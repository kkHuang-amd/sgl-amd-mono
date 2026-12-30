# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/device/ops.py
"""Device-side primitives of the mono kernels: wave reductions and shuffles, the
approximate hardware math, bf16 / fp8 packing, buffer resources, the
execution-model constants and the kernel symbol naming.

Ported from the FlyDSL GLM-5 layer kernel (ROCm/FlyDSL branch
``glm5-mla-moe-layer-monokernel`` @ 1e28fd8a,
``kernels/mla_moe_layer/shared_reuse_moe_kernel.py``). Only published flydsl APIs
and aiter's vendored ``buffer_ops`` / ``dpp_utils`` are used.

Every function but ``kernel_symbol`` and ``launcher`` is traced inside a
``@flyc.kernel`` body.

Raw boundaries kept, for want of an equivalent on the pinned FlyDSL:
``buffer_ops`` loads / stores (the kernels take raw Int64 addresses, no tensors
for ``make_buffer_tensor``); raw MFMA intrinsics (hand-laid operands: permlane
transposes, fp8 packing, MXFP4 scales); the LLVM intrinsics here (``expect``,
``s_memrealtime``, the approximate rsq / rcp / exp2) and the struct unpacking of
``permlane*_swap``.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key import (  # noqa: F401
    kernel_symbol,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    THREADS,
    WAVES,
)

# gfx95x cache policy bits (LLVM CPol): SC0 = 1, SC1 = 16. SC1 alone is device
# scope (past the per-XCD caches); SC0 | SC1 is system scope (peers over XGMI).
CM_DEV = 16


CM_SYS = 17


# NT = 2: nontemporal. A weight a layer reads once streams past the caches it
# would only evict the step's reused data from
CM_NT = 2


def launcher(symbol):
    """``flyc.jit`` for the launcher of the kernel named ``symbol``
    (``kernel_symbol``), named ``launch_<stem>_<params>`` after it: FlyDSL
    names a launcher's cache directory after the function, on its first call.
    Renamed once jitted: the rewriter finds the function by its name."""
    name = re.fullmatch(r"_ZN4mono\d+(\w+)E", symbol)[1]

    def jit(fn):
        jitted = flyc.jit(fn)
        jitted.func.__name__ = f"launch_{name}"
        return jitted

    return jit


@dataclass(frozen=True)
class Resource:
    """A buffer resource built once (``bound``) for several accesses in a row
    -- one destination's stores of a push: ``rsrc`` hands it back as it is,
    so a lane-table base (``LaneAddr``) is read and its words built once, not
    at every store."""

    value: object


def bound(addr, nbytes=None) -> Resource:
    """``addr``'s buffer resource, built here once (``Resource``)."""
    return Resource(rsrc(addr, nbytes))


def rsrc(addr, nbytes=None):
    """``addr``'s buffer resource (a ``Resource`` is one already built)."""
    if const_expr(isinstance(addr, Resource)):
        return addr.value
    if const_expr(isinstance(addr, LaneAddr)):
        addr = addr.address()
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def lds_dma(r, byte, lds, size, aux=0, offset=0, base=0):
    """An async buffer load of ``size`` bytes a lane at byte ``base`` +
    ``byte`` of the resource ``r`` into LDS (``base`` wave uniform, the
    instruction's SGPR offset: a lane's ``byte`` then stays one VGPR over
    copies whose source moves alike): the wave's active lane l lands at
    ``lds`` (wave uniform) + l ``size``; ``offset`` (bytes, a build-time
    0 .. 4095, the instruction's own) moves both the source and the LDS
    address, so copies at fixed distances share one ``byte`` and ``lds``
    (one M0). The
    compiler's wait insertion does not track it:
    the issuing wave waits for its copies before a barrier publishes them --
    ``rocdl.asyncmark`` groups and ``rocdl.wait_asyncmark`` (aiter's
    ``bmm_a8w8_mxscale_gfx950``) where every wave issues alike, an explicit
    vmcnt of the wave's own count (``ring_publish``; aiter's mega_moe) where
    the copies are issued under a branch, whose count the marks lose; that
    count holds in issue order, which ``close_dma_group`` fixes. A GEMV
    streaming its token rows this way is ``ring_gemv.ring_gemv``."""
    rocdl.raw_ptr_buffer_load_async_lds(
        r,
        fx.to_llvm_ptr(lds),
        fx.Int32(size).ir_value(),
        fx.Int32(byte).ir_value(),
        fx.Int32(base).ir_value(),
        fx.Int32(offset).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), aux),
    )


def close_dma_group():
    """End a group of this wave's async LDS copies (``lds_dma``, a
    ``global_load_async_lds``): the scheduler moves no instruction across, so
    the group stays ahead of every vector-memory op issued after it -- the
    issue order a later vmcnt count of the groups still in flight holds in
    (``ring_publish``; vmcnt retires in order)."""
    rocdl.sched_barrier(0)


def ring_copies_landed(pending=0):
    """A copying wave's copies landed: every vector-memory op of this wave
    but its last ``pending`` (its copies of the stages the readers take next;
    those still in flight are later stages' copies or loads past them), the
    groups closed first so the count holds in issue order. The barrier is the
    caller's -- one after a per-wave branch of these, not one a branch (an
    ``ordered_barrier`` is opaque: LLVM merges no copies of it)."""
    close_dma_group()
    rocdl.s_waitcnt(vmcnt=pending)


def ring_publish(pending=0):
    """A copying wave's side of an LDS ring barrier: its copies landed
    (``ring_copies_landed``), then the barrier (``ordered_barrier``). Unlike
    ``gpu.barrier`` it leaves the ``pending`` loads in flight."""
    ring_copies_landed(pending)
    ordered_barrier()


def ordered_barrier():
    """``s_barrier`` that waits for no counter but orders memory in the
    compiler: an inline asm with a memory clobber, so no load or store moves
    across it (``rocdl.s_barrier`` alone is memory-free to LLVM's IR passes).
    The wave's own accesses still in flight stay so: a caller that publishes
    or releases waits for them first."""
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def ring_release():
    """A reading wave's side of an LDS ring barrier: this wave's LDS reads
    returned (``lgkmcnt(0)``), then the barrier (``ordered_barrier``) -- a
    copy issued past it into a stage it read does not land under a read in
    flight. Unlike ``gpu.barrier`` its vector loads (weights ahead) stay in
    flight."""
    rocdl.s_waitcnt(lgkmcnt=0)
    ordered_barrier()


def permlane_swap(off, x, y):
    """v_permlane{32,16}_swap on registers (x, y): off 32 trades x's upper-half
    lanes with y's lower-half lanes; off 16 trades x's odd 16-lane rows with y's
    even rows (each within its half). -> (x', y')."""
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    pr = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(fx.Int32(x)),
        as_ir_value(fx.Int32(y)),
        False,
        False,
    )
    return tuple(fx.Int32(llvm.extractvalue(T.i32, pr, [j])) for j in range(2))


def lane_gather(v, src_lane):
    """Lane ``src_lane``'s value of v, a source lane a lane (ds_bpermute)."""
    return fx.Int32(
        rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v).ir_value())
    )


def readlane(v, src_lane):
    """Lane ``src_lane``'s value of v (wave-uniform)."""
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    r = fx.Int32(rocdl.readlane(T.i32, bits, fx.Int32(src_lane)))
    return r.bitcast(fx.Float32) if isinstance(v, fx.Float32) else r


def swizzle(v, and_mask, or_mask, xor_mask=0):
    """``ds_swizzle_b32`` in its bitmask mode: each lane takes v of lane
    ((lane & and_mask) | or_mask) ^ xor_mask within its 32 (5-bit masks). One
    LDS-path op, no LDS memory, a per-lane gather a ``readlane`` cannot do."""
    assert max(and_mask, or_mask, xor_mask) < 32, (and_mask, or_mask, xor_mask)
    offset = and_mask | or_mask << 5 | xor_mask << 10
    return fx.Int32(
        rocdl.ds_swizzle(T.i32, as_ir_value(fx.Int32(v)), as_ir_value(fx.Int32(offset)))
    )


def byte_perm(hi, lo, sel):
    """``v_perm_b32``: byte i of the result is byte (sel >> 8 i) & 0xFF of the
    pair (hi, lo) -- 0..3 lo's bytes, 4..7 hi's, 0x0c a zero byte. Four bytes
    picked per lane from two words in one op."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.perm",
            [as_ir_value(fx.Int32(hi)), as_ir_value(fx.Int32(lo)), as_ir_value(fx.Int32(sel))],
            [], [],
        )
    )  # fmt: skip


def readlane64(v, src_lane):
    """Lane ``src_lane``'s 64-bit value of v (wave-uniform)."""
    return fx.Int64(rocdl.readlane(T.i64, fx.Int64(v), fx.Int32(src_lane)))


def memrealtime():
    """s_memrealtime: the 100 MHz device clock (no FlyDSL wrapper)."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def pin_v(v):
    """``v`` (a per-lane Int32) through an opaque move, here: the lane math built
    on it is computed at its use, where LLVM would otherwise hoist it out of a task
    loop or CSE it across stages into registers held for the whole kernel (spills,
    and a kernel with scratch is refused: ``runtime.build_gate``)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [fx.Int32(v).ir_value()], "v_mov_b32 $0, $1", "=v,v",
            has_side_effects=True,
        )
    )  # fmt: skip


def pin_s(v):
    """``pin_v`` for a wave-uniform Int32: an SGPR LLVM cannot merge with
    another copy (an empty asm tied to its input, no instruction), so the
    scalar math built on it, an LDS row address an M0 takes, say, stays inside
    the loop that uses it instead of a register set held across the loop."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [uniform(v).ir_value()], "; pin $0", "=s,0",
            has_side_effects=True,
        )
    )  # fmt: skip


# ``own_kernarg_s64`` / ``own_kernarg_s32``'s asm strings: a counter restarted
# at each trace. FlyDSL traces a launcher in an MLIR context of its own every
# time and keys its cache by the traced IR: a process-wide counter gave a
# retrace (or another process) other strings, so a rebuild never hit the cache
_KERNARG_TAG = [itertools.count(), None]


def _kernarg_tag():
    """The next string of the current trace (a new MLIR context restarts
    the counter)."""
    ctx = ir.Context.current
    if ctx is not _KERNARG_TAG[1]:
        _KERNARG_TAG[0], _KERNARG_TAG[1] = itertools.count(), ctx
    return f"f{next(_KERNARG_TAG[0])}"


def own_kernarg_s64(v):
    """A wave-uniform Int64 kernel argument through an ``s_mov_b64`` of an
    asm string of its own (no side effects, so it schedules freely): a value
    LLVM cannot merge with another. A kernel argument read late (a scratch or
    peer base) taken through it at the kernel's start is a value of its own,
    not a part of a merged 4- / 8-dword kernarg load whose whole tuple is
    then held in SGPRs across the kernel."""
    return fx.Int64(
        llvm.inline_asm(
            T.i64, [fx.Int64(v).ir_value()], f"s_mov_b64 $0, $1 ; {_kernarg_tag()}",
            "=s,s",
        )
    )  # fmt: skip


def own_kernarg_s32(v):
    """``own_kernarg_s64`` for a wave-uniform Int32 (``s_mov_b32``)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [fx.Int32(v).ir_value()], f"s_mov_b32 $0, $1 ; {_kernarg_tag()}",
            "=s,s",
        )
    )  # fmt: skip


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def _hw_f32(name, x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(x).ir_value()], [], [])
    )


def hw_rsq(x):
    """v_rsq_f32 (~1 ulp, no libm range fixups)."""
    return _hw_f32("llvm.amdgcn.rsq.f32", x)


def hw_rcp(x):
    return _hw_f32("llvm.amdgcn.rcp.f32", x)


def hw_exp2(x):
    return _hw_f32("llvm.amdgcn.exp2.f32", x)


def rms_rstd(total, n: int, eps: float):
    """aiter's RMSNorm rstd (``rmsnorm2d_fwd``'s HIP kernel, built with
    -ffast-math) of a row whose squares sum to ``total`` over ``n`` columns:
    the mean as ``total`` times the reciprocal of ``n`` (its v_rcp_f32 of a
    runtime ``n``, the correctly rounded 1/n at the widths a mono norm takes,
    512 and 5120), ``eps`` added in f64, then v_rsq_f32."""
    mean = fx.Float32(total) * fx.Float32(1.0 / n)
    return hw_rsq(fx.Float32(fx.Float64(mean) + fx.Float64(eps)))


LOG2E = 1.4426950408889634


def exp_f32(x):
    """``tl.exp``: exp2(x log2(e)) through ``llvm.exp2.f32``, its denormal
    range kept (``hw_exp2`` is the bare v_exp_f32)."""
    return _hw_f32("llvm.exp2.f32", fx.Float32(x) * fx.Float32(LOG2E))


def div_rn(x, d, r):
    """``x / d`` rounded to nearest, bit-identical to the IEEE division, given
    ``r = 1.0 / d`` from one true division per divisor (Markstein: a quotient
    within 1 ulp plus its exact fma residual times RN(1/d) rounds correctly)."""
    q = x * r
    return fx.Float32(fmath.fma(fx.Float32(fmath.fma(-q, d, x)), r, q))


def xshfl(v, off):
    """Value of lane ``lane ^ off``: offsets 32 / 16 via v_permlane*_swap, in-row
    offsets via DPP (VALU latency, not LDS); 8 is one row_ror:8, which within a
    16-lane row is lane ^ 8 exactly. A lane whose partner is inactive keeps its
    own v (every in-row move's old operand is v). Powers of two only: any other
    offset would take the lane ^ 1 path."""
    assert off in (1, 2, 4, 8, 16, 32), off
    if off >= 16:
        return v.shuffle_xor(off, 64)
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x128, 0xF, 0xF, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32) if is_f else y


def xred(v, off, op):
    """op(v, lane ^ off) for a symmetric op; 32 / 16 take both halves of one swap."""
    if off < 16:
        return op(v, xshfl(v, off))
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    a, b = permlane_swap(off, x, x)
    if is_f:
        return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    return op(type(v)(a), type(v)(b))


def _add(a, b):
    return a + b


def butterfly(v, offsets, op=_add):
    """Butterfly reduction over the given xor offsets, in the given order.

    The order is the numerical contract: the aiter per-head norm reduces 32
    lanes with offsets 16, 8, 4, 2, 1, and matching it keeps rstd bit-exact."""
    for off in offsets:
        v = xred(v, off, op)
    return v


def butterflies(vs, offsets, op=_add):
    """``butterfly`` of each of ``vs``, an offset of all of them before the next:
    independent reductions issued side by side, so their cross-lane latencies
    overlap instead of adding up. Each value's order is ``butterfly``'s."""
    for off in offsets:
        vs = [xred(v, off, op) for v in vs]
    return vs


def traced(fn):
    """Apply flydsl's AST rewriting to a helper, so its ``while`` / ``if`` over
    traced values lower to scf ops. Kernels rewrite only their own body."""
    return ASTRewriter.transform(fn)


def dpp_i32(x, ctrl):
    """DPP ``ctrl`` of an i32 (every row and bank; a lane reading outside its
    row takes 0)."""
    return fx.Int32(update_dpp_i32(fx.Int32(0), x, ctrl, 0xF, 0xF, True))


def row_shr(v, lane, k):
    """DPP row_shr:k of an f32: lane - k of the same 16-lane row, else 0."""
    moved = lane_gather(v.bitcast(fx.Int32), fx.max(lane - k, 0)).bitcast(fx.Float32)
    return fx.Float32((lane % 16 >= k).select(moved, fx.Float32(0.0)))


def wave_prefix_dpp(v, op=_add):
    """Inclusive prefix ``op`` (sum by default; ``fx.max`` of values >= 0) of an
    Int32 or Float32 over the wave's 64 lanes in lane order: DPP row shifts
    within 16-lane rows, then the row broadcasts 15 and 31 (gfx9; six DPP steps,
    no exchange and select a step as ``wave_incl_scan``). A lane shifted in from
    outside its row reads 0 (+0.0)."""
    is_f = isinstance(v, fx.Float32)
    v = v if is_f else fx.Int32(v)
    for ctrl, rows in ((0x111, 0xF), (0x112, 0xF), (0x114, 0xF), (0x118, 0xF),
                       (0x142, 0xA), (0x143, 0xC)):  # fmt: skip
        bits = v.bitcast(fx.Int32) if is_f else v
        moved = fx.Int32(update_dpp_i32(fx.Int32(0), bits, ctrl, rows, 0xF, False))
        v = op(v, moved.bitcast(fx.Float32) if is_f else moved)
    return v


def global_load(addr, words=1, nt=False):
    """``words`` i32 (1, 2 or 4) at the 64-bit global address ``addr``. A pool
    past 4 GiB is reached only this way: a buffer load's offset (index x stride
    included) is 32 bits. ``nt``: nontemporal."""
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if words == 1 else ir.VectorType.get([words], i32)
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr)))
    return llvm.LoadOp(
        ty, ptr.result, alignment=4 * words, nontemporal=nt or None
    ).result


def ld_i32(ptr, i):
    """Word ``i`` of a buffer, a plain Int32 load."""
    return fx.Int32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32))


def ld_f32(ptr, i, dtype=None):
    """Element ``i`` of a buffer of ``dtype`` (f32 when None, or bf16 widened)
    as f32. (``T.f32`` needs an MLIR context: not a default argument.)"""
    dtype = T.f32 if dtype is None else dtype
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=dtype))


def st_dev(v, ptr, i):
    """Word ``i`` of a buffer stored at device scope: past the per-XCD L2, so
    another CTA reads it after the flag that follows."""
    bo.buffer_store(v, rsrc(ptr), i, cache_modifier=CM_DEV)


def ld_dev(ptr, i, words=1):
    """``words`` i32 (1, 2 or 4) of a buffer from word ``i``, at device scope
    (past the per-XCD L2)."""
    return bo.buffer_load(
        rsrc(ptr), i, vec_width=words, dtype=T.i32, cache_modifier=CM_DEV
    )


LOAD_BATCH = 4  # rounds of a strided loop whose loads go out together


def first_rounds(tid, n, load, batch=LOAD_BATCH):
    """``batched_rounds``' first batch of loads, issued by a caller ahead of a
    wait the loads do not depend on (``batched_rounds(..., first=)``)."""
    rounds = -(-n // THREADS)
    return [load(fx.min(tid + THREADS * i, n - 1)) for i in range(min(batch, rounds))]


@traced
def batched_rounds(tid, n, load, use, batch=LOAD_BATCH, first=None):
    """A CTA's strided loop over elements v = tid + THREADS i < n (n a Python
    int): ``load(v)`` of ``batch`` rounds issued before any ``use(v, loaded)``.
    A round whose ``use`` stores to global memory keeps the next round's loads
    behind it (they may alias), so the rounds' loads would go out in series. A
    round past n loads element n - 1 (in range) and uses nothing. ``first``:
    the first batch's loads, already issued (``first_rounds``)."""
    rounds = -(-n // THREADS)
    assert first is None or len(first) == min(batch, rounds), (len(first), n)
    for b0 in range_constexpr(0, rounds, batch):
        idx = range(b0, min(b0 + batch, rounds))
        if const_expr(b0 == 0 and first is not None):
            got = first
        else:
            got = [load(fx.min(tid + THREADS * i, n - 1)) for i in idx]
        for i, g in zip(idx, got):
            v = tid + THREADS * i
            if v < n:
                use(v, g)


def rows_to_lds(tid, src, rows, row_words, dst, dst_row):
    """``rows`` rows of ``row_words`` words (a multiple of 4) read at device scope
    from address ``src`` -> LDS ``dst``, a row every ``dst_row`` words: 16 B a
    lane, the loads batched (``batched_rounds``)."""
    assert row_words % 4 == 0, row_words
    batched_rounds(
        tid, rows * row_words // 4,
        lambda v: fx.Vector(ld_dev(src, v * 4, 4)),
        lambda v, w: fx.ptr_store(
            w, dst + (v * 4 // row_words * dst_row + v * 4 % row_words)
        ),
    )  # fmt: skip


def mfma_bf16(a, b, c):
    return fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))


def row_sum(red, r, t, waves=None):
    """Row r, token t of the waves' 16x16 MFMA accumulators (wave w's at ``red``
    + (w * 64 + lane) * 4), summed in wave order from 0 (``waves``: which, in
    order; all of them by default)."""
    tot = fx.Float32(0.0)
    for w in waves if waves is not None else range(WAVES):
        tot = tot + fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))
    return tot


def head_sum(terms):
    """The sum over 32 index heads of w_h relu(dot_h), in the order aiter's
    gluon ``deepgemm_fp8_paged_mqa_logits`` reduces it: ``terms[h, e]`` =
    (relu term, weight) of head 16 h + 4 (lane // 16) + e; k = 4 h + e, pairs
    (0,2)(1,3)(4,6)(5,7) as fma(w_a r_a, w_b r_b), (s0 + s2) + (s1 + s3), then
    the lane groups xor 32, then xor 16."""
    rw = [terms[k // 4, k % 4] for k in range(8)]
    firsts = [
        fx.Float32(fmath.fma(rw[a][0], rw[a][1], rw[b][0] * rw[b][1]))
        for a, b in ((0, 2), (1, 3), (4, 6), (5, 7))
    ]
    v = (firsts[0] + firsts[2]) + (firsts[1] + firsts[3])
    for off in (32, 16):
        v = xred(v, off, lambda x, y: x + y)
    return v


def mfma_fp8(a, b, c):
    """16x16x32 fp8 x fp8 MFMA, unscaled: ``a`` / ``b`` an i64 of 8 E4M3 each."""
    return fx.Vector(
        rocdl.mfma_f32_16x16x32_fp8_fp8(T.vec(4, T.f32), [a, b, c, 0, 0, 0])
    )


def ballot(pred):
    """The wave's lanes where ``pred`` holds, a bit a lane."""
    return fx.Int64(rocdl.ballot(T.i64, as_ir_value(pred)))


def popcount(x):
    return fx.Int32(fx.ctpop(x))


def lanes_below(bal, lane):
    """How many of the lanes in ballot ``bal`` are below ``lane``."""
    return popcount(bal & ((fx.Int64(1) << fx.Int64(lane)) - 1))


def load_ptr64(table, i):
    """Entry ``i`` of an i64 table in memory, wave-uniform (each half through
    ``uniform``): a peer's buffer base, a kernel argument block's pointer."""
    pw = fx.Vector(bo.buffer_load(rsrc(table), i * 2, vec_width=2, dtype=T.i32))
    return (fx.Int64(uniform(pw[1])) << 32) | fx.Int64(fx.Uint32(uniform(pw[0])))


def _read_lane(v, lane):
    """Lane ``lane`` (a Python int, or a wave-uniform traced Int32) of the
    per-lane Int32 ``v``. A Python int lane comes through ``pin_s``, so LLVM
    neither hoists nor merges the read: its value lives from here to its use.
    The read stays the intrinsic: as inline asm the hazard recognizer would not
    see the VALU write of the SGPR a buffer access then takes for its resource."""
    if const_expr(isinstance(lane, int)):
        lane = pin_s(lane)
    return fx.Int32(
        rocdl.readlane(T.i32, fx.Int32(v).ir_value(), fx.Int32(lane).ir_value())
    )


# a lane table's (``lane_table64``) high words from this lane on
HALF_WAVE = 32


@dataclass(frozen=True)
class LaneAddr:
    """A wave-uniform 64-bit address in one VGPR (``lane_table64``): entry
    ``lane``'s low word in that lane, its high word in lane ``lane`` + 32, plus
    byte ``offset``. ``address()`` reads it where it is used (``rsrc`` takes
    one), so an address every stage uses holds no SGPRs between its uses, and
    no load either. ``v_readlane`` reads any lane whatever the exec mask, so
    an access inside a branch reads the table as well as one outside it, as
    long as the table is not written over under a partial mask there: a VGPR
    moved under one (an AGPR spill reloaded, a copy in a divergent block)
    keeps only its active lanes. The build gate refuses a build addressing
    scratch (``runtime.build_gate``), whose spill reloads are such writes;
    where a build wrote the table over under a branch, the access reads its
    base before the branch (``sync.Addr.read_base``: the mono LM head's
    fans)."""

    words: object
    lane: object
    offset: object = 0

    def __add__(self, delta):
        return replace(self, offset=self.offset + delta)

    def address(self):
        lo = _read_lane(self.words, self.lane)
        hi = _read_lane(self.words, self.lane + HALF_WAVE)
        a = (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))
        if const_expr(isinstance(self.offset, int) and self.offset == 0):
            return a
        return a + fx.Int64(self.offset)


def lane_table64(table, n):
    """Entries 0 .. n - 1 (n <= 32) of an i64 table in memory in one VGPR, one
    load a wave at full exec (``pin_v`` keeps it there): entry p's low word in
    lane p, its high word in lane p + 32 (``LaneAddr``)."""
    assert n <= HALF_WAVE, f"{n} entries: a lane table holds {HALF_WAVE}"
    lane = fx.Int32(fx.thread_idx.x) % 64
    entry = fx.min(lane % HALF_WAVE, n - 1)
    return pin_v(
        bo.buffer_load(
            rsrc(table), entry * 2 + lane // HALF_WAVE, vec_width=1, dtype=T.i32
        )
    )


def bf16_round(a):
    return fx.Float32(fx.Float32(a).to(fx.BFloat16))


def bf16_pair(a, b):
    """Two f32 -> one f32-typed word holding (bf16(a), bf16(b))."""
    return (
        fx.Vector.from_elements([a, b], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Float32)[0]
    )


def bf16_words(vals):
    """Eight f32 -> four packed bf16 pair words (RNE)."""
    return fx.Vector.from_elements(
        [bf16_pair(vals[2 * e], vals[2 * e + 1]).bitcast(fx.Int32) for e in range(4)],
        fx.Int32,
    )


def i64_of(lo, hi):
    """The Int64 of words (lo, hi)."""
    return fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(
        fx.Int64
    )[0]


def i64_words(v):
    """An Int64's words (lo, hi)."""
    w = fx.Vector.from_elements([fx.Int64(v)], fx.Int64).bitcast(fx.Int32)
    return w[0], w[1]


def words4(ptr, at):
    """Words ``at`` .. + 3 of the buffer at ``ptr``, one 16-byte load."""
    return fx.Vector(bo.buffer_load(rsrc(ptr), at, vec_width=4, dtype=T.i32))


def lds_bytes(struct) -> int:
    """The LDS an ``fx.struct`` class takes, alignment included."""
    return struct.__dsl_size_of__()


def bf_lo(w):
    """The f32 of a packed bf16 pair word's low half."""
    return (w << 16).bitcast(fx.Float32)


def bf_hi(w):
    """The f32 of a packed bf16 pair word's high half."""
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def bf2_f32(w):
    """Packed bf16 pair word -> (f32 low, f32 high)."""
    return bf_lo(w), bf_hi(w)


def fp8_pack4(a, b, c, d):
    """Four f32 (already in range) -> one dword of four E4M3 bytes, RNE."""
    lo = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False))
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, c, d, lo, True))


# --- moved verbatim from GLM-5.2's second copy of this file ---


def read_lane_i32(value, lane):
    """Read one i32 from ``lane`` while keeping IR conversion local."""

    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(value), fx.Int32(lane)))


def mxfp8_to_bf16x8(word0, word1, scale):
    """Convert two dwords of eight FP8 values with one E8M0 block scale to BF16."""

    scale = as_ir_value(scale)
    parts = []
    for word in (word0, word1):
        for half in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(word), scale, bool(half)
                )
            )
            parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)
