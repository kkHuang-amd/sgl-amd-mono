# SPDX-License-Identifier: Apache-2.0
"""The compressor's rows of a 12/24/48-row step on SGLang's records, a launch of
its own (``compress.build_compress``): requests of six rows each.

ATOM's projection of every row, then a row a workgroup: at ratio 2 the pair of
an even position is parked in the request's ring and an odd one is pooled with
the row before it (in the block, or the ring for a block's first row); at ratio 1
every row is an entry. The V4 record, RoPE, FP4 rounding and index key are the
text of the 6-row builds (``sgl_c2_finish``, ``sgl_c1_finish``) without their
second copy for a reader in the same launch: the readers are later launches."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import mfma_bf16
from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.device import BLOCKS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.sgl_c2_finish import (
    CM_DEV,
    COLS,
    DATA,
    DIM,
    FT,
    IDX,
    KEY,
    LAT,
    NOPE,
    NOPE_T,
    REC_WORDS,
    ROPE_D,
    _fake_kv,
    _ring_pair,
    atom_publish,
    await_all,
    bf16_round,
    butterfly,
    ceil_exp,
    clamp_fp8,
    div_rn,
    fma,
    fp8_pack4,
    fp8_roundtrip,
    gstore,
    hw_rsq,
    index_key_rest,
    ld_f32,
    ld_i32,
    mx_mul,
    plus,
    record_scales,
    rsrc,
    stage_index_key,
    wk_weights,
    xshfl,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    bf16_pair,
    exp_f32,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    ld_f32 as read_float,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    readlane,
    traced,
    uniform,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.trace import enter_stage

from .index_query import FP4_MIN_AMAX, _e2m1

BLOCK_ROWS = 6  # a request's rows


def pair_loads(c, a, t, t0, per_req, owns_k):
    """Every load of row t's finish that waits on nothing (``stage_finish``), issued
    before its wait on the GEMM."""
    tid, lane = c["tid"], c["lane"]
    tg = plus(t0, t)
    tx = fx.min(tid, FT - 1)
    d0 = 2 * tx
    pos = ld_i32(a["pos"], 2 * tg)
    req = ld_i32(a["comp_req"], 2 * tg)
    L = dict(
        tg=tg, tx=tx, d0=d0, pos=pos, req=req,
        loc=ld_i32(a["comp_loc"], a["comp_loc_words"] * tg),
        nw=[c["ldbf"](a["comp_nw"], d0 + i) for i in range(2)],
    )  # fmt: skip
    ring = a["comp_ring_size"]
    wo = pos % ring
    rrow = req * ring + (wo == 0).select(ring - 1, wo - 1)
    L |= dict(wo=wo, ko=_ring_pair(a, rrow, d0), so=_ring_pair(a, rrow, DIM + d0))
    fb = fx.max(pos - 1, 0) * ROPE_D + 2 * fx.max(tx - NOPE_T, 0)
    L |= dict(fre=ld_f32(a["comp_freqs"], fb), fim=ld_f32(a["comp_freqs"], fb + 1))
    if const_expr(owns_k):
        lane32 = lane % 32
        L["iloc"] = ld_i32(a["comp_iloc"], 2 * tg)
        L["kn"] = [
            c["ldbf"](a["comp_kn"], i)
            for i in (2 * lane32, 2 * lane32 + 1, IDX // 2 + 2 * lane32, IDX // 2 + 2 * lane32 + 1)
        ]  # fmt: skip
        ifb = (pos & fx.Int32(-2)) * ROPE_D + 2 * lane32
        L |= dict(
            ifre=ld_f32(a["comp_freqs"], ifb), ifim=ld_f32(a["comp_freqs"], ifb + 1)
        )
    return L


@flyc.jit
def stage_pairs(c, a, t, t0, per_req, wks, wait, pairs):
    """Row t (step row t0 + t) once every GEMM task published: flash_c2_decode_kernel's
    row (``flash_c2_decode_kernel<Verify>`` for per_req > 1), then its index key where
    ``wks`` (``wk_weights``) is given."""
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    L = pair_loads(c, a, t, t0, per_req, wks is not None)
    enter_stage("cp.pool")
    wait(c, [(0, COLS // 16)])
    c["stamp"](2)
    tg, tx, d0, pos, req, loc = (L[k] for k in ("tg", "tx", "d0", "pos", "req", "loc"))
    mine = tid < FT
    ring = a["comp_ring_size"]
    wo = L["wo"]
    kn, sn = pairs(c, [(tg, d0), (tg, DIM + d0)])
    ko, so = L["ko"], L["so"]
    if const_expr(per_req > 1):
        # a verify block: every row but the first pairs with the row before it
        inb = (fx.Int32(tg) % per_req) != 0
        prev = fx.max(fx.Int32(tg) - 1, 0)
        kp, sp = pairs(c, [(prev, d0), (prev, DIM + d0)])
        ko = [inb.select(kp[i], ko[i]) for i in range(2)]
        so = [inb.select(sp[i], so[i]) for i in range(2)]
    if const_expr(c["key"].cporder & 2):
        # behind the projected rows: these land under the pool's arithmetic
        wks = wk_weights(c, a, 0, c["key"].rows)
    live = loc != 0
    odd = (pos & 1) == 1
    if live & ((pos & 1) == 0) & mine:
        wrow = (req * ring + wo) * COLS
        for col, v in ((d0, kn), (DIM + d0, sn)):
            bo.buffer_store(
                fx.Vector.from_elements(v, fx.Float32), rsrc(a["comp_ring"]), wrow + col
            )
    if live & odd:
        # the pool: with two scores exp(-|s0 - s1|) is the whole softmax
        stg = []
        for i in range_constexpr(2):
            delta = so[i] - sn[i]
            e = fx.Float32(fmath.exp(-abs(delta)))
            up = delta > 0.0
            s0 = up.select(fx.Float32(1.0), e)
            s1 = up.select(e, fx.Float32(1.0))
            stg.append(bf16_round((ko[i] * s0 + kn[i] * s1) / (fx.Float32(1.0) + e)))
        ssq = butterfly(stg[0] * stg[0] + stg[1] * stg[1], (32, 16, 8, 4, 2, 1))
        if (lane == 0) & mine:
            fx.ptr_store(ssq, red + wave)
        gpu.barrier()
        tot = ((fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + fx.ptr_load(red + 2)) + (
            fx.ptr_load(red + 3)
        )
        nf = hw_rsq(tot * fx.Float32(1.0 / DIM) + a["comp_eps"])
        c["stamp"](3)
        out = [bf16_round((stg[i] * nf) * L["nw"][i]) for i in range(2)]
        if mine:
            for i in range_constexpr(2):
                fx.ptr_store(out[i].bitcast(fx.Int32), lds + (LAT + d0 + i))
        c["stamp"](4)
        # RoPE of the tail at the position the latent stands for
        is_rope = tx >= NOPE_T
        fre, fim = L["fre"], L["fim"]
        re = bf16_round(out[0] * fre - out[1] * fim)
        im = bf16_round(out[0] * fim + out[1] * fre)
        v = [is_rope.select(re, out[0]), is_rope.select(im, out[1])]
        # FP4 fake quant over 16 elements (8 threads), its scale E4M3
        amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4), fx.max)
        raw = fx.min(
            fx.max(amax * fx.Float32(1.0 / 6.0), fx.Float32(2.0**-9)), fx.Float32(448.0)
        )
        scale = fp8_roundtrip(raw, raw)[0]
        sinv = fx.Float32(1.0) / scale
        v = [_fake_kv(v[i], scale, sinv) for i in range(2)]
        # the V4 record: e4m3 nope with a UE8M0 scale a 64-block (32 threads), bf16 rope
        amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4, 8, 16), fx.max)
        rcode = ceil_exp(
            div_rn(
                fx.max(amax, fx.Float32(1e-4)),
                fx.Float32(448.0),
                fx.Float32(1.0 / 448.0),
            )
        )
        inv = mx_mul(rcode)
        q0, q1 = clamp_fp8(v[0] * inv), clamp_fp8(v[1] * inv)
        word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
        rope_word = (
            fx.Vector.from_elements(v, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        )
        out_loc = loc >> 1
        blk = a["comp_block"]
        base = a["comp_pool"] + fx.Int64(out_loc // blk) * fx.Int64(
            a["comp_pool_stride"]
        )
        off = out_loc % blk
        rec = base + fx.Int64(off * DATA)
        if mine & (tx % 32 == 0) & (tx < NOPE_T):
            fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tx // 32)
        gpu.barrier()
        if mine:
            at = tg * REC_WORDS
            if tx < NOPE_T:
                if tx % 2 == 0:
                    gstore(rec + fx.Int64(2 * tx), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
            if tx == 0:
                sc = base + fx.Int64(blk * DATA + off * 8)
                words = record_scales(red)
                gstore(sc, fx.Vector.from_elements(words, fx.Int32), words=2)
        c["stamp"](5)
        if const_expr(wks is not None):
            gpu.barrier()
            stage_index_key(c, a, L, wks)
            c["stamp"](7)
    gpu.barrier()


def row_loads(c, a, t):
    tid, lane = c["tid"], c["lane"]
    tg = plus(0, t)
    tx = fx.min(tid, FT - 1)
    d0 = 2 * tx
    lane32 = lane % 32
    pos = ld_i32(a["pos"], 2 * tg)
    fb = pos * ROPE_D + 2 * fx.max(tx - NOPE_T, 0)
    ifb = pos * ROPE_D + 2 * lane32
    return dict(
        tg=tg,
        tx=tx,
        d0=d0,
        pos=pos,
        loc=ld_i32(a["comp_loc"], 2 * tg),
        iloc=ld_i32(a["comp_iloc"], 2 * tg),
        nw=[c["ldbf"](a["comp_nw"], d0 + i) for i in range(2)],
        fre=ld_f32(a["comp_freqs"], fb),
        fim=ld_f32(a["comp_freqs"], fb + 1),
        kn=[
            c["ldbf"](a["comp_kn"], i)
            for i in (
                2 * lane32,
                2 * lane32 + 1,
                IDX // 2 + 2 * lane32,
                IDX // 2 + 2 * lane32 + 1,
            )
        ],
        ifre=ld_f32(a["comp_freqs"], ifb),
        ifim=ld_f32(a["comp_freqs"], ifb + 1),
    )


@flyc.jit
def stage_rows(c, a, t, wks, wait, pairs):
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    L = row_loads(c, a, t)
    enter_stage("cp.pool")
    wait(c, [(0, DIM // 16)])
    c["stamp"](2)
    tg, tx, d0, loc = (L[k] for k in ("tg", "tx", "d0", "loc"))
    mine = tid < FT
    (stg,) = pairs(c, [(tg, d0)])
    if loc > 0:
        ssq = butterfly(stg[0] * stg[0] + stg[1] * stg[1], (32, 16, 8, 4, 2, 1))
        if (lane == 0) & mine:
            fx.ptr_store(ssq, red + wave)
        gpu.barrier()
        tot = ((fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + fx.ptr_load(red + 2)) + (
            fx.ptr_load(red + 3)
        )
        nf = hw_rsq(tot * fx.Float32(1.0 / DIM) + a["comp_eps"])
        c["stamp"](3)
        out = [bf16_round((stg[i] * nf) * L["nw"][i]) for i in range(2)]
        if mine:
            for i in range_constexpr(2):
                fx.ptr_store(out[i].bitcast(fx.Int32), lds + (LAT + d0 + i))
        c["stamp"](4)
        # RoPE of the tail at the position the latent stands for
        is_rope = tx >= NOPE_T
        fre, fim = L["fre"], L["fim"]
        re = bf16_round(out[0] * fre - out[1] * fim)
        im = bf16_round(out[0] * fim + out[1] * fre)
        v = [is_rope.select(re, out[0]), is_rope.select(im, out[1])]
        # FP4 fake quant over 16 elements (8 threads), its scale E4M3
        amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4), fx.max)
        raw = fx.min(
            fx.max(amax * fx.Float32(1.0 / 6.0), fx.Float32(2.0**-9)), fx.Float32(448.0)
        )
        scale = fp8_roundtrip(raw, raw)[0]
        sinv = fx.Float32(1.0) / scale
        v = [_fake_kv(v[i], scale, sinv) for i in range(2)]
        # the V4 record: e4m3 nope with a UE8M0 scale a 64-block (32 threads), bf16 rope
        amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4, 8, 16), fx.max)
        rcode = ceil_exp(
            div_rn(
                fx.max(amax, fx.Float32(1e-4)),
                fx.Float32(448.0),
                fx.Float32(1.0 / 448.0),
            )
        )
        inv = mx_mul(rcode)
        q0, q1 = clamp_fp8(v[0] * inv), clamp_fp8(v[1] * inv)
        word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
        rope_word = (
            fx.Vector.from_elements(v, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        )
        out_loc = loc
        blk = a["comp_block"]
        base = a["comp_pool"] + fx.Int64(out_loc // blk) * fx.Int64(
            a["comp_pool_stride"]
        )
        off = out_loc % blk
        rec = base + fx.Int64(off * DATA)
        if mine & (tx % 32 == 0) & (tx < NOPE_T):
            fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tx // 32)
        gpu.barrier()
        if mine:
            at = tg * REC_WORDS
            if tx < NOPE_T:
                if tx % 2 == 0:
                    gstore(rec + fx.Int64(2 * tx), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
            if tx == 0:
                sc = base + fx.Int64(blk * DATA + off * 8)
                words = record_scales(red)
                gstore(sc, fx.Vector.from_elements(words, fx.Int32), words=2)
        c["stamp"](5)
        if const_expr(wks is not None):
            gpu.barrier()
            stage_index_key(c, a, L, wks)
            c["stamp"](7)
    gpu.barrier()


@traced
def finish_rows(c, t, wait, pairs):
    """Row ``t`` of the step on its workgroup."""
    p, a = c["key"], c["args"]
    assert p.rows in (12, 24, 48) and p.rows % BLOCK_ROWS == 0 and p.rows <= BLOCKS
    assert p.lds_words >= 2048 and p.cols == DIM * p.ratio and "kvrow" not in c
    if t < p.rows:
        # The projection's LDS again: LAT and KEY take words [0, 640), the
        # reductions the words from 640 on.
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        d["bid"] = t
        args = dict(
            pos=a["slots"],
            comp_wk=a["wk"],
            comp_kn=a["k_norm_w"],
            comp_req=a["cplan"],
            comp_loc=a["wplan"],
            comp_loc_words=a["table_stride"],
            comp_ring=a["kv_state"],
            comp_ring_size=a["ring"],
            comp_nw=a["norm_w"],
            comp_freqs=a["cos"],
            comp_iloc=a["tables"],
            comp_pool=a["pages"],
            comp_pool_stride=a["page_stride"],
            comp_block=a["per_page"],
            comp_ipay=a["ivals"],
            comp_iscale=a["iscales"],
            comp_eps=fx.Float32(p.eps),
            comp_keps=fx.Float32(p.k_eps),
        )
        weights = []
        if const_expr(not p.cporder & 2):
            weights = wk_weights(d, args, 0, p.rows)
        waits = await_all if const_expr(p.cporder & 1) else wait
        if const_expr(p.ratio == 2):
            stage_pairs(d, args, t, 0, BLOCK_ROWS, weights, waits, pairs)
        else:
            stage_rows(d, args, t, weights, waits, pairs)
        rocdl.s_waitcnt(vmcnt=0)


SLICES = 4  # a row's workgroups: a wave of pair threads (128 columns) each


@traced
def slice_weights(c, a, h):
    """The operands of slice ``h``'s chains, columns 128 h .. of ``wk``: key o on thread 128 + o
    (waves 2 and 3; none elsewhere), in ``wk_weights``' order."""
    tid, wave = c["tid"], c["wave"]
    zero = fx.Vector.filled(4, 0, fx.Int32)
    out = [zero] * 16
    if (wave == 2) | (wave == 3):
        out = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["comp_wk"]),
                    ((tid - 128) * DIM + h * 128 + i * 8) // 2,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for i in range(16)
        ]
    return out


def slice_rows(c, a, h):
    """(the bench's MFMA key) ``wk``'s columns of slice ``h``, a wave 16 keys."""
    lane, wave = c["lane"], c["wave"]
    k0 = (wave * 16 + lane % 16) * DIM + h * 128 + 8 * (lane // 16)
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["comp_wk"]), (k0 + i * 32) // 2, vec_width=4, dtype=T.i32
            )
        )
        for i in range(4)
    ]


@traced
def slice_product(c, wks, cell):
    """Key o's chain over this slice's 128 columns, term by term as ``stage_index_key``'s thread (o, h)."""
    tid, wave, lds = c["tid"], c["wave"], c["xl"]
    v4 = fx.Vector.make_type(4, fx.Int32)
    if (wave == 2) | (wave == 3):
        acc = fx.Float32(0.0)
        for i in range_constexpr(16):
            xs = [
                fx.ptr_load(lds + (LAT + i * 8 + 4 * q), result_type=v4)
                for q in range(2)
            ]
            for e in range_constexpr(4):
                w = wks[i][e]
                lo = (w << 16).bitcast(fx.Float32)
                hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
                x0 = xs[e // 2][2 * (e % 2)].bitcast(fx.Float32)
                x1 = xs[e // 2][2 * (e % 2) + 1].bitcast(fx.Float32)
                acc = fma(x1, hi, fma(x0, lo, acc))
        c["mb"].put(c["ckp"], cell * IDX + tid - 128, acc)


@traced
def slice_mfma(c, wks, cell):
    lane, wave, lds = c["lane"], c["wave"], c["xl"]
    v4 = fx.Vector.make_type(4, fx.Int32)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(4):
        xs = [
            fx.ptr_load(lds + (LAT + i * 32 + 8 * (lane // 16) + 4 * q), result_type=v4)
            for q in range(2)
        ]
        x = fx.Vector.from_elements(
            [xs[e // 4][e % 4].bitcast(fx.Float32) for e in range(8)], fx.Float32
        ).to(fx.BFloat16)
        acc = mfma_bf16(wks[i].bitcast(fx.BFloat16), x, acc)
    if lane % 16 == 0:
        for e in range_constexpr(4):
            c["mb"].put(c["ckp"], cell * IDX + wave * 16 + 4 * (lane // 16) + e, acc[e])


@traced
def stage_slice(c, a, t, h, wait, pairs):
    """Slice ``h`` (columns 128 h ..) of row ``t``: ``stage_pairs`` (ratio 2) or ``stage_rows`` on one wave
    of pair threads; the norm's four sums and the key's four chains meet over CSS and CKP."""
    p = c["key"]
    two = p.ratio == 2
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    tg = plus(0, t)
    at = fx.min(tid, 63)
    tx = h * 64 + at
    d0 = 2 * tx
    mine = tid < 64
    lane32 = lane % 32
    pos = ld_i32(a["pos"], 2 * tg)
    loc = ld_i32(a["comp_loc"], (a["comp_loc_words"] if const_expr(two) else 2) * tg)
    nw = [c["ldbf"](a["comp_nw"], d0 + i) for i in range(2)]
    fb = (fx.max(pos - 1, 0) if const_expr(two) else pos) * ROPE_D + 2 * fx.max(
        tx - NOPE_T, 0
    )
    fre, fim = ld_f32(a["comp_freqs"], fb), ld_f32(a["comp_freqs"], fb + 1)
    ifb = ((pos & fx.Int32(-2)) if const_expr(two) else pos) * ROPE_D + 2 * lane32
    L = dict(
        tg=tg,
        iloc=ld_i32(a["comp_iloc"], 2 * tg),
        kn=[
            c["ldbf"](a["comp_kn"], i)
            for i in (
                2 * lane32,
                2 * lane32 + 1,
                IDX // 2 + 2 * lane32,
                IDX // 2 + 2 * lane32 + 1,
            )
        ],
        ifre=ld_f32(a["comp_freqs"], ifb),
        ifim=ld_f32(a["comp_freqs"], ifb + 1),
    )
    if const_expr(two):
        req = ld_i32(a["comp_req"], 2 * tg)
        ring = a["comp_ring_size"]
        wo = pos % ring
        rrow = req * ring + (wo == 0).select(ring - 1, wo - 1)
        ko, so = _ring_pair(a, rrow, d0), _ring_pair(a, rrow, DIM + d0)
    wks = slice_rows(c, a, h) if const_expr(p.cq & 4) else slice_weights(c, a, h)
    enter_stage("cp.pool")
    wait(c, [(h * 8, 8), (DIM // 16 + h * 8, 8)] if const_expr(two) else [(h * 8, 8)])
    c["stamp"](2)
    if const_expr(two):
        kn, sn = pairs(c, [(tg, d0), (tg, DIM + d0)])
        # a verify block: every row but the first pairs with the row before it
        inb = (fx.Int32(tg) % BLOCK_ROWS) != 0
        prev = fx.max(fx.Int32(tg) - 1, 0)
        kp, sp = pairs(c, [(prev, d0), (prev, DIM + d0)])
        ko = [inb.select(kp[i], ko[i]) for i in range(2)]
        so = [inb.select(sp[i], so[i]) for i in range(2)]
        live = loc != 0
        if live & ((pos & 1) == 0) & mine:
            wrow = (req * ring + wo) * COLS
            for col, v in ((d0, kn), (DIM + d0, sn)):
                bo.buffer_store(
                    fx.Vector.from_elements(v, fx.Float32),
                    rsrc(a["comp_ring"]),
                    wrow + col,
                )
        stg = []
        for i in range_constexpr(2):
            delta = so[i] - sn[i]
            e = fx.Float32(fmath.exp(-abs(delta)))
            up = delta > 0.0
            s0 = up.select(fx.Float32(1.0), e)
            s1 = up.select(e, fx.Float32(1.0))
            stg.append(bf16_round((ko[i] * s0 + kn[i] * s1) / (fx.Float32(1.0) + e)))
        done = live & ((pos & 1) == 1)
        out_loc = loc >> 1
    else:
        (stg,) = pairs(c, [(tg, d0)])
        done = loc > 0
        out_loc = loc
    if done:
        # wave h's sum of the undivided row, then the four in its order
        ssq = butterfly(stg[0] * stg[0] + stg[1] * stg[1], (32, 16, 8, 4, 2, 1))
        if tid == 0:
            c["mb"].put(c["css"], t * 8 + h, ssq)
        if wave == 0:
            (got,) = c["mb"].poll([(c["css"], t * 8 + fx.min(lane, 3), 1)])
            if lane < 4:
                fx.ptr_store(got[0].bitcast(fx.Float32), red + lane)
        gpu.barrier()
        tot = ((fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + fx.ptr_load(red + 2)) + (
            fx.ptr_load(red + 3)
        )
        nf = hw_rsq(tot * fx.Float32(1.0 / DIM) + a["comp_eps"])
        c["stamp"](3)
        out = [bf16_round((stg[i] * nf) * nw[i]) for i in range(2)]
        if mine:
            for i in range_constexpr(2):
                fx.ptr_store(out[i].bitcast(fx.Int32), lds + (LAT + 2 * at + i))
        gpu.barrier()
        c["stamp"](4)
        # the products on their waves while wave 0 makes the record
        if const_expr(p.cq & 4):
            slice_mfma(c, wks, t * 8 + h)
        else:
            slice_product(c, wks, t * 8 + h)
        if wave == 0:
            # RoPE of the tail at the position the latent stands for
            is_rope = tx >= NOPE_T
            re = bf16_round(out[0] * fre - out[1] * fim)
            im = bf16_round(out[0] * fim + out[1] * fre)
            v = [is_rope.select(re, out[0]), is_rope.select(im, out[1])]
            # FP4 fake quant over 16 elements (8 threads), its scale E4M3
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4), fx.max)
            raw = fx.min(
                fx.max(amax * fx.Float32(1.0 / 6.0), fx.Float32(2.0**-9)),
                fx.Float32(448.0),
            )
            scale = fp8_roundtrip(raw, raw)[0]
            sinv = fx.Float32(1.0) / scale
            v = [_fake_kv(v[i], scale, sinv) for i in range(2)]
            # the V4 record: e4m3 nope with a UE8M0 scale a 64-block (32 threads), bf16 rope
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4, 8, 16), fx.max)
            rcode = ceil_exp(
                div_rn(
                    fx.max(amax, fx.Float32(1e-4)),
                    fx.Float32(448.0),
                    fx.Float32(1.0 / 448.0),
                )
            )
            inv = mx_mul(rcode)
            q0, q1 = clamp_fp8(v[0] * inv), clamp_fp8(v[1] * inv)
            word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
            rope_word = (
                fx.Vector.from_elements(v, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            here = uniform(out_loc)
            blk = a["comp_block"]
            base = a["comp_pool"] + fx.Int64(here // blk) * fx.Int64(
                a["comp_pool_stride"]
            )
            off = here % blk
            rec = base + fx.Int64(off * DATA)
            if tx < NOPE_T:
                if tx % 2 == 0:
                    gstore(rec + fx.Int64(2 * tx), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
            # this slice's two of the eight code bytes (the eighth is 0)
            low = readlane(rcode, 0)
            high = (h == SLICES - 1).select(fx.Int32(0), readlane(rcode, 32))
            if lane == 0:
                bo.buffer_store(
                    fx.Int16(low | (high << 8)),
                    rsrc(base + fx.Int64(blk * DATA + off * 8)),
                    h,
                )
            c["stamp"](5)
        if h == 0:
            if wave == 1:
                got = c["mb"].poll(
                    [(c["ckp"], (t * 8 + g) * IDX + 2 * lane, 2) for g in range(SLICES)]
                )
                for j in range_constexpr(2):
                    f = [got[g][j].bitcast(fx.Float32) for g in range(SLICES)]
                    fx.ptr_store(
                        bf16_round((f[0] + f[1]) + (f[2] + f[3])).bitcast(fx.Int32),
                        lds + (KEY + 2 * lane + j),
                    )
                index_key_rest(c, a, L)
    gpu.barrier()
    c["stamp"](7)


@traced
def finish_slices(c, i, wait, pairs):
    """Task i: slice i % 4 of the step's row i // 4 (``finish_rows``, a row in four)."""
    p, a = c["key"], c["args"]
    assert p.rows in (12, 24, 48) and SLICES * p.rows <= BLOCKS
    assert p.lds_words >= 2048 and p.cols == DIM * p.ratio and "kvrow" not in c
    if i < SLICES * p.rows:
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        args = dict(
            pos=a["slots"],
            comp_wk=a["wk"],
            comp_kn=a["k_norm_w"],
            comp_req=a["cplan"],
            comp_loc=a["wplan"],
            comp_loc_words=a["table_stride"],
            comp_ring=a["kv_state"],
            comp_ring_size=a["ring"],
            comp_nw=a["norm_w"],
            comp_freqs=a["cos"],
            comp_iloc=a["tables"],
            comp_pool=a["pages"],
            comp_pool_stride=a["page_stride"],
            comp_block=a["per_page"],
            comp_ipay=a["ivals"],
            comp_iscale=a["iscales"],
            comp_eps=fx.Float32(p.eps),
            comp_keps=fx.Float32(p.k_eps),
        )
        stage_slice(d, args, i // SLICES, i % SLICES, wait, pairs)
        rocdl.s_waitcnt(vmcnt=0)


@traced
def stage_slice6(c, a, t, h, wait, pairs):
    """``stage_slice`` for a one-request step, inside its layer kernel: the record goes into
    ``kvrow`` too, and row t's CRDY follows everything its four slices wrote, as ``finish_c2`` / ``finish_c1``."""
    p = c["key"]
    two = p.ratio == 2
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    tg = plus(0, t)
    at = fx.min(tid, 63)
    tx = h * 64 + at
    d0 = 2 * tx
    mine = tid < 64
    lane32 = lane % 32
    pos = ld_i32(a["pos"], 2 * tg)
    loc = ld_i32(a["comp_loc"], (a["comp_loc_words"] if const_expr(two) else 2) * tg)
    nw = [c["ldbf"](a["comp_nw"], d0 + i) for i in range(2)]
    fb = (fx.max(pos - 1, 0) if const_expr(two) else pos) * ROPE_D + 2 * fx.max(
        tx - NOPE_T, 0
    )
    fre, fim = ld_f32(a["comp_freqs"], fb), ld_f32(a["comp_freqs"], fb + 1)
    ifb = ((pos & fx.Int32(-2)) if const_expr(two) else pos) * ROPE_D + 2 * lane32
    L = dict(
        tg=tg,
        iloc=ld_i32(a["comp_iloc"], 2 * tg),
        kn=[
            c["ldbf"](a["comp_kn"], i)
            for i in (
                2 * lane32,
                2 * lane32 + 1,
                IDX // 2 + 2 * lane32,
                IDX // 2 + 2 * lane32 + 1,
            )
        ],
        ifre=ld_f32(a["comp_freqs"], ifb),
        ifim=ld_f32(a["comp_freqs"], ifb + 1),
    )
    if const_expr(two):
        req = ld_i32(a["comp_req"], 2 * tg)
        ring = a["comp_ring_size"]
        wo = pos % ring
        rrow = req * ring + (wo == 0).select(ring - 1, wo - 1)
        ko, so = _ring_pair(a, rrow, d0), _ring_pair(a, rrow, DIM + d0)
    wks = slice_weights(c, a, h)
    enter_stage("cp.pool")
    wait(c, [(h * 8, 8), (DIM // 16 + h * 8, 8)] if const_expr(two) else [(h * 8, 8)])
    if const_expr(two):
        kn, sn = pairs(c, [(tg, d0), (tg, DIM + d0)])
        # a verify block: every row but the first pairs with the row before it
        inb = (fx.Int32(tg) % BLOCK_ROWS) != 0
        prev = fx.max(fx.Int32(tg) - 1, 0)
        kp, sp = pairs(c, [(prev, d0), (prev, DIM + d0)])
        ko = [inb.select(kp[i], ko[i]) for i in range(2)]
        so = [inb.select(sp[i], so[i]) for i in range(2)]
        live = loc != 0
        if live & ((pos & 1) == 0) & mine:
            wrow = (req * ring + wo) * COLS
            for col, v in ((d0, kn), (DIM + d0, sn)):
                bo.buffer_store(
                    fx.Vector.from_elements(v, fx.Float32),
                    rsrc(a["comp_ring"]),
                    wrow + col,
                )
        stg = []
        for i in range_constexpr(2):
            delta = so[i] - sn[i]
            e = fx.Float32(fmath.exp(-abs(delta)))
            up = delta > 0.0
            s0 = up.select(fx.Float32(1.0), e)
            s1 = up.select(e, fx.Float32(1.0))
            stg.append(bf16_round((ko[i] * s0 + kn[i] * s1) / (fx.Float32(1.0) + e)))
        done = live & ((pos & 1) == 1)
        out_loc = loc >> 1
    else:
        (stg,) = pairs(c, [(tg, d0)])
        done = loc > 0
        out_loc = loc
    if done:
        # wave h's sum of the undivided row, then the four in its order
        ssq = butterfly(stg[0] * stg[0] + stg[1] * stg[1], (32, 16, 8, 4, 2, 1))
        if tid == 0:
            c["mb"].put(c["css"], t * 8 + h, ssq)
        if wave == 0:
            (got,) = c["mb"].poll([(c["css"], t * 8 + fx.min(lane, 3), 1)])
            if lane < 4:
                fx.ptr_store(got[0].bitcast(fx.Float32), red + lane)
        gpu.barrier()
        tot = ((fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + fx.ptr_load(red + 2)) + (
            fx.ptr_load(red + 3)
        )
        nf = hw_rsq(tot * fx.Float32(1.0 / DIM) + a["comp_eps"])
        out = [bf16_round((stg[i] * nf) * nw[i]) for i in range(2)]
        if mine:
            for i in range_constexpr(2):
                fx.ptr_store(out[i].bitcast(fx.Int32), lds + (LAT + 2 * at + i))
        gpu.barrier()
        # the products on their waves while wave 0 makes the record
        slice_product(c, wks, t * 8 + h)
        if wave == 0:
            # RoPE of the tail at the position the latent stands for
            is_rope = tx >= NOPE_T
            re = bf16_round(out[0] * fre - out[1] * fim)
            im = bf16_round(out[0] * fim + out[1] * fre)
            v = [is_rope.select(re, out[0]), is_rope.select(im, out[1])]
            # FP4 fake quant over 16 elements (8 threads), its scale E4M3
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4), fx.max)
            raw = fx.min(
                fx.max(amax * fx.Float32(1.0 / 6.0), fx.Float32(2.0**-9)),
                fx.Float32(448.0),
            )
            scale = fp8_roundtrip(raw, raw)[0]
            sinv = fx.Float32(1.0) / scale
            v = [_fake_kv(v[i], scale, sinv) for i in range(2)]
            # the V4 record: e4m3 nope with a UE8M0 scale a 64-block (32 threads), bf16 rope
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4, 8, 16), fx.max)
            rcode = ceil_exp(
                div_rn(
                    fx.max(amax, fx.Float32(1e-4)),
                    fx.Float32(448.0),
                    fx.Float32(1.0 / 448.0),
                )
            )
            inv = mx_mul(rcode)
            q0, q1 = clamp_fp8(v[0] * inv), clamp_fp8(v[1] * inv)
            word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
            rope_word = (
                fx.Vector.from_elements(v, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            here = uniform(out_loc)
            blk = a["comp_block"]
            base = a["comp_pool"] + fx.Int64(here // blk) * fx.Int64(
                a["comp_pool_stride"]
            )
            off = here % blk
            rec = base + fx.Int64(off * DATA)
            current = (
                c["kvrow"] + fx.Int64(6 + t) * 1024
            )  # (t, not tg: a workgroup's one address)
            if tx < NOPE_T:
                if tx % 2 == 0:
                    gstore(rec + fx.Int64(2 * tx), word, words=1)
                    gstore(current + fx.Int64(2 * tx), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
                gstore(current + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
            # this slice's two of the eight code bytes (the eighth is 0)
            low = readlane(rcode, 0)
            high = (h == SLICES - 1).select(fx.Int32(0), readlane(rcode, 32))
            if lane == 0:
                codes = fx.Int16(low | (high << 8))
                bo.buffer_store(
                    codes,
                    rsrc(base + fx.Int64(blk * DATA + off * 8)),
                    h,
                    cache_modifier=CM_DEV,
                )
                bo.buffer_store(
                    codes, rsrc(current + fx.Int64(DATA)), h, cache_modifier=CM_DEV
                )
            # this slice's part of the record in place, then its report
            rocdl.s_waitcnt(vmcnt=0)
            if lane == 0:
                c["mb"].put(c["css"], t * 8 + SLICES + h, 1)
        enter_stage("cp.key")
        if h == 0:
            if wave == 1:
                got = c["mb"].poll(
                    [(c["ckp"], (t * 8 + g) * IDX + 2 * lane, 2) for g in range(SLICES)]
                )
                for j in range_constexpr(2):
                    f = [got[g][j].bitcast(fx.Float32) for g in range(SLICES)]
                    fx.ptr_store(
                        bf16_round((f[0] + f[1]) + (f[2] + f[3])).bitcast(fx.Int32),
                        lds + (KEY + 2 * lane + j),
                    )
                index_key_rest(c, a, L)
            if wave == 4:
                c["mb"].poll([(c["css"], t * 8 + SLICES + fx.min(lane, 3), 1)])
    gpu.barrier()
    if h == 0:
        # on all six rows, the parked and the padded ones too: the scorer and the attention wait for six
        atom_publish(c["mb"].put, c["crdy"], t, 1, tid == 0)
    gpu.barrier()


MONO_SLICES = 8  # ATOM's at 6 rows (``CompressBuild.parts``): 64 columns each


@traced
def key_out8(c, a, t, iloc, kn, ifre, ifim):
    """``compress._key_out`` on SGLang's index plane: wave 0 of row t's first slice, the slices' shares added in slice
    order and rounded to bf16, normed, rotated, quantized once. The plane's bytes lie as ATOM's, its codes do not."""
    lane = c["lane"]
    got = c["mb"].poll(
        [(c["ckp"], (t * 8 + g) * IDX + 2 * lane, 2) for g in range(MONO_SLICES)]
    )
    k = []
    for j in range_constexpr(2):
        s = got[0][j].bitcast(fx.Float32)
        for g in range_constexpr(1, MONO_SLICES):
            s = s + got[g][j].bitcast(fx.Float32)
        k.append(bf16_round(s))
    ss = butterfly(k[0] * k[0] + k[1] * k[1], (1, 2, 4, 8, 16, 32))
    rstd = hw_rsq(ss * fx.Float32(1.0 / IDX) + a["comp_keps"])
    q = [bf16_round((k[j] * rstd) * kn[j]) for j in range(2)]
    rot = lane >= 32
    e = rot.select(bf16_round(q[0] * ifre - q[1] * ifim), q[0])
    o = rot.select(bf16_round(q[1] * ifre + q[0] * ifim), q[1])
    amax = butterfly(fx.max(abs(e), abs(o)), (1, 2, 4, 8), fx.max)
    bits = (fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)).bitcast(
        fx.Int32
    )
    code = (bits >> 23) + fx.Int32(
        ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
    )
    inv = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
    byte = _e2m1(e * inv) | (_e2m1(o * inv) << 4)
    chunk = lane // 16
    if iloc > 0:
        page, slot = iloc // 64, iloc % 64
        bo.buffer_store(
            fx.Int8(byte),
            rsrc(a["comp_ipay"]),
            page * (4 * 64 * 16) + slot * 16 + chunk * (64 * 16) + lane % 16,
            cache_modifier=CM_DEV,
        )
        if lane % 16 == 0:
            bo.buffer_store(
                fx.Int8(code),
                rsrc(a["comp_iscale"]),
                page * (4 * 64) + (slot % 16) * 4 + slot // 16 + chunk * 64,
                cache_modifier=CM_DEV,
            )


@traced
def stage_slice8(c, a, t, h, wait, pairs):
    """ATOM's slice (``compress.pool``) on SGLang's stores: slice ``h`` of eight, 64 columns, of row ``t``. ATOM's:
    the pool, norm and RoPE without a rounding between them, the eight sums and the eight key shares added in slice
    order, the key by MFMA on all eight waves, one quantization of it, a slice's record in place before its key share
    (so CRDY behind the shares needs no other flag). SGLang's, because they are formats and not arithmetic: the ring's
    layout, the 584-byte record with its FP4 rounding, ``loc`` / ``iloc``, the fp32 RoPE table, no APE."""
    p = c["key"]
    two = p.ratio == 2
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    at = fx.min(tid, 31)
    tx = h * 32 + at
    d0 = 2 * tx
    mine = tid < 32
    pos = ld_i32(a["pos"], 2 * t)
    loc = ld_i32(a["comp_loc"], (a["comp_loc_words"] if const_expr(two) else 2) * t)
    iloc = ld_i32(a["comp_iloc"], 2 * t)
    nw = [c["ldbf"](a["comp_nw"], d0 + i) for i in range(2)]
    fb = (fx.max(pos - 1, 0) if const_expr(two) else pos) * ROPE_D + 2 * fx.max(
        tx - NOPE_T, 0
    )
    fre, fim = ld_f32(a["comp_freqs"], fb), ld_f32(a["comp_freqs"], fb + 1)
    ifb = ((pos & fx.Int32(-2)) if const_expr(two) else pos) * ROPE_D + 2 * fx.max(
        lane - 32, 0
    )
    ifre, ifim = ld_f32(a["comp_freqs"], ifb), ld_f32(a["comp_freqs"], ifb + 1)
    kn = [c["ldbf"](a["comp_kn"], 2 * lane + i) for i in range(2)]
    if const_expr(two):
        req = ld_i32(a["comp_req"], 2 * t)
        ring = a["comp_ring_size"]
        wo = pos % ring
        rrow = req * ring + (wo == 0).select(ring - 1, wo - 1)
        ko, so = _ring_pair(a, rrow, d0), _ring_pair(a, rrow, DIM + d0)
    # ``compress.wk_share``: 16 keys a wave, two K steps
    k0 = (wave * 16 + lane % 16) * DIM + h * 64 + 8 * (lane // 16)
    wks = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["comp_wk"]), (k0 + i * 32) // 2, vec_width=4, dtype=T.i32
            )
        )
        for i in range(2)
    ]
    enter_stage("cp.pool")
    wait(c, [(h * 4, 4), (DIM // 16 + h * 4, 4)] if const_expr(two) else [(h * 4, 4)])
    if const_expr(two):
        kv, sn = pairs(c, [(t, d0), (t, DIM + d0)])
        # a verify block: every row but the first pairs with the row before it
        inb = fx.Int32(t) != 0
        prev = fx.max(fx.Int32(t) - 1, 0)
        kp, sp = pairs(c, [(prev, d0), (prev, DIM + d0)])
        ko = [inb.select(kp[i], ko[i]) for i in range(2)]
        so = [inb.select(sp[i], so[i]) for i in range(2)]
        live = loc != 0
        if live & ((pos & 1) == 0) & mine:
            wrow = (req * ring + wo) * COLS
            for col, word2 in ((d0, kv), (DIM + d0, sn)):
                bo.buffer_store(
                    fx.Vector.from_elements(word2, fx.Float32),
                    rsrc(a["comp_ring"]),
                    wrow + col,
                )
        stg = []
        for i in range_constexpr(2):
            # ``compress._pooled`` for two entries: the larger score weighs 1
            delta = so[i] - sn[i]
            less = exp_f32(-abs(delta))
            up = delta > 0.0
            w0 = up.select(fx.Float32(1.0), less)
            w1 = up.select(less, fx.Float32(1.0))
            stg.append((ko[i] * w0 + kv[i] * w1) / (w0 + w1))
        done = live & ((pos & 1) == 1)
        out_loc = loc >> 1
    else:
        (stg,) = pairs(c, [(t, d0)])
        done = loc > 0
        out_loc = loc
    if done:
        ssq = butterfly(
            mine.select(stg[0] * stg[0] + stg[1] * stg[1], fx.Float32(0.0)),
            (1, 2, 4, 8, 16, 32),
        )
        if tid == 0:
            c["mb"].put(c["css"], t * 8 + h, ssq)
        if wave == 0:
            (got,) = c["mb"].poll([(c["css"], t * 8 + fx.min(lane, 7), 1)])
            if lane < 8:
                fx.ptr_store(got[0].bitcast(fx.Float32), red + lane)
        gpu.barrier()
        tot = fx.ptr_load(red + 0)
        for g in range_constexpr(1, MONO_SLICES):
            tot = tot + fx.ptr_load(red + g)
        nf = hw_rsq(tot * fx.Float32(1.0 / DIM) + a["comp_eps"])
        nv = [(stg[i] * nf) * nw[i] for i in range(2)]
        if mine:
            fx.ptr_store(bf16_pair(nv[0], nv[1]).bitcast(fx.Int32), lds + (LAT + at))
        if wave == 0:
            is_rope = tx >= NOPE_T
            v = [
                bf16_round(is_rope.select(nv[0] * fre - nv[1] * fim, nv[0])),
                bf16_round(is_rope.select(nv[1] * fre + nv[0] * fim, nv[1])),
            ]
            # FP4 fake quant over 16 elements (8 threads), its scale E4M3
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4), fx.max)
            raw = fx.min(
                fx.max(amax * fx.Float32(1.0 / 6.0), fx.Float32(2.0**-9)),
                fx.Float32(448.0),
            )
            scale = fp8_roundtrip(raw, raw)[0]
            sinv = fx.Float32(1.0) / scale
            v = [_fake_kv(v[i], scale, sinv) for i in range(2)]
            # the V4 record: e4m3 nope with a UE8M0 scale a 64-block (32 threads), bf16 rope
            amax = butterfly(fx.max(abs(v[0]), abs(v[1])), (1, 2, 4, 8, 16), fx.max)
            rcode = ceil_exp(
                div_rn(
                    fx.max(amax, fx.Float32(1e-4)),
                    fx.Float32(448.0),
                    fx.Float32(1.0 / 448.0),
                )
            )
            inv = mx_mul(rcode)
            q0, q1 = clamp_fp8(v[0] * inv), clamp_fp8(v[1] * inv)
            word = fp8_pack4(q0, q1, xshfl(q0, 1), xshfl(q1, 1))
            rope_word = (
                fx.Vector.from_elements(v, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
            )
            here = uniform(out_loc)
            blk = a["comp_block"]
            base = a["comp_pool"] + fx.Int64(here // blk) * fx.Int64(
                a["comp_pool_stride"]
            )
            off = here % blk
            rec = base + fx.Int64(off * DATA)
            current = c["kvrow"] + fx.Int64(6 + t) * 1024
            if mine:
                if tx < NOPE_T:
                    if tx % 2 == 0:
                        gstore(rec + fx.Int64(2 * tx), word, words=1)
                        gstore(current + fx.Int64(2 * tx), word, words=1)
                else:
                    gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
                    gstore(
                        current + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1
                    )
            # a slice is one of the seven blocks of 64 with a code; the eighth byte is 0
            block_code = fx.Int8(
                (h == MONO_SLICES - 1).select(fx.Int32(0), readlane(rcode, 0))
            )
            if lane == 0:
                bo.buffer_store(
                    block_code,
                    rsrc(base + fx.Int64(blk * DATA + off * 8)),
                    h,
                    cache_modifier=CM_DEV,
                )
                bo.buffer_store(
                    block_code, rsrc(current + fx.Int64(DATA)), h, cache_modifier=CM_DEV
                )
        # the slice's record drained before its key share, as ATOM's; its latent in LDS
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(2):
            xv = fx.Vector(
                fx.ptr_load(
                    lds + (LAT + i * 16 + 4 * (lane // 16)),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            acc = mfma_bf16(wks[i].bitcast(fx.BFloat16), xv.bitcast(fx.BFloat16), acc)
        if lane % 16 == 0:
            for g in range_constexpr(4):
                c["mb"].put(
                    c["ckp"],
                    (t * 8 + h) * IDX + wave * 16 + 4 * (lane // 16) + g,
                    acc[g],
                )
        enter_stage("cp.key")
        if h == 0:
            if wave == 0:
                key_out8(c, a, t, iloc, kn, ifre, ifim)
    gpu.barrier()
    if h == 0:
        atom_publish(c["mb"].put, c["crdy"], t, 1, tid == 0)
    gpu.barrier()


@traced
def finish_slices8(c, i, wait, pairs):
    """Task i: slice i % 8 of the step's row i // 8, ATOM's (``compress.plan_rows``)."""
    p, a = c["key"], c["args"]
    assert (
        p.rows == 6 == BLOCK_ROWS
        and p.cq in (4, 12)
        and p.parts == MONO_SLICES
        and "kvrow" in c
        and DATA == 576
    )
    assert p.lds_words >= 2048 and p.cols == DIM * p.ratio
    if i < MONO_SLICES * 6:
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        args = dict(
            pos=a["slots"],
            comp_wk=a["wk"],
            comp_kn=a["k_norm_w"],
            comp_req=a["cplan"],
            comp_loc=a["wplan"],
            comp_loc_words=a["table_stride"],
            comp_ring=a["kv_state"],
            comp_ring_size=a["ring"],
            comp_nw=a["norm_w"],
            comp_freqs=a["cos"],
            comp_iloc=a["tables"],
            comp_pool=a["pages"],
            comp_pool_stride=a["page_stride"],
            comp_block=a["per_page"],
            comp_ipay=a["ivals"],
            comp_iscale=a["iscales"],
            comp_eps=fx.Float32(p.eps),
            comp_keps=fx.Float32(p.k_eps),
        )
        stage_slice8(d, args, i // MONO_SLICES, i % MONO_SLICES, wait, pairs)
        rocdl.s_waitcnt(vmcnt=0)


@traced
def finish_slices6(c, i, wait, pairs):
    """Task i: slice i % 4 of the step's row i // 4 (``finish_slices`` for a launch with its readers in it)."""
    p, a = c["key"], c["args"]
    assert p.rows == 6 == BLOCK_ROWS and p.cq == 1 and "kvrow" in c and DATA == 576
    assert p.lds_words >= 2048 and p.cols == DIM * p.ratio
    if i < SLICES * 6:
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        args = dict(
            pos=a["slots"],
            comp_wk=a["wk"],
            comp_kn=a["k_norm_w"],
            comp_req=a["cplan"],
            comp_loc=a["wplan"],
            comp_loc_words=a["table_stride"],
            comp_ring=a["kv_state"],
            comp_ring_size=a["ring"],
            comp_nw=a["norm_w"],
            comp_freqs=a["cos"],
            comp_iloc=a["tables"],
            comp_pool=a["pages"],
            comp_pool_stride=a["page_stride"],
            comp_block=a["per_page"],
            comp_ipay=a["ivals"],
            comp_iscale=a["iscales"],
            comp_eps=fx.Float32(p.eps),
            comp_keps=fx.Float32(p.k_eps),
        )
        stage_slice6(d, args, i // SLICES, i % SLICES, wait, pairs)
        rocdl.s_waitcnt(vmcnt=0)
