# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/sgl_draft_head.py
"""The DSpark draft head in one launch, with SGLang's draft sampling.

ATOM's ``draft_head`` does the work around the draw: it lands the rows the last
draft layer pushed (``tail_row``), norms them, multiplies by this rank's LM head
shard (``lm_head.dot``) and swaps the ranks' bests (``lm_head.argmax``). The draw is
SGLang's (``markov_sample.py`` / ``draft_markov_block``), per request b and position j:

    value_v = fp32(base_v) + fp32(bf16(W1[x_{j-1}] . W2[v]))       kept, [b][j][v]
    key_v   = value_v / T_b - log(-log1p(-u_v)), or value_v where T_b is 0
    x_j     = the id with the largest key over every rank, the lowest id on ties;
              a NaN key wins, the lowest id of them
    u_v     = (word + 1/2) 2^-32, word v % 4 of Philox4x32-10 at counter
              (v / 4, b, j, low word of the noise counter) under the server's key

The step temperatures are SGLang's ``resolve_draft_params_by_slot``: the table's
temperature, at least 1e-5; 0 where top_k <= 1; every row greedy at temperature 1
under the force flag. No other sampling parameter reaches the draft.

Outputs, as today's kernels leave them: the tokens (int64), SGLang's verify ids
(anchor, tokens), the step logits of this shard (fp32), the three parameter
vectors, the collapsed rows, and the noise counter one further.

The draws need no token, so they are made while the rows of x are awaited
(``meanwhile``, called by ``lm_head.dot.x_ready``).
"""

import struct
from dataclasses import dataclass, fields

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64, T
from flydsl.extension.random.universal import philox_impl

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import draft_head as dh
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    HEAD_TAG,
    WriterGroup,
    peer_layout,
    step_epoch,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.sources import SOURCES
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    _hw_f32,
    bf16_round,
    kernel_symbol,
    launcher,
    ld_f32,
    ld_i32,
    rsrc,
    traced,
    uniform,
    xshfl,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ranks import group_view
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import Mailbox, preg
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.lm_head import argmax as va
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.lm_head.dot import (
    RG,
    VT,
    dots,
    lds_quad,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key import key_tuple
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import THREADS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.trace import enter_stage
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.abi import KernelAbi
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)

# __ocmlpriv_lnep_f32's constants, by their fp32 bits
TWO_THIRDS, P2, P1, P0, LN2_HI, LN2_LO = struct.unpack(
    "<6f", struct.pack("<6I", 0x3F2AAAAB, 0x3E9B6DAC, 0x3ECC95A3, 0x3F2AAADA,
                       0x3F317218, 0xB102E308)
)  # fmt: skip

# ``anchor``: the draft's input ids [rows] int64, a request's anchor at its first
# row. ``trow`` / ``krow``: the sampling table's temperature (fp32) and top_k rows,
# ``cols`` slots each; ``slots`` [requests], int32 or int64 (``slot_w`` words).
# ``force``: one bool. ``temps`` / ``greedy`` / ``step``: SGLang's DraftParams.
ABI = KernelAbi(
    (
        "x", "w", "w1", "w2", "anchor", "ids", "verify", "norm_w", "hidden",
        "logits", "trow", "krow", "cols", "slots", "slot_w", "force", "temps",
        "greedy", "step", "offset", "key_lo", "key_hi", "first", "sym", "peers",
        "rank",
    )
)  # fmt: skip


@dataclass(frozen=True)
class SglDraftHeadBuild(dh.DraftHeadBuild):
    """ATOM's build with the draws and temperatures in its LDS too."""

    def refusal(self) -> str | None:
        if not self.layer_pushes or self.confidence or self.timeline:
            return "the last layer's pushes, no confidence head"
        if self.peer.dp_attention or self.vocab % RG or self.requests > RG:
            return "plain TP, whole row groups"
        return super().refusal()

    @property
    def ids_task(self) -> int:
        return VT * self.blocks

    @property
    def _tail(self) -> int:
        # past ATOM's words (+3: the draws' 16-byte reads aligned)
        return super()._tail + 3 + self.rows * self.ids_task + self.requests

    @property
    def a_noise(self) -> int:
        """log(-log1p(-u)) [row][id of the task]."""
        return -(-(self.a_ids + self.rows) // 4) * 4

    @property
    def a_temp(self) -> int:
        """Each request's step temperature."""
        return self.a_noise + self.rows * self.ids_task


def of(base: dh.DraftHeadBuild, rows: int) -> SglDraftHeadBuild:
    """The build beside ATOM's planned one, at ``rows`` rows."""
    if base is None or base.rows != rows:
        raise ValueError(f"no planned draft head at {rows} rows")
    args = {f.name: getattr(base, f.name) for f in fields(base)}
    key = SglDraftHeadBuild(**{**args, "confidence": False})
    if key.refusal() is not None:
        raise ValueError(key.refusal())
    return key


# ---------------------------------------------------------------- logarithms
def fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


def ldexp(x, e):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.ldexp.f32.i32", [x.ir_value(), e.ir_value()], [], []
        )
    )


def frexp_exp(x):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.frexp.exp.i32.f32", [x.ir_value()], [], []
        )
    )


def log_f32(x):
    """``__ocml_log_f32`` (``logf``, ``tl.log``): the backend's own log."""
    return _hw_f32("llvm.log.f32", x)


def log1p_f32(x):
    """``__ocml_log1p_f32`` (``log1pf``, ``libdevice.log1p``) for x in [-1, 0],
    operation by operation (ROCm's ocml, ``__ocmlpriv_lnep_f32`` on 1 + x as a
    head and a tail), so the draws are today's to the bit. FlyDSL lowers no
    ``math.log1p``."""
    one = fx.Float32(1.0)
    # 1 + x = hi + lo
    hi = x + one
    d = hi - one
    lo = (x - d) + ((d - hi) + one)
    # scaled into [2/3, 4/3)
    small = _hw_f32("llvm.amdgcn.frexp.mant.f32", hi) < fx.Float32(TWO_THIRDS)
    e = frexp_exp(hi) + small.select(fx.Int32(-1), fx.Int32(0))
    mh, ml = ldexp(hi, -e), ldexp(lo, -e)
    # n = m - 1, d = m + 1, as heads and tails
    a = mh - one
    t = ml + (mh - (a + one))
    nh = a + t
    nl = t - (nh - a)
    b = mh + one
    t = ml + (mh - (b - one))
    dh_ = b + t
    dl = t - (dh_ - b)
    r = _hw_f32("llvm.amdgcn.rcp.f32", dh_)
    # n / d = q0 + q1 + q2
    q0 = nh * r
    rh, rl = nh, nl
    qs = [q0]
    for _ in range(2):
        q = qs[-1]
        p = dh_ * q
        s = fma(q, dl, fma(q, dh_, -p))
        ph = p + s
        pl = s - (ph - p)
        u = rh - ph
        v = (rl + ((rh - u) - ph)) - pl
        w = u + v
        rl = v - (w - u)
        rh = w
        qs.append(r * rh)
    q1, q2 = qs[1], qs[2]
    s = q0 + q1
    t = (q1 - (s - q0)) + q2
    xh = s + t
    xl = t - (xh - s)
    z = xh * xh
    poly = fma(z, fma(z, fx.Float32(P2), fx.Float32(P1)), fx.Float32(P0))
    # e ln 2
    ef = e.to(fx.Float32)
    lh = ef * fx.Float32(LN2_HI)
    t = fma(ef, fx.Float32(LN2_LO), fma(ef, fx.Float32(LN2_HI), -lh))
    kh = lh + t
    kl = t - (kh - lh)
    # 2 x + x^3 poly
    x2 = xh * fx.Float32(2.0)
    c = poly * (xh * z)
    s = x2 + c
    t = xl * fx.Float32(2.0) + (c - (s - x2))
    yh = s + t
    yl = t - (yh - s)
    # the sum of both
    s = yh + kh
    t = s - kh
    e1 = (yh - t) + (kh - (s - t))
    v = yl + kl
    t = v - kl
    e2 = (yl - t) + (kl - (v - t))
    v = v + e1
    w = s + v
    out = w + (e2 + (v - (w - s)))
    out = (x == -one).select(fx.Float32(float("-inf")), out)
    return (abs(x) < fx.Float32(2.0**-24)).select(x, out)


# ---------------------------------------------------------------- the draws
def gumbel_term(word):
    """log(-log1p(-u)) of one Philox word (Uint32), u in (0, 1]."""
    u = (word.to(fx.Float32) + fx.Float32(0.5)) * fx.Float32(2.0**-32)
    return log_f32(-log1p_f32(-u))


def draw_words(gid, seq, step, offset, key_lo, key_hi):
    """The words of ids ``gid`` .. + 3 (``gid`` a multiple of 4)."""
    return philox_impl(
        fx.Uint32(gid >> 2), fx.Uint32(seq), fx.Uint32(step), fx.Uint32(offset),
        fx.Uint32(key_lo), fx.Uint32(key_hi),
    )  # fmt: skip


@traced
def draws(c):
    """Every row's draws of the task's ids into LDS, four ids a thread a round."""
    p, a = c["key"], c["args"]
    quads = p.ids_task // 4
    total = p.rows * quads
    for k in range_constexpr(-(-total // THREADS)):
        i = c["tid"] + k * THREADS
        if i < total:
            row, q = i // quads, i % quads
            words = draw_words(
                c["first"] + c["t"] * p.ids_task + 4 * q, row // p.positions,
                row % p.positions, c["off"][0], a["key_lo"], a["key_hi"],
            )  # fmt: skip
            quad = fx.Vector.from_elements([gumbel_term(w) for w in words], fx.Float32)
            fx.ptr_store(quad, c["ldsf"] + (p.a_noise + row * p.ids_task + 4 * q))


def step_params(raw, top_k, force):
    """``resolve_draft_params_by_slot`` of one row -> (temperature, greedy, step
    temperature)."""
    low = fx.Float32(1e-5)
    t = force.select(fx.Float32(1.0), (raw < low).select(low, raw))
    greedy = (top_k <= fx.Int32(1)) | force
    return t, greedy, greedy.select(fx.Float32(0.0), t)


@traced
def params(c):
    """Thread b < requests: request b's temperature into LDS; CTA 0 also writes
    SGLang's three vectors, which the acceptance reads."""
    p, tid, a = c["key"], c["tid"], c["args"]
    if tid < p.requests:
        slot = ld_i32(a["slots"], tid * a["slot_w"])
        slot = fx.min(fx.max(slot, fx.Int32(0)), a["cols"] - 1)
        raw = ld_f32(a["trow"], slot)
        top_k = ld_i32(a["krow"], slot)
        force = (ld_i32(a["force"], 0) & 255) != fx.Int32(0)
        t, greedy, st = step_params(raw, top_k, force)
        fx.ptr_store(st, c["ldsf"] + (p.a_temp + tid))
        if c["t"] == 0:
            bo.buffer_store(t, rsrc(a["temps"]), tid)
            bo.buffer_store(st, rsrc(a["step"]), tid)
            flag = greedy.select(fx.Int32(1), fx.Int32(0))
            bo.buffer_store(fx.Int8(flag), rsrc(a["greedy"]), tid)


def while_waiting(c):
    """``lm_head.dot.x_ready``'s: past a barrier, the first weight loads in flight."""
    draws(c)
    params(c)


# ---------------------------------------------------------------- a position
def score_key(value, term, t):
    """The order key (u32 in an Int32) of a candidate: larger first; every NaN
    alike and above +inf, -0 as +0."""
    s = (t == fx.Float32(0.0)).select(value, value / t - term)
    nan = (s.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)
    return nan.select(fx.Int32(-1), va.value_key(s))


@traced
def anchors(c):
    """Each request's anchor (its low word) into LDS ``a_prev``."""
    p, tid = c["key"], c["tid"]
    if tid < p.requests:
        v = ld_i32(c["args"]["anchor"], tid * p.positions * 2)
        fx.ptr_store(v, c["lds"] + (p.a_prev + tid))


@traced
def w1_rows(c):
    """Every request's ``W1[x_{j-1}]`` into its LDS row, 16 B a thread."""
    p, tid = c["key"], c["tid"]
    per = p.rw // 4
    if tid < p.requests * per:
        b, k = tid // per, tid % per
        prev = fx.Int32(fx.ptr_load(c["lds"] + (p.a_prev + b)))
        got = fx.Vector(
            bo.buffer_load(c["r_w1"], prev * p.rw + k * 4, vec_width=4, dtype=T.i32)
        )
        fx.ptr_store(got.bitcast(fx.Float32), c["ldsf"] + (p.a_w1 + b * p.rw + k * 4))


@traced
def keep_logits(c, row, lid, live, vals):
    """Four ids' step logits, a 16-byte store."""
    p = c["key"]
    if live:
        quad = fx.Vector.from_elements(vals, fx.Float32)
        bo.buffer_store(quad, c["r_logits"], row * p.vocab + lid)


@traced
def position(c, j):
    """Position j of every request given x_{j-1} (LDS ``a_prev``) -> x_j there."""
    p, lane = c["key"], c["lane"]
    w1_rows(c)
    gpu.barrier()
    b = fx.min(lane % 16, fx.Int32(p.requests - 1))
    live = lane % 16 < p.requests
    row = b * p.positions + j
    t = fx.Float32(fx.ptr_load(c["ldsf"] + (p.a_temp + b)))
    kk, ii = fx.Int32(0), fx.Int32(va.INT_MAX)
    for blk in range_constexpr(p.blocks):
        acc = dh.bias(c, dh.w2_quads(c, blk))
        v0 = blk * VT + c["wave"] * RG + (lane // 16) * 4
        at = row * p.ids_task + v0
        base = lds_quad(c, p.a_base + at).bitcast(fx.Float32)
        term = lds_quad(c, p.a_noise + at).bitcast(fx.Float32)
        lid = c["t"] * p.ids_task + v0
        # a row group lies in the shard or past it as a whole
        ok = live & (lid < p.vocab)
        vals = [base[e] + bf16_round(acc[e]) for e in range(4)]
        keep_logits(c, row, lid, ok, vals)
        for e in range_constexpr(4):
            ke = ok.select(score_key(vals[e], term[e], t), fx.Int32(0))
            ie = ok.select(lid + e + c["first"], fx.Int32(va.INT_MAX))
            kk, ii = va.take(kk, ii, ke, ie)
    # the lanes of a request: xor 16, 32
    for off in (16, 32):
        kk, ii = va.take(kk, ii, xshfl(kk, off), xshfl(ii, off))
    dh.wave_bests(c, kk, ii)
    gpu.barrier()
    dh.task_push(c, j)
    dh.rank_reduce(c, j)
    dh.pick(c, j)
    gpu.barrier()


@traced
def positions(c):
    for j in range(c["key"].positions):
        position(c, j)


@traced
def outputs(c):
    """CTA 0, past the last pick: tokens, verify ids, the noise counter. Every CTA
    read the counter before it put a best of position 0."""
    p, tid, a = c["key"], c["tid"], c["args"]
    if c["t"] == 0:
        wide = p.positions + 1
        verify = rsrc(a["verify"], p.requests * wide * 8)
        if tid < p.rows:
            v = fx.Int32(fx.ptr_load(c["lds"] + (p.a_ids + tid)))
            word = fx.Vector.from_elements([v, fx.Int32(0)], fx.Int32)
            bo.buffer_store(word, rsrc(a["ids"], p.rows * 8), tid * 2)
            at = tid // p.positions * wide + tid % p.positions + 1
            bo.buffer_store(word, verify, at * 2)
        if tid < p.requests:
            word = fx.Vector(
                bo.buffer_load(
                    rsrc(a["anchor"]), tid * p.positions * 2, vec_width=2, dtype=T.i32
                )
            )
            bo.buffer_store(word, verify, tid * wide * 2)
        if tid == 0:
            lo, hi = c["off"]
            lo = lo + 1
            hi = hi + (lo == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            word = fx.Vector.from_elements([lo, hi], fx.Int32)
            bo.buffer_store(word, rsrc(a["offset"], 8), 0)


@builds(SglDraftHeadBuild, ABI)
def build_sgl_draft_head(key: SglDraftHeadBuild):
    assert key.refusal() is None, key.refusal()
    keyed = key_tuple(key, SOURCES)
    peer = peer_layout(key.peer)
    ranks = key.peer.ranks(WriterGroup.ATTN)

    @fx.struct
    class Smem:
        words: fx.Array[fx.Int32, key.lds_words, 16]

    name = kernel_symbol(
        "v41_sgl_draft_head", b=key.requests, t=key.positions, n=key.vocab, tp=key.tp
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def sgl_draft_head(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        verify: Int64, norm_w: Int64, hidden: Int64, logits: Int64, trow: Int64,
        krow: Int64, cols: Int32, slots: Int64, slot_w: Int32, force: Int64,
        temps: Int64, greedy: Int64, step: Int64, offset: Int64, key_lo: Int32,
        key_hi: Int32, first: Int32, sym: Int64, peers: Int64, rank: Int32,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(Smem).peek().words.ptr
        bases, rank, _ = group_view(peers, sym, rank, ranks)
        c = {
            "key": key, "tid": tid, "lane": tid % 64, "wave": tid // 64,
            "t": fx.block_idx.x, "first": first, "rank": rank,
            "lds": lds, "ldsf": fx.recast_iter(fx.Float32, lds),
            "args": {"x": x, "anchor": anchor, "ids": ids, "verify": verify,
                     "norm_w": norm_w, "hidden": hidden, "trow": trow, "krow": krow,
                     "cols": cols, "slots": slots, "slot_w": slot_w, "force": force,
                     "temps": temps, "greedy": greedy, "step": step,
                     "offset": offset, "key_lo": key_lo, "key_hi": key_hi},
            "off": (uniform(ld_i32(offset, 0)), uniform(ld_i32(offset, 1))),
            "r_w": rsrc(w, key.vocab * key.hidden * 2),
            "r_w1": rsrc(w1, key.vocab * key.tp * key.rank_r * 2),
            "r_w2": rsrc(w2),
            "r_logits": rsrc(logits, key.rows * key.vocab * 4),
            "mb": Mailbox(HEAD_TAG, epoch=step_epoch(sym)),
            "mtop": preg(sym, peer, "mtop"),
            "mrank": preg(sym, peer, "mrank"),
            "mrank_fan": [preg(base, peer, "mrank") for base in bases],
            "hxr": preg(sym, peer, "hxr"),
            "cg": preg(sym, peer, "cg"),
        }  # fmt: skip

        c["meanwhile"] = lambda: while_waiting(c)
        dh.tail(c)
        enter_stage("dh.dot")
        dots(c, dh.base_put)
        if const_expr(key.w2_lds):
            gpu.barrier()  # every wave past x
            dh.w2_tile(c)
        anchors(c)
        gpu.barrier()
        positions(c)
        outputs(c)
        _ = keyed

    @launcher(name)
    def launch(
        x: Int64, w: Int64, w1: Int64, w2: Int64, anchor: Int64, ids: Int64,
        verify: Int64, norm_w: Int64, hidden: Int64, logits: Int64, trow: Int64,
        krow: Int64, cols: Int32, slots: Int64, slot_w: Int32, force: Int64,
        temps: Int64, greedy: Int64, step: Int64, offset: Int64, key_lo: Int32,
        key_hi: Int32, first: Int32, sym: Int64, peers: Int64, rank: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        sgl_draft_head(
            x, w, w1, w2, anchor, ids, verify, norm_w, hidden, logits, trow, krow,
            cols, slots, slot_w, force, temps, greedy, step, offset, key_lo, key_hi,
            first, sym, peers, rank,
        ).launch(grid=(key.tasks,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(sgl_draft_head, launch)
    return launch
