# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/index_query.py
"""K1's indexer projections (FULL / REINDEX layers): the index query and the
head weights the scorer reads, bit for bit the original chain
(``Indexer.project`` then ``quantize_query_rows`` and ``scale_indexer_weights``,
``p31_indexer_plan.md``). The indexer is replicated: every rank computes all 32
heads, as the original does.

    iw      (32 tasks, a row of weights_proj [32, 5120] each, a wave a token): aiter
            ``wv_splitk_small<bf16, 64, 1, 1, 8, 4, 6>`` -- a lane's 8-element
            chunks at k = k1 + 512 k2 + 8 lane in (k1, k2) order, each
            (a0 b0, a1 b1) then fma chains on the even and odd elements, the
            chunk's x + y added to the lane's sum; across lanes v_add_f32 dpp
            row_shr 8, 4, 2, wave_shr 1, row_bcast 15, row_bcast 31, lane 63
            (``harness/p31_wvsplitk_emul.py``) -> bf16 -> IW
    iq      (256 tasks, 16 rows of wq_b [4096, 1280], ``attn_pre.stage_iq``):
            the FP8 GEMV of the q latent -> bf16 -> GPT-J RoPE on each head's
            dims 64..127 -> IQ
    iquant  (S x 32 tasks, a (token, head) row of 128): aiter
            ``dynamic_per_token_scaled_quant``: amax (seeded 1e-10),
            scale = rn(amax x f32(1/448)), inv = 1 / scale (IEEE), e4m3 of
            clamp(rn(x inv), +-448); then the head weight rn(rn(w q_scale) x
            weights_scale) -> global ``iq_out`` / ``iqs_out`` / ``iw_out``;
            on the FP4 plane (``stage_iquant_fp4``) ``quantize_fp4``'s group-32
            E8M0 E2M1 instead, the scales in the mqa_rowgroup scorer's packed
            order and the weight rn(w x weights_scale)
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import index_plan as ip
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.gemv import acc_sum
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.lane_max import (
    lane_amax,
    lane_max,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.mx import (
    FP8_MAX,
    clamp_fp8,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    CM_NT,
    bf2_f32,
    bf16_round,
    bf_hi,
    bf_lo,
    fp8_pack4,
    lane_gather,
    ld_i32,
    pin_v,
    row_shr,
    rsrc,
    traced,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import Quad
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    THREADS,
    WAVES,
)

IDX_ROWS = ip.HEADS * ip.DIM  # 4096
IDX_ROPE = 64  # a head's rotated tail
IDX_WEIGHTS_SCALE = ip.DIM**-0.5 * ip.HEADS**-0.5  # 1/64: exact
IW_TASKS = ip.HEADS  # a row a task, a wave a token
IQ_GROUPS = ip.DIM // 32  # FP4 groups a head's query: IQDONE flags a (token, head)
# the widest step whose FP4 query its GEMV quantizes in place: one token tile
# (``attn_pre.TILE``, an MFMA's N)
IQ_IN_PLACE_MAX = 16


def iq_in_place(s: int, index_fp4: bool) -> bool:
    """Whether the layer kernel's index query of ``s`` rows is quantized by
    its GEMV's group tasks (``iq_group_fp4``: no quantization stage, a
    flag a (token, head, group)) rather than by ``stage_iquant_fp4`` (a flag a
    (token, head)). The producer (K1) and the scorer's wait (K2a) both ask."""
    return index_fp4 and s <= IQ_IN_PLACE_MAX


AMAX_SEED = 1e-10


def scratch_pairs(tokens: int, hidden: int) -> dict[str, int]:
    return {
        "nb": tokens * hidden // 2,  # the normed row, bf16 pairs
        "iq": tokens * IDX_ROWS // 2,  # the rotated index query, bf16 pairs
        "iw": tokens * ip.HEADS,  # weights_proj out, f32 of bf16
    }


def _wv_reduce(v, lane):
    """wv_splitk's cross-lane v_add_f32 dpp chain, the value lane 63 ends with."""
    for k in (8, 4, 2):
        v = row_shr(v, lane, k) + v
    moved = lane_gather(v.bitcast(fx.Int32), fx.max(lane - 1, 0)).bitcast(fx.Float32)
    v = fx.Float32((lane >= 1).select(moved + v, v))  # wave_shr:1
    row = lane // 16
    b15 = lane_gather(v.bitcast(fx.Int32), fx.max(row * 16 - 1, 0)).bitcast(fx.Float32)
    v = fx.Float32((row % 2 == 1).select(b15 + v, v))
    b31 = lane_gather(v.bitcast(fx.Int32), 31).bitcast(fx.Float32)
    v = fx.Float32((row >= 2).select(b31 + v, v))
    return lane_gather(v.bitcast(fx.Int32), 63).bitcast(fx.Float32)


def iw_tasks(s):
    """``stage_iw``'s tasks for ``s`` tokens: a (token group of WAVES, row of
    weights_proj) each, the group major."""
    return IW_TASKS * -(-s // WAVES)


@traced
def stage_iw(c, task, hidden, nbl, load_group):
    """Row ``task`` % 32 of weights_proj for token group ``task`` // 32: wave w
    its token w of the group, the group's normed rows in LDS ``nbl`` (bf16
    pairs, row-packed; ``load_group(first token, tokens)`` puts them there) ->
    IW. A task a group, not a row's every group in series: each (row, token)
    sum keeps wv_splitk's per-lane order, so spreading the tokens over tasks
    and waves changes nothing but the latency."""
    s, lane = c["S"], c["lane"]
    a = c["args"]
    m = task % IW_TASKS
    group = task // IW_TASKS
    ks = [
        k1 + k2 * 512
        for k1 in range(0, hidden, 2048)
        for k2 in range(4)
        if k1 + k2 * 512 < hidden
    ]
    wvs = []
    for k0 in ks:
        kk = fx.min(k0 + lane * 8, hidden - 8)
        wvs.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["iw_w"]),
                    (m * hidden + kk) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )
        )
    for g in range_constexpr(0, s, WAVES):
        if group == g // WAVES:
            _iw_group(c, m, g, ks, wvs, hidden, nbl, load_group)


@traced
def _iw_group(c, m, g, ks, wvs, hidden, nbl, load_group):
    """``stage_iw``'s row ``m`` for tokens g .. g + WAVES - 1 (``wvs`` its
    weights, at ``ks``)."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    n = min(WAVES, s - g)
    load_group(g, n)
    tl = fx.min(wave, n - 1)
    t = tl if g == 0 else tl + g
    total = fx.Float32(0.0)
    for i in range_constexpr(len(ks)):
        k = ks[i] + lane * 8
        live = k < hidden
        kk = fx.min(k, hidden - 8)
        xv = fx.Vector(
            fx.ptr_load(
                nbl + ((tl * hidden + kk) // 2),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        wv = wvs[i]
        ax = [bf_lo(xv[j]) for j in range(4)]
        ay = [bf_hi(xv[j]) for j in range(4)]
        bx = [bf_lo(wv[j]) for j in range(4)]
        by = [bf_hi(wv[j]) for j in range(4)]
        accx = ax[0] * bx[0]
        accy = ay[0] * by[0]
        for j in range_constexpr(1, 4):
            accx = fx.Float32(fmath.fma(ax[j], bx[j], accx))
            accy = fx.Float32(fmath.fma(ay[j], by[j], accy))
        total = fx.Float32(live.select(total + (accx + accy), total))
    w = _wv_reduce(total, lane)
    if (lane == 0) & (wave < n):
        if const_expr(c["tok_par"]):
            # token parallel: to every rank, at the token's row of the step
            for p in range_constexpr(c["d"].tp):
                dst = c["iw_dsts"][p]
                c["put"](dst, (c["t0"] + t) * ip.HEADS + m, bf16_round(w))
        else:
            c["put"](c["iw"], t * ip.HEADS + m, bf16_round(w))
    gpu.barrier()


def poll_query(c, t, h, lane):
    """Token t, head h: the lane's pair of the index query and the head's weight,
    one poll batch (IW in the peer buffer in a token-parallel launch: IWG)."""
    q = (c["iq"], (t * IDX_ROWS + h * ip.DIM) // 2 + lane, 1)
    w = (c["iw"], t * ip.HEADS + h, 1)
    return c["poll"]([q, w])


@traced
def stage_iquant(c, task):
    """Token task // 32, head task % 32: a wave, 2 dims a lane (wave 0)."""
    lane, wave = c["lane"], c["wave"]
    a = c["args"]
    t = task // ip.HEADS
    h = task % ip.HEADS
    if wave == 0:
        got = poll_query(c, t, h, lane)
        x0, x1 = bf2_f32(got[0][0])
        amax = lane_amax(fx.max(fx.max(abs(x0), abs(x1)), fx.Float32(AMAX_SEED)))
        scale = amax * fx.Float32(1.0 / FP8_MAX)
        inv = fx.Float32(1.0) / scale
        q = fp8_pack4(
            clamp_fp8(x0 * inv), clamp_fp8(x1 * inv), fx.Float32(0.0), fx.Float32(0.0)
        )
        row = t * ip.HEADS + h
        bo.buffer_store(
            fx.Int16(q & 0xFFFF), rsrc(a["iq_out"]), row * (ip.DIM // 2) + lane
        )
        if lane == 0:
            w = got[1][0].bitcast(fx.Float32)
            bo.buffer_store(scale, rsrc(a["iqs_out"]), row)
            bo.buffer_store(
                (w * scale) * fx.Float32(IDX_WEIGHTS_SCALE), rsrc(a["iw_out"]), row
            )
        query_done(c, row)


@traced
def step_queried(c):
    """Whether this step scores a row (``index_plan.scored`` on its widest
    bound, ``ibound``: the bounds the scorer's tasks come from, written before
    the launch). The query, the head weights and their quantization feed the
    scorer alone: a step whose every row selects all it sees needs none of
    them. Alike on every CTA and rank."""
    # a row a lane (S <= 64), one wave maximum read into a scalar: a load a
    # lane whatever S is (S unrolled loads held at once spill K1 at large S),
    # and a uniform branch on an SGPR, not a VGPR live through K1
    assert c["S"] <= 64, c["S"]
    row = pin_v(fx.min(c["lane"], fx.Int32(c["S"] - 1)))
    return ip.scored(fx.Int32(lane_max(fx.Uint32(ld_i32(c["args"]["ibound"], row)))))


@traced
def await_queries(c, lead, span, rows):
    """The layer kernel (``fused``): every head's query of rows lead .. lead
    + span - 1 (at most ``rows``) written (``query_done``'s IQDONE), a thread
    a (row, head), then the CTA past the waits; a step whose query is
    quantized in place (``iq_in_place``) its 4 group flags, two 16-byte polls.
    Every thread calls it."""
    if const_expr(c["fused"]):
        # a thread a (row, head): THREADS // HEADS rows a pass
        per = THREADS // ip.HEADS
        for first in range(0, rows, per):
            n = min(per, rows - first)
            k = fx.min(c["tid"], fx.Int32(n * ip.HEADS - 1))
            row = lead + fx.min(first + k // ip.HEADS, span - 1)
            f = row * ip.HEADS + k % ip.HEADS
            if const_expr(iq_in_place(c["S"], c["index_fp4"])):
                c["k1_poll"](
                    [
                        (c["iqdone"], Quad(f * (IQ_GROUPS // 2) + i), 2)
                        for i in range(IQ_GROUPS // 2)
                    ]
                )
            else:
                c["k1_poll"]([(c["iqdone"], f, 1)])
        gpu.barrier()


@traced
def query_done(c, row):
    """The layer kernel (``fused``): the wave's stores of (token, head)
    ``row`` drained, then its IQDONE flag (K2a's scorer reads them in this
    launch)."""
    if const_expr(c["fused"]):
        rocdl.s_waitcnt(vmcnt=0)
        if c["lane"] == 0:
            c["put"](c["iqdone"], row, 1)


@traced
def iq_group_weight(c, group, t0, n):
    """``iq_group_fp4``'s head weight, polled before the GEMV's wait (the head
    weights land well before the q latent): thread (token, 0) of a head's
    group 0, 0 elsewhere."""
    tid = c["tid"]
    w = fx.Int32(0)
    if (tid < 16 * n) & (tid % 16 == 0) & (group % IQ_GROUPS == 0):
        row = (t0 + tid // 16) * ip.HEADS + group // IQ_GROUPS
        w = c["poll"]([(c["iw"], row, 1)])[0][0]
    return w.bitcast(fx.Float32)


@traced
def iq_group_fp4(c, group, t0, n, rope, iw, red, red_task):
    """The layer kernel's FP4 index query in place (``iq_in_place``), group
    task ``group`` (head group // 4, dims 32 (group % 4) ..): its two GEMV
    tasks' rows in ``red`` (parts ``red_task`` apart) -> bf16 -> RoPE ->
    ``stage_iquant_fp4``'s code and scale, a thread (token, dim pair), a group
    16 lanes; group 0 of a head its weight ``iw`` too (``iq_group_weight``);
    the wave's stores drained, then the (token, head, group) IQDONE flag."""
    tid = c["tid"]
    a = c["args"]
    if tid < 16 * n:
        rp = tid % 16
        tl = tid // 16
        t = t0 + tl
        part = red + rp // 8 * red_task
        r = 2 * (rp % 8)
        v0 = bf16_round(acc_sum(part, r, tl))
        v1 = bf16_round(acc_sum(part, r + 1, tl))
        d = (group * 32 + 2 * rp) % ip.DIM
        live = d >= ip.DIM - IDX_ROPE
        cs, sn = rope
        x0 = bf16_round(live.select(v0 * cs - v1 * sn, v0))
        x1 = bf16_round(live.select(v0 * sn + v1 * cs, v1))
        if const_expr(
            not c["kv_fp8"] and ((c["S"] == 6 and not c["atom_math"]) or c["tok_par"])
        ):
            v0, v1 = x0, x1
            # rope_tail_fake_quant_fp4_row: a 32-group = 16 lanes
            amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
            a6 = fx.max(amax, fx.Float32(6 * 2.0**-126)) * fx.Float32(1.0 / 6.0)
            bits = a6.bitcast(fx.Int32)
            e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
                fx.Int32(1), fx.Int32(0)
            )
            scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

            def fake(v):
                s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
                mag = abs(s)
                step = (mag < 2.0).select(
                    fx.Float32(0.5),
                    (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0)),
                )
                istep = (mag < 2.0).select(
                    fx.Float32(2.0),
                    (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5)),
                )
                sgn = (s > 0.0).select(
                    fx.Float32(1.0), (s < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0))
                )
                q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
                return bf16_round(q * scale)

            v0, v1 = fake(v0), fake(v1)
            # quantize_fp4_indexer_row (RNE)
            amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
            sf = fx.max(
                div_rn(amax, fx.Float32(6.0), fx.Float32(1.0 / 6.0)), fx.Float32(1.0e-4)
            )
            sbits = sf.bitcast(fx.Int32)
            se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
                fx.Int32(1), fx.Int32(0)
            )
            se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
            sinv = _pow2_bits(254 - se)
            byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
            h = group // IQ_GROUPS
            g = group % IQ_GROUPS
            row = t * ip.HEADS + h
            bo.buffer_store(fx.Int8(byte), rsrc(a["iq_out"]), row * 64 + g * 16 + rp)
            if rp == 0:
                at = t * QS_BYTES + g * 64 + (h % 16) * 4
                bo.buffer_store(fx.Int8(se), rsrc(a["iqs_out"]), at + h // 16)
                if h < 16:
                    bo.buffer_store(fx.Int8(0), rsrc(a["iqs_out"]), at + 2)
                    bo.buffer_store(fx.Int8(0), rsrc(a["iqs_out"]), at + 3)
            if (rp == 0) & (g == 0):
                bo.buffer_store(
                    bf16_round(iw * fx.Float32(IDX_WEIGHTS_SCALE)),
                    rsrc(a["iw_out"]),
                    row,
                )
        else:
            amax = lane_amax(fx.max(abs(x0), abs(x1)), 16)
            bits = (
                fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)
            ).bitcast(fx.Int32)
            code = (bits >> 23) + fx.Int32(
                ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
            )
            inv = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
            h = group // IQ_GROUPS
            g = group % IQ_GROUPS
            row = t * ip.HEADS + h
            byte = _e2m1(x0 * inv) | (_e2m1(x1 * inv) << 4)
            bo.buffer_store(
                fx.Int8(byte), rsrc(a["iq_out"]), row * (ip.DIM // 2) + g * 16 + rp
            )
            if rp == 0:
                bo.buffer_store(
                    fx.Int8(code),
                    rsrc(a["iqs_out"]),
                    t * QS_BYTES
                    + g * (16 * QS_M_TILES)
                    + h % 16 * QS_M_TILES
                    + h // 16,
                )
            if (rp == 0) & (g == 0):
                bo.buffer_store(
                    iw * fx.Float32(IDX_WEIGHTS_SCALE), rsrc(a["iw_out"]), row
                )
        rocdl.s_waitcnt(vmcnt=0)
        if rp == 0:
            c["put"](c["iqdone"], row * IQ_GROUPS + g, 1)


# the FP4 query's E8M0 scales a token, as the mqa_rowgroup scorer packs them:
# [32-dim chunk][head % 16][head // 16, the M tiles padded to a dword]
QS_M_TILES = -(-(ip.HEADS // 16) // 4) * 4
QS_BYTES = ip.DIM // 32 * 16 * QS_M_TILES
FP4_MIN_AMAX = 6.0 * 2.0**-126  # the smallest normal times E2M1's max


# Adapted from gfx950/attention/index_query.py.
from flydsl.expr import math as fmath

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    ballot,
    butterfly,
    div_rn,
)

E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _e2m1_code(x):
    """quantize_fp4_indexer_row's RNE E2M1 code of x (already at its group scale)."""
    ax = fx.min(abs(x), fx.Float32(6.0))
    idx = fx.Int32(0)
    edge = ax < fx.Float32(-1.0)  # false
    for e in E2M1_EDGES:
        idx = idx + (ax >= fx.Float32(e)).select(fx.Int32(1), fx.Int32(0))
        edge = edge | (ax == fx.Float32(e))
    idx = (edge & ((idx & 1) == 1)).select(idx - 1, idx)
    sign = (x < fx.Float32(0.0)) & (idx != 0)
    return idx | sign.select(fx.Int32(8), fx.Int32(0))


def _pow2_bits(e):
    """2^(e - 127) for a biased exponent e in [1, 254]."""
    return (e << 23).bitcast(fx.Float32)


def _e2m1(x):
    """The E2M1 nibble of ``x`` (a value over its scale): nearest-even with
    ``quantize_fp4``'s asymmetric midpoints, the sign bit x's."""
    m = abs(x)
    code = fx.Int32(0)
    for edge, value, inclusive in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False), (1.75, 4, True),
        (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):  # fmt: skip
        past = (m >= fx.Float32(edge)) if inclusive else (m > fx.Float32(edge))
        code = fx.Int32(past.select(fx.Int32(value), code))
    sign = (x.bitcast(fx.Int32) >> 31) & 1
    return code | (sign << 3)


def _twice_quantized(x0, x1):
    v0, v1 = x0, x1
    # rope_tail_fake_quant_fp4_row: a 32-group = 16 lanes
    amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
    a6 = fx.max(amax, fx.Float32(6 * 2.0**-126)) * fx.Float32(1.0 / 6.0)
    bits = a6.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

    def fake(v):
        s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
        mag = abs(s)
        step = (mag < 2.0).select(
            fx.Float32(0.5), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0))
        )
        istep = (mag < 2.0).select(
            fx.Float32(2.0), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5))
        )
        sgn = (s > 0.0).select(
            fx.Float32(1.0), (s < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0))
        )
        q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
        return bf16_round(q * scale)

    v0, v1 = fake(v0), fake(v1)
    # quantize_fp4_indexer_row (RNE)
    amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
    sf = fx.max(
        div_rn(amax, fx.Float32(6.0), fx.Float32(1.0 / 6.0)), fx.Float32(1.0e-4)
    )
    sbits = sf.bitcast(fx.Int32)
    se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
    sinv = _pow2_bits(254 - se)
    byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
    return byte, se


def _once_quantized(x0, x1):
    """``_twice_quantized``'s (byte, scale code) from one rounding, and whether a group is too small for it.
    The first rounding leaves 0 .. 6 of the grid at scale 2^(e - 127), a group's largest 3, 4 or 6. The second
    takes ceil(log2(largest / 6)): e - 1 for 3, every code doubled (0 .5 1 1.5 2 3 -> 0 1 2 3 4 6), else e and
    the same codes. Its floor of 1e-4 changes nothing from scale code 114 up."""
    amax = butterfly(fx.max(abs(x0), abs(x1)), (1, 2, 4, 8), fx.max)
    bits = (fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)).bitcast(
        fx.Int32
    )
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    inv = _pow2_bits(254 - e)
    size = [_e2m1(x * inv) & 7 for x in (x0, x1)]
    large = ballot((size[0] >= 6) | (size[1] >= 6))
    mine = fx.Int32(
        (large >> fx.Int64(fx.thread_idx.x % 64 // 16 * 16)) & fx.Int64(0xFFFF)
    )
    half = mine == 0
    size = [
        fx.Int32(half.select((fx.Int32(0x765420) >> (4 * n)) & 15, n)) for n in size
    ]
    sign = [
        ((x < fx.Float32(0.0)) & (n != 0)).select(fx.Int32(8), fx.Int32(0))
        for x, n in zip((x0, x1), size)
    ]
    se = e - half.select(fx.Int32(1), fx.Int32(0))
    return (size[0] | sign[0]) | ((size[1] | sign[1]) << 4), se, ballot(se < 114) != 0


@traced
def stage_iquant_fp4(c, task, live):
    """``stage_iquant`` on the FP4 plane: token task // 32, head task % 32, a
    wave (each wave its own task, where ``live`` says it has one), 2 dims a
    lane and a 32-dim group 16 lanes. ``quantize_fp4`` to the bit: code =
    ceil(log2(max(amax, FP4_MIN_AMAX) x f32(1/6))), the value times 2^(127 -
    code) (its scale's exact inverse) to E2M1, the even dim the low nibble."""
    lane = c["lane"]
    a = c["args"]
    t = task // ip.HEADS
    h = task % ip.HEADS
    if live:
        got = poll_query(c, t, h, lane)
        x0, x1 = bf2_f32(got[0][0])
        row = t * ip.HEADS + h
        if const_expr(not c["kv_fp8"] and (not c["fused"] or c["tok_par"])):
            if const_expr(c["cq"] & 2):
                byte, se, small = _once_quantized(x0, x1)
                if small:
                    byte, se = _twice_quantized(x0, x1)
            else:
                v0, v1 = x0, x1
                # rope_tail_fake_quant_fp4_row: a 32-group = 16 lanes
                amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
                a6 = fx.max(amax, fx.Float32(6 * 2.0**-126)) * fx.Float32(1.0 / 6.0)
                bits = a6.bitcast(fx.Int32)
                e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
                scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

                def fake(v):
                    s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
                    mag = abs(s)
                    step = (mag < 2.0).select(
                        fx.Float32(0.5),
                        (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0)),
                    )
                    istep = (mag < 2.0).select(
                        fx.Float32(2.0),
                        (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5)),
                    )
                    sgn = (s > 0.0).select(
                        fx.Float32(1.0),
                        (s < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0)),
                    )
                    q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
                    return bf16_round(q * scale)

                v0, v1 = fake(v0), fake(v1)
                # quantize_fp4_indexer_row (RNE)
                amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
                sf = fx.max(
                    div_rn(amax, fx.Float32(6.0), fx.Float32(1.0 / 6.0)),
                    fx.Float32(1.0e-4),
                )
                sbits = sf.bitcast(fx.Int32)
                se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
                se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
                sinv = _pow2_bits(254 - se)
                byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
            bo.buffer_store(
                fx.Int8(byte),
                rsrc(a["iq_out"]),
                (t * ip.HEADS + h) * (ip.DIM // 2) + lane,
            )
            # the scale byte of 32-group g at [t, 0, g, h % 16, h // 16]
            if lane % 16 == 0:
                g = lane // 16
                at = t * QS_BYTES + g * 64 + (h % 16) * 4
                bo.buffer_store(fx.Int8(se), rsrc(a["iqs_out"]), at + h // 16)
                if h < 16:
                    # the head groups this head count lacks stay zero
                    for hg in range_constexpr(ip.HEADS // 16, 4):
                        bo.buffer_store(fx.Int8(0), rsrc(a["iqs_out"]), at + hg)
            if lane == 0:
                w = got[1][0].bitcast(fx.Float32)
                if const_expr(c["fused"] or c["S"] > 6):
                    # ATOM's scorer, in this launch or the next, reads f32
                    bo.buffer_store(
                        bf16_round(w * fx.Float32(IDX_WEIGHTS_SCALE)),
                        rsrc(a["iw_out"]),
                        row,
                    )
                else:
                    bo.buffer_store(
                        (w * fx.Float32(IDX_WEIGHTS_SCALE)).to(fx.BFloat16),
                        rsrc(a["iw_out"]),
                        row,
                    )
        else:
            amax = lane_amax(fx.max(abs(x0), abs(x1)), 16)
            bits = (
                fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)
            ).bitcast(fx.Int32)
            code = (bits >> 23) + fx.Int32(
                ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
            )
            inv = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
            row = t * ip.HEADS + h
            byte = _e2m1(x0 * inv) | (_e2m1(x1 * inv) << 4)
            bo.buffer_store(
                fx.Int8(byte), rsrc(a["iq_out"]), row * (ip.DIM // 2) + lane
            )
            if lane % 16 == 0:
                bo.buffer_store(
                    fx.Int8(code),
                    rsrc(a["iqs_out"]),
                    t * QS_BYTES
                    + lane // 16 * (16 * QS_M_TILES)
                    + h % 16 * QS_M_TILES
                    + h // 16,
                )
            if lane == 0:
                w = got[1][0].bitcast(fx.Float32)
                bo.buffer_store(
                    w * fx.Float32(IDX_WEIGHTS_SCALE), rsrc(a["iw_out"]), row
                )
        query_done(c, row)
