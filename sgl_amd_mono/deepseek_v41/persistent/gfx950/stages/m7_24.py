# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""Run routing, the shared and routed experts, and the TP reduction of one V4.1 layer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    UNIT_SCALE,
    clamp_fp8,
    code_ceil,
    fp4_tile_load,
    mfma_scaled,
    rcp_pow2,
    scale_index,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    fresh,
    hw_exp2,
    hw_rcp,
    lane_gather,
    lanes_below,
    popcount,
    row_sum,
    rsrc,
    sum_partials,
    uniform64,
    wave_max_i32,
    wave_prefix_dpp,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.stamps import stamp
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.sync import (
    MASK_OOB,
    preg,
    publish,
    sreg,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages import moe_plan as mplan
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.dims import UG_PART

# FlyDSL keys a build by the source of same-directory functions it names: import helpers by name
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.gemv import (
    ROWS,
    TILE,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    ld_f32,
    lds_row,
    lds_tail,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.moe_shape import (
    MASK_WORDS,
    ROUTER0,
    MoeBuild,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.router import (
    PARTS as ROUTER_PARTS,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.router import (
    router_k_offsets,
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.seam import (
    HIDDEN,
    lin_rstd,
    lssq_specs,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.token_par import peer_offsets

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS
# 32-row scale blocks a down wave holds (``down_wave_tasks``): at 4 the wave spilled
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
# a reduce task's columns: 32 keeps each thread's poll to 1-2 passes
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS
# CTA b polls route copy b % ROUTE_COPIES, so CTAs do not serialize on one region
ROUTE_COPIES = 8
X8_WORDS = HIDDEN // 4
ROUTER_K = HIDDEN // ROUTER_PARTS
ROUTER_UNITS = (
    ROUTER_K // 4
)  # a router K part's LIN quads a token (``router_x_normed``)
TAGS = 256  # the ug queue's / down count's slots, a word each: ``c["tag"]`` picks one

XQ0 = 0
RED0 = 0


# the MoE stages' kernel arguments, in launch order
ARGS = (
    "x",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    rs = route_shape(key)
    tokens, experts, topk = key.tokens, rs.experts, rs.topk
    d = rs.dims
    pairs = {
        # the routed experts' and the shared expert's MXFP8 x: their amax floors differ
        "x8r": tokens * X8_WORDS // 2,
        "x8rs": tokens * HIDDEN // 32 // 2,
        "x8": tokens * X8_WORDS // 2,
        "x8s": tokens * HIDDEN // 32 // 2,
        # a token's four MXFP8 regions written (plain words): ``stage_xq``
        "x8rdy": tokens,
        "logit": tokens * experts * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * topk,
        "smid": tokens * d.sh_inter,
        # SMID quantize_fp8'd (``smid_quant``): the down stage's MXFP8 rows
        "smq": tokens * d.sh_inter // 4,
        "smc": tokens * d.sh_inter // 32,
        # a pick a row, in the slot order (``RouteShape.order0``)
        "mid": rs.picks * d.mid_words,
        "mids": rs.picks * d.inter // 32,
        # the ug task queue: tagged words, counting up from the step's clear
        "ugq": TAGS // 2,
        # the down unit queue, a word a tag (``take_down_unit``)
        "dq": TAGS // 2,
        # each pick's bf16 down contribution, [pick][HIDDEN] pairs (``down_store_y``)
        "dy": rs.picks * HIDDEN // 2,
        # the shared expert's bf16 down rows, [task][token][16 rows] pairs (``shared_down_unit``)
        "sdo": DOWN_TASKS * tokens * ROWS // 2,
    }
    return pair_layout(pairs.items())


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


# ---------------------------------------------------------------- xq
@flyc.jit
def stage_xq(c, t):
    """Quantize token t's x into X8R and X8, a group of 32 a thread."""
    tid = c["tid"]
    a = c["args"]
    # thread g < 160 owns the 32 values of group g; the rest mirror thread 159
    g = fx.min(tid, HIDDEN // 32 - 1)
    mine = tid < HIDDEN // 32
    # 32 bf16 as four 16-byte loads: a load an element leaves the stage issue bound
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                (t * HIDDEN + g * 32) // 2 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for q in range(4)
    ]
    v = [(bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2]) for i in range(32)]
    amax0 = abs(v[0])
    for y in v[1:]:
        amax0 = fx.max(amax0, abs(y))
    # routed experts: amax floored 1e-10; shared expert: vLLM's mxfp8_e4m3_quantize
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))
        put_mxfp8_group_vllm(c, "x8", "x8s", t, g, v, amax0)


def put_mxfp8_group(c, words_mb, codes_mb, t, g, v, amax):
    """Store token t's group g of 32 values as MXFP8 into ``words_mb`` / ``codes_mb``."""
    code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
    inv = rcp_pow2(code)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


@flyc.jit
def norm_xq(c, t, col, ys, live):
    """``stage_xq`` of token t's 8 values ``ys`` at ``col`` as the FFN norm holds them (a
    group of 32 on 4 lanes), into X8R / X8R's codes and X8 / X8's codes."""
    amax0 = abs(ys[0])
    for y in ys[1:]:
        amax0 = fx.max(amax0, abs(y))
    amax0 = butterfly(amax0, (1, 2), fx.max)
    # routed experts: amax floored 1e-10; shared expert: vLLM's mxfp8_e4m3_quantize
    code_r = code_ceil(fx.max(amax0, fx.Float32(1e-10)) * fx.Float32(1.0 / FP8_MAX))
    code_s = vllm_mx_code(amax0)
    outs = []
    for code, inv in (
        (code_r, rcp_pow2(code_r)),
        (code_s, ((254 - code_s) << 23).bitcast(fx.Float32)),
    ):
        words = [
            fp8_pack4(*[clamp_fp8(ys[4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        outs.append((code, fx.Vector.from_elements(words, fx.Int32)))
    if live:
        regions = (("x8r", "x8rs"), ("x8", "x8s"))
        for (code, words), (words_mb, codes_mb) in zip(outs, regions):
            st_dev(words, c[words_mb], t * X8_WORDS + col // 4)
            if c["tid"] % 4 == 0:
                st_dev(code, c[codes_mb], t * (HIDDEN // 32) + col // 32)


FLT_MIN = 1.1754943508222875e-38


def vllm_mx_code(amax):
    """vLLM's ``mxfp8_e4m3_quantize`` scale code: ceil power of two of RN(max(amax, FLT_MIN) / 448)."""
    a = fx.max(amax, fx.Float32(FLT_MIN))
    q = div_rn(a, fx.Float32(FP8_MAX), fx.Float32(1.0 / FP8_MAX))
    bits = q.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))


def put_mxfp8_group_vllm(c, words_mb, codes_mb, t, g, v, amax):
    """``put_mxfp8_group`` with vLLM's scale rule (``vllm_mx_code``)."""
    code = vllm_mx_code(amax)
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


# ---------------------------------------------------------------- router
ROUTER_EARLY_FROM = 12  # rows from which the router loads its gate rows early


def router_task(rs, task):
    """A router task's (first row tile, K part, the group's tasks)."""
    nt = rs.router_tiles
    per_group = rs.experts // ROWS // nt * ROUTER_PARTS
    return task % per_group // ROUTER_PARTS * nt, task % ROUTER_PARTS, per_group


def router_weights(c, task):
    """The router task's gate rows, a list a row tile (``stage_router`` takes them early)."""
    tile0, part, _ = router_task(c["rs"], task)
    return [
        router_weight_loads(
            c["args"]["gate_w"], tile0 + i, part, c["lane"], c["wave"], CM_NT
        )
        for i in range(c["rs"].router_tiles)
    ]


@flyc.jit
def stage_router(c, task, wvs=None):
    """Router task: K part ``part`` of the gate rows of ``router_tiles`` 16-row tiles from
    ``tile0`` times the group's tokens -> f32 sums."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    rs = c["rs"]
    experts, nt = rs.experts, rs.router_tiles
    groups, per = rs.router_groups
    tile0, part, per_group = router_task(rs, task)
    g0 = 0 if groups == 1 else task // per_group * per
    # the group's token tiles: (first token, tokens), tokens traced past one group
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    if const_expr(wvs is None):
        wvs = router_weights(c, task)
    if const_expr(rs.router_reads_seam):
        xs = router_x_normed(c, part, per)
    else:
        xs = [
            router_x_loads(a["x"], part, n, lane, wave, CM_DEV, t0) for t0, n in tiles
        ]
    for (t0, n), xvs in zip(tiles, xs):
        for i in range_constexpr(nt):
            router_tile_mfma(wvs[i], xvs, lane, wave, red + i * WAVES * 256)
        gpu.barrier()
        # thread (row tile, token, row): a tile's 256 threads, TILE tokens
        i, q = tid // (ROWS * TILE), tid % (ROWS * TILE)
        r, tl = q % ROWS, q // ROWS
        if (tid < nt * ROWS * TILE) & (tl < n):
            v = row_sum(red + i * WAVES * 256, r, tl)
            row = (tile0 + i) * ROWS + r
            c["put"](
                c["logit"], (plus(t0, tl) * experts + row) * ROUTER_PARTS + part, v
            )
        gpu.barrier()


def router_x_normed(c, part, per):
    """``stage_router``'s x operands (``router_x_loads``' layout) from the FFN seam's LIN
    (``dot_norm``: its LIN and LSSQ, the norm weight), the task normalizing its own K part
    with the norm's bits (``lin_rstd``, bf16((x rstd) w)): the router waits for the slices,
    not for the norm. Every LIN quad of the part polled once and landed normalized in LDS
    (``rxl``, a token a row), wave w taking the rstd of tokens w, w + WAVES, .. in the same
    poll; the MFMA operands then read from LDS. One token group of one tile."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    dn = c["dot_norm"]
    assert per == s <= TILE
    xl = c["rxl"]
    rs_lds = xl + per * lds_row(ROUTER_K // 2)
    units = per * ROUTER_UNITS
    rounds = -(-units // THREADS)
    us = [fx.min(tid + THREADS * i, units - 1) for i in range(rounds)]
    cols = [part * ROUTER_K + u % ROUTER_UNITS * 4 for u in us]
    # the norm weights, which no wait decides: issued first
    gws = [
        fx.Vector(bo.buffer_load(rsrc(dn["w"]), col // 2, vec_width=2, dtype=T.i32))
        for col in cols
    ]
    waves_tokens = -(-per // WAVES)
    specs = []
    for k in range(waves_tokens):
        specs += lssq_specs(dn["lssq"], fx.min(wave + WAVES * k, s - 1), lane)
    for u, col in zip(us, cols):
        specs.append((dn["lin"], (u // ROUTER_UNITS * HIDDEN + col) // 2, 2))
    got = c["poll"](specs)
    per_tok = len(lssq_specs(dn["lssq"], 0, lane))
    for k in range_constexpr(waves_tokens):
        r = lin_rstd(lane, got[k * per_tok : (k + 1) * per_tok], dn["sgl"])
        j = wave + WAVES * k
        put_lds_live(rs_lds + j, r.bitcast(fx.Int32), (lane == 0) & (j < per))
    gpu.barrier()
    e = waves_tokens * per_tok
    for i in range_constexpr(rounds):
        u = us[i]
        r = fx.Int32(fx.ptr_load(rs_lds + u // ROUTER_UNITS)).bitcast(fx.Float32)
        words = got[e + i]
        out = [
            bf16_pair(
                bf16_round((bf_lo(words[q]) * r) * bf_lo(gws[i][q])),
                bf16_round((bf_hi(words[q]) * r) * bf_hi(gws[i][q])),
            ).bitcast(fx.Int32)
            for q in range(2)
        ]
        at = u // ROUTER_UNITS * lds_row(ROUTER_K // 2) + u % ROUTER_UNITS * 2
        fx.ptr_store(fx.Vector.from_elements(out, fx.Int32), xl + at)
    gpu.barrier()
    row = fx.min(lane % 16, per - 1)
    return [
        [
            fx.Vector(
                fx.ptr_load(
                    xl + (row * lds_row(ROUTER_K // 2) + (k0 - part * ROUTER_K) // 2),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for k0 in router_k_offsets(part, lane, wave)
        ]
    ]


@flyc.jit
def put_lds_live(ptr, v, live):
    if live:
        fx.ptr_store(v, ptr)


# ---------------------------------------------------------------- route
def _score(x):
    """sqrt(log2(1 + exp2(x log2e)) ln2), x itself past 20 (topk_gating)."""
    sp = (x > fx.Float32(20.0)).select(
        x,
        fx.Float32(
            rocdl.log(
                T.f32, (fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))).ir_value()
            )
        )
        * fx.Float32(LN2),
    )
    return fmath.sqrt(sp)


KEY_LEAST = -(2**31)  # a route lane's key past its last expert: below every score's


def f32_key(v):
    """An order-preserving signed 32-bit key of an f32: a negative one's magnitude flipped."""
    b = v.bitcast(fx.Int32)
    return (b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b)


@flyc.jit
def route_scores(c, t):
    """Token t's scores, an expert a thread over every wave: its router part sums added in
    part order (vLLM's gate: f32 out) -> score; its biased value (NaN as -inf: never
    wins) at LDS ``red`` + expert, the unbiased score (NaN as 0) ``experts`` past."""
    tid, red = c["tid"], c["red"]
    experts = c["rs"].experts
    assert experts <= THREADS and ROUTER_PARTS == 4
    if tid < experts:
        # the bias in flight before the logits' wait
        bias = ld_f32(c["args"]["bias"], tid)
        got = c["poll"](
            [(c["logit"], (t * experts + tid) * ROUTER_PARTS + h, 2) for h in (0, 2)]
        )
        parts = got[0] + got[1]
        tot = fx.Float32(0.0)
        for p in range_constexpr(ROUTER_PARTS):
            tot = tot + parts[p].bitcast(fx.Float32)
        sc = _score(tot)
        biased = sc + bias
        fx.ptr_store(
            fx.isnan(biased).select(fx.Float32(float("-inf")), biased), red + tid
        )
        fx.ptr_store(fx.isnan(sc).select(fx.Float32(0.0), sc), red + (experts + tid))


@flyc.jit
def stage_route(c, t):
    """vLLM's topk_hash_softplus_sqrt for token t: the scores on every wave
    (``route_scores``), the top-k on wave 0."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    experts, topk = c["rs"].experts, c["rs"].topk
    # own routes (token parallel): row t of this rank's, pushed to every rank at the step's row
    raw_dsts = c.get("route_dsts")
    own = c.get("own_routes")
    rows, tg = (c["S"], t) if own is None else (own["rows"], plus(own["t0"], t))
    route_scores(c, t)
    gpu.barrier()
    if wave == 0:
        ept = experts // 64
        # a lane's keys sorted descending with their experts, ties in index order
        vals = [f32_key(fx.ptr_load(red + (lane + 64 * i))) for i in range(ept)]
        idxs = [fx.Int32(lane + 64 * i) for i in range(ept)]
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        # round k's winner: the lowest lane holding the wave's max head, which then pops it.
        # A lane whose list runs out (the draft's 2 a lane, top 3) takes KEY_LEAST: 64 ept
        # >= topk, so a live entry wins every round
        assert 64 * ept >= topk
        ids = []
        for k in range_constexpr(topk):
            best = wave_max_i32(vals[0])
            win = fx.Int32(fmath.cttz(ballot(vals[0] == best)))
            ids.append(fx.Int32(rocdl.readlane(T.i32, idxs[0], win)))
            popped = lane == win
            # only the entries a later round can still reach
            reach = min(ept, topk - k)
            for j in range_constexpr(reach - 1):
                vals[j] = popped.select(vals[j + 1], vals[j])
                idxs[j] = popped.select(idxs[j + 1], idxs[j])
            if const_expr(reach == ept):
                vals[ept - 1] = popped.select(fx.Int32(KEY_LEAST), vals[ept - 1])
        my_id = ids[0]
        for k in range_constexpr(1, topk):
            my_id = (lane == k).select(ids[k], my_id)
        # lane k's winner's unbiased score; the k winners' summed in top-k order
        my_w = fx.Float32(fx.ptr_load(red + (experts + my_id)))
        total = fx.Float32(0.0)
        for k in range_constexpr(topk):
            total = total + fx.Int32(
                rocdl.readlane(T.i32, my_w.bitcast(fx.Int32), k)
            ).bitcast(fx.Float32)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        send_route(c, lane, rows, tg, my_id, my_w, scale)
    gpu.barrier()


@flyc.jit
def send_route(c, lane, rows, tg, my_id, my_w, scale):
    mode = 5 if c.get("pipe24", False) else 0
    topk = c["rs"].topk
    own = c.get("own_routes")
    raw_dsts = c.get("route_dsts")
    if const_expr(mode != 0):
        assert (
            own is not None and len(raw_dsts) == 4 and topk == 6 and ROUTE_COPIES == 8
        )
    dsts = (
        [preg(uniform64(d.value), 0, "rtg") for d in raw_dsts] if mode & 4 else raw_dsts
    )
    if const_expr((mode & 3) == 1):
        if lane < topk:
            for d in dsts:
                for r in range_constexpr(ROUTE_COPIES):
                    at = (r * rows + tg) * 2 * topk + lane
                    c["put"](d, at, my_id)
                    c["put"](d, at + topk, my_w * scale)
    else:
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * rows + tg) * 2 * topk + lane
                for d in dsts if dsts is not None else [c["route"]]:
                    c["put"](d, at, my_id)
                    c["put"](d, at + topk, my_w * scale)


@flyc.jit
def base_load_route(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch
    idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
    for i in range_constexpr(len(idxs)):
        if idxs[i] < 2 * n:
            fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # 64 experts a wave: each chunk's counts and prefixes, then the totals of the chunks below
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
        count = count + popcount(word)
    ball = ballot(count != 0)
    # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
    fast_prefix = c["fast_prefix"]
    incl = (
        wave_prefix_dpp(count) if const_expr(fast_prefix) else lane_prefix(count, lane)
    )
    tiles = mplan.pick_tiles(count)
    tincl = (
        (
            wave_prefix_dpp(tiles)
            if const_expr(fast_prefix)
            else lane_prefix(tiles, lane)
        )
        if rs.multi
        else tiles
    )
    totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    # e afresh: hoisted, its address would hold a VGPR across the prefix sums and spill
    e_at = fresh(e)
    if wave < chunks:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(e, tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


def load_route(c, tab):
    if c.get("scan_mode", 0):
        packed_load_route(c, tab)
    else:
        base_load_route(c, tab)


@flyc.jit
def packed_load_route(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch
    idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    got = c["poll"]([(c["route"], copy_at + fx.min(idx, 2 * n - 1), 1) for idx in idxs])
    for i in range_constexpr(len(idxs)):
        if idxs[i] < 2 * n:
            fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # 64 experts a wave: each chunk's counts and prefixes, then the totals of the chunks below
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
        count = count + popcount(word)
    mode = c.get("scan_mode", 0)
    packed, inverse, early = mode & 1, mode & 2, mode & 4
    if const_expr(early):
        assert s <= 24 and n <= THREADS
        qt = fx.min(tid, n - 1)
        token = qt // topk
        cached = fx.ptr_load(tab + (token * 2 * topk + qt % topk))
        bits = fx.ptr_load(tab + (rs.mask0 + cached * MASK_WORDS))
        prior = popcount(bits & ((fx.Int32(1) << token) - 1))
    if const_expr(packed):
        # Each selected expert, pick, and tile occurs once. Each field's sum
        # is <= s*topk, even if every request goes to the same six experts.
        assert s <= 24 and n < 256 and chunks == 6
        tiles = mplan.pick_tiles(count)
        value = (count != 0).select(fx.Int32(1), fx.Int32(0)) + (count << 8)
        if const_expr(rs.multi):
            value = value + (tiles << 16)
        through = wave_prefix_dpp(value)
        total = lane_gather(through, 63)
        if (wave < chunks) & (lane == 0):
            fx.ptr_store(total.bitcast(fx.Float32), sums + wave)
        gpu.barrier()
        below = fx.Int32(0)
        for j in range_constexpr(chunks - 1):
            item = fx.ptr_load(sums + j).bitcast(fx.Int32)
            below = below + (j < wave).select(item, fx.Int32(0))
        before = (through - value) + below
        slot = before & 255
        first_pick = (before >> 8) & 255
        tf = before >> 16
        n_all = (below + total) & 255
        all_tiles = (below + total) >> 16
    else:
        ball = ballot(count != 0)
        # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
        fast_prefix = c["fast_prefix"]
        incl = (
            wave_prefix_dpp(count)
            if const_expr(fast_prefix)
            else lane_prefix(count, lane)
        )
        tiles = mplan.pick_tiles(count)
        tincl = (
            (
                wave_prefix_dpp(tiles)
                if const_expr(fast_prefix)
                else lane_prefix(tiles, lane)
            )
            if rs.multi
            else tiles
        )
        totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
        if (wave < chunks) & (lane == 0):
            for k in range_constexpr(3):
                fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
        gpu.barrier()
        below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]
        for j in range_constexpr(chunks - 1):
            for k in range_constexpr(3):
                v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
                below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
        n_u, first, tile0 = below_c
        slot = n_u + lanes_below(ball, lane)
        first_pick = first + incl - count
        tf = tile0 + tincl - tiles
        n_all = n_u + totals[0]
        all_tiles = tile0 + totals[2]
    # e afresh: hoisted, its address would hold a VGPR across the prefix sums and spill
    e_at = fresh(e)
    if wave < chunks:
        index = slot + (first_pick << 8) if inverse else slot
        fx.ptr_store(index, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(e, tab + (base + 1 + slot))
            fx.ptr_store(first_pick, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(all_tiles, tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        if const_expr(early):
            eid = cached
        ix = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        slot = ix & 255 if inverse else ix
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        if const_expr(early):
            rank = prior
        else:
            rank = fx.Int32(0)
            for w in range_constexpr(MASK_WORDS):
                word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
                lo = t - 32 * w
                keep = (lo >= 32).select(
                    fx.Int32(-1),
                    (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
                )
                rank = rank + popcount(word & keep)
        start = (ix >> 8) if inverse else fx.ptr_load(tab + (rs.first0 + slot))
        pos = start + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


# ---------------------------------------------------------------- shared ug
def _silu_mul(g, u):
    """vLLM's silu_and_mul_with_clamp: gate min limit, up clamped, silu rounded to bf16."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fmath.exp(-g)))
    return act * u


@flyc.jit
def stage_shared(c, task, gops, t0, n):
    """Shared expert gate / up rows 16 task .. for tokens t0 .. t0 + n -> silu x up -> SMID."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    rows = None if isinstance(n, int) else n
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, gops, rows=rows)
    gpu.barrier()
    gate = fx.Float32(0.0)
    if tid < ROWS * n:
        gate = row_sum(red, tid % ROWS, tid // ROWS)
    gpu.barrier()
    uops = gemv_fp8_loads(
        c,
        a["sgu"],
        a["sgu_s"],
        HIDDEN,
        d.shared_tasks + task,
        row_major=not c["shared_packed"],
    )
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, uops, rows=rows)
    gpu.barrier()
    if tid < ROWS * n:
        r = tid % ROWS
        t = plus(t0, tid // ROWS)
        up = row_sum(red, r, tid // ROWS)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        fx.ptr_store(v, c["pair"] + tid)
    gpu.barrier()
    if task % 2 == 1:
        smid_quant(c, task, t0, n)
    gpu.barrier()


@flyc.jit
def smid_quant(c, task, t0, n):
    """Quantize odd shared task ``task``'s group of 32 columns (quantize_fp8) into SMQ / SMC."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        got = c["poll"](
            [(c["smid"], t * sh + (task - 1) * ROWS + r, 1) for r in range(ROWS)]
        )
        vals = [got[r][0].bitcast(fx.Float32) for r in range(ROWS)] + [
            fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)
        ]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        for w in range_constexpr(8):
            word = fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            c["put_words"](c["smq"], t * (sh // 4) + g * 8 + w, [word])
        c["put_words"](c["smc"], t * (sh // 32) + g, [code])


# ---------------------------------------------------------------- routed ug
@flyc.jit
def gemv_fp4_pair(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, scale_cols, col):
    """Run tiles rg0 and rg0 + 1 of expert e's MXFP4 weight against 16 MXFP8 rows over K slice ``ks``."""
    lane, wave = c["lane"], c["wave"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(k, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    # rounds whose loads are in flight past the one computing
    ahead = slices // 2
    if c.get("pipe24", False):
        # Same K steps per chain, issued in groups of four with three in flight.
        assert k == 5120 and slices == 2 and c["ug_scale"] == 2
        rounds = [
            (st + i, st + i, 4, 4) for _, st, n, _ in rounds for i in range(0, n, 4)
        ]
        ahead = 3
    ops = [
        fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[q])
        for q in range(min(ahead, len(rounds)))
    ]
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[r]
        if const_expr(c["ug_scale"] >= 2):
            words = sv
        else:
            fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        if const_expr(c["ug_scale"]):
            sas = [[words[i // 2] for i in range(n)] for _ in range(2)]
        else:
            sas = [
                [
                    lds_u8(
                        sl,
                        scale_index(
                            t * 16 + lane % 16, (st0 + i) * 4 + lane // 16, scale_cols
                        )
                        - 128 * sc0,
                    )
                    for i in range(n)
                ]
                for t in range(2)
            ]
        accs = fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col)
        if const_expr(r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def ug_rounds(k, ks, slices):
    """Return K slice ``ks``'s rounds (first scale step loaded, first step, steps, scale steps loaded).

    Halves: the 8-step scale blocks 2 r + ks, an odd last block split 4 + 4. Quarters: steps
    8 i + 2 ks and + 1 of each block i, a round loading only their scales (the shuffled
    layout keeps 2 steps' together).
    """
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2
    rounds = [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]
    if blocks % 2:
        last = (blocks - 1) * 8
        rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def direct_scales(c, ws, base, st0, steps):
    """A dword holds scales for two adjacent tasks and steps, lane=col%4*16+row%16."""
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(ws),
                base + st0 * 32 + j * 64 + c["lane"],
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for j in range((steps + 1) // 2)
    ]


def fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps):
    """Issue a round's loads for ``gemv_fp4_pair``: scales and both tiles' weight operands."""
    lane = c["lane"]
    block = (e * n_rows + rg0 * 16) // 32 * (scale_cols * 8)
    words = sc_steps // 2
    if const_expr(c["ug_scale"] >= 2):
        sv = direct_scales(c, ws, block, st0, n)
    else:
        sv = bo.buffer_load(
            rsrc(ws),
            block + 32 * sc0 + lane * words,
            vec_width=words,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
        sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n) for t in range(2)]


def scale_block_loads(c, ws, first_row, scale_cols):
    """Issue the 16-byte loads of the 32-row E8M0 block holding ``first_row``."""
    lane = c["lane"]
    words = scale_cols * 8
    block = first_row // 32 * words
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                block + fx.min(256 * i + lane * 4, words - 4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for i in range((words + 255) // 256)
    ]


def down_scale_words(d) -> int:
    """Return a down tile's scale block words in LDS."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """Return a wave's LDS scale words."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def scale_block_store(c, svs, sl):
    """Store ``scale_block_loads``' words into this wave's LDS block ``sl``."""
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(sl, local_row, lane, st0, blk, scale_cols):
    """Read K steps st0 .. st0 + blk's scale bytes of this lane's row from LDS."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index(local_row, (st0 + i) * 4 + lane // 16, scale_cols)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + idx // 4)
        out.append((word >> (idx % 4 * 8)) & 0xFF)
    return out


def lds_u8(ptr, i):
    return (fx.ptr_load(ptr + i // 4) >> (i % 4 * 8)) & 0xFF


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None):
    """Issue the weight loads of expert e's tile rg, K steps st0 .. st0 + blk."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4  # dwords: expert e
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
            real = (st0 + i) * 128 + lane // 16 * 32 < k_real
            at = real.select(lane * 4, lane % 16 * 4)
        else:
            at = lane * 4
        v = fp4_tile_load(rsrc(w), base, rg, k, st0 + i, at)
        if const_expr(past):
            v = real.select(v, fx.Vector.filled(4, 0, fx.Int32))
        out.append(v)
    return out


def fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col):
    """Chain ``accs`` (two tiles) through ``n`` K steps against the MXFP8 rows in LDS."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane // 16
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        if const_expr(c.get("resident", 0) >= 2):
            sb = (fx.ptr_load(xsl + (col * 44 + st0 + i)) >> (j * 8)) & 255
        else:
            sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            at = (i % 2) * 2 + t if c["ug_scale"] else 0
            sa = sas[t][i]
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sa, sb, FP4, FP8, sa_byte=at)
    return accs


def fp8_operand(halves):
    """Pack a lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [h[d] for h in halves for d in range(4)],
        fx.Int32,
    )


def down_lds_words(n):
    """Return a down wave's LDS block of n words."""
    return -(-n // 256) * 256


def st_dev(v, region, i):
    """Store v at word i of scratch ``region`` at device scope."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


@flyc.jit
def take_ug_task(c):
    """Take this CTA's next ug task from the launch queue."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(task, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def stage_ug(c, task):
    """Run one ug task for a single token tile: GEMV, silu x up, MXFP8 requant into MID."""
    s, lane, tab = c["S"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts = rs.ug_parts
    u = task // ug_parts
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        # the slot's picks, a column each (a column past them repeats the last)
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(lane % 16, count - 1))
        ug_pass(c, e, task % ug_parts * rs.ug_groups, first, count, pick // rs.topk)
    gpu.barrier()


def ug_wave_pair(c, part0):
    """Return this wave's share of an ug task: (group, gate tile, K slice, in real width)."""
    wave, slices = c["wave"], c["rs"].ug_k_slices
    p = wave // (2 * slices)
    b = (part0 + p) * 2 + wave % 2
    return p, 2 * b, wave // 2 % slices, part0 + p < c["d"].inter_real // UG_PART


def ug_red_slot(rs, p, bb, ks, t):
    """Return RED's 64-lane slot of an ug task's partial."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Sum ``vs`` as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_tile_task(c, task):
    """Return ug task ``task``'s expert, first group, first pick and pick count."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@flyc.jit
def all_x8r(c):
    tid = c["tid"]
    if tid < 24:
        c["poll"]([(c["x8rdy"], tid, 1)])
    gpu.barrier()


@flyc.jit
def resident_x8r(c):
    # ug_scale=2: UG does not use the scale workspace. Reuse its base;
    # down waits for every wave past the UG reads before reusing it.
    assert c["S"] == 24 and c["ug_scale"] == 2 and X8_WORDS == 1280
    all_x8r(c)
    tid = c["tid"]
    # 24 * 320 aligned payload quads: exactly 15 issues per lane.
    for start in range_constexpr(0, 15, 5):
        vals = []
        for j in range_constexpr(5):
            q = tid + (start + j) * THREADS
            vals.append(
                fx.Vector(
                    bo.buffer_load(
                        rsrc(c["x8r"].value),
                        q * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
            )
        rocdl.sched_barrier(0)
        for j in range_constexpr(5):
            q = tid + (start + j) * THREADS
            fx.ptr_store(vals[j], c["xl"] + (q // 320 * lds_row(1280) + q % 320 * 4))
    # Four independent scale codes per word. Preserve each low byte exactly.
    for j in range_constexpr(2):
        q = tid + j * THREADS
        if q < 960:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["x8rs"].value),
                    q * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            bits = (
                (v[0] & 255)
                | ((v[1] & 255) << 8)
                | ((v[2] & 255) << 16)
                | ((v[3] & 255) << 24)
            )
            fx.ptr_store(bits, c["xsl"] + (q // 40 * 44 + q % 40))
    gpu.barrier()


@flyc.jit
def stage_ug_tile(c, task, total):
    """Run ug task ``task`` of ``total`` for one pick tile, then the next queued task."""
    lane = c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    col = fx.min(lane % 16, count - 1)
    if const_expr(c.get("resident", 0) >= 2):
        col = c["rs"].pick_at(c["tab"], first + col) // c["rs"].topk
    else:
        gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, col)
    return (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)


@flyc.jit
def ug_pass(c, e, part0, first, count, col):
    """Run an ug task's GEMV and epilogue for the slot's picks first .. first + min(count, 16)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    # a group in the padding has zero weights: skip its GEMV, still write its zero MID
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if real:
        acc = gemv_fp4_pair(
            c,
            a["w13"],
            a["w13_s"],
            e,
            2 * d.inter,
            HIDDEN,
            rg0,
            ks,
            c["xl"],
            c["xsl"],
            HIDDEN // 32,
            col,
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()
    # thread (p, j, i): group p, pick j, intermediate column 32 part + i
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


def x8_window(c, words_mb, codes_mb, xl, xsl, token_of, live, ahead):
    # caller has polled X8RDY and crossed the original barrier.
    rows = tile_rows(c["S"])
    tid = c["tid"]
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        iters = -(-rows * quads // THREADS)
        for start in range(0, iters, ahead):
            held = []
            for i in range(start, min(start + ahead, iters)):
                q = tid + THREADS * i
                row = q // quads
                col = (q % quads) * 4
                full = c["S"] <= TILE and (i + 1) * THREADS <= rows * quads
                if full:
                    offset = q * 4
                    dest = row * lds_row(width) + col
                    valid = None
                else:
                    valid = (q < rows * quads) & (row < live)
                    # Invalid lanes never access a past-the-end pick or LDS pointer.
                    safe = fx.min(row, rows - 1)
                    offset = valid.select(
                        token_of(safe) * width + col, fx.Int32(MASK_OOB // 4)
                    )
                    dest = safe * lds_row(width) + col
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value, MASK_OOB),
                        offset,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                held.append((dst + dest, v, valid))
            rocdl.sched_barrier(0)
            for target, value, active in held:
                if active is None:
                    fx.ptr_store(value, target)
                else:
                    put_lds_live(target, value, active)


@flyc.jit
def load_x8_base(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS."""
    tid = c["tid"]
    if const_expr(words_mb != "x8r" or c.get("resident", 0) != 1):
        if tid < TILE:
            c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-TILE * quads // THREADS)):
            q = tid + THREADS * i
            row = q // quads
            if (q < TILE * quads) & (row < live):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + q % quads * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    gpu.barrier()


@flyc.jit
def load_x8_batch(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    ahead = 16 if words_mb == "x8r" else 4
    x8_window(c, words_mb, codes_mb, xl, xsl, token_of, live, ahead)
    gpu.barrier()


def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
    mode = c.get("xload", 0)
    if (mode == 1 and words_mb == "x8r") or (mode == 7 and words_mb == "x8"):
        load_x8_batch(c, words_mb, codes_mb, xl, xsl, token_of, live)
    else:
        load_x8_base(c, words_mb, codes_mb, xl, xsl, token_of, live)


def gather_x8r(c, first, count):
    """Load the X8R rows of the slot's picks first .. first + min(count, 16) into LDS."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        return c["rs"].pick_at(tab, first + fx.min(j, count - 1)) // topk

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@flyc.jit
def ug_epilogue(c, part0, idx, first, count):
    """Quantize thread ``idx``'s silu x up value into MID, its group's scale code into MIDS (tagged)."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = idx // (cols * UG_PART)
        part = part0 + p
        t = idx % (cols * UG_PART) // UG_PART
        i = idx % UG_PART
        tile = i // 16
        r = i % 16
        at = (16 * (r // 4) + t) * 4 + r % 4
        g, up = [
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, t) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
            for t in range(2)
        ]
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        # stage-2 input quant (fused_mx_quant_moe_sort): amax floored 1e-10, ceil code, RNE
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        nb = [
            lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(fx.Float32)
            for q in range(1, 4)
        ]
        # 4 threads' bytes -> one word
        word = fp8_pack4(q8, *nb)
        row = first + t
        # tagged pairs: a down unit polls its slot's rows themselves (``down_unit``)
        if (i % 4 == 0) & (t < count):
            c["put_words"](c["mid"], row * d.mid_words + part * 8 + i // 4, [word])
        if (i == 0) & (t < count):
            c["put"](c["mids"], mid_code_index(d, row, part), code)


# ---------------------------------------------------------------- down
# a routed down unit's weight tiles a wave holds (a 16-row task's K steps each): TP4 four tasks
DOWN_WAVE_TILES = 20
# the shared expert's down tasks a queue unit
SHARED_DOWN_TASKS = 2
SHARED_DOWN_UNITS = DOWN_TASKS // SHARED_DOWN_TASKS


def down_wave_tasks(d) -> int:
    """A routed down unit's adjacent 16-row tasks a wave: whole 32-row scale blocks, ``DOWN_R_MAX``
    at most, their weights within DOWN_WAVE_TILES."""
    fit = DOWN_WAVE_TILES // (d.inter // 128) // 2 * 2
    return max(2, min(2 * DOWN_R_MAX, fit))


def down_unit_blocks(d) -> int:
    """A slot's routed down units: hidden blocks of ``down_wave_tasks`` tasks a wave."""
    assert DOWN_TASKS % (WAVES * down_wave_tasks(d)) == 0
    return DOWN_TASKS // (WAVES * down_wave_tasks(d))


def down_pairs(s) -> int:
    """The combine's pairs: rows 2 rp, 2 rp + 1 of every down task for every token."""
    return DOWN_TASKS * s * (ROWS // 2)


def down_cta_pairs(s) -> int:
    """A CTA's share of ``down_pairs``: a contiguous range, every CTA alike."""
    return -(-down_pairs(s) // BLOCKS)


@flyc.jit
def run_down(c):
    """The down stage by queue units: the slots' (slot, or past one token tile pick tile, of U x
    hidden block), then the shared expert's, taken by the CTAs as they reach down, so a CTA whose
    ug ended last finds the queue empty; then this CTA's share of the combine. A unit's next is
    taken after it: taken ahead, the first CTAs to arrive claim two each and the last none."""
    s, tid, rs, tab, d = c["S"], c["tid"], c["rs"], c["tab"], c["d"]
    assert down_cta_pairs(s) <= THREADS
    nu = rs.n_union(tab, s)
    tiles = rs.tile_first(tab, nu) if const_expr(rs.multi) else nu
    routed = tiles * down_unit_blocks(d)
    total = routed + SHARED_DOWN_UNITS
    # every wave past ug (its LDS reads, its read of the ug queue's word) before the take
    gpu.barrier()
    unit = take_down_unit(c)
    while unit < total:
        unit = down_step(c, unit, routed)
    per_cta = down_cta_pairs(s)
    idx = c["bid"] * per_cta + tid
    if const_expr(c.get("dy_linear", False)):
        linear_combine(c, idx, (tid < per_cta) & (idx < down_pairs(s)))
    else:
        down_combine(c, idx, (tid < per_cta) & (idx < down_pairs(s)))
    gpu.barrier()


@flyc.jit
def down_step(c, unit, routed):
    """Run down unit ``unit`` (the slots' ``routed`` first, then the shared expert's); return the next.
    The thread id afresh a unit: LLVM held the units' lane addresses through the loop (spills)."""
    tid = fresh(c["tid"])
    cu = c | {"tid": tid, "lane": tid % 64, "wave": tid // 64}
    if unit < routed:
        down_unit(cu, unit)
    if unit >= routed:
        shared_down_unit(cu, unit - routed)
    return take_down_unit(c)


@flyc.jit
def take_down_unit(c):
    """Take this CTA's next down unit from the launch's queue (DQ, a word a tag, from 0)."""
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        unit = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(unit, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def down_unit(c, unit):
    """Routed down unit ``unit``: slot (past one token tile: pick tile) ``unit // blocks`` of U, a
    wave its ``down_wave_tasks`` adjacent 16-row tasks of the unit's hidden block. The slot's MID
    rows polled into LDS, the poll's first pass issued before the scale blocks and every task's
    weights and checked after them (loads return in issue order: a poll behind the weights waits
    for them); every task's chains, then each pick's bf16(v w) to DY as tagged pairs (vmcnt counts
    stores too: a store ahead of a later weight wait holds it for the store's ack)."""
    tab, d, a, rs, s = c["tab"], c["d"], c["args"], c["rs"], c["S"]
    n_tasks, blocks = down_wave_tasks(d), down_unit_blocks(d)
    task0 = (unit % blocks * WAVES + c["wave"]) * n_tasks
    if const_expr(rs.multi):
        v = unit // blocks
        u = rs.tile_slot(tab, v)
        first = mplan.tile_pick0(rs.slot_first(tab, u), v, rs.tile_first(tab, u))
        count = fx.min(fx.Int32(TILE), rs.slot_first(tab, u + 1) - first)
    else:
        u = unit // blocks
        first = rs.slot_first(tab, u)
        count = rs.slot_first(tab, u + 1) - first
    e = rs.union_expert(tab, s, u)
    nst = d.inter // 128
    sw = down_scale_words(d)
    sl = c["wsl"] + c["wave"] * wsl_words(d)
    tasks = [task0 + j for j in range(n_tasks)]
    specs, stores = mid_row_specs(c, first, count)
    # Publish no additional flags: each valid pair still polled at its
    # own address. The middle rounds are needed only from 8 picks on.
    specs = [specs[0], specs[-1]]
    stores = [stores[0], stores[-1]]
    masks = m7_masks(c, count)
    got = c["poll_issue"](specs, masks)
    if const_expr(c["fast_wide"]):
        # Compiler scheduling boundary only, not a wait or a memory fence.
        rocdl.sched_barrier(0)
    if const_expr(c["dn_scale"] >= 2):
        svs = [
            direct_scales(
                c,
                a["w2_s"],
                (e * HIDDEN // 32 + task0 // 2 + q) * (d.down_scale_cols * 8),
                0,
                nst,
            )
            for q in range(n_tasks // 2)
        ]
    else:
        svs = [
            scale_block_loads(
                c, a["w2_s"], e * HIDDEN + (task0 + 2 * b) * 16, d.down_scale_cols
            )
            for b in range(n_tasks // 2)
        ]
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, d.inter, t, 0, nst, d.inter_real)
        for t in tasks
    ]
    mid_rows_store(c, stores, c["poll_wait"](specs, got, masks))
    if count > 7:
        m7_continue(c, first, count)
    if const_expr(c["fast_wide"]):
        # MID crosses waves. sl is a different LDS slice for every wave.
        gpu.barrier()
    if const_expr(c["dn_scale"] < 2):
        for b in range_constexpr(len(svs)):
            scale_block_store(c, svs[b], sl + b * sw)
    if const_expr(not c["fast_wide"]):
        gpu.barrier()
    if const_expr(c["fast_wide"]):
        route = down_route(c, first, count)
    mid = mid_lds_operands(c, count)
    accs = [
        down_chains(c, tasks[j], sl + j // 2 * sw, mid, avs[j], j % 2, svs[j // 2])
        for j in range(n_tasks)
    ]
    for j in range_constexpr(n_tasks):
        if const_expr(c["fast_wide"]):
            down_store_y(c, accs[j], tasks[j], first, count, route)
        else:
            down_store_y(c, accs[j], tasks[j], first, count)
    gpu.barrier()


def m7_masks(c, count):
    tid = c["tid"]
    if c["m7"] == 1:
        return None
    return (tid < count * 72, tid < count * 20 if c["m7"] == 2 else None)


@flyc.jit
def m7_continue(c, first, count):
    # Rare crowded tile; same first and count, same clamped valid source,
    # ordinal 512..end, no code or padding writes and no shared barrier.
    specs, stores = mid_row_specs(c, first, count)
    tail = specs[1:-1]
    first_pass = c["poll_issue"](tail)
    values = c["poll_wait"](tail, first_pass)
    for (at, live, real), v in zip(stores[1:-1], values):
        put_lds_live(at, fx.Vector.from_elements(v, fx.Int32), live)


def mid_row_specs(c, first, count):
    """The poll specs of the MID rows of picks first .. first + count (tagged pairs, two words a
    spec, the real width) and of their real groups' codes (a padding group's position polls the
    row's first code), with each value's LDS word, whether it is this thread's and, for a code,
    whether its group is real. A row past ``count`` polls the last."""
    d, tid = c["d"], c["tid"]
    words, real_words = d.mid_words, d.inter_real // 4
    groups, steps = d.inter // 32, d.inter // 128
    real_groups = d.inter_real // 32
    rows = tile_rows(c["S"])
    assert real_words % 2 == 0
    specs, stores = [], []
    units = rows * real_words // 2
    for i in range_constexpr(-(-units // THREADS)):
        k = tid + THREADS * i
        q = fx.min(k, units - 1)
        r, w = q // (real_words // 2), q % (real_words // 2) * 2
        specs.append((c["mid"], (first + fx.min(r, count - 1)) * words + w, 2))
        stores.append(
            (c["dml"] + (r * lds_row(words) + w), (k < units) & (r < count), None)
        )
    for i in range_constexpr(-(-rows * groups // THREADS)):
        k = tid + THREADS * i
        q = fx.min(k, rows * groups - 1)
        r, p = q // groups, q % groups
        real = p % steps * 4 + p // steps < real_groups
        row = first + fx.min(r, count - 1)
        specs.append((c["mids"], row * groups + real.select(p, 0), 1))
        stores.append(
            (
                c["dmsl"] + (r * lds_row(groups) + p),
                (k < rows * groups) & (r < count),
                real,
            )
        )
    return specs, stores


def mid_rows_store(c, stores, got):
    """``mid_row_specs``' values into LDS; the padding past the real width zero (a zero weight
    does not mask a NaN byte), a padding group's code the unit scale."""
    d, tid = c["d"], c["tid"]
    for (at, live, real), v in zip(stores, got):
        if const_expr(real is None):
            put_lds_live(at, fx.Vector.from_elements(v, fx.Int32), live)
        else:
            put_lds_live(at, real.select(v[0], fx.Int32(UNIT_SCALE)), live)
    words, real_words = d.mid_words, d.inter_real // 4
    pad, rows = words - real_words, tile_rows(c["S"])
    for i in range_constexpr(-(-rows * pad // THREADS)):
        q = fx.min(tid + THREADS * i, rows * pad - 1)
        at = c["dml"] + (q // pad * lds_row(words) + real_words + q % pad)
        put_lds_live(at, fx.Int32(0), tid + THREADS * i < rows * pad)


def mid_lds_operands(c, count):
    """The MFMA B operands of the unit's picks in LDS (column lane % 16 the pick; past ``count``
    the last): each K step's two 16-byte halves and its group's code."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    vec4 = fx.Vector.make_type(4, fx.Int32)
    # a constant offset after an opaque lane word folds into the immediate (no extra VGPR)
    words = fresh(row * lds_row(d.mid_words) + j * 4)
    bvs = [
        fp8_operand(
            [
                fx.ptr_load(c["dml"] + (words + (st * 32 + 16 * h)), result_type=vec4)
                for h in range(2)
            ]
        )
        for st in range(steps)
    ]
    codes = fresh(row * lds_row(d.inter // 32) + j * steps)
    sbs = [fx.Int32(fx.ptr_load(c["dmsl"] + (codes + st))) for st in range(steps)]
    return bvs, sbs


def mid_code_index(d, row, group):
    """Return the MIDS word of pick row ``row``'s MXFP8 group ``group``."""
    steps = d.inter // 128
    return row * (d.inter // 32) + group % 4 * steps + group // 4


def down_chains(c, task, sl, mid, av, half, scales):
    """Down task ``task`` on a unit's picks: the K steps on DOWN_CHAINS accumulators in turn,
    summed in order."""
    lane, d = c["lane"], c["d"]
    if const_expr(c["dn_scale"] >= 2):
        sas = [scales[i // 2] for i in range(len(av))]
    elif const_expr(c["dn_scale"] == 1):
        sas = [
            fx.Int32(fx.ptr_load(sl + ((i // 2) * 64 + lane))) for i in range(len(av))
        ]
    else:
        sas = lds_scales(
            sl, task % 2 * 16 + lane % 16, lane, 0, len(av), d.down_scale_cols
        )
    bvs, sbs = mid
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        at = (i % 2) * 2 + half if c["dn_scale"] else 0
        sa = sas[i]
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sa, sbs[i], FP4, FP8, sa_byte=at)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    return acc


def down_route(c, first, count):
    lane, tab, s, rs = c["lane"], c["tab"], c["S"], c["rs"]
    jj = lane % 16
    pick = rs.pick_at(tab, first + fx.min(jj, count - 1))
    w = rs.route_w(tab, s, pick // rs.topk, pick % rs.topk)
    return pick, w


@flyc.jit
def down_store_y(c, acc, task, first, count, route=None):
    """Each of picks first .. first + count's contribution bf16(v w) to rows 16 task .. into DY
    as tagged pairs (``down_combine`` polls them)."""
    lane = c["lane"]
    jj = lane % 16
    if const_expr(route is None):
        pick, w = down_route(c, first, count)
    else:
        pick, w = route
    # rows r .. r + 3 (r = 4 (lane // 16)): two words, one 16-byte put
    words = [bf16_pair(acc[q] * w, acc[q + 1] * w).bitcast(fx.Int32) for q in (0, 2)]
    if jj < count:
        at = pick * (HIDDEN // 2) + (task * ROWS + 4 * (lane // 16)) // 2
        c["put_words"](c["dy"], at, words)


@flyc.jit
def shared_down_unit(c, k):
    """Shared down tasks SHARED_DOWN_TASKS k .. for every token (its MXFP8 intermediate, a token
    tile at a time) -> bf16 -> SDO [task][token][16 rows] as tagged pairs. Every task's weights in
    flight first; a task's SDO word held and stored at the unit's end (a later task's weight
    wait would else wait for the store's ack)."""
    s, tid, red, d, a = c["S"], c["tid"], c["red"], c["d"], c["args"]
    tasks = [k * SHARED_DOWN_TASKS + j for j in range(SHARED_DOWN_TASKS)]
    shops = [
        gemv_fp8_loads(
            c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=not c["shared_packed"]
        )
        for task in tasks
    ]
    rp, tl = tid % (ROWS // 2), tid // (ROWS // 2)
    held = []
    live = c.get("smid_live", False)
    single = live and s == 24
    if const_expr(single):
        # The full shared intermediate fits in UG's input tile. Separate its
        # scales past the ragged last K load, including the LDS tail.
        assert d.sh_inter == 576
        words = s * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
        assert words + s * lds_row(d.sh_inter // 32) <= tile_rows(s) * lds_row(X8_WORDS)
        wide = c | {"shared_xsl": c["shared_xl"] + words}
        load_smid_tile(wide, 0, s, d.sh_inter // 32)
    for t0, nn in token_tiles(s):
        if const_expr(single):
            xl = wide["shared_xl"] + t0 * lds_row(d.sh_inter // 4)
            xsl = wide["shared_xsl"] + t0 * lds_row(d.sh_inter // 32)
        else:
            load_smid_tile(c, t0, nn, d.sh_inter // 32)
            xl, xsl = c["shared_xl"], c["shared_xsl"]
        for j in range_constexpr(len(tasks)):
            gemv_fp8_mfmas(c, d.sh_inter, xl, xsl, red, shops[j], rows=nn)
            gpu.barrier()
            if const_expr(live):
                word = fx.Int32(0)
                if tid < ROWS * nn // 2:
                    vs = [bf16_round(row_sum(red, 2 * rp + h, tl)) for h in range(2)]
                    word = bf16_pair(vs[0], vs[1]).bitcast(fx.Int32)
            else:
                tc = fx.min(tl, nn - 1)
                vs = [bf16_round(row_sum(red, 2 * rp + h, tc)) for h in range(2)]
                word = bf16_pair(vs[0], vs[1]).bitcast(fx.Int32)
            held.append((j, t0, nn, word))
            gpu.barrier()
    for j, t0, nn, word in held:
        if tid < ROWS * nn // 2:
            at = (tasks[j] * s + plus(t0, tl)) * (ROWS // 2) + rp
            c["put_words"](c["sdo"], at, [word])


@flyc.jit
def down_combine(c, idx, live):
    """Combine pair ``idx`` of ``down_pairs`` (task-major, then token, then rp; ``live``: the
    pair is this thread's): rows 2 rp, 2 rp + 1 of the task for one token, its top-k picks'
    contributions polled from DY and summed in top-k order, then the shared expert's (SDO),
    pushed to every rank (token parallel: the row's owner alone)."""
    s, d = c["S"], c["d"]
    topk = c["rs"].topk
    per_task = s * (ROWS // 2)
    if live:
        task = idx // per_task
        rem = idx % per_task
        t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
        col = task * ROWS + 2 * rp
        got = c["dy_poll"](
            [
                (c["dy"], (t * topk + k) * (HIDDEN // 2) + col // 2, 1)
                for k in range(topk)
            ]
            + [(c["sdo"], (task * s + t) * (ROWS // 2) + rp, 1)]
        )
        # aiter's stage 2 rounds to bf16 at every add; here in top-k order
        r0, r1 = fx.Float32(0.0), fx.Float32(0.0)
        for k in range_constexpr(topk):
            r0 = bf16_round(r0 + bf_lo(got[k][0]))
            r1 = bf16_round(r1 + bf_hi(got[k][0]))
        v0 = bf16_round(r0 + bf_lo(got[topk][0]))
        v1 = bf16_round(r1 + bf_hi(got[topk][0]))
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(own is None):
                c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])
            else:
                # token parallel: to the row's owner alone, at its row there
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])


@flyc.jit
def linear_combine(c, idx, live):
    """Combine pair ``idx`` of ``down_pairs`` (task-major, then token, then rp; ``live``: the
    pair is this thread's): rows 2 rp, 2 rp + 1 of the task for one token, its top-k picks'
    contributions polled from DY and summed in top-k order, then the shared expert's (SDO),
    pushed to every rank (token parallel: the row's owner alone)."""
    s, d = c["S"], c["d"]
    topk = c["rs"].topk
    per_task = s * (ROWS // 2)
    if live:
        t = idx // (HIDDEN // 2)
        pair_col = idx % (HIDDEN // 2)
        task, rp = pair_col // (ROWS // 2), pair_col % (ROWS // 2)
        col = 2 * pair_col
        got = c["dy_poll"](
            [
                (c["dy"], (t * topk + k) * (HIDDEN // 2) + col // 2, 1)
                for k in range(topk)
            ]
            + [(c["sdo"], (task * s + t) * (ROWS // 2) + rp, 1)]
        )
        # aiter's stage 2 rounds to bf16 at every add; here in top-k order
        r0, r1 = fx.Float32(0.0), fx.Float32(0.0)
        for k in range_constexpr(topk):
            r0 = bf16_round(r0 + bf_lo(got[k][0]))
            r1 = bf16_round(r1 + bf_hi(got[k][0]))
        v0 = bf16_round(r0 + bf_lo(got[topk][0]))
        v1 = bf16_round(r1 + bf_hi(got[topk][0]))
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(own is None):
                c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])
            else:
                # token parallel: to the row's owner alone, at its row there
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])


# ---------------------------------------------------------------- loaders


@flyc.jit
def load_smid_tile(c, t0, n, groups):
    """Load the shared expert's MXFP8 intermediate of tokens t0 .. t0 + n into LDS."""
    tid, words = c["tid"], c["d"].sh_inter // 4
    poll_copy(
        c,
        tid,
        THREADS,
        [
            (c["smq"], lambda u: plus(t0 * words, u), n * words, c["shared_xl"], words),
            (
                c["smc"],
                lambda u: plus(t0 * groups, u),
                n * groups,
                c["shared_xsl"],
                groups,
            ),
        ],
    )
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum columns ``RED_COLS`` task .. of the TP partials in rank order, fp32 -> bf16 -> ``out``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@flyc.jit
def reduce_pair(c, task, idx):
    """Thread ``idx``'s column pair of token ``idx // (RED_COLS // 2)``."""
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    packed = c["pair_out"]
    if idx < s * RED_COLS // 2:
        t = idx // (RED_COLS // 2)
        col = task * RED_COLS + 2 * (idx % (RED_COLS // 2))
        own = preg(c["sym"], c["ffn_off"], "ffn")
        acc0, acc1 = sum_partials(
            c["poll"], own, lambda src: region_pair(src, t, s, col), tp
        )
        if const_expr(packed):
            pair = bf16_pair(acc0, acc1).bitcast(fx.Int32)
            bo.buffer_store(pair, rsrc(a["out"]), (t * HIDDEN + col) // 2)
        else:
            bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
            bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


def moe_smem(s, rs, resident=False):
    """The MoE stages' LDS."""

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        pair: fx.Array[fx.Float32, ROWS * s, 16]
        # one stage's buffers at a time (``stage_lds``)
        stage: fx.Array[
            fx.Int32,
            max(
                sum(stage_lds(s, rs)["words"].values()),
                24 * (1284 + 44) if resident else 0,
            ),
            16,
        ]

    return Smem


def stage_lds(s, rs):
    """Word offsets into ``Smem.stage`` of the buffers that only one stage reads."""
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    # a down unit's MID rows and codes (``mid_row_specs``)
    dml = rows * lds_row(d.mid_words)
    dmsl = rows * lds_row(d.inter // 32)
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "shared_xl": wsl,
        "shared_xsl": wsl + shared_xl,
        "dml": wsl,
        "dmsl": wsl + dml,
        # the router's normalized x tile, then its tokens' rstd (``router_x_normed``)
        "rxl": 0,
    }
    words = {
        "router": rows * lds_row(ROUTER_K // 2) + rows,
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": wsl + max(dml + dmsl, shared_xl + shared_xsl),
    }
    return {"offsets": offsets, "words": {"all": max(words.values())}}


def moe_context(s, rs, lds, mb, bases, layout, scratch, args, rank, sym):
    """Return the MoE stages' context: LDS, mailbox, scratch regions and arguments."""
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "dy_poll": mb.poll,
        "pair_out": False,
        "poll_issue": mb.poll_issue,
        "poll_wait": mb.poll_wait,
        "tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "ffn_off": peer_offsets(s, rs.tp)["ffn"],
        # token parallel: the down sums to each row's owner, ``own`` rows a rank
        "own": None,
        "rs": rs,
        "d": rs.dims,
        "args": args,
    }
    for name, off in stage_lds(s, rs)["offsets"].items():
        c[name] = lds.stage.ptr + off
    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


@flyc.jit
def run_moe(c, key, bid, before_ug=None):
    """The MoE stages, in order (``before_ug``: work for this CTA once its shared
    expert's unit is done, off the routing's path)."""
    s, tid = key.tokens, c["tid"]
    router_tasks = c["rs"].router_tasks
    route0, shared0 = c["rs"].route0, c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    ug_tasks = c["rs"].max_u * c["rs"].ug_parts
    if const_expr(not c["rs"].xq_in_norm):
        for t in range(first_task(bid, XQ0), s, BLOCKS):
            await_x(c, [t])
            stage_xq(c, t)
            publish(c["put"], c["x8rdy"], t, 1, tid == 0)
    stamp(c, 19)
    multi = len(token_tiles(s)) > 1
    own = c.get("own_routes")
    if const_expr(own is not None):
        # token parallel: the router and route on this rank's rows alone, ready with its own
        # norm (not the gather), past the xq tasks; each route pushed to every rank (ROCm/ATOM
        # 55f811b4c ``own_routes``)
        t0, n = own["t0"], own["n"]
        rs = c["rs"]
        rso = route_shape(MoeBuild(n, rs.tp, rs.experts, rs.topk, rs.ug_groups, False))
        args = c["args"]
        cr = {
            **c,
            "S": n,
            "rs": rso,
            "args": {**args, "x": args["x"] + fx.Int64(t0) * fx.Int64(HIDDEN * 2)},
            "own_routes": {"t0": t0, "rows": s},
        }
        r0 = max(ROUTER0, s)
        for task in range(first_task(bid, r0), rso.router_tasks, BLOCKS):
            # the task's weights in flight through x's wait
            wvs = router_weights(cr, task)
            if const_expr(c["fast_wide"]):
                if tid < n:
                    c["poll"]([(c["xrdy"], plus(t0, fx.min(tid, n - 1)), 1)])
                gpu.barrier()
            else:
                await_x(c, [plus(t0, j) for j in range(n)])
            stage_router(cr, task, wvs)
        stamp(c, 20)
        for t in range(first_task(bid, r0 + rso.router_tasks), n, BLOCKS):
            stage_route(cr, t)
    else:
        for task in range(first_task(bid, c["rs"].router0), router_tasks, BLOCKS):
            if const_expr(c["rs"].router_reads_seam):
                stage_router(c, task)
            else:
                # wide, the gate rows go out before x's wait (narrower it is slower: ROCm/ATOM)
                wvs = (
                    router_weights(c, task)
                    if const_expr(s >= ROUTER_EARLY_FROM)
                    else None
                )
                await_x(c, list(range(s)))
                stage_router(c, task, wvs)
        stamp(c, 20)
        for t in range(first_task(bid, route0), s, BLOCKS):
            stage_route(c, t)
    stamp(c, 21)
    c["xl"], c["xsl"] = c["x8l"], c["x8sl"]
    # one shared unit a CTA at most: straight-line code, so LLVM does not hoist its loads
    assert c["rs"].shared_units <= BLOCKS
    unit = first_task(bid, shared0)
    if unit < c["rs"].shared_units:
        # the gate weights in flight before x's wait
        a = c["args"]
        gops = gemv_fp8_loads(
            c,
            a["sgu"],
            a["sgu_s"],
            HIDDEN,
            unit % shared_tasks,
            row_major=not c["shared_packed"],
        )
        if const_expr(not multi):
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
            stage_shared(c, unit, gops, 0, s)
        else:
            tile_start = unit // shared_tasks * TILE
            tile_n = fx.min(fx.Int32(TILE), s - tile_start)
            load_x8_rows(
                c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: tile_start + j, tile_n
            )
            stage_shared(c, unit % shared_tasks, gops, tile_start, tile_n)
    stamp(c, 22)
    if const_expr(before_ug is not None):
        before_ug()
    c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
    if const_expr(multi):
        if const_expr(c.get("resident", 0) >= 2):
            c["xl"], c["xsl"] = c["wsl"], c["wsl"] + 24 * 1284
        if const_expr(c.get("resident", 0) == 3):
            resident_x8r(c)
        if const_expr(c.get("resident", 0) == 1):
            all_x8r(c)
        load_route(c, c["tab"])
        if const_expr(c.get("resident", 0) == 2):
            resident_x8r(c)
        n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
        ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
        task = first_task(bid, c["rs"].ug0)
        while task < ug_total:
            task = stage_ug_tile(c, task, ug_total)
    else:
        # one token tile: every task placed; shared-unit CTAs reach ug late, so take none (``ug0``)
        loaded = fx.Int32(0)
        free = BLOCKS - c["rs"].shared_units
        at = first_task(bid, c["rs"].ug0)
        for task in range(at, (at < free).select(fx.Int32(ug_tasks), at), free):
            if loaded == 0:
                # X8R first: it is ready long before the routing
                load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s)
                load_route(c, c["tab"])
            loaded = fx.Int32(1)
            stage_ug(c, task)
        if loaded == 0:
            # no ug task here: the down stage still reads the route table
            load_route(c, c["tab"])
    stamp(c, 24)
    run_down(c)
    stamp(c, 25)
    # token parallel: this rank's rows' sums alone, ``out`` from its first row
    cr = c if const_expr(c["own"] is None) else c["own_view"]
    for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
        stage_reduce(cr, task)
    stamp(c, 26)


def await_x(c, tokens):
    """Wait for the FFN seam's normed rows of ``tokens``."""
    c["poll"]([(c["xrdy"], t, 1) for t in tokens])


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in ``ARGS`` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
