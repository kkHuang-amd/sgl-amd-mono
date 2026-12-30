# SPDX-License-Identifier: Apache-2.0
"""A KV source's ratio-2 compressor in K1: SGLang's ``_low_ratio_compress_fused`` on a
decode or static-verify step, which otherwise runs after K1 (``spec._select``).

- ``gemm``: ``project_fused``, K1's normed input against ``wkv_gate`` [1024, 5120] bf16
  (kv, then score) in f32: 64 column tiles x 3 K splits, a task a CTA in q's wait
  (``layer.seam_gate``), each its partials to CPART and a flag to CPRDY.
- ``finish``: a row a CTA past the qkv CTAs, once every partial landed:
  ``flash_c2_decode_kernel`` (the pair's other half from the ring, or from the block's
  previous row; the two-way softmax pool, RMSNorm, RoPE of dims 448.. at pos - 1, the
  FP4 fake quant, the V4 record at ``raw_out_loc >> 1``; an even position parks its
  pair in the ring instead) and, where the layer owns its index keys, ``wk``,
  ``k_norm``, RoPE and the FP4 index key of ``flash_index_k_split_kernel`` at
  ``c2_out_loc`` (> 0 only on a completing row).

Close to SGLang's, not bit for bit: the projection and ``wk`` sum in other orders than
hipBLASLt's GEMMs."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.epoch import gstore
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf16_round,
    butterfly,
    fp8_pack4,
    fp8_roundtrip,
    hw_rsq,
    rsrc,
    xshfl,
)
from sgl_amd_mono.common.plan import first_task
from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.device import (
    THREADS,
    WAVES,
    ceil_exp,
    div_rn,
    fma,
    ld_i32,
    mx_mul,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.front import record_scales
from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.index_query import (
    FP4_AMAX_FLOOR,
    INV6,
    _e2m1_code,
    _pow2_bits,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.plan import DATA, NOPE
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.gemv import ld_f32, plus

DIM = 512  # the compressed latent
COLS = 2 * DIM  # the projection: kv, then score
TILES = COLS // 16
KSPLITS = 3
GEMM_TASKS = TILES * KSPLITS  # 192
ROPE_D = DIM - NOPE  # 64
IDX = 128  # an index key
FT = DIM // 2  # the finish threads, two dims each (flash_c2_decode_kernel's CTA)
NOPE_T = NOPE // 2
PLANE_PAGE = 64  # index plane rows a page
# token parallel: the peer regions' words a row (``token_par.peer_layout``)
RING_WORDS, REC_WORDS, KEY_WORDS = COLS, DATA // 4 + 2, 34
LAT = 0  # LDS words of the finish: the latent, then the index key
KEY = DIM


from flydsl.expr import rocdl

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    ld_f32 as read_float,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    traced,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import (
    publish as atom_publish,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.trace import enter_stage


def _pair(c, row, col):
    """CPART's two columns col, col + 1 of step row ``row``, its K splits summed in order."""
    out = None
    for ks in range_constexpr(KSPLITS):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(c["cpart"]),
                (ks * c["S"] + row) * COLS + col,
                vec_width=2,
                dtype=T.f32,
                cache_modifier=CM_DEV,
            )
        )
        out = [v[0], v[1]] if out is None else [out[0] + v[0], out[1] + v[1]]
    return out


def _ring_pair(a, rrow, col):
    v = fx.Vector(
        bo.buffer_load(
            rsrc(a["comp_ring"]), rrow * COLS + col, vec_width=2, dtype=T.f32
        )
    )
    return [v[0], v[1]]


def _fake_kv(v, scale, inv):
    """fake_quant_compressed_kv: RNE onto the e2m1 grid at an E4M3 scale."""
    s = div_rn(v, scale, inv)
    mag = fx.min(abs(s), fx.Float32(6.0))
    step = (mag < 2.0).select(
        fx.Float32(0.5), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0))
    )
    istep = (mag < 2.0).select(
        fx.Float32(2.0), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5))
    )
    q = fx.Float32(fmath.roundeven(mag * istep)) * step
    return (s < 0.0).select(-q, q) * scale


def _fake_fp4(v, scale, inv):
    """fp4::fake_quant_x2 at a power-of-two scale."""
    s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
    mag = abs(s)
    step = (mag < 2.0).select(
        fx.Float32(0.5), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0))
    )
    istep = (mag < 2.0).select(
        fx.Float32(2.0), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5))
    )
    q = fx.Float32(fmath.roundeven(mag * istep)) * step
    return (s < 0.0).select(-q, q) * scale


@traced
def await_all(c, ranges):
    """``compress.await_groups`` for a row that reads every column: the flags of every
    projection CTA in one batch (16-byte loads, wave 0), then the CTA past."""
    ((first, groups),) = ranges
    flags = groups * c["key"].quarters
    per = flags // 128
    assert first == 0 and flags == 128 * per and per in (1, 2)
    lane = c["lane"]
    if c["wave"] == 0:
        c["mb"].poll([(c["cpf"], 2 * (per * lane + k), 2) for k in range(per)])
    gpu.barrier()


@flyc.jit
def stage_index_key(c, a, L, wks):
    """``wk`` (this thread's operands ``wks``) on the latent in LDS, then
    flash_index_k_split_kernel's row: k_norm, RoPE of dims 64.. at pos & ~1, the FP4
    key and its exponents into the split plane (``L``: ``finish_loads``)."""
    iloc = L["iloc"]
    tid, lane, wave, lds = c["tid"], c["lane"], c["wave"], c["xl"]
    o, p = tid // 4, tid % 4
    acc = fx.Float32(0.0)
    v4 = fx.Vector.make_type(4, fx.Int32)
    for i in range_constexpr(DIM // 4 // 8):
        k = p * (DIM // 4) + i * 8
        wv = wks[i]
        xs = [fx.ptr_load(lds + (LAT + k + 4 * h), result_type=v4) for h in range(2)]
        for e in range_constexpr(4):
            w = wv[e]
            lo = (w << 16).bitcast(fx.Float32)
            hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
            x0 = xs[e // 2][2 * (e % 2)].bitcast(fx.Float32)
            x1 = xs[e // 2][2 * (e % 2) + 1].bitcast(fx.Float32)
            acc = fma(x1, hi, fma(x0, lo, acc))
    acc = butterfly(acc, (1, 2))
    if p == 0:
        fx.ptr_store(bf16_round(acc).bitcast(fx.Int32), lds + (KEY + o))
    gpu.barrier()
    if wave == 0:
        lane32 = lane % 32
        ld = lambda i: fx.ptr_load(lds + (KEY + i)).bitcast(fx.Float32)  # noqa: E731
        h0, h1 = ld(2 * lane32), ld(2 * lane32 + 1)
        q0, q1 = ld(IDX // 2 + 2 * lane32), ld(IDX // 2 + 2 * lane32 + 1)
        ssq = butterfly(h0 * h0 + h1 * h1 + q0 * q0 + q1 * q1, (1, 2, 4, 8, 16))
        inv = hw_rsq(ssq * fx.Float32(1.0 / IDX) + a["comp_keps"])
        wn = L["kn"]
        head = [bf16_round(wn[0] * (h0 * inv)), bf16_round(wn[1] * (h1 * inv))]
        tail = [bf16_round(wn[2] * (q0 * inv)), bf16_round(wn[3] * (q1 * inv))]
        fre, fim = L["ifre"], L["ifim"]
        data = head + [
            bf16_round(fma(tail[0], fre, -(tail[1] * fim))),
            bf16_round(fma(tail[0], fim, tail[1] * fre)),
        ]
        for h in range_constexpr(2):
            amax = butterfly(
                fx.max(abs(data[2 * h]), abs(data[2 * h + 1])), (1, 2, 4, 8), fx.max
            )
            e = ceil_exp(fx.max(amax, fx.Float32(FP4_AMAX_FLOOR)) * fx.Float32(INV6))
            scale, sinv = _pow2_bits(e), _pow2_bits(254 - e)
            data[2 * h] = _fake_fp4(data[2 * h], scale, sinv)
            data[2 * h + 1] = _fake_fp4(data[2 * h + 1], scale, sinv)
        bytes_, exps = [], []
        for h in range_constexpr(2):
            amax = butterfly(
                fx.max(abs(data[2 * h]), abs(data[2 * h + 1])), (1, 2, 4, 8), fx.max
            )
            sf = fx.max(
                div_rn(amax, fx.Float32(6.0), fx.Float32(INV6)), fx.Float32(1.0e-4)
            )
            se = fx.min(fx.max(ceil_exp(sf), fx.Int32(1)), fx.Int32(254))
            sinv = _pow2_bits(254 - se)
            bytes_.append(
                _e2m1_code(data[2 * h] * sinv)
                | (_e2m1_code(data[2 * h + 1] * sinv) << 4)
            )
            exps.append(se)
        if (lane < 32) & (iloc > 0):
            at = L["tg"] * KEY_WORDS
            page, slot = iloc // PLANE_PAGE, iloc % PLANE_PAGE
            pay = page * (4 * PLANE_PAGE * 16) + slot * 16
            for h in range_constexpr(2):
                bo.buffer_store(
                    fx.Int8(bytes_[h]),
                    rsrc(a["comp_ipay"]),
                    pay + (2 * h + lane32 // 16) * (PLANE_PAGE * 16) + lane32 % 16,
                    cache_modifier=CM_DEV,
                )
            if lane32 % 16 == 0:
                at = page * (4 * PLANE_PAGE) + (slot % 16) * 4 + slot // 16
                first = lane32 // 16
                for h in range_constexpr(2):
                    bo.buffer_store(
                        fx.Int8(exps[h]),
                        rsrc(a["comp_iscale"]),
                        at + (2 * h + first) * PLANE_PAGE,
                        cache_modifier=CM_DEV,
                    )


@traced
def index_key_rest(c, a, L):
    """``stage_index_key`` behind its product: k_norm, RoPE and the FP4 key, on the calling wave."""
    iloc = L["iloc"]
    lane, lds = c["lane"], c["xl"]
    lane32 = lane % 32
    ld = lambda i: fx.ptr_load(lds + (KEY + i)).bitcast(fx.Float32)  # noqa: E731
    h0, h1 = ld(2 * lane32), ld(2 * lane32 + 1)
    q0, q1 = ld(IDX // 2 + 2 * lane32), ld(IDX // 2 + 2 * lane32 + 1)
    ssq = butterfly(h0 * h0 + h1 * h1 + q0 * q0 + q1 * q1, (1, 2, 4, 8, 16))
    inv = hw_rsq(ssq * fx.Float32(1.0 / IDX) + a["comp_keps"])
    wn = L["kn"]
    head = [bf16_round(wn[0] * (h0 * inv)), bf16_round(wn[1] * (h1 * inv))]
    tail = [bf16_round(wn[2] * (q0 * inv)), bf16_round(wn[3] * (q1 * inv))]
    fre, fim = L["ifre"], L["ifim"]
    data = head + [
        bf16_round(fma(tail[0], fre, -(tail[1] * fim))),
        bf16_round(fma(tail[0], fim, tail[1] * fre)),
    ]
    for h in range_constexpr(2):
        amax = butterfly(
            fx.max(abs(data[2 * h]), abs(data[2 * h + 1])), (1, 2, 4, 8), fx.max
        )
        e = ceil_exp(fx.max(amax, fx.Float32(FP4_AMAX_FLOOR)) * fx.Float32(INV6))
        scale, sinv = _pow2_bits(e), _pow2_bits(254 - e)
        data[2 * h] = _fake_fp4(data[2 * h], scale, sinv)
        data[2 * h + 1] = _fake_fp4(data[2 * h + 1], scale, sinv)
    bytes_, exps = [], []
    for h in range_constexpr(2):
        amax = butterfly(
            fx.max(abs(data[2 * h]), abs(data[2 * h + 1])), (1, 2, 4, 8), fx.max
        )
        sf = fx.max(div_rn(amax, fx.Float32(6.0), fx.Float32(INV6)), fx.Float32(1.0e-4))
        se = fx.min(fx.max(ceil_exp(sf), fx.Int32(1)), fx.Int32(254))
        sinv = _pow2_bits(254 - se)
        bytes_.append(
            _e2m1_code(data[2 * h] * sinv) | (_e2m1_code(data[2 * h + 1] * sinv) << 4)
        )
        exps.append(se)
    if (lane < 32) & (iloc > 0):
        at = L["tg"] * KEY_WORDS
        page, slot = iloc // PLANE_PAGE, iloc % PLANE_PAGE
        pay = page * (4 * PLANE_PAGE * 16) + slot * 16
        for h in range_constexpr(2):
            bo.buffer_store(
                fx.Int8(bytes_[h]),
                rsrc(a["comp_ipay"]),
                pay + (2 * h + lane32 // 16) * (PLANE_PAGE * 16) + lane32 % 16,
                cache_modifier=CM_DEV,
            )
        if lane32 % 16 == 0:
            at = page * (4 * PLANE_PAGE) + (slot % 16) * 4 + slot // 16
            first = lane32 // 16
            for h in range_constexpr(2):
                bo.buffer_store(
                    fx.Int8(exps[h]),
                    rsrc(a["comp_iscale"]),
                    at + (2 * h + first) * PLANE_PAGE,
                    cache_modifier=CM_DEV,
                )


def finish_loads(c, a, t, t0, per_req, owns_k):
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
def stage_finish(c, a, t, t0, per_req, wks):
    """Row t (step row t0 + t) once every GEMM task published: flash_c2_decode_kernel's
    row (``flash_c2_decode_kernel<Verify>`` for per_req > 1), then its index key where
    ``wks`` (``wk_weights``) is given."""
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    L = finish_loads(c, a, t, t0, per_req, wks is not None)
    enter_stage("cp.pool")
    if tid < GEMM_TASKS:
        c["mb"].poll([(c["cprdy"], fx.min(tid, GEMM_TASKS - 1), 1)])
    gpu.barrier()
    tg, tx, d0, pos, req, loc = (L[k] for k in ("tg", "tx", "d0", "pos", "req", "loc"))
    mine = tid < FT
    ring = a["comp_ring_size"]
    wo = L["wo"]
    kn, sn = _pair(c, tg, d0), _pair(c, tg, DIM + d0)
    ko, so = L["ko"], L["so"]
    if const_expr(per_req > 1):
        # a verify block: every row but the first pairs with the row before it
        inb = (fx.Int32(tg) % per_req) != 0
        prev = fx.max(fx.Int32(tg) - 1, 0)
        kp, sp = _pair(c, prev, d0), _pair(c, prev, DIM + d0)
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
        out = [bf16_round((stg[i] * nf) * L["nw"][i]) for i in range(2)]
        if mine:
            for i in range_constexpr(2):
                fx.ptr_store(out[i].bitcast(fx.Int32), lds + (LAT + d0 + i))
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
        current = c["kvrow"] + fx.Int64(6 + tg) * 1024
        if mine & (tx % 32 == 0) & (tx < NOPE_T):
            fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tx // 32)
        gpu.barrier()
        if mine:
            at = tg * REC_WORDS
            if tx < NOPE_T:
                if tx % 2 == 0:
                    gstore(rec + fx.Int64(2 * tx), word, words=1)
                    gstore(current + fx.Int64(2 * tx), word, words=1)
            else:
                gstore(rec + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
                gstore(current + fx.Int64(NOPE + 4 * (tx - NOPE_T)), rope_word, words=1)
            if tx == 0:
                sc = base + fx.Int64(blk * DATA + off * 8)
                words = record_scales(red)
                gstore(sc, fx.Vector.from_elements(words, fx.Int32), words=2)
                gstore(current + 576, fx.Vector.from_elements(words, fx.Int32), words=2)
        if const_expr(wks is not None):
            gpu.barrier()
            stage_index_key(c, a, L, wks)
    gpu.barrier()


def wk_weights(c, a, base, n):
    """``wk``'s operands of this thread (output tid // 4, K quarter tid % 4) on the
    finish CTAs (n from ``base``; none elsewhere), loaded ahead of the finish."""
    o, p = c["tid"] // 4, c["tid"] % 4
    nb = (first_task(c["bid"], base) < n).select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["comp_wk"], nb),
                (o * DIM + p * (DIM // 4) + i * 8) // 2,
                vec_width=4,
                dtype=T.i32,
            )
        )
        for i in range(DIM // 4 // 8)
    ]


@traced
def finish_c2(c):
    p, a, t = c["key"], c["args"], c["t"]
    assert p.rows == 6 and p.cols == 1024 and p.lds_words >= 2048
    assert THREADS == 512 and WAVES == 8 and GEMM_TASKS == 192
    if t < 6:
        # Reuse the same physical LDS after cp.project; LAT and KEY consume
        # [0,640), so the scalar reduction plane starts at word 640.
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["cpart"] = a["parts"]
        d["cprdy"] = c["cpf"]
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        d["S"] = 6
        d["bid"] = t
        d["tok_par"] = False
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
            weights = wk_weights(d, args, 0, 6)
        stage_finish(d, args, t, 0, 6, weights)
        enter_stage("cp.key")
        # Publish on *all* six rows, even the parked and padded ones. The
        # scorer and attention consume precisely these six release flags.
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        atom_publish(c["mb"].put, c["crdy"], t, 1, c["tid"] == 0)
