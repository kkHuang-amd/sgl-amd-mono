# SPDX-License-Identifier: Apache-2.0
"""A KV source's ratio-1 compressor inside the layer kernel.

ATOM's projection and flags; the record, RoPE, FP4 fake quantization and index
key are those of the ratio-2 finish (sgl_c2_finish), at the row's own position
and its own raw location. No pair pooling and no ring at ratio 1.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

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

from .sgl_c2_finish import (
    DATA,
    DIM,
    FT,
    IDX,
    LAT,
    NOPE,
    NOPE_T,
    REC_WORDS,
    ROPE_D,
    _fake_kv,
    await_all,
    bf16_round,
    butterfly,
    ceil_exp,
    clamp_fp8,
    div_rn,
    fp8_pack4,
    fp8_roundtrip,
    gstore,
    hw_rsq,
    ld_f32,
    ld_i32,
    mx_mul,
    plus,
    record_scales,
    stage_index_key,
    wk_weights,
    xshfl,
)


def finish_loads(c, a, t):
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
def stage_finish(c, a, t, wks, wait, pairs):
    tid, lane, wave, red, lds = c["tid"], c["lane"], c["wave"], c["red"], c["xl"]
    L = finish_loads(c, a, t)
    enter_stage("cp.pool")
    wait(c, [(0, DIM // 16)])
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
        out_loc = loc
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


@traced
def finish_c1(c, t, wait, pairs):
    p, a = c["key"], c["args"]
    assert p.rows == 6 and p.ratio == 1 and p.cols == DIM and p.lds_words >= 2048
    if t < 6:
        d = dict(c)
        d["xl"] = c["lds"]
        d["red"] = c["ldsf"] + 640
        d["ldbf"] = lambda ptr, i: read_float(ptr, i, T.bf16)
        d["bid"] = t
        d["S"] = 6
        d["tok_par"] = False
        args = dict(
            pos=a["slots"],
            comp_wk=a["wk"],
            comp_kn=a["k_norm_w"],
            comp_loc=a["wplan"],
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
        weights = wk_weights(d, args, 0, 6)
        stage_finish(
            d, args, t, weights, await_all if const_expr(p.cporder & 1) else wait, pairs
        )
        enter_stage("cp.key")
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        atom_publish(c["mb"].put, c["crdy"], t, 1, c["tid"] == 0)
