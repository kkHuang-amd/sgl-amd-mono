# SPDX-License-Identifier: Apache-2.0
"""REINDEX only. No NEW PAGE READS. One wave per 64-column score step."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import bf_hi, bf_lo, global_load, ld_i32, rsrc
from sgl_amd_mono.common.plan import THREADS, WAVES, kernel_sources

from .score_fp4 import _keys, _step

SOURCES = kernel_sources(__name__)
STREAM = fx.Stream(None)


@flyc.jit
def direct(c, token, step):
    a = c["args"]
    lane = c["lane"]
    l, g = lane % 16, lane // 16
    bound = ld_i32(a["ibound"], token)
    if (bound > 512) & (step * 64 < bound):
        # Page and key offsets for valid lanes exactly match ishift==0.
        # Inactive lanes of a partial final wave duplicate its final live page;
        # their stores are masked by the original rsrc size.
        page_idx = fx.min(step * 8 + l // 2, (bound - 1) // 8)
        page = ld_i32(a["itab"], token * 2048 + page_idx)
        q = [
            global_load(
                a["iq"] + fx.Int64(token * 2048 + (mi * 16 + l) * 64 + g * 16), 4
            )
            for mi in range(2)
        ]
        qs = ld_i32(a["iqs"], token * 64 + g * 16 + l)
        kv, kvs = _keys(c, page, False)
        weights = []
        for mi in range_constexpr(2):
            i = token * 16 + mi * 8 + g * 2
            a0 = ld_i32(a["iw"], i)
            a1 = ld_i32(a["iw"], i + 1)
            weights.append(
                [
                    v * fx.Float32(0.5)
                    for v in (bf_lo(a0), bf_hi(a0), bf_lo(a1), bf_hi(a1))
                ]
            )
        out = rsrc(a["ilog"] + fx.Int64(token) * fx.Int64(65536), bound * 4)
        _step(c, [(bound, q, qs, weights)], [out], kv, kvs, step, lambda: None)


def build(tokens):
    assert tokens in (6, 12) and THREADS == 512 and WAVES == 8
    name = kernel_symbol("dsv41_reindex_flat", s=tokens)
    keyed = (("tokens", tokens), ("sources", SOURCES))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        iplan: Int64,
        itab: Int64,
        itab_stride: Int32,
        itab_len: Int32,
        ibatch: Int64,
        ishift: Int32,
        ibound: Int64,
        ilog: Int64,
        lstride: Int32,
        reindex: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        c = {
            "lane": tid % 64,
            "args": {
                "iq": iq,
                "iqs": iqs,
                "iw": iw,
                "plane": plane,
                "pscale": pscale,
                "itab": itab,
                "ibound": ibound,
                "ilog": ilog,
            },
        }
        direct(c, bid // 32, (bid % 32) * 8 + tid // 64)

    @flyc.jit
    def launch(
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        iplan: Int64,
        itab: Int64,
        itab_stride: Int32,
        itab_len: Int32,
        ibatch: Int64,
        ishift: Int32,
        ibound: Int64,
        ilog: Int64,
        lstride: Int32,
        reindex: Int32,
        stream: fx.Stream = STREAM,
    ):
        _ = keyed
        kernel(
            iq,
            iqs,
            iw,
            plane,
            pscale,
            iplan,
            itab,
            itab_stride,
            itab_len,
            ibatch,
            ishift,
            ibound,
            ilog,
            lstride,
            reindex,
        ).launch(grid=(tokens * 32,), block=(THREADS,), stream=stream)

    return launch
