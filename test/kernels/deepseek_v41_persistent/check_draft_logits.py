# SPDX-License-Identifier: Apache-2.0
"""The draft's MXFP8 logits in one launch (``head.draft_logits``) against SGLang's MXFP8 path
(``aiter_mxfp8_blockscaled_linear`` on draft_sampler's weight copy) and the bf16 head: relative
error, argmax agreement, graph timings at the DSpark draft's row counts. Exits nonzero if
a row count's relative error is past its limit.

HIP_VISIBLE_DEVICES=0 python check_draft_logits.py [--width 32320] [--hidden 5120]
"""

from __future__ import annotations

import argparse
import sys

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=32320)
    ap.add_argument("--hidden", type=int, default=5120)
    args = ap.parse_args()
    from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear

    from sgl_amd_mono.deepseek_v41.persistent.draft_sampler import _mxfp8_weight
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

    ops, dev = head.ops(), torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(3)
    w = (
        torch.randn(args.width, args.hidden, generator=g, device=dev) * 0.02
    ).bfloat16()
    q, codes = _mxfp8_weight(w)
    fails = []
    for rows in (1, 5, 10, 15, 16, 17, 20, 24):
        x = (torch.randn(rows, args.hidden, generator=g, device=dev) * 2).bfloat16()
        out = torch.empty(rows, args.width, dtype=torch.bfloat16, device=dev)
        ops.draft_logits(x, q, codes, args.width, out)
        ref = aiter_mxfp8_blockscaled_linear(x, q, codes)
        exact = x.float() @ w.float().t()
        torch.cuda.synchronize()
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        rel_exact = ((out.float() - exact).norm() / exact.norm()).item()
        rel_ref_exact = ((ref.float() - exact).norm() / exact.norm()).item()
        agree = (out.float().argmax(-1) == ref.float().argmax(-1)).float().mean().item()
        print(
            f"rows {rows:2d}: rel vs aiter {rel:.2e} | vs fp32 ours {rel_exact:.2e} aiter "
            f"{rel_ref_exact:.2e} | argmax agree {agree:.2f}",
            flush=True,
        )
        # a NaN is within no limit
        if not (rel <= 2e-2 and rel_exact <= 2 * rel_ref_exact + 1e-3):
            fails.append(rows)
    # graph timings: 20 calls a replay
    for rows in (5, 10, 20):
        x = (torch.randn(rows, args.hidden, generator=g, device=dev) * 2).bfloat16()
        out = torch.empty(rows, args.width, dtype=torch.bfloat16, device=dev)
        res = {}
        for name, fn in (
            ("ours", lambda: ops.draft_logits(x, q, codes, args.width, out)),
            ("aiter", lambda: aiter_mxfp8_blockscaled_linear(x, q, codes)),
            ("bf16", lambda: torch.matmul(x, w.t())),
        ):
            fn()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(20):
                    fn()
            gr.replay()
            torch.cuda.synchronize()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            ev[0].record()
            for _ in range(10):
                gr.replay()
            ev[1].record()
            torch.cuda.synchronize()
            res[name] = ev[0].elapsed_time(ev[1]) * 1e3 / 200
        print(
            f"rows {rows}: us ours {res['ours']:.1f} aiter (quant + GEMM) {res['aiter']:.1f} bf16 {res['bf16']:.1f}"
        )
    print("ALL PASS" if not fails else f"FAILED rows {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
