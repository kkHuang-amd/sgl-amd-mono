# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Both Engram projections of a 48-row step on this rank's quarter of the output columns.

``wkv_pair._wkv2``'s kernel, unchanged, at 48 rows: the caller gathers the columns of the
four ranks as it does at 12 and 24 rows.
"""

import torch
import triton

# rows a tile, columns a tile, K step, warps, stages, neighbours share columns
ARM = (64, 64, 512, 8, 2, False)


def layout(x, xs, w, ws, rows):
    return (
        rows == 48
        and x.dtype == w.dtype == torch.float8_e4m3fn
        and xs.dtype == ws.dtype == torch.uint8
        and x.shape == (2 * rows, 6144)
        and xs.shape == (2 * rows, 192)
        and w.shape == (12800, 6144)
        and ws.shape == (400, 192)
        and all(
            a.is_cuda and a.device == x.device and a.is_contiguous()
            for a in (x, xs, w, ws)
        )
    )


def project(kernel, x, xs, w, ws, rows, arm=ARM):
    m, n, k, warps, stages, adjacent = arm
    if m not in (16, 32, 64) or 6400 % n or 6144 % k:
        raise ValueError(arm)
    out = torch.empty((rows, 12800), dtype=torch.bfloat16, device=x.device)
    kernel[(2 * triton.cdiv(rows, m) * (6400 // n),)](
        x,
        xs,
        w,
        ws,
        out,
        rows,
        m,
        n,
        k,
        adjacent,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
        waves_per_eu=0,
    )
    return out


def try_project(tp, keys, rows, quant, slices):
    """``wkv_pair.try_project`` at 48 rows; None (a GEMM a layer) where the views are others."""
    if (
        tp != 4
        or quant is None
        or "all" not in slices
        or len(keys) != 2
        or list(keys) != sorted(set(keys))
    ):
        return None
    w, ws, packed = slices["all"]
    if packed or any(
        slices[k][2]
        or slices[k][0].shape != (6400, 6144)
        or slices[k][1].shape != (200, 192)
        for k in keys
    ):
        return None
    if not layout(*quant, w, ws, rows):
        return None
    from ..wkv_pair import _wkv2

    return project(_wkv2, *quant, w, ws, rows)
