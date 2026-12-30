# SPDX-License-Identifier: Apache-2.0
"""Exact two-layer diagonal-only MXFP8 projection. No sampling or gather changes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _wkv2(
    X,
    XS,
    W,
    WS,
    Y,
    T: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ADJACENT: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks: tl.constexpr = 6400 // N
    mt: tl.constexpr = tl.cdiv(T, M)
    layer = pid // (mt * chunks)
    tile = pid % (mt * chunks)
    if ADJACENT:
        mi = tile % mt
        ni = tile // mt
    else:
        mi = tile // chunks
        ni = tile % chunks
    rows = mi * M + tl.arange(0, M)
    r = layer * T + tl.minimum(rows, T - 1)
    n = layer * 6400 + ni * N + tl.arange(0, N)
    k = tl.arange(0, K)
    g = tl.arange(0, K // 32)
    acc = tl.zeros((M, N), tl.float32)
    for j in range(6144 // K):
        a = tl.load(X + r[:, None] * 6144 + j * K + k[None, :])
        b = tl.load(W + n[None, :] * 6144 + j * K + k[:, None])
        sa = tl.load(XS + r[:, None] * 192 + j * (K // 32) + g[None, :])
        sb = tl.load(WS + (n[:, None] // 32) * 192 + j * (K // 32) + g[None, :])
        acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc)
    tl.store(
        Y + rows[:, None] * 12800 + n[None, :],
        acc.to(tl.bfloat16),
        mask=rows[:, None] < T,
    )


def project(x, xs, w, ws, t, arm):
    assert t in (12, 24)
    assert all(a.is_contiguous() and a.device == x.device for a in (x, xs, w, ws))
    assert (
        x.dtype == w.dtype == torch.float8_e4m3fn
        and xs.dtype == ws.dtype == torch.uint8
    )
    assert x.shape == (t * 2, 6144) and xs.shape == (t * 2, 192)
    assert w.shape == (12800, 6144) and ws.shape == (400, 192)
    m, n, k, warps, stages, adj = arm
    assert 6400 % n == 6144 % k == 0
    out = torch.empty((t, 12800), dtype=torch.bfloat16, device=x.device)
    _wkv2[(2 * triton.cdiv(t, m) * (6400 // n),)](
        x,
        xs,
        w,
        ws,
        out,
        t,
        m,
        n,
        k,
        adj,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
        waves_per_eu=0,
    )
    return out


def try_project(tp, keys, rows, quant, slices):
    """Return None before launch if the stacked views do not match the tested layout."""
    if tp != 4 or rows not in (12, 24) or quant is None or "all" not in slices:
        return None
    if (
        len(keys) != 2
        or list(keys) != sorted(set(keys))
        or any(slices[k][2] for k in keys)
    ):
        return None
    x, xs = quant
    w, ws, packed = slices["all"]
    if packed or not (
        x.dtype == w.dtype == torch.float8_e4m3fn
        and xs.dtype == ws.dtype == torch.uint8
    ):
        return None
    if not (
        x.shape == (2 * rows, 6144)
        and xs.shape == (2 * rows, 192)
        and w.shape == (12800, 6144)
        and ws.shape == (400, 192)
    ):
        return None
    if not x.is_cuda or not all(
        a.device == x.device and a.is_contiguous() for a in (x, xs, w, ws)
    ):
        return None
    if any(
        slices[k][0].shape != (6400, 6144) or slices[k][1].shape != (200, 192)
        for k in keys
    ):
        return None
    arm = (16, 32, 512, 2, 2, False) if rows == 12 else (32, 32, 512, 4, 2, False)
    return project(x, xs, w, ws, rows, arm)
