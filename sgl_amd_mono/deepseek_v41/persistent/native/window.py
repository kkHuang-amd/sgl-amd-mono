# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Direct SWA for causal six-token target and noncausal five-token draft blocks."""

import torch
import triton
import triton.language as tl

from .dynamic import extent


@triton.jit
def _window(
    SWA,
    OUT,
    IDS,
    LEN,
    SLOT,
    POS,
    CUR,
    TAB,
    SEL,
    META,
    REL,
    ABS,
    BAD,
    SEEN,
    N: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    LIMIT: tl.constexpr,
    PRIVATE: tl.constexpr,
    RECORD: tl.constexpr,
):
    pid = tl.program_id(0)
    width: tl.constexpr = 6 if N == 6 else 5
    sw: tl.constexpr = 128 if N == 6 else 192
    t = pid // sw
    k = pid % sw
    dest = tl.load(SLOT + t).to(tl.int64)
    live = dest >= 0
    pos = tl.load(POS + t).to(tl.int64)
    length = tl.load(LEN + t)
    count = tl.where(live, tl.minimum(tl.maximum(length, 0), sw), 0)
    slot = tl.load(IDS + pid).to(tl.int64)
    valid = (slot >= 0) & (slot < B * P)
    lane = tl.arange(0, 64)
    dst = tl.load(SLOT + lane, mask=lane < N, other=-1).to(tl.int64)
    hit = (lane < N) & (dst >= 0) & (dst == slot)
    own = (lane // width == t // width) & ((width == 5) | (lane <= t))
    j = tl.max(tl.where(hit & own, lane, -1), 0)
    new = j >= 0
    alias = (~new) & (tl.max(hit.to(tl.int32), 0) != 0)
    valid = valid & (~alias)
    use = (k < count) & valid
    read = use & (~new)
    safe = tl.where(read, slot, 0)
    base = SWA + safe // B * STRIDE
    data = base + safe % B * 576
    scale = base + B * 576 + safe % B * 8
    cur = CUR + tl.maximum(0, j) * 1024
    zero = (TAB + (640 * N + N + 1) * 2).to(tl.pointer_type(tl.uint8))
    idx = t * 640 + k
    tl.store(TAB + idx * 2, tl.where(use, tl.where(new, cur, data), zero).to(tl.int64))
    tl.store(
        TAB + idx * 2 + 1,
        tl.where(use, tl.where(new, cur + 576, scale), zero + 576).to(tl.int64),
    )
    tl.store(SEL + idx, tl.where(use, tl.where(new, -1 - j, pid + 1), 0))
    dup = tl.sum(((lane < N) & (dst == dest)).to(tl.int32), 0) > 1
    good = live & (dest < P * B) & (~dup)
    if k == 0:
        if RECORD:
            tl.store(SEEN + t, pos)
        output = tl.where(good, dest, 0)
        if PRIVATE:
            page = OUT + t * B * 584
        else:
            page = OUT + output // B * STRIDE
        at = (640 * N + t) * 2
        tl.store(TAB + at, (page + output % B * 576).to(tl.int64))
        tl.store(TAB + at + 1, (page + B * 576 + output % B * 8).to(tl.int64))
        tl.store(REL + t, tl.where(good, t, -1))
        tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, LIMIT - 1)))
        tl.store(META + t * 4 + 1, count)
        # PV still issues masked loads across the native 640-column layout.
        pad = sw + tl.arange(0, 512)
        tl.store(TAB + (640 * t + pad) * 2, zero.to(tl.int64), mask=pad < 640)
        tl.store(
            TAB + (640 * t + pad) * 2 + 1, (zero + 576).to(tl.int64), mask=pad < 640
        )
    col = tl.arange(0, 512)
    byte = tl.load(data + col, mask=read & (col < 448), other=0)
    exp = tl.load(scale + col, mask=read & (col < 7), other=127)
    bad = tl.max(
        ((byte == 127) | (byte == 255) | (exp == 0) | (exp == 255)).to(tl.int32), 0
    )
    malformed = live & (
        (~good) | (pos < 0) | (pos >= LIMIT) | (length <= 0) | (length > sw)
    )
    tl.store(BAD + pid, malformed | ((k < count) & (~valid)) | (bad != 0))


def prepare(
    layer,
    keys,
    slots,
    positions,
    planes,
    bad,
    max_pos,
    *,
    kvrow,
    private=None,
    reduce=True,
    seen=None,
):
    n = positions.numel()
    sw = 128 if n == 6 else 192
    ids, lens = keys[:2]
    pages, b = layer.swa, layer.swa_block
    dev = pages.device
    if (
        n not in (5, 6, 10, 20, 40)
        or max_pos <= 0
        or dev.type != "cuda"
        or b <= 0
        or pages.dtype != torch.uint8
        or pages.ndim != 2
        or pages.shape[0] < 1
        or pages.shape[1] < b * 584
        or pages.stride(1) != 1
        or pages.stride(0) < pages.shape[1]
        or pages.stride(0) % 8
        or slots.numel() != n
    ):
        raise ValueError("invalid native window geometry")
    planes.check(dev, n)
    for a, minimum in ((ids, n * sw), (lens, n), (positions, n), (slots, n)):
        extent(a, dev, a.element_size())
        if (
            not a.is_contiguous()
            or a.numel() < minimum
            or a.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("invalid window metadata")
    extent(bad, dev)
    if bad.numel() != n * sw or not bad.is_contiguous() or bad.dtype != torch.bool:
        raise ValueError("invalid status extent")
    if (
        kvrow.dtype != torch.uint8
        or kvrow.numel() < n * 1024
        or not kvrow.is_contiguous()
        or planes.pool.shape != (n * 640 + 129, 2)
        or planes.pool.dtype != torch.int64
    ):
        raise ValueError("invalid address table")
    buffers = [pages, planes.pool, kvrow]
    if private is not None:
        if (
            private.shape != (n, b * 584)
            or not private.is_contiguous()
            or private.dtype != torch.uint8
        ):
            raise ValueError("invalid private output")
        buffers.append(private)
    if seen is not None:
        extent(seen, dev, 8)
        if seen.numel() != n or not seen.is_contiguous() or seen.dtype != torch.int64:
            raise ValueError("invalid replay identity")
    spans = sorted(extent(t, dev, 8) for t in buffers)
    if any(stop > start for (_, stop), (start, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping SWA, KT, KVROW or test allocations")
    _window[(n * sw,)](
        pages,
        pages if private is None else private,
        ids,
        lens,
        slots,
        positions,
        kvrow,
        planes.pool,
        planes.selection,
        planes.meta,
        planes.ring_rows,
        planes.positions,
        bad,
        positions if seen is None else seen,
        n,
        b,
        pages.shape[0],
        pages.stride(0),
        max_pos,
        private is not None,
        seen is not None,
        num_warps=2,
    )
    return ~bad.any() if reduce else None


@triton.jit
def _lead(SRC, DST, BAD, WIDTH: tl.constexpr):
    """Copy lane 0 of an HC embedding; flag a row whose four lanes differ."""
    t = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * 1024 + tl.arange(0, 1024)
    base = SRC + t * 4 * WIDTH + col
    x = tl.load(base)
    bad = tl.full((), 0, tl.int32)
    for h in tl.static_range(1, 4):
        y = tl.load(base + h * WIDTH)
        same = x.to(tl.float32) == y.to(tl.float32)
        bad = bad | tl.max((~same).to(tl.int32), 0)
    tl.store(DST + t * WIDTH + col, x)
    tl.store(BAD + t * tl.num_programs(1) + tile, bad)


def lead(state, out, bad):
    n = out.shape[0]
    if (
        state.numel() != n * 4 * 5120
        or state.dtype != torch.bfloat16
        or not state.is_contiguous()
        or out.shape != (n, 5120)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or bad.numel() != n * 5
        or bad.dtype != torch.bool
        or not bad.is_contiguous()
    ):
        raise ValueError("invalid HC embedding geometry")
    a, b = extent(state, out.device, 16), extent(out, out.device, 16)
    if a[0] < b[1] and b[0] < a[1]:
        raise ValueError("overlapping HC embedding")
    _lead[(n, 5)](state, out, bad, 5120, num_warps=2)
