# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""One launch for the window half of layers 2..19 of a one-request step.

Three groups: a ratio-two selecting layer (2, 8, 14) and the five layers after it
that read its records in its order. The compressed half of all six tables is
written by the selecting layer's own kernel. Every distinct window record's codes
are checked, once a layer.
"""

import torch
import triton
import triton.language as tl

FIRST = 2
LAYERS = 18
GROUP = 6
ROWS = 3969


@triton.jit
def _windows(
    SWAS,
    SLOT,
    IDS,
    LEN,
    POS,
    VIS,
    CUR,
    NEXT,
    OWN,
    SHARED,
    SEL,
    REL,
    ABS,
    META,
    BOUND,
    BAD,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    LAYERS_: tl.constexpr,
    ROWS_: tl.constexpr,
):
    work = tl.program_id(0)
    h = work // 768
    task = work % 768
    t = task // 128
    k = task % 128
    swa = SWAS[0]
    for j in tl.static_range(1, LAYERS_):
        swa = tl.where(h == j, SWAS[j], swa)
    slot = tl.load(SLOT + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    live = slot >= 0
    start = tl.minimum(tl.load(VIS + t), 512)
    length = tl.where(live, tl.minimum(tl.maximum(tl.load(LEN + t), 0), 128), 0)
    q = h // 6
    follow = h % 6
    tab = tl.where(
        follow == 0,
        OWN + q * ROWS_ * 2,
        SHARED + (q * 5 + tl.maximum(follow, 1) - 1) * ROWS_ * 2,
    )
    zero = (tab + 3847 * 2).to(tl.pointer_type(tl.uint8))
    wi = tl.load(IDS + task).to(tl.int64)
    source = tl.full((), -1, tl.int32)
    duplicate = tl.full((), False, tl.int1)
    future = tl.full((), False, tl.int1)
    for j in tl.static_range(6):
        other = tl.load(SLOT + j).to(tl.int64)
        duplicate = duplicate | ((j != t) & (other == slot))
        future = future | ((j > t) & (wi == other) & (other >= 0))
        source = tl.where((j <= t) & (wi == other) & (other >= 0), j, source)
    good = live & (slot < NPAGE * B) & (~duplicate)
    valid = (wi >= 0) & (wi < NPAGE * B) & (~future)
    use = (k < length) & valid
    fresh = source >= 0
    fetch = use & (~fresh)
    idx = tl.where(fetch, wi, 0)
    page = swa + idx // B * STRIDE
    data = page + idx % B * 576
    sc = page + B * 576 + idx % B * 8
    # The selecting layer and its readers hand their own new rows over apart.
    step = tl.where(follow == 0, CUR, NEXT) + tl.maximum(source, 0) * 1024
    pid = t * 640 + start + k
    tl.store(
        tab + pid * 2, tl.where(use, tl.where(fresh, step, data), zero).to(tl.int64)
    )
    tl.store(
        tab + pid * 2 + 1,
        tl.where(use, tl.where(fresh, step + 576, sc), zero + 576).to(tl.int64),
    )
    col = tl.arange(0, 512)
    if k == 0:
        # No reader may meet an entry of an earlier step.
        pad = tl.where(col < start, col, col + 128)
        tl.store(tab + 2 * (t * 640 + pad), zero.to(tl.int64))
        tl.store(tab + 2 * (t * 640 + pad) + 1, (zero + 576).to(tl.int64))
        dest = tl.where(good, slot, 0)
        target = swa + dest // B * STRIDE
        tl.store(tab + 2 * (3840 + t), (target + dest % B * 576).to(tl.int64))
        tl.store(
            tab + 2 * (3840 + t) + 1, (target + B * 576 + dest % B * 8).to(tl.int64)
        )
    if h == 0:
        tl.store(SEL + pid, tl.where(use, tl.where(fresh, -1 - source, pid + 1), 0))
        quad = k * 4 + tl.arange(0, 4)
        tl.store(SEL + t * 640 + quad, t * 640 + quad + 1, mask=quad < start)
        if k == 0:
            tl.store(REL + t, tl.where(good, t, -1))
            tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, MAXPOS - 1)))
            tl.store(META + t * 4, 0)
            tl.store(META + t * 4 + 1, length)
            tl.store(META + t * 4 + 2, 0)
            tl.store(META + t * 4 + 3, 0)
            tl.store(BOUND + t, start + length)
    # Row t+1's window holds this very record one place later and checks it.
    twin = tl.minimum(task + 129, 767)
    below = tl.minimum(t + 1, 5)
    after = (
        (t < 5)
        & (k < 127)
        & (tl.load(IDS + twin).to(tl.int64) == wi)
        & (k + 1 < tl.load(LEN + below))
        & (tl.load(SLOT + below) >= 0)
    )
    bad = tl.full((), 0, tl.int32)
    if fetch & (~after):
        byte = tl.load(data + col, mask=col < 448, other=0)
        code = tl.load(sc + col, mask=col < 7, other=127)
        bad = tl.max(
            ((byte == 127) | (byte == 255) | (code == 0) | (code == 255)).to(tl.int32),
            0,
        )
    tl.store(
        BAD + work,
        (live & ((~good) | ((k == 0) & (wi != slot))))
        | ((k < length) & (~valid))
        | (bad != 0),
    )


def windows(
    layers,
    keys,
    slots,
    pos,
    visible,
    current,
    following,
    own,
    shared,
    x,
    invalid,
    limit,
    extent,
):
    """``layers``: 2..19 in order; ``current``/``following``: the two owners' new rows."""
    dev = slots.device
    w, wb = layers[0].swa, layers[0].swa_block
    if len(layers) != LAYERS or [L.i for L in layers] != list(
        range(FIRST, FIRST + LAYERS)
    ):
        raise ValueError("ratio-two range")
    if (
        w.ndim != 2
        or w.dtype != torch.uint8
        or wb <= 0
        or w.shape[1] < wb * 584
        or w.stride(1) != 1
        or w.stride(0) < w.shape[1]
        or w.stride(0) % 8
    ):
        raise ValueError("SWA geometry")
    spans = []
    for j, L in enumerate(layers):
        head = layers[j // GROUP * GROUP]
        if (
            L.ratio != 2
            or L.comp.data_ptr() != head.comp.data_ptr()
            or L.comp.shape != head.comp.shape
            or L.comp.stride() != head.comp.stride()
            or L.comp_block != head.comp_block
            or L.swa_block != wb
            or L.swa.shape != w.shape
            or L.swa.stride() != w.stride()
            or L.swa.dtype != torch.uint8
        ):
            raise ValueError(("shared KV owner", L.i))
        spans.append(extent(L.swa, dev, 8))
    spans += [extent(layers[j].comp, dev, 8) for j in range(0, LAYERS, GROUP)]
    sw, sl, _, cl = keys
    for a, n in ((sw, 768), (sl, 6), (cl, 6), (slots, 6), (pos, 6), (visible, 6)):
        extent(a, dev, a.element_size())
        if (
            a.dtype not in (torch.int32, torch.int64)
            or a.numel() < n
            or not a.is_contiguous()
        ):
            raise ValueError("row metadata")
    if slots.numel() != 6 or pos.numel() != 6 or not 0 < limit < 2**31:
        raise ValueError("not a single w6 request")
    for a, shape in ((own, (3, ROWS, 2)), (shared, (15, ROWS, 2))):
        if (
            a.shape != shape
            or a.dtype != torch.int64
            or not a.is_contiguous()
            or a.data_ptr() % 16
        ):
            raise ValueError("address tables")
    for a in (current, following):
        if a.numel() < 6 * 1024 or a.dtype != torch.uint8 or a.data_ptr() % 16:
            raise ValueError("handoff extent")
    if (
        invalid.numel() != LAYERS * 768
        or invalid.dtype != torch.bool
        or not invalid.is_contiguous()
    ):
        raise ValueError("window status plane")
    spans += [
        (a.data_ptr(), a.data_ptr() + a.nbytes)
        for a in (own, shared, current, following)
    ]
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError("aliased KV allocations")
    _windows[(LAYERS * 768,)](
        tuple(L.swa for L in layers),
        slots,
        sw,
        sl,
        pos,
        visible,
        current,
        following,
        own,
        shared,
        x.selection,
        x.ring_rows,
        x.positions,
        x.meta,
        x.bounds,
        invalid,
        w.shape[0],
        wb,
        w.stride(0),
        limit,
        LAYERS,
        ROWS,
        num_warps=2,
    )
