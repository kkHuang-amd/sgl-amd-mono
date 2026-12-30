# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Two launches in front of the wide (12/24/48 rows) selecting layers 24/28/32/36.

`_wide_windows` writes the window half of the sixteen ordered address tables of
layers 24..39, clears their compressed half to the zero record, writes the rows'
metadata, checks every distinct window record's codes once a layer and arms the
selection status planes. `_wide_blocks` turns SGLang's candidate blocks of this
rank's own rows into ATOM's block list and block table. The compressed half is
written by the selecting kernels (``kernels/sgl_publish.py``).

A table: rows * 640 places, then the rows' write addresses, then (one row past
them) the zero record: the ordinary layers' layout (``dynamic._addresses``).
"""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

FIRST = 24
LAYERS = 16
GROUP = 4
WIDTHS = (12, 24, 48)
PART = 16
BLOCKS = 2048


def places(rows):
    return 640 * rows + 129


def workspace(device, rows):
    def buf(*shape, dtype=torch.int32):
        return torch.zeros(shape, device=device, dtype=dtype)

    return SimpleNamespace(
        rows=rows,
        tables=buf(LAYERS, places(rows), 2, dtype=torch.int64),
        context=buf(rows),
        seen=buf(rows, dtype=torch.int64),
        zero=buf(rows),
        raw=buf(rows, 512),
        ids=buf(rows, BLOCKS),
        blocks=buf(rows, BLOCKS),
        flags=torch.ones(rows, device=device, dtype=torch.bool),
        invalid=torch.ones(LAYERS * rows * 128, device=device, dtype=torch.bool),
        errors=torch.ones(
            (LAYERS // GROUP, rows * 512), device=device, dtype=torch.int32
        ),
        page_bad=torch.ones(rows // 4, device=device, dtype=torch.bool),
    )


@triton.jit
def _wide_windows(
    SWAS,
    SLOT,
    IDS,
    LEN,
    POS,
    BOUND_IN,
    CAP,
    CUR,
    TABLES,
    REL,
    ABS,
    META,
    BOUND,
    CONTEXT,
    SEEN,
    FLAGS,
    BAD,
    ERR,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    COLUMNS: tl.constexpr,
    R: tl.constexpr,
    LAYERS_: tl.constexpr,
    PART_: tl.constexpr,
):
    parts: tl.constexpr = 128 // PART_
    work = tl.program_id(0)
    h = work // (R * parts)
    task = work % (R * parts)
    t = task // parts
    first = (task % parts) * PART_
    k = first + tl.arange(0, PART_)
    row = t % 6
    req = t - row
    swa = SWAS[0]
    for j in tl.static_range(1, LAYERS_):
        swa = tl.where(h == j, SWAS[j], swa)
    slot = tl.load(SLOT + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    live = slot >= 0
    seen = live & (pos >= 0) & (pos < MAXPOS) & (pos < COLUMNS * 64)
    visible = tl.where(seen, pos + 1, 0).to(tl.int32)
    start = tl.minimum(visible, 512)
    count = tl.load(LEN + t).to(tl.int32)
    length = tl.where(live, tl.minimum(tl.maximum(count, 0), 128), 0)
    tab = TABLES + h * (640 * R + 129) * 2
    zero = (tab + (640 * R + 1 + R) * 2).to(tl.pointer_type(tl.uint8)).to(tl.int64)
    wi = tl.load(IDS + t * 128 + k).to(tl.int64)
    # This step's rows: the request's own up to this one come from the handoff,
    # any other row's slot is refused. Prefix pages can be shared.
    source = tl.full([PART_], -1, tl.int32)
    future = tl.full([PART_], False, tl.int1)
    for j in tl.static_range(6):
        other = tl.load(SLOT + req + j).to(tl.int64)
        hit = (wi == other) & (other >= 0)
        future = future | ((j > row) & hit)
        source = tl.where((j <= row) & hit, req + j, source)
    lane = tl.arange(0, 64)
    dst = tl.load(SLOT + lane, mask=lane < R, other=-1).to(tl.int64)
    here = (lane < R) & (dst >= 0)
    duplicate = tl.max((here & (lane != t) & (dst == slot)).to(tl.int32), 0) != 0
    away = here & ((lane // 6) != (t // 6))
    alias = tl.max((away[None, :] & (dst[None, :] == wi[:, None])).to(tl.int32), 1) != 0
    good = live & (slot < NPAGE * B) & (~duplicate)
    valid = (wi >= 0) & (wi < NPAGE * B) & (~future) & (~alias)
    use = (k < length) & valid
    fresh = source >= 0
    fetch = use & (~fresh)
    idx = tl.where(fetch, wi, 0)
    data = idx // B * STRIDE + idx % B * 576
    sc = idx // B * STRIDE + B * 576 + idx % B * 8
    base = swa.to(tl.int64)
    step = CUR.to(tl.int64) + tl.maximum(source, 0).to(tl.int64) * 1024
    pid = t * 640 + start + k
    tl.store(tab + pid * 2, tl.where(use, tl.where(fresh, step, base + data), zero))
    tl.store(
        tab + pid * 2 + 1,
        tl.where(use, tl.where(fresh, step + 576, base + sc), zero + 576),
    )
    if first == 0:
        # No reader may meet an entry of an earlier step.
        col = tl.arange(0, 512)
        pad = t * 640 + tl.where(col < start, col, col + 128)
        tl.store(tab + pad * 2, zero)
        tl.store(tab + pad * 2 + 1, zero + 576)
        dest = tl.where(good, slot, 0)
        target = base + dest // B * STRIDE
        tl.store(tab + 2 * (640 * R + t), target + dest % B * 576)
        tl.store(tab + 2 * (640 * R + t) + 1, target + B * 576 + dest % B * 8)
        if h == 0:
            bound = tl.load(BOUND_IN + t).to(tl.int32)
            cap = tl.load(CAP + t).to(tl.int32)
            wrong = (
                (~seen)
                | (count <= 0)
                | (count > 128)
                | (bound != visible)
                | (tl.minimum(bound, 512) != tl.minimum(cap, 512))
            )
            blocks = (visible + 7) // 8
            tl.store(FLAGS + t, live & wrong)
            tl.store(SEEN + t, pos)
            tl.store(REL + t, tl.where(good, t, -1))
            tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, MAXPOS - 1)))
            tl.store(META + t * 4, 0)
            tl.store(META + t * 4 + 1, length)
            tl.store(META + t * 4 + 2, visible)
            tl.store(META + t * 4 + 3, 0)
            tl.store(BOUND + t, start + length)
            # The candidate columns of any row: ``index_plan.candidate_bound``.
            # Every rank asks the same question of every row (``step_queried``).
            tl.store(CONTEXT + t, visible - tl.maximum(blocks - 2048, 0) * 8)
    if h % 4 == 0:
        # Every selected place starts as unwritten.
        word = t * 512 + first * 4 + tl.arange(0, PART_ * 4)
        tl.store(ERR + h // 4 * R * 512 + word, 1)
    # Row t+1's window holds this very record one place later and checks it.
    # Any difference, or that place being out of its length, keeps it here.
    below = tl.minimum(t + 1, R - 1)
    twin = tl.load(IDS + below * 128 + tl.minimum(k + 1, 127)).to(tl.int64)
    after = (
        (row < 5)
        & (k < 127)
        & (twin == wi)
        & (k + 1 < tl.load(LEN + below))
        & (tl.load(SLOT + below) >= 0)
    )
    check = fetch & (~after)
    quad = tl.arange(0, 128)
    words = tl.load(
        (swa + data[:, None]).to(tl.pointer_type(tl.int32)) + quad[None, :],
        mask=check[:, None] & (quad[None, :] < 112),
        other=0,
    )
    nan = ((words & 0x7F7F7F7F) + 0x01010101) & (-2139062144)
    byte = tl.arange(0, 8)
    codes = tl.load(
        swa + sc[:, None] + byte[None, :],
        mask=check[:, None] & (byte[None, :] < 7),
        other=127,
    )
    bad = (
        tl.max((nan != 0).to(tl.int32), 1)
        | tl.max(((codes == 0) | (codes == 255)).to(tl.int32), 1)
    ) != 0
    tl.store(
        BAD + h * R * 128 + t * 128 + k,
        (live & ((~good) | ((k == 0) & (wi != slot))))
        | ((k < length) & (~valid))
        | (check & bad),
    )


@triton.jit
def _wide_blocks(
    CAND,
    PAGES,
    META,
    IDS,
    TABLE,
    BAD,
    LO,
    CSTRIDE: tl.constexpr,
    PSTRIDE: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """SGLang's candidate blocks (unordered, -1 after the kept ones) of own row
    LO + token, the newest moved last: with it last, the row's context stops the
    scorer short of its rows past the visible ones (``indexer/candidate_table.py``).
    A row without exactly its blocks is flagged; its context stays the one every
    rank computed (`_wide_windows`), so no rank waits for a query another skips."""
    token = tl.program_id(0)
    t = LO + token
    at = tl.arange(0, 2048)
    cand = tl.load(CAND + token * CSTRIDE + at)
    seen = tl.load(META + t * 4 + 2)
    live = cand >= 0
    kept = tl.sum(live.to(tl.int32), 0)
    newest = (seen - 1) // 8
    known = live & (cand <= newest) & (seen > 0)
    place = tl.max(tl.where(live & (cand == newest), at, -1), 0)
    last = kept - 1
    moved = tl.sum(tl.where(at == last, cand, 0), 0)
    swap = place >= 0
    order = tl.where(
        swap & (at == place), moved, tl.where(swap & (at == last), newest, cand)
    )
    inside = (order >= 0) & (order <= newest) & (seen > 0)
    page = tl.load(
        PAGES + t * PSTRIDE + tl.where(inside, order, 0) // 8, mask=inside, other=-1
    )
    held = (page >= 0) & (page < LIMIT)
    tl.store(IDS + t * 2048 + at, order)
    tl.store(TABLE + t * 2048 + at, tl.where(inside & held, page * 8 + order % 8, 0))
    bad = tl.max((live & (~known)).to(tl.int32), 0) | tl.max(
        (inside & (~held)).to(tl.int32), 0
    )
    bad = bad | tl.max(((at < kept) != live).to(tl.int32), 0)
    tl.store(
        BAD + token,
        (bad != 0) | ((seen > 0) & ((~swap) | (kept != tl.minimum(newest + 1, 2048)))),
    )


def check(
    layers,
    keys,
    slots,
    pos,
    bounds,
    table,
    cand,
    plane,
    kvrow,
    irow,
    x,
    info,
    limit,
    extent,
):
    """All extents and owners, before any address leaves. ``layers``: 24..39 in
    order; ``cand``: SGLang's blocks of this rank's own rows. Returns the rows
    both the KV pool and the index plane hold."""
    dev = slots.device
    n = info.rows
    head = layers[0]
    w, wb, comp, cb = head.swa, head.swa_block, head.comp, head.comp_block
    if (
        n not in WIDTHS
        or len(layers) != LAYERS
        or [L.i for L in layers] != list(range(FIRST, FIRST + LAYERS))
    ):
        raise ValueError("ratio-one range")
    spans = []
    for L in layers:
        if (
            L.ratio != 1
            or L.comp.data_ptr() != comp.data_ptr()
            or L.comp.shape != comp.shape
            or L.comp.stride() != comp.stride()
            or L.comp_block != cb
            or L.swa_block != wb
            or L.swa.shape != w.shape
            or L.swa.stride() != w.stride()
            or L.swa.dtype != torch.uint8
        ):
            raise ValueError(("shared KV owner", L.i))
        spans.append(extent(L.swa, dev, 8))
    for buf, block in ((w, wb), (comp, cb)):
        if (
            buf.ndim != 2
            or buf.dtype != torch.uint8
            or block <= 0
            or buf.shape[1] < block * 584
            or buf.stride(1) != 1
            or buf.stride(0) < buf.shape[1]
            or buf.stride(0) % 8
        ):
            raise ValueError("KV geometry")
    # a winner's word holds its place in ten bits
    if cb > 1024 or comp.shape[0] >= 2**21 or comp.stride(0) >= 2**31:
        raise ValueError(("KV page", cb, tuple(comp.shape)))
    sw, sl, _, cl = keys
    for a, count in (
        (sw, n * 128),
        (sl, n),
        (cl, n),
        (slots, n),
        (pos, n),
        (bounds, n),
    ):
        extent(a, dev, a.element_size())
        if (
            a.dtype not in (torch.int32, torch.int64)
            or a.numel() < count
            or not a.is_contiguous()
        ):
            raise ValueError("row metadata")
    if slots.numel() != n or pos.numel() != n or not 0 < limit < 2**31:
        raise ValueError("not this step's rows")
    if (
        table.ndim != 2
        or table.shape[0] != n
        or table.dtype != torch.int32
        or table.stride(1) != 1
        or not 0 < table.shape[1] <= table.stride(0) <= 32768
    ):
        raise ValueError("ratio-one page table")
    extent(table, dev, 4)
    if (
        cand.shape != (n // 4, BLOCKS)
        or cand.dtype != torch.int32
        or cand.stride(1) != 1
        or cand.stride(0) < BLOCKS
    ):
        raise ValueError("candidate blocks")
    extent(cand, dev, 4)
    pay, scale = plane
    # SGLang's index pool reserves a wider logical page than the KV pool, so it may
    # end past the last KV record. A row is usable only when both pools hold it.
    held = pay.numel() // 64
    capacity = comp.shape[0] * cb
    usable = min(held, capacity)
    if (
        pay.numel() % 4096
        or scale.numel() != held * 4
        or usable <= 0
        or usable % 64
        or abs(capacity - held) >= max(cb, 128)
        or capacity >= 2**30
        or pay.element_size() != 1
        or scale.element_size() != 1
        or not pay.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            ("index plane", capacity, cb, tuple(pay.shape), tuple(scale.shape))
        )
    for a in (pay, scale):
        extent(a, dev, 16)
    for name, shape, dtype in (
        ("tables", (LAYERS, places(n), 2), torch.int64),
        ("context", (n,), torch.int32),
        ("raw", (n, 512), torch.int32),
        ("ids", (n, BLOCKS), torch.int32),
        ("blocks", (n, BLOCKS), torch.int32),
        ("errors", (LAYERS // GROUP, n * 512), torch.int32),
        ("invalid", (LAYERS * n * 128,), torch.bool),
        ("flags", (n,), torch.bool),
        ("page_bad", (n // 4,), torch.bool),
    ):
        a = getattr(info, name)
        if (
            a.shape != shape
            or a.dtype != dtype
            or not a.is_contiguous()
            or a.data_ptr() % 16
            and a.ndim > 1
        ):
            raise ValueError("wide workspace: " + name)
    for name, shape, dtype in (
        ("bounds", (n,), torch.int32),
        ("meta", (n, 4), torch.int32),
        ("positions", (n,), torch.int64),
        ("ring_rows", (n,), torch.int32),
    ):
        a = getattr(x, name)
        if a.shape != shape or a.dtype != dtype or not a.is_contiguous():
            raise ValueError("row planes: " + name)
    if kvrow.numel() < n * 1024 or kvrow.dtype != torch.uint8 or kvrow.data_ptr() % 16:
        raise ValueError("handoff extent")
    for a in irow:
        if (
            a.shape != (n, 512)
            or a.dtype != torch.int32
            or not a.is_contiguous()
            or a.data_ptr() % 16
        ):
            raise ValueError("winner storage")
    spans += [extent(comp, dev, 8)]
    spans += [
        (a.data_ptr(), a.data_ptr() + a.nbytes)
        for a in (info.tables, info.errors, kvrow, *irow)
    ]
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError("aliased KV allocations")
    return usable


def issue(
    layers, keys, slots, pos, bounds, table, cand, kvrow, x, info, first, usable, limit
):
    """Both launches. ``first``: this rank's first own row."""
    n = info.rows
    w = layers[0].swa
    if first % (n // 4) or not 0 <= first < n:
        raise ValueError("own rows")
    _wide_windows[(LAYERS * n * (128 // PART),)](
        tuple(L.swa for L in layers),
        slots,
        keys[0],
        keys[1],
        pos,
        bounds,
        keys[3],
        kvrow,
        info.tables,
        x.ring_rows,
        x.positions,
        x.meta,
        x.bounds,
        info.context,
        info.seen,
        info.flags,
        info.invalid,
        info.errors,
        w.shape[0],
        layers[0].swa_block,
        w.stride(0),
        limit,
        table.shape[1],
        n,
        LAYERS,
        PART,
        num_warps=4,
    )
    _wide_blocks[(n // 4,)](
        cand,
        table,
        x.meta,
        info.ids,
        info.blocks,
        info.page_bad,
        first,
        cand.stride(0),
        table.stride(0),
        usable // 64,
        num_warps=4,
    )
