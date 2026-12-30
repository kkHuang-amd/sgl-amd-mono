# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Metadata of a wide (12/24/48 rows) step whose compressing layers run on ATOM's kernels.

`_all_windows`, one launch before the step's first native layer, covers a run of
layers FIRST .. FIRST + count - 1 of 0..39: the window half of their ordered
address tables, the compressed half cleared to the zero record, every distinct
window record's codes once a layer, the selection status planes armed, and the
rows' metadata for the three kinds of layer (window only, ratio 2, ratio 1). It
also checks the scheduler's rows for the compressors: positions, request, ring
and record locations, and that the page tables name the very record the
compressor is about to write.
`_all_pages` copies this rank's own rows of the page tables, checked, for the
scorers. The walk plans are ATOM's own launch. The candidate table of layers
24..36 is ``wix_meta._wide_blocks`` on ATOM's candidate blocks.

A table: rows * 640 places, then the rows' write addresses, then (one row past
them) the zero record: the ordinary layers' layout (``dynamic._addresses``).
"""

from types import SimpleNamespace

import torch

WIDTHS = (12, 24, 48)
SELECTING = (2, 8, 14, 20, 24, 28, 32, 36)  # rows of the status planes, in order
PART = 16
TABLE_COLUMNS = 32768
KINDS = 3  # window only, ratio 2, ratio 1


def places(rows):
    return 640 * rows + 129


def kind(i):
    return 0 if i < 2 else 1 if i < 20 else 2


def workspace(device, rows, compress=True):
    def buf(*shape, dtype=torch.int32):
        return torch.zeros(shape, device=device, dtype=dtype)

    layers = 40 if compress else 2
    own = torch.arange(rows)
    quarter = rows // 4
    # The page table row a piece of own rows is scored through: its request's last
    # one here, which covers the pages of all of them.
    owner = torch.minimum(own // 6 * 6 + 5, own // quarter * quarter + quarter - 1).to(
        torch.int32
    )
    x = SimpleNamespace(
        rows=rows,
        layers=layers,
        tables=buf(layers, places(rows), 2, dtype=torch.int64),
        ring_rows=buf(rows),
        positions=buf(rows, dtype=torch.int64),
        meta=buf(KINDS, rows, 4),
        bounds=buf(KINDS, rows),
        visible=buf(KINDS, rows),
        walk=buf(rows, dtype=torch.int64),
        flags=torch.ones(rows, device=device, dtype=torch.bool),
        invalid=torch.ones((layers, rows * 128), device=device, dtype=torch.bool),
    )
    if compress:
        x.__dict__.update(
            req=buf(rows, dtype=torch.int64),
            loc2=buf(rows, dtype=torch.int64),
            iloc2=buf(rows, dtype=torch.int64),
            loc1=buf(rows, dtype=torch.int64),
            iloc1=buf(rows, dtype=torch.int64),
            context=buf(rows),
            owner=owner.to(device),
            raw=buf(rows, 512),
            errors=torch.ones(
                (len(SELECTING), rows * 512), device=device, dtype=torch.int32
            ),
            safe2=buf(rows, TABLE_COLUMNS),
            safe1=buf(rows, TABLE_COLUMNS),
            page_bad=torch.ones(
                quarter * 2 * (TABLE_COLUMNS // 256), device=device, dtype=torch.bool
            ),
            ring_dummy=buf(rows),
            meta_dummy=buf(rows, 4),
        )
    return x


def _geometry(buf, block):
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


def usable(comp, block, plane, extent):
    """Rows both a layer's KV pool and its index plane hold. SGLang's index pool
    reserves a wider logical page than the KV pool, so it may end past it."""
    _geometry(comp, block)
    # a winner's word holds its place in ten bits (``index_score``)
    if block > 1024 or comp.shape[0] >= 2**21 or comp.stride(0) >= 2**31:
        raise ValueError(("KV page", block, tuple(comp.shape)))
    pay, scale = plane
    held = pay.numel() // 64
    capacity = comp.shape[0] * block
    rows = min(held, capacity)
    if (
        pay.numel() % 4096
        or scale.numel() != held * 4
        or rows <= 0
        or rows % 64
        or abs(capacity - held) >= max(block, 128)
        or capacity >= 2**30
        or pay.nbytes >= 2**32
        or pay.element_size() != 1
        or scale.element_size() != 1
        or not pay.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            ("index plane", capacity, block, tuple(pay.shape), tuple(scale.shape))
        )
    for a in (pay, scale):
        extent(a, comp.device, 16)
    return rows


def ring_rows(state, device, extent):
    """Requests one ratio-2 owner's ring holds: whole rings only."""
    ring = state.kv_score_buffer.kv_score
    # The even rows of a block are written while its first row reads the slot
    # before it: seven slots keep the two apart.
    if (
        state.ring_size < 7
        or ring.dtype != torch.float32
        or ring.shape[-1] != 1024
        or not ring.is_contiguous()
        or ring.device != device
        or ring.data_ptr() % 16
        or ring.numel() % 1024
        or ring.numel() >= 2**31
    ):
        raise ValueError(
            ("FP32 ring geometry", state.ring_size, tuple(ring.shape), str(ring.dtype))
        )
    extent(ring, device, 16)
    n = ring.numel() // (state.ring_size * 1024)
    if n <= 0:
        raise ValueError("no complete ring")
    return n


def check(
    layers, first, sw, sl, slots, pos, sides, kvrow, winners, info, limit, extent
):
    """All extents and owners, before any address leaves. ``layers``: from
    ``first`` on, in order. ``sides``: ratio -> its rows' tensors (SimpleNamespace
    raw, iloc, bounds, caps, table, req), for the ratios whose layers compress
    here; ``winners``: the selecting layers' word rows."""
    dev = slots.device
    n = info.rows
    w, wb = layers[0].swa, layers[0].swa_block
    if (
        n not in WIDTHS
        or not layers
        or [L.i for L in layers] != list(range(first, first + len(layers)))
        or first + len(layers) > info.layers
        or first not in (0, 2)
    ):
        raise ValueError("layer range")
    _geometry(w, wb)
    spans = []
    heads = {}
    for L in layers:
        ratio = (0, 2, 1)[kind(L.i)]
        if (
            L.ratio != ratio
            or L.swa_block != wb
            or L.swa.shape != w.shape
            or L.swa.stride() != w.stride()
            or L.swa.dtype != torch.uint8
        ):
            raise ValueError(("window owner", L.i))
        spans.append(extent(L.swa, dev, 8))
        if not ratio:
            continue
        q = 20 if L.i >= 20 else (L.i - 2) // 6 * 6 + 2
        head = heads.setdefault(q, L)
        if (
            L.comp.data_ptr() != head.comp.data_ptr()
            or L.comp.shape != head.comp.shape
            or L.comp.stride() != head.comp.stride()
            or L.comp_block != head.comp_block
        ):
            raise ValueError(("shared KV owner", L.i))
    for head in heads.values():
        _geometry(head.comp, head.comp_block)
        spans.append(extent(head.comp, dev, 8))
    rows = [(sw, n * 128), (sl, n), (slots, n), (pos, n)]
    for side in sides.values():
        rows += [
            (a, n) for a in (side.raw, side.iloc, side.bounds, side.caps, side.req)
        ]
        t = side.table
        if (
            t.ndim != 2
            or t.shape[0] != n
            or t.dtype != torch.int32
            or t.stride(1) != 1
            or t.device != dev
            or not 0 < t.shape[1] <= t.stride(0) <= TABLE_COLUMNS
        ):
            raise ValueError("page table")
        extent(t, dev, 4)
    for a, count in rows:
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
        bool(sides) != bool(heads)
        or (1 in sides) != (20 in heads)
        or sides
        and 2 not in sides
    ):
        raise ValueError("compressing layers without their rows")
    if kvrow.numel() < n * 1024 or kvrow.dtype != torch.uint8 or kvrow.data_ptr() % 16:
        raise ValueError("handoff extent")
    for a in winners:
        if (
            a.shape != (n, 512)
            or a.dtype != torch.int32
            or not a.is_contiguous()
            or a.data_ptr() % 16
        ):
            raise ValueError("winner storage")
    own = [
        info.tables,
        info.meta,
        info.bounds,
        info.visible,
        info.positions,
        info.ring_rows,
        info.walk,
        info.flags,
        info.invalid,
    ]
    if sides:
        own += [
            info.req,
            info.loc2,
            info.iloc2,
            info.loc1,
            info.iloc1,
            info.context,
            info.errors,
            info.safe2,
            info.safe1,
            info.page_bad,
        ]
    if any(
        a.device != dev or not a.is_contiguous() for a in own
    ) or info.tables.shape != (info.layers, places(n), 2):
        raise ValueError("wide workspace")
    spans += [(a.data_ptr(), a.data_ptr() + a.nbytes) for a in (*own, kvrow, *winners)]
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError("aliased KV allocations")


def safe_table(info, ratio, columns):
    """This rank's own rows of a page table as `_all_pages` left them (n x columns)."""
    return (
        getattr(info, f"safe{ratio}")
        .view(-1)[: info.rows * columns]
        .view(info.rows, columns)
    )


def walk(info, table, plans, own0):
    """ATOM's score plans over this rank's own rows: ratio -> its plan."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import (
        write_step_meta,
    )

    n = info.rows
    for p in plans.values():
        if (
            p.dtype != torch.int32
            or p.ndim != 2
            or p.shape[1] != 4
            or not p.is_contiguous()
            or p.shape[0] < 256 + n
        ):
            raise ValueError("walk plan")
    step = SimpleNamespace(
        batch_ids=info.owner, slots=info.owner, positions=info.walk, block_tables=table
    )
    write_step_meta(
        step,
        SimpleNamespace(window_size=128),
        SimpleNamespace(slot_rows=128, ring_slots=128),
        info.ring_dummy,
        info.meta_dummy,
        plans,
        (own0, n // 4),
    )
