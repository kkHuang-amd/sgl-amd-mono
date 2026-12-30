# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""One metadata launch for the ratio-one half (layers 20..39) of a w6 step.

It checks the scheduler's rows, writes the window half of all twenty ordered
address tables, checks every window record's codes and arms the selection
status planes. The compressed half is written by the selecting kernels.
"""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

FIRST = 20
LAYERS = 20
GROUPS = 5
ROWS = 3969
STATUS = 15360


def workspace(device):
    def buf(*shape, dtype=torch.int64):
        return torch.zeros(shape, device=device, dtype=dtype)

    return SimpleNamespace(
        loc=buf(6),
        iloc=buf(6),
        walk_pos=buf(6),
        seen=buf(6),
        bounds=buf(6, dtype=torch.int32),
        context=buf(6, dtype=torch.int32),
        owner=torch.full((6,), 5, device=device, dtype=torch.int32),
        zero=buf(6, dtype=torch.int32),
        ring=buf(6, dtype=torch.int32),
        meta=buf(6, 4, dtype=torch.int32),
        candidates=buf(6, 2048, dtype=torch.int32),
        flags=torch.ones(6, device=device, dtype=torch.bool),
        invalid=torch.ones(LAYERS * 768, device=device, dtype=torch.bool),
        errors=torch.ones((GROUPS, STATUS), device=device, dtype=torch.int32),
        pages=buf(6, 32768, dtype=torch.int32),
        page_bad=torch.ones(6 * 128, device=device, dtype=torch.bool),
    )


@triton.jit
def _groups(
    SWAS,
    SLOT,
    IDS,
    LEN,
    POS,
    RAW,
    ILOC,
    BOUND_IN,
    CAP,
    CUR,
    OWN,
    SHARED,
    SEL,
    REL,
    ABS,
    META,
    BOUND,
    LO,
    IO,
    VIS,
    WP,
    SEEN,
    FLAGS,
    BAD,
    ERR,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    RECORDS: tl.constexpr,
    COLUMNS: tl.constexpr,
    LAYERS_: tl.constexpr,
    ROWS_: tl.constexpr,
    STATUS_: tl.constexpr,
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
    seen = live & (pos >= 0) & (pos < MAXPOS) & (pos < COLUMNS * 64)
    visible = tl.where(seen, pos + 1, 0).to(tl.int32)
    start = tl.minimum(visible, 512)
    count = tl.load(LEN + t)
    length = tl.where(live, tl.minimum(tl.maximum(count, 0), 128), 0)
    q = h // 4
    follow = h % 4
    tab = tl.where(
        follow == 0,
        OWN + q * ROWS_ * 2,
        SHARED + (q * 3 + tl.maximum(follow, 1) - 1) * ROWS_ * 2,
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
    step = CUR + tl.maximum(source, 0) * 1024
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
        # The front reads its destinations at row 3840 (index layers) or at
        # its ring offset less one (REUSE): the same six entries.
        tl.store(tab + 2 * (3840 + t), (target + dest % B * 576).to(tl.int64))
        tl.store(
            tab + 2 * (3840 + t) + 1, (target + B * 576 + dest % B * 8).to(tl.int64)
        )
    if h == 0:
        tl.store(SEL + pid, tl.where(use, tl.where(fresh, -1 - source, pid + 1), 0))
        quad = k * 4 + tl.arange(0, 4)
        tl.store(SEL + t * 640 + quad, t * 640 + quad + 1, mask=quad < start)
        if k == 0:
            raw = tl.load(RAW + t).to(tl.int64)
            key = tl.load(ILOC + t).to(tl.int64)
            bound = tl.load(BOUND_IN + t).to(tl.int64)
            cap = tl.load(CAP + t).to(tl.int64)
            lane = tl.arange(0, 8)
            active = (lane < 6) & (tl.load(SLOT + lane, mask=lane < 6, other=-1) >= 0)
            others = tl.load(RAW + lane, mask=active, other=0).to(tl.int64)
            places = tl.load(POS + lane, mask=active, other=-1).to(tl.int64)
            clash = (others == raw) | (places - pos != lane - t)
            wrong = (
                (~seen)
                | (raw <= 0)
                | (raw >= RECORDS)
                | (key != raw)
                | (count <= 0)
                | (count > 128)
                | (bound != visible)
                | (tl.minimum(bound, 512) != tl.minimum(cap, 512))
                | (tl.max((active & (lane != t) & clash).to(tl.int32), 0) != 0)
            )
            take = live & (~wrong)
            tl.store(LO + t, tl.where(take, raw, 0))
            tl.store(IO + t, tl.where(take, raw, 0))
            tl.store(FLAGS + t, live & wrong)
            tl.store(VIS + t, visible)
            tl.store(WP + t, visible.to(tl.int64) - 1)
            tl.store(SEEN + t, pos)
            tl.store(REL + t, tl.where(good, t, -1))
            tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, MAXPOS - 1)))
            tl.store(META + t * 4, 0)
            tl.store(META + t * 4 + 1, length)
            tl.store(META + t * 4 + 2, visible)
            tl.store(META + t * 4 + 3, 0)
            tl.store(BOUND + t, start + length)
    if follow == 0:
        # 3072 places start as unwritten, 12288 reader words as clean.
        word = task * 20 + tl.arange(0, 32)
        tl.store(
            ERR + q * STATUS_ + word,
            (word < 3072).to(tl.int32),
            mask=tl.arange(0, 32) < 20,
        )
    # Row t+1's window holds this very record one place later and checks it.
    # Any difference, or that place being out of its length, keeps it here.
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


def groups(
    layers,
    keys,
    slots,
    pos,
    raw,
    iloc,
    bounds,
    own,
    shared,
    plane,
    kvrow,
    info,
    limit,
    extent,
):
    """``layers``: the twenty layer owners in order; ``plane``: the index planes'
    (payload, scale). All extents are checked here, before any address leaves."""
    dev = slots.device
    first = layers[0]
    w, wb = first.swa, first.swa_block
    comp, cb = first.comp, first.comp_block
    if len(layers) != LAYERS or [L.i for L in layers] != list(
        range(FIRST, FIRST + LAYERS)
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
    sw, sl, ck, cl = keys
    for a, n in (
        (sw, 768),
        (sl, 6),
        (cl, 6),
        (slots, 6),
        (pos, 6),
        (raw, 6),
        (iloc, 6),
        (bounds, 6),
    ):
        extent(a, dev, a.element_size())
        if (
            a.dtype not in (torch.int32, torch.int64)
            or a.numel() < n
            or not a.is_contiguous()
        ):
            raise ValueError("row metadata")
    if slots.numel() != 6 or pos.numel() != 6:
        raise ValueError("not a single w6 request")
    pay, scale = plane
    # SGLang's index pool reserves a wider logical page than the KV pool, so it may
    # end past the last KV record. A row is usable only when both pools hold it.
    held = pay.numel() // 64
    capacity = comp.shape[0] * cb
    rows = min(held, capacity)
    if (
        pay.numel() % 4096
        or scale.numel() != held * 4
        or rows <= 0
        or rows % 64
        or abs(capacity - held) >= max(cb, 128)
        or capacity >= 2**30
        or pay.nbytes >= 2**32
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
    for a, shape in ((own, (GROUPS, ROWS, 2)), (shared, (GROUPS * 3, ROWS, 2))):
        if (
            a.shape != shape
            or a.dtype != torch.int64
            or not a.is_contiguous()
            or a.data_ptr() % 16
        ):
            raise ValueError("address tables")
    if kvrow.numel() < 12 * 1024 or kvrow.dtype != torch.uint8 or kvrow.data_ptr() % 16:
        raise ValueError("handoff extent")
    spans += [extent(a, dev, 8) for a in (comp, shared)]
    spans += [(a.data_ptr(), a.data_ptr() + a.nbytes) for a in (own, kvrow)]
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError("aliased KV allocations")
    return rows, capacity


def issue(
    layers,
    keys,
    slots,
    pos,
    raw,
    iloc,
    bounds,
    columns,
    own,
    shared,
    x,
    kvrow,
    info,
    rows,
    limit,
):
    w = layers[0].swa
    _groups[(LAYERS * 768,)](
        tuple(L.swa for L in layers),
        slots,
        keys[0],
        keys[1],
        pos,
        raw,
        iloc,
        bounds,
        keys[3],
        kvrow,
        own,
        shared,
        x.selection,
        x.ring_rows,
        x.positions,
        x.meta,
        x.bounds,
        info.loc,
        info.iloc,
        info.bounds,
        info.walk_pos,
        info.seen,
        info.flags,
        info.invalid,
        info.errors,
        w.shape[0],
        layers[0].swa_block,
        w.stride(0),
        limit,
        rows,
        columns,
        LAYERS,
        ROWS,
        STATUS,
        num_warps=2,
    )


def walk(info, table, plan, rank):
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import (
        write_step_meta,
    )

    assert (
        rank in range(4)
        and plan.dtype == torch.int32
        and plan.shape[1] == 4
        and plan.shape[0] >= 262
    )
    step = SimpleNamespace(
        batch_ids=info.zero,
        slots=info.zero,
        positions=info.walk_pos,
        block_tables=table,
    )
    write_step_meta(
        step,
        SimpleNamespace(window_size=128),
        SimpleNamespace(slot_rows=128, ring_slots=128),
        info.ring,
        info.meta,
        {1: plan},
        (0, 6),
        tp=4,
        rank=rank,
    )


def candidates(info, table, icand):
    """ATOM's own candidate block table, on buffers owned across replay."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.candidate_table import (
        _candidate_table_kernel,
    )

    assert icand.shape[1] == 2048 and icand.shape[0] >= 6 and icand.dtype == torch.int32
    _candidate_table_kernel[(6,)](
        icand,
        table,
        info.owner,
        info.bounds,
        info.candidates,
        info.context,
        icand.stride(0),
        table.stride(0),
        1,
        2048,
        UNITS=8,
        ROWS=8,
        BLOCK=2048,
    )
