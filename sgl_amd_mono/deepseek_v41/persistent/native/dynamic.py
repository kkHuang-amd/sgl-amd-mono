# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Build only the ordered address table. No history conversion, no KV commit pass."""

import torch
import triton
import triton.language as tl

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
}


def signature(layer, keys, slots, pos, x, spec):
    def identity(t):
        return t.data_ptr(), tuple(t.shape), t.stride(), t.dtype

    return (
        spec.kv_owner,
        spec.topk_owner,
        spec.ratio,
        layer.comp_block,
        *(
            identity(t)
            for t in (
                layer.comp,
                *keys,
                slots,
                pos,
                x["pool"],
                x["sel"],
                x["sbound"],
                x["kmeta"],
                x["ring_rows"],
                x["pos"],
            )
        ),
    )


def extent(a, device, align=1):
    if (
        a.device != device
        or not a.numel()
        or a.data_ptr() % align
        or not a.data_ptr()
        or any(s <= 0 for s in a.stride())
    ):
        raise ValueError("unaligned or foreign KV storage")
    size = (
        1 + sum((n - 1) * s for n, s in zip(a.shape, a.stride()))
    ) * a.element_size()
    storage = a.untyped_storage()
    if (
        a.data_ptr() != storage.data_ptr() + a.storage_offset() * a.element_size()
        or a.data_ptr() + size > storage.data_ptr() + storage.nbytes()
    ):
        raise ValueError("KV allocation extent")
    return a.data_ptr(), a.data_ptr() + size


@triton.jit
def _range_addresses(
    CK,
    WK,
    CL,
    WL,
    SLOT,
    POS,
    COMP,
    SWA,
    TARGET,
    CURRENT,
    TABLE,
    INDEX,
    BOUNDS,
    META,
    REL,
    ABS,
    INVALID,
    BAD_SLOT,
    ROWS: tl.constexpr,
    C_ROWS: tl.constexpr,
    W_ROWS: tl.constexpr,
    CB: tl.constexpr,
    WB: tl.constexpr,
    CS: tl.constexpr,
    WS: tl.constexpr,
    TS: tl.constexpr,
    LIMIT: tl.constexpr,
    REUSE: tl.constexpr,
    PRIVATE: tl.constexpr,
    P1,
    P2,
    P3,
    P4,
    DEPTH: tl.constexpr,
    RAW,
    COMPACT,
    PAIRS,
    TICKET: tl.constexpr,
):
    tl.static_assert(not REUSE)
    tl.static_assert(DEPTH == 3 or DEPTH == 4 or DEPTH == 5)
    tables: tl.constexpr = (640 * ROWS + 129) * 2
    work = tl.program_id(0)
    t = work // 128 if REUSE else work // 640
    out = tl.load(SLOT + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    live = out >= 0
    nc = tl.where(live, tl.minimum(tl.maximum(tl.load(CL + t), 0), 512), 0)
    nw = tl.where(live, tl.minimum(tl.maximum(tl.load(WL + t), 0), 128), 0)
    k = nc + work % 128 if REUSE else work % 640
    pid = t * 640 + k
    comp = k < nc
    if TICKET:
        # ``address_slot`` of gfx950/stxa6.py, one original winner per place.
        # Do not read CK concurrently with the stores. SWA positions do not
        # read the source ticket, even when a compressed row is short.
        at = 512 * t + k
        index = tl.load(COMPACT + at, mask=k < 512, other=-1)
        present = (index >= 0) & (index < 16384)
        safe_index = tl.minimum(tl.maximum(index, 0), 16383)
        word = tl.load(PAIRS + t * 2048 + safe_index // 8, mask=present, other=0)
        delta = safe_index % 8
        logical = tl.where(present, word.to(tl.int32) + delta, -1)
        physical = tl.where(present, (word >> 32).to(tl.int32) + delta, -1)
        tl.store(RAW + at, logical, mask=k < 512)
        tl.store(CK + at, physical, mask=k < 512)
        ci = physical.to(tl.int64)
    else:
        ci = tl.load(CK + 512 * t + tl.minimum(k, 511)).to(tl.int64)
    wi = tl.load(WK + 128 * t + tl.minimum(tl.maximum(k - nc, 0), 127)).to(tl.int64)
    slot = tl.where(comp, ci, wi)
    used = k < nc + nw
    valid = (slot >= 0) & (slot < tl.where(comp, C_ROWS * CB, W_ROWS * WB))

    # Reject duplicate destinations and noncausal aliases before passing any
    # dereferenceable address to the layer. Prefix pages can be shared.
    j = tl.arange(0, 64)
    other = tl.load(SLOT + j, mask=j < ROWS, other=-1).to(tl.int64)
    hit = (j < ROWS) & (other >= 0) & (other == wi)
    source = tl.max(tl.where(hit & (j // 6 == t // 6) & (j <= t), j, -1), 0)
    fresh = (~comp) & (source >= 0)
    alias = (~comp) & (source < 0) & (tl.max(hit.to(tl.int32), 0) != 0)
    ok = used & valid & (~alias)
    fetch = ok & (~fresh)
    safe = tl.where(fetch, slot, 0)
    cp = COMP + safe // CB * CS
    cur = CURRENT + tl.maximum(source, 0) * 1024
    zero = (TABLE + (640 * ROWS + 1 + ROWS) * 2).to(tl.pointer_type(tl.uint8))
    windows = (SWA, P1, P2, P3, P4)
    col = tl.arange(0, 512)
    bad = tl.full((), 0, tl.int32)
    for h in tl.static_range(DEPTH):
        tab = TABLE + h * tables
        wp = windows[h] + safe // WB * WS
        data = tl.where(comp, cp + safe % CB * 576, wp + safe % WB * 576)
        scale = tl.where(
            comp, cp + CB * 576 + safe % CB * 8, wp + WB * 576 + safe % WB * 8
        )
        tl.store(
            tab + pid * 2, tl.where(ok, tl.where(fresh, cur, data), zero).to(tl.int64)
        )
        tl.store(
            tab + pid * 2 + 1,
            tl.where(ok, tl.where(fresh, cur + 576, scale), zero + 576).to(tl.int64),
        )
        if (h == 0) | (~comp):
            byte = tl.load(data + col, mask=fetch & (col < 448), other=0)
            exp = tl.load(scale + col, mask=fetch & (col < 7), other=127)
            bad = bad | tl.max(
                ((exp == 255) | (exp == 0) | (byte == 127) | (byte == 255)).to(
                    tl.int32
                ),
                0,
            )
    tl.store(INDEX + pid, tl.where(ok, tl.where(fresh, -1 - source, pid + 1), 0))
    if k == nc if REUSE else k == 0:
        dup = tl.sum(((j < ROWS) & (out == other)).to(tl.int32), 0) > 1
        good = live & (out < W_ROWS * WB) & (~dup)
        dst = tl.where(good, out, 0)
        page = t.to(tl.int64) if PRIVATE else dst // WB
        for h in tl.static_range(DEPTH):
            if PRIVATE:
                base = TARGET + (h * ROWS + page) * TS
            else:
                base = windows[h] + page * TS
            index = (640 * ROWS + t) * 2 + h * tables
            tl.store(TABLE + index, (base + dst % WB * 576).to(tl.int64))
            tl.store(TABLE + index + 1, (base + WB * 576 + dst % WB * 8).to(tl.int64))
        tl.store(REL + t, tl.where(good, t, -1))
        tl.store(BAD_SLOT + t, live & (~good))
        tl.store(BOUNDS + t, nc + nw)
        tl.store(META + t * 4, 0)
        tl.store(META + t * 4 + 1, nw)
        tl.store(META + t * 4 + 2, 0)
        tl.store(META + t * 4 + 3, 0)
        tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, LIMIT - 1)))

    malformed = live & (
        (out >= W_ROWS * WB)
        | (pos < 0)
        | (pos >= LIMIT)
        | (nw == 0)
        | ((k == nc) & (wi != out))
    )
    tl.store(INVALID + work, malformed | (used & (~ok)) | (bad != 0))


def make_tables(
    layers,
    tables,
    keys,
    slots,
    pos,
    x,
    max_pos,
    *,
    kvrow,
    errors,
    private=None,
    reduce=True,
    reuse=False,
    ticket=None,
):
    assert len(layers) in (3, 4, 5) and not reuse
    layer = layers[0]
    swa, sl, topk, lens = keys
    c, w = layer.comp, layer.swa
    cb, wb = layer.comp_block, layer.swa_block
    device = c.device
    n = x["sel"].shape[0]
    if n not in (6, 12, 24, 48) or device.type != "cuda" or max_pos <= 0:
        raise ValueError("unsupported native selection geometry")
    for a, count in (
        (swa, n * 128),
        (sl, n),
        (topk, n * 512),
        (lens, n),
        (pos, n),
        (slots, n),
    ):
        extent(a, device)
        if (
            not a.is_contiguous()
            or a.numel() < count
            or a.dtype not in (torch.int32, torch.int64)
            or (a is slots and a.numel() != n)
        ):
            raise ValueError("invalid verify metadata")
    for buf, block in ((c, cb), (w, wb)):
        extent(buf, device, 8)
        if (
            buf.ndim != 2
            or buf.dtype != torch.uint8
            or block <= 0
            or buf.shape[1] < block * 584
            or buf.stride(1) != 1
            or buf.stride(0) < buf.shape[1]
            or buf.stride(0) % 8
        ):
            raise ValueError("invalid KV geometry")
    objects = dict(x, errors=errors)
    for name, shape, dtype in (
        ("pool", (640 * n + 129, 2), torch.int64),
        ("sel", (n, 640), torch.int32),
        ("sbound", (n,), torch.int32),
        ("invalid", (640 * n,), torch.bool),
        ("errors", (n,), torch.bool),
        ("pos", (n,), torch.int64),
        ("ring_rows", (n,), torch.int32),
        ("kmeta", (n, 4), torch.int32),
    ):
        a = objects[name]
        extent(a, device, 16 if name == "pool" else a.element_size())
        if a.shape != shape or a.dtype != dtype or not a.is_contiguous():
            raise ValueError("address table extent: " + name)
    extent(kvrow, device, 16)
    if (
        kvrow.dtype != torch.uint8
        or kvrow.numel() < 1024 * n
        or not kvrow.is_contiguous()
    ):
        raise ValueError("uncached handoff extent")
    target = w if private is None else private
    depth = len(layers)
    if (
        tables.shape != (5, 640 * n + 129, 2)
        or tables.dtype != torch.int64
        or not tables.is_contiguous()
        or tables.data_ptr() != x["pool"].data_ptr()
    ):
        raise ValueError("group table extent")
    pages = []
    for other in layers:
        if (
            other.comp.data_ptr() != c.data_ptr()
            or other.comp.shape != c.shape
            or other.comp.dtype != c.dtype
            or other.comp.stride() != c.stride()
            or other.comp.device != device
            or other.comp_block != cb
            or other.swa_block != wb
            or other.swa.shape != w.shape
            or other.swa.stride() != w.stride()
            or other.swa.dtype != w.dtype
        ):
            raise ValueError("incompatible range")
        pages.append(other.swa)
    if private is not None and (
        private.shape != (depth, n, wb * 584)
        or private.dtype != torch.uint8
        or not private.is_contiguous()
    ):
        raise ValueError("private output extent")
    buffers = [*pages, c, kvrow, tables]
    if private is not None:
        buffers.append(private)
    ranges = sorted(extent(a, device, 8) for a in buffers)
    if any(b > c0 for (_, b), (c0, _) in zip(ranges, ranges[1:])):
        raise ValueError("aliased native KV allocations")
    blocks = n * (128 if reuse else 640)
    if ticket is not None:
        if n != 6 or depth != 4 or ticket.page.data_ptr() != topk.data_ptr():
            raise ValueError("wrong address ticket owner")
        ticket_spans = []
        for a, shape, dtype in (
            (ticket.raw, (n, 512), torch.int32),
            (ticket.page, (n, 512), torch.int32),
            (ticket.pos, (n, 512), torch.int32),
            (ticket.pairs, (n, 2048), torch.int64),
        ):
            ticket_spans.append(extent(a, device, 16))
            if a.dtype != dtype or a.shape != shape or not a.is_contiguous():
                raise ValueError("ticket geometry")
        spans = sorted(ticket_spans + ranges)
        if any(b > c0 for (_, b), (c0, _) in zip(spans, spans[1:])):
            raise ValueError("aliased address ticket")
        extra = ticket.raw, ticket.pos, ticket.pairs, True
    else:
        extra = topk, topk, topk, False
    _range_addresses[(blocks,)](
        topk,
        swa,
        lens,
        sl,
        slots,
        pos,
        c,
        w,
        target,
        kvrow,
        x["pool"],
        x["sel"],
        x["sbound"],
        x["kmeta"],
        x["ring_rows"],
        x["pos"],
        x["invalid"],
        errors,
        n,
        c.shape[0],
        w.shape[0],
        cb,
        wb,
        c.stride(0),
        w.stride(0),
        target.stride(-2),
        max_pos,
        reuse,
        private is not None,
        *(pages[1:] + [w] * (5 - depth)),
        depth,
        *extra,
        num_warps=2,
    )
    if reduce:
        return ~(x["invalid"][:blocks].any() | errors.any())


RANGES = ((3, 7), (9, 13), (15, 19), (21, 23), (25, 27), (29, 31), (33, 35), (37, 39))


def prepare_group(
    unit,
    L,
    keys,
    slots,
    pos,
    x,
    limit,
    *,
    reuse,
    private=False,
    errors=None,
    ticket=None,
):
    n = unit.rows
    if n == 6 and L.i >= 20 and unit.ri:
        first = L.i // 4 * 4
        last = first + 3
    else:
        first, last = next((a, b) for a, b in RANGES if a <= L.i <= b)
    r = unit.runner
    if r._staged_layers[L.i] is not L or reuse != (L.i != first):
        raise ValueError("group selection/ownership changed")
    current = signature(L, keys, slots, pos, x, r.model.topology[L.i])
    if not reuse:
        layers = [r._staged_layers[i] for i in range(first, last + 1)]
        assert all(
            layer.i == i and r.bindings[i].cos.shape[0] == limit
            for i, layer in enumerate(layers, first)
        )
        # spec._launch binds the individual layer lazily. Resolve the same
        # owning pool's views at this range's first launch, before capture.
        if any(other.swa is None for other in layers):
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            owner = get_token_to_kv_pool()
            if owner.get_swa_raw_buffer(first).data_ptr() != L.swa.data_ptr():
                raise ValueError("SWA owner changed")
            for other in layers:
                if other.swa is None:
                    if (
                        not other.ratio
                        or other.ratio != L.ratio
                        or other.comp is not None
                    ):
                        raise ValueError("not an ordinary shared KV range")
                    swa = owner.get_swa_raw_buffer(other.i)
                    comp = owner.get_extra_key_buffer(other.i).view(torch.uint8)
                    other.swa_block = owner.get_swa_key_page_size()
                    other.comp_block = owner.get_extra_key_page_size(other.i)
                    other.comp = comp
                    other.swa = swa
        unit.range_signature = current
        unit.range_index = first
        unit.targets = None
        if private:
            unit.targets = torch.full(
                (len(layers), n, L.swa_block * 584),
                0xA5,
                dtype=torch.uint8,
                device=pos.device,
            )
            errors = torch.empty(n, device=pos.device, dtype=torch.bool)
        unit.range_errors = errors
        unit.range_ok = make_tables(
            layers,
            unit.tables,
            keys,
            slots,
            pos,
            dict(x, pool=unit.tables[0]),
            limit,
            kvrow=unit.kvrow,
            errors=errors,
            private=unit.targets,
            reduce=private,
            ticket=ticket,
        )
    if unit.range_index != L.i or current != unit.range_signature:
        raise ValueError("unexpected selection or layer order")
    unit.range_index += 1
    unit.use_table = (L.i, unit.tables[L.i - first])
    if private:
        unit.test_target = unit.targets[L.i - first]
        unit.test_bad = unit.range_errors
    return unit.range_ok
