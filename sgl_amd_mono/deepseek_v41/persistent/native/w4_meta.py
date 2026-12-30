# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""One launch for a wide step's window tables, rows and own page tables.

``wx2_meta._all_windows`` gives a workgroup 16 places of one row of one layer: 15360
workgroups at 48 rows, each finding out again which of its places are this step's own
rows, which are refused and which record another row reads. None of that depends on the
layer. Here a workgroup takes the same 16 places of LAYERS layers, reads the records of
all of them together and writes a place's two addresses in one store; the selected
places are cleared by all the workgroups of a row instead of its first. The tiles of
``_all_pages`` are further workgroups of the same launch.

Every rule, value and status byte is ``wx2_meta``'s.
"""

from types import SimpleNamespace

import triton
import triton.language as tl

from .wx2_meta import PART

LAYERS = 8  # layers a workgroup
WARPS = 4


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _tile(
    PAGE,
    top,
    SAFE,
    BAD,
    t,
    tile,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    LIMIT: tl.constexpr,
):
    at = tile * 256 + tl.arange(0, 256)
    present = at < COLS
    needed = at * 64 < top
    page = tl.load(PAGE + t * STRIDE + at, mask=present, other=0)
    valid = (page >= 0) & (page < LIMIT)
    tl.store(SAFE + t * COLS + at, tl.where(valid, page, 0), mask=present)
    tl.store(BAD, tl.max((present & needed & (~valid)).to(tl.int32), 0) != 0)


@triton.jit
def _part(
    SWAS,
    SLOT,
    IDS,
    LEN,
    POS,
    REQ,
    RAW,
    ILOC2,
    ILOC1,
    BOUND2,
    BOUND1,
    CAP2,
    CAP1,
    PAGE2,
    PAGE1,
    CUR,
    TABLES,
    REL,
    ABS,
    META,
    BOUND,
    VIS,
    WALK,
    RO,
    LO2,
    IO2,
    LO1,
    IO1,
    CONTEXT,
    FLAGS,
    BAD,
    ERR,
    work,
    FIRST: tl.constexpr,
    COUNT: tl.constexpr,
    GROUPS: tl.constexpr,
    G: tl.constexpr,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    TOKENS: tl.constexpr,
    R: tl.constexpr,
    PART_: tl.constexpr,
    PAIRS: tl.constexpr,
    ONES: tl.constexpr,
    NREQ: tl.constexpr,
    RECORDS2: tl.constexpr,
    RECORDS1: tl.constexpr,
    PSTRIDE2: tl.constexpr,
    PSTRIDE1: tl.constexpr,
):
    parts: tl.constexpr = 128 // PART_
    g = work // (R * parts)
    task = work % (R * parts)
    t = task // parts
    first = (task % parts) * PART_
    k = first + tl.arange(0, PART_)
    row = t % 6
    req0 = t - row
    slot = tl.load(SLOT + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    live = slot >= 0
    seen = live & (pos >= 0) & (pos < MAXPOS) & (pos < TOKENS)
    tokens = tl.where(seen, pos + 1, 0).to(tl.int32)
    count = tl.load(LEN + t).to(tl.int32)
    length = tl.where(live, tl.minimum(tl.maximum(count, 0), 128), 0)
    # a row that fills up a smaller batch : no key, so the kernels route it to no expert
    length = tl.where((pos == 0) & (tl.load(POS) != 0), 0, length)
    wi = tl.load(IDS + t * 128 + k).to(tl.int64)
    # This step's rows: the request's own up to this one come from the handoff,
    # any other row's slot is refused. Prefix pages can be shared.
    source = tl.full([PART_], -1, tl.int32)
    future = tl.full([PART_], False, tl.int1)
    for j in tl.static_range(6):
        other = tl.load(SLOT + req0 + j).to(tl.int64)
        hit = (wi == other) & (other >= 0)
        future = future | ((j > row) & hit)
        source = tl.where((j <= row) & hit, req0 + j, source)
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
    dest = tl.where(good, slot, 0)
    write = dest // B * STRIDE
    step = CUR.to(tl.int64) + tl.maximum(source, 0).to(tl.int64) * 1024
    half2 = tl.arange(0, 2)
    clear = tl.arange(0, PART_ * 8)
    empty = first * 4 + clear // 2  # selected places this workgroup clears
    for j in tl.static_range(G):
        h = tl.minimum(g * G + j, COUNT - 1)
        i = FIRST + h
        swa = SWAS[j]
        for m in tl.static_range(1, GROUPS):
            swa = tl.where(g == m, SWAS[m * G + j], swa)
        base = swa.to(tl.int64)
        start = tl.minimum(
            tl.where(i < 2, 0, tl.where(i < 20, tokens // 2, tokens)), 512
        )
        tab = TABLES + i * (640 * R + 129) * 2
        zero = (tab + (640 * R + 1 + R) * 2).to(tl.pointer_type(tl.uint8)).to(tl.int64)
        at = tl.where(use, tl.where(fresh, step, base + data), zero)
        codes_at = tl.where(use, tl.where(fresh, step + 576, base + sc), zero + 576)
        tl.store(
            tab + (t * 640 + start + k)[:, None] * 2 + half2[None, :],
            tl.where(half2[None, :] == 0, at[:, None], codes_at[:, None]),
        )
        # No reader may meet an entry of an earlier step.
        blank = zero + (clear % 2) * 576
        if start == 512:
            tl.store(tab + (t * 640 + first * 4) * 2 + clear, blank)
        else:
            tl.store(
                tab
                + (t * 640 + tl.where(empty < start, empty, empty + 128)) * 2
                + clear % 2,
                blank,
            )
        if first == 0:
            tl.store(tab + 2 * (640 * R + t), base + write + dest % B * 576)
            tl.store(tab + 2 * (640 * R + t) + 1, base + write + B * 576 + dest % B * 8)
        if PAIRS:
            if tl.where(i < 20, (i >= 2) & ((i - 2) % 6 == 0), i % 4 == 0):
                # Every selected place starts as unwritten.
                q = tl.where(i < 20, (i - 2) // 6, 3 + (i - 20) // 4)
                tl.store(
                    ERR + q * R * 512 + t * 512 + first * 4 + tl.arange(0, PART_ * 4), 1
                )
    if (g == 0) & (first == 0):
        places_ = tl.load(POS + lane, mask=here, other=0).to(tl.int64)
        mate = here & ((lane // 6) == (t // 6)) & (lane != t)
        wrong = (~seen) | (count <= 0) | (count > 128)
        wrong = wrong | (
            tl.max((mate & (places_ - pos != (lane - t))).to(tl.int32), 0) != 0
        )
        if PAIRS:
            # The compressors' rows. A record or a ring slot has one writer.
            peer = here & (lane != t)
            raw = tl.load(RAW + t).to(tl.int64)
            raws = tl.load(RAW + lane, mask=here, other=-1).to(tl.int64)
            req = tl.load(REQ + t).to(tl.int64)
            reqs = tl.load(REQ + lane, mask=here, other=-1).to(tl.int64)
            wrong = (
                wrong | (raw <= 0) | (raw >= 2 * RECORDS2) | (req < 0) | (req >= NREQ)
            )
            wrong = wrong | (tl.max((peer & (raws == raw)).to(tl.int32), 0) != 0)
            wrong = wrong | (
                tl.max(
                    ((mate & (reqs != req)) | (away & (reqs == req))).to(tl.int32), 0
                )
                != 0
            )
            odd = (pos % 2) == 1
            half = raw // 2
            entry = tl.where(seen, pos, 0) // 2
            page = tl.load(
                PAGE2 + t * PSTRIDE2 + tl.where(seen & odd, entry // 64, 0)
            ).to(tl.int64)
            index = tl.load(ILOC2 + t).to(tl.int64)
            named = (
                (page >= 0)
                & (half == page * 64 + entry % 64)
                & (index == half)
                & (half > 0)
                & (half < RECORDS2)
            )
            twice = (
                tl.max(
                    (peer & ((places_ % 2) == 1) & (raws // 2 == half)).to(tl.int32), 0
                )
                != 0
            )
            bound = tl.load(BOUND2 + t).to(tl.int32)
            cap = tl.load(CAP2 + t).to(tl.int32)
            wrong = wrong | (odd & ((~named) | twice)) | (bound != tokens // 2)
            wrong = wrong | (tl.minimum(bound, 512) != tl.minimum(cap, 512))
            if ONES:
                place = tl.where(seen, pos, 0)
                page1 = tl.load(PAGE1 + t * PSTRIDE1 + place // 64).to(tl.int64)
                index1 = tl.load(ILOC1 + t).to(tl.int64)
                bound1 = tl.load(BOUND1 + t).to(tl.int32)
                cap1 = tl.load(CAP1 + t).to(tl.int32)
                wrong = (
                    wrong
                    | (page1 < 0)
                    | (raw != page1 * 64 + place % 64)
                    | (index1 != raw)
                    | (raw >= RECORDS1)
                )
                wrong = (
                    wrong
                    | (bound1 != tokens)
                    | (tl.minimum(bound1, 512) != tl.minimum(cap1, 512))
                )
            take = live & (~wrong)
            tl.store(RO + t, tl.where(take, req, 0))
            tl.store(LO2 + t, tl.where(take, raw, 0))
            tl.store(IO2 + t, tl.where(take & odd, index, 0))
            if ONES:
                tl.store(LO1 + t, tl.where(take, raw, 0))
                tl.store(IO1 + t, tl.where(take, raw, 0))
            # A REINDEX row's candidate columns (``index_plan.candidate_bound``),
            # of every row alike on every rank.
            blocks = (tokens + 7) // 8
            tl.store(CONTEXT + t, tokens - tl.maximum(blocks - 2048, 0) * 8)
        tl.store(FLAGS + t, live & wrong)
        tl.store(WALK + t, tokens.to(tl.int64) - 1)
        tl.store(REL + t, tl.where(good, t, -1))
        tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, MAXPOS - 1)))
        for s in tl.static_range(3):
            if s == 0:
                v = tokens * 0
            elif s == 1:
                v = tokens // 2
            else:
                v = tokens
            to = s * R + t
            tl.store(META + to * 4, 0)
            tl.store(META + to * 4 + 1, length)
            tl.store(META + to * 4 + 2, v)
            tl.store(META + to * 4 + 3, 0)
            tl.store(BOUND + to, tl.minimum(v, 512) + length)
            tl.store(VIS + to, v)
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
    found = tl.full([PART_], 0, tl.int32)  # bit j: layer j's record is malformed
    if tl.max(check.to(tl.int32), 0) != 0:
        # Every address is a record of its pool (a place without a check reads the
        # first one), so the loads need no mask and are in flight together.
        quad = tl.arange(0, 128)
        byte = tl.arange(0, 8)
        nans = tl.full([PART_, 128], 0, tl.int32)
        ends = tl.full([PART_, 8], 0, tl.int32)
        for j in tl.static_range(G):
            swa = SWAS[j]
            for m in tl.static_range(1, GROUPS):
                swa = tl.where(g == m, SWAS[m * G + j], swa)
            words = tl.load(
                (swa + data[:, None]).to(tl.pointer_type(tl.int32)) + quad[None, :]
            )
            codes = tl.load(swa + sc[:, None] + byte[None, :])
            nan = ((words & 0x7F7F7F7F) + 0x01010101) & (-2139062144)
            nans = nans | (((nan != 0) & (quad[None, :] < 112)).to(tl.int32) << j)
            ends = ends | (
                (((codes == 0) | (codes == 255)) & (byte[None, :] < 7)).to(tl.int32)
                << j
            )
        found = tl.reduce(nans, 1, _or) | tl.reduce(ends, 1, _or)
    wrong_ = (live & ((~good) | ((k == 0) & (wi != slot)))) | ((k < length) & (~valid))
    for j in tl.static_range(G):
        i = FIRST + tl.minimum(g * G + j, COUNT - 1)
        tl.store(
            BAD + i * R * 128 + t * 128 + k,
            wrong_ | (check & (((found >> j) & 1) != 0)),
        )


@triton.jit
def _all_tables(
    SWAS,
    SLOT,
    IDS,
    LEN,
    POS,
    REQ,
    RAW,
    ILOC2,
    ILOC1,
    BOUND2,
    BOUND1,
    CAP2,
    CAP1,
    PAGE2,
    PAGE1,
    CUR,
    TABLES,
    REL,
    ABS,
    META,
    BOUND,
    VIS,
    WALK,
    RO,
    LO2,
    IO2,
    LO1,
    IO1,
    CONTEXT,
    FLAGS,
    BAD,
    ERR,
    SAFE2,
    SAFE1,
    PBAD,
    LO,
    FIRST: tl.constexpr,
    COUNT: tl.constexpr,
    GROUPS: tl.constexpr,
    G: tl.constexpr,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    TOKENS: tl.constexpr,
    R: tl.constexpr,
    PART_: tl.constexpr,
    PAIRS: tl.constexpr,
    ONES: tl.constexpr,
    NREQ: tl.constexpr,
    RECORDS2: tl.constexpr,
    RECORDS1: tl.constexpr,
    PSTRIDE2: tl.constexpr,
    PSTRIDE1: tl.constexpr,
    OWN: tl.constexpr,
    TILES2: tl.constexpr,
    C2: tl.constexpr,
    TILES1: tl.constexpr,
    C1: tl.constexpr,
):
    windows: tl.constexpr = GROUPS * R * (128 // PART_)
    work = tl.program_id(0)
    if work < windows:
        _part(
            SWAS,
            SLOT,
            IDS,
            LEN,
            POS,
            REQ,
            RAW,
            ILOC2,
            ILOC1,
            BOUND2,
            BOUND1,
            CAP2,
            CAP1,
            PAGE2,
            PAGE1,
            CUR,
            TABLES,
            REL,
            ABS,
            META,
            BOUND,
            VIS,
            WALK,
            RO,
            LO2,
            IO2,
            LO1,
            IO1,
            CONTEXT,
            FLAGS,
            BAD,
            ERR,
            work,
            FIRST,
            COUNT,
            GROUPS,
            G,
            NPAGE,
            B,
            STRIDE,
            MAXPOS,
            TOKENS,
            R,
            PART_,
            PAIRS,
            ONES,
            NREQ,
            RECORDS2,
            RECORDS1,
            PSTRIDE2,
            PSTRIDE1,
        )
    elif PAIRS:
        # Own row LO + r: its page table, an entry outside either pool as page 0 and flagged.
        at = work - windows
        each: tl.constexpr = TILES1 if TILES1 > 0 else 1
        two = at < OWN * TILES2
        t = LO + tl.where(two, at // TILES2, (at - OWN * TILES2) // each)
        pos = tl.load(POS + t).to(tl.int64)
        seen = (
            (tl.load(SLOT + t).to(tl.int64) >= 0)
            & (pos >= 0)
            & (pos < MAXPOS)
            & (pos < TOKENS)
        )
        tokens = tl.where(seen, pos + 1, 0).to(
            tl.int32
        )  # what VIS holds after this launch
        if two:
            _tile(
                PAGE2,
                tokens // 2,
                SAFE2,
                PBAD + at,
                t,
                at % TILES2,
                PSTRIDE2,
                C2,
                RECORDS2 // 64,
            )
        elif TILES1 > 0:
            _tile(
                PAGE1,
                tokens,
                SAFE1,
                PBAD + at,
                t,
                (at - OWN * TILES2) % each,
                PSTRIDE1,
                C1,
                RECORDS1 // 64,
            )


def issue(
    layers,
    first,
    sw,
    sl,
    slots,
    pos,
    sides,
    kvrow,
    info,
    limit,
    own0,
    nreq=0,
    records=None,
    shape=None,
):
    """``wx2_meta.issue`` in one launch. Returns the page tables' status. ``shape``:
    (layers a workgroup, warps), the bench's."""
    n = info.rows
    quarter = n // 4
    w = layers[0].swa
    if own0 % quarter or not 0 <= own0 < n:
        raise ValueError("own rows")
    two, one = sides.get(2), sides.get(1)
    tokens = limit
    if two is not None:
        tokens = min(tokens, two.table.shape[1] * 128)
    if one is not None:
        tokens = min(tokens, one.table.shape[1] * 64)
        if two is None:
            raise ValueError("ratio 1 alone")
    d = slots  # an argument the variant never reads
    a = two or SimpleNamespace(raw=d, iloc=d, bounds=d, caps=d, table=d, req=d)
    b = one or SimpleNamespace(raw=d, iloc=d, bounds=d, caps=d, table=d, req=d)
    pairs = two is not None
    out = [
        getattr(info, k) if pairs else d
        for k in ("req", "loc2", "iloc2", "loc1", "iloc1", "context")
    ]
    many, warps = shape or (LAYERS, WARPS)
    many = min(many, len(layers))
    groups = triton.cdiv(len(layers), many)
    if many > 31:
        raise ValueError("a bit a layer")
    swas = tuple(layers[min(h, len(layers) - 1)].swa for h in range(groups * many))
    t2 = triton.cdiv(two.table.shape[1], 256) if pairs else 0
    t1 = triton.cdiv(one.table.shape[1], 256) if one is not None else 0
    tiles = quarter * (t2 + t1)
    status = info.page_bad[:tiles] if pairs else None
    records = records or {}
    _all_tables[(groups * n * (128 // PART) + tiles,)](
        swas,
        slots,
        sw,
        sl,
        pos,
        a.req,
        a.raw,
        a.iloc,
        b.iloc,
        a.bounds,
        b.bounds,
        a.caps,
        b.caps,
        a.table,
        b.table,
        kvrow,
        info.tables,
        info.ring_rows,
        info.positions,
        info.meta,
        info.bounds,
        info.visible,
        info.walk,
        *out,
        info.flags,
        info.invalid,
        info.errors if pairs else d,
        info.safe2 if pairs else d,
        info.safe1 if pairs else d,
        status if pairs else d,
        own0,
        first,
        len(layers),
        groups,
        many,
        w.shape[0],
        layers[0].swa_block,
        w.stride(0),
        limit,
        tokens,
        n,
        PART,
        pairs,
        one is not None,
        nreq,
        records.get(2, 0),
        records.get(1, 0),
        a.table.stride(0),
        b.table.stride(0),
        quarter,
        t2,
        two.table.shape[1] if pairs else 1,
        t1,
        one.table.shape[1] if t1 else 1,
        num_warps=warps,
    )
    return status
