# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The one-request step's address, page and check programs (tl2_meta.py) with their table entries spread over sixteen a workgroup,
and the launches that join them (host side: b1.py)."""

import triton
import triton.language as tl

from .tl2_meta import (
    _lead_at,
    _pages_at_1,
    _pages_at_2,
    _rows_at,
    _step_meta_at_1,
    _step_meta_at_2,
    _visible_2,
)


@triton.jit
def _spoiled(data, scale, m, K_: tl.constexpr):
    """Which of the K_ records (where ``m``) hold a malformed code: a reserved E4M3 byte
    in the first 448 or a scale of 0 or 255 in the first 7."""
    bad = tl.zeros([K_], dtype=tl.int32)
    if tl.max(m.to(tl.int32), 0) != 0:
        col = tl.arange(0, 512)
        byte = tl.load(
            data[:, None] + col[None, :],
            mask=m[:, None] & (col[None, :] < 448),
            other=0,
        )
        part = tl.arange(0, 8)
        code = tl.load(
            scale[:, None] + part[None, :],
            mask=m[:, None] & (part[None, :] < 7),
            other=127,
        )
        bad = tl.max(((byte == 127) | (byte == 255)).to(tl.int32), 1) | tl.max(
            ((code == 0) | (code == 255)).to(tl.int32), 1
        )
    return bad


@triton.jit
def _sources(SLOT, wi, slot, t, K_: tl.constexpr):
    """(the row of this step whose record each entry is, else -1; whether it is a later
    row's; whether this row's destination is another's too)"""
    source = tl.full([K_], -1, tl.int32)
    future = tl.full([K_], False, tl.int1)
    duplicate = tl.full((), False, tl.int1)
    for j in tl.static_range(6):
        other = tl.load(SLOT + j).to(tl.int64)
        duplicate = duplicate | ((j != t) & (other == slot))
        future = future | ((j > t) & (wi == other) & (other >= 0))
        source = tl.where((j <= t) & (wi == other) & (other >= 0), j, source)
    return source, future, duplicate


@triton.jit
def _once(IDS, LEN, SLOT, task, t, k, wi):
    """Row t+1's window holds this very record one place later and checks it. Any
    difference, or that place being out of its length, keeps it here."""
    twin = tl.minimum(task + 129, 767)
    below = tl.minimum(t + 1, 5)
    return (
        (t < 5)
        & (k < 127)
        & (tl.load(IDS + twin).to(tl.int64) == wi)
        & (k + 1 < tl.load(LEN + below))
        & (tl.load(SLOT + below) >= 0)
    )


@triton.jit
def _table(
    tab,
    swa,
    step0,
    t,
    start,
    good,
    slot,
    use,
    fresh,
    source,
    wi,
    fetch,
    pid,
    zero,
    first,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
):
    """The entries' address pairs; with ``first`` the row's padding and its destination.
    Returns the records' (data, scales)."""
    idx = tl.where(fetch, wi, 0)
    page = swa + idx // B * STRIDE
    data = page + idx % B * 576
    sc = page + B * 576 + idx % B * 8
    step = step0 + tl.maximum(source, 0) * 1024
    tl.store(
        tab + pid * 2, tl.where(use, tl.where(fresh, step, data), zero).to(tl.int64)
    )
    tl.store(
        tab + pid * 2 + 1,
        tl.where(use, tl.where(fresh, step + 576, sc), zero + 576).to(tl.int64),
    )
    if first:
        # No reader may meet an entry of an earlier step.
        col = tl.arange(0, 512)
        pad = tl.where(col < start, col, col + 128)
        tl.store(tab + 2 * (t * 640 + pad), zero.to(tl.int64))
        tl.store(tab + 2 * (t * 640 + pad) + 1, (zero + 576).to(tl.int64))
        dest = tl.where(good, slot, 0)
        target = swa + dest // B * STRIDE
        tl.store(tab + 2 * (3840 + t), (target + dest % B * 576).to(tl.int64))
        tl.store(
            tab + 2 * (3840 + t) + 1, (target + B * 576 + dest % B * 8).to(tl.int64)
        )
    return data, sc


@triton.jit
def _windows_c(
    WORK,
    SWA,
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
    V_SRC,
    V_SLOT,
    NPAGE: tl.constexpr,
    B: tl.constexpr,
    STRIDE: tl.constexpr,
    MAXPOS: tl.constexpr,
    LAYERS_: tl.constexpr,
    ROWS_: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
    K_: tl.constexpr,
):
    """Entries WORK K_ .. of ``_windows``."""
    work0 = WORK * K_
    h = work0 // 768
    t = work0 % 768 // 128
    k0 = work0 % 128
    k = k0 + tl.arange(0, K_)
    task = t * 128 + k
    slot = tl.load(SLOT + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    live = slot >= 0
    start = tl.minimum(_visible_2(V_SRC, V_SLOT, t, V_COLUMNS, V_MAXPOS), 512)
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
    source, future, duplicate = _sources(SLOT, wi, slot, t, K_)
    good = live & (slot < NPAGE * B) & (~duplicate)
    valid = (wi >= 0) & (wi < NPAGE * B) & (~future)
    use = (k < length) & valid
    fresh = source >= 0
    fetch = use & (~fresh)
    pid = t * 640 + start + k
    # The selecting layer and its readers hand their own new rows over apart.
    data, sc = _table(
        tab,
        SWA,
        tl.where(follow == 0, CUR, NEXT),
        t,
        start,
        good,
        slot,
        use,
        fresh,
        source,
        wi,
        fetch,
        pid,
        zero,
        k0 == 0,
        B,
        STRIDE,
    )
    if h == 0:
        tl.store(SEL + pid, tl.where(use, tl.where(fresh, -1 - source, pid + 1), 0))
        quad = k0 * 4 + tl.arange(0, 4 * K_)
        tl.store(SEL + t * 640 + quad, t * 640 + quad + 1, mask=quad < start)
        if k0 == 0:
            tl.store(REL + t, tl.where(good, t, -1))
            tl.store(ABS + t, tl.maximum(0, tl.minimum(pos, MAXPOS - 1)))
            tl.store(META + t * 4, 0)
            tl.store(META + t * 4 + 1, length)
            tl.store(META + t * 4 + 2, 0)
            tl.store(META + t * 4 + 3, 0)
            tl.store(BOUND + t, start + length)
    bad = _spoiled(data, sc, fetch & (~_once(IDS, LEN, SLOT, task, t, k, wi)), K_)
    tl.store(
        BAD + work0 + tl.arange(0, K_),
        (live & ((~good) | ((k == 0) & (wi != slot))))
        | ((k < length) & (~valid))
        | (bad != 0),
    )


@triton.jit
def _groups_c(
    WORK,
    SWA,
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
    K_: tl.constexpr,
):
    """Entries WORK K_ .. of ``_groups``."""
    work0 = WORK * K_
    h = work0 // 768
    t = work0 % 768 // 128
    k0 = work0 % 128
    k = k0 + tl.arange(0, K_)
    task = t * 128 + k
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
    source, future, duplicate = _sources(SLOT, wi, slot, t, K_)
    good = live & (slot < NPAGE * B) & (~duplicate)
    valid = (wi >= 0) & (wi < NPAGE * B) & (~future)
    use = (k < length) & valid
    fresh = source >= 0
    fetch = use & (~fresh)
    pid = t * 640 + start + k
    data, sc = _table(
        tab,
        SWA,
        CUR,
        t,
        start,
        good,
        slot,
        use,
        fresh,
        source,
        wi,
        fetch,
        pid,
        zero,
        k0 == 0,
        B,
        STRIDE,
    )
    if h == 0:
        tl.store(SEL + pid, tl.where(use, tl.where(fresh, -1 - source, pid + 1), 0))
        quad = k0 * 4 + tl.arange(0, 4 * K_)
        tl.store(SEL + t * 640 + quad, t * 640 + quad + 1, mask=quad < start)
        if k0 == 0:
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
        at = tl.arange(0, 32 * K_)
        word = (t * 128 + k0) * 20 + at
        tl.store(
            ERR + q * STATUS_ + word, (word < 3072).to(tl.int32), mask=at < 20 * K_
        )
    bad = _spoiled(data, sc, fetch & (~_once(IDS, LEN, SLOT, task, t, k, wi)), K_)
    tl.store(
        BAD + work0 + tl.arange(0, K_),
        (live & ((~good) | ((k == 0) & (wi != slot))))
        | ((k < length) & (~valid))
        | (bad != 0),
    )


@triton.jit
def _window_c(
    WORK,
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
    K_: tl.constexpr,
):
    """Entries WORK K_ .. of ``_window``."""
    width: tl.constexpr = 6 if N == 6 else 5
    sw: tl.constexpr = 128 if N == 6 else 192
    pid0 = WORK * K_
    t = pid0 // sw
    k0 = pid0 % sw
    k = k0 + tl.arange(0, K_)
    pid = t * sw + k
    dest = tl.load(SLOT + t).to(tl.int64)
    live = dest >= 0
    pos = tl.load(POS + t).to(tl.int64)
    length = tl.load(LEN + t)
    count = tl.where(live, tl.minimum(tl.maximum(length, 0), sw), 0)
    slot = tl.load(IDS + pid).to(tl.int64)
    lane = tl.arange(0, 64)
    dst = tl.load(SLOT + lane, mask=lane < N, other=-1).to(tl.int64)
    hit = ((lane < N) & (dst >= 0))[None, :] & (dst[None, :] == slot[:, None])
    own = (lane // width == t // width) & ((width == 5) | (lane <= t))
    j = tl.max(tl.where(hit & own[None, :], lane[None, :], -1), 1)
    new = j >= 0
    alias = (~new) & (tl.max(hit.to(tl.int32), 1) != 0)
    valid = (slot >= 0) & (slot < B * P) & (~alias)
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
    if k0 == 0:
        if RECORD:
            tl.store(SEEN + t, pos)
        output = tl.where(good, dest, 0)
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
    bad = _spoiled(data, scale, read, K_)
    malformed = live & (
        (~good) | (pos < 0) | (pos >= LIMIT) | (length <= 0) | (length > sw)
    )
    tl.store(BAD + pid, malformed | ((k < count) & (~valid)) | (bad != 0))


@triton.jit
def _spans_at(
    work,
    SWAS,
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
    SRC,
    DST,
    MIXED,
    N: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    LIMIT: tl.constexpr,
    LAYERS_: tl.constexpr,
    WIDTH: tl.constexpr,
    K_: tl.constexpr,
):
    """tl2's ``_spans``: blocks of layer h's windows, then ``_lead``'s."""
    entries: tl.constexpr = N * (128 if N == 6 else 192)
    span: tl.constexpr = entries // K_
    if work < LAYERS_ * span:
        h = work // span
        swa = SWAS[0]
        for j in tl.static_range(1, LAYERS_):
            swa = tl.where(h == j, SWAS[j], swa)
        _window_c(
            work % span,
            swa,
            swa,
            IDS,
            LEN,
            SLOT,
            POS,
            CUR,
            TAB + h * (640 * N + 129) * 2,
            SEL,
            META,
            REL,
            ABS,
            BAD + h * entries,
            SEEN,
            N,
            B,
            P,
            STRIDE,
            LIMIT,
            False,
            True,
            K_,
        )
    if WIDTH > 0:
        if work >= LAYERS_ * span:
            _lead_at(work - LAYERS_ * span, SRC, DST, MIXED, WIDTH)


@triton.jit
def _spans_c(
    F_SWAS,
    F_IDS,
    F_LEN,
    F_SLOT,
    F_POS,
    F_CUR,
    F_TAB,
    F_SEL,
    F_META,
    F_REL,
    F_ABS,
    F_BAD,
    F_SEEN,
    F_SRC,
    F_DST,
    F_MIXED,
    F_N: tl.constexpr,
    F_B: tl.constexpr,
    F_P: tl.constexpr,
    F_STRIDE: tl.constexpr,
    F_LIMIT: tl.constexpr,
    F_LAYERS_: tl.constexpr,
    F_WIDTH: tl.constexpr,
    F_ITEMS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + F_ITEMS):
        _spans_at(
            work - (0),
            F_SWAS,
            F_IDS,
            F_LEN,
            F_SLOT,
            F_POS,
            F_CUR,
            F_TAB,
            F_SEL,
            F_META,
            F_REL,
            F_ABS,
            F_BAD,
            F_SEEN,
            F_SRC,
            F_DST,
            F_MIXED,
            F_N,
            F_B,
            F_P,
            F_STRIDE,
            F_LIMIT,
            F_LAYERS_,
            F_WIDTH,
            16,
        )


@triton.jit
def _two_c(
    W_SWAS,
    W_SLOT,
    W_IDS,
    W_LEN,
    W_POS,
    W_VIS,
    W_CUR,
    W_NEXT,
    W_OWN,
    W_SHARED,
    W_SEL,
    W_REL,
    W_ABS,
    W_META,
    W_BOUND,
    W_BAD,
    V2_SRC,
    V2_SLOT,
    R_REQ,
    R_RAW,
    R_ILOC,
    R_POS,
    R_BOUND,
    R_CL,
    R_SL,
    R_SLOTS,
    R_RO,
    R_LO,
    R_IO,
    R_VIS,
    R_WP,
    R_FLAGS,
    R_ERR,
    R_SEEN,
    P2_PAGE,
    P2_SAFETABLE,
    P2_CAP,
    P2_BAD,
    M2_batch_ids,
    M2_slots,
    M2_positions,
    M2_ring_rel,
    M2_key_meta,
    M2_walk_plans,
    M2_walk_lo,
    M2_walk_hi,
    M2_table_stride,
    M2_slot_rows,
    M2_ring_slots,
    M2_window_size,
    M2_n,
    M2_rank,
    W_NPAGE: tl.constexpr,
    W_B: tl.constexpr,
    W_STRIDE: tl.constexpr,
    W_MAXPOS: tl.constexpr,
    W_LAYERS_: tl.constexpr,
    W_ROWS_: tl.constexpr,
    V2_COLUMNS: tl.constexpr,
    V2_MAXPOS: tl.constexpr,
    W_ITEMS: tl.constexpr,
    R_NREQ: tl.constexpr,
    R_RING: tl.constexpr,
    R_RECORDS: tl.constexpr,
    R_KEYS: tl.constexpr,
    R_COLUMNS: tl.constexpr,
    R_MAXPOS: tl.constexpr,
    R_RECORD: tl.constexpr,
    R_ITEMS: tl.constexpr,
    P2_PAGES: tl.constexpr,
    P2_STRIDE: tl.constexpr,
    P2_COLS: tl.constexpr,
    P2_ITEMS: tl.constexpr,
    M2_WORDS: tl.constexpr,
    M2_RATIOS: tl.constexpr,
    M2_TP: tl.constexpr,
    M2_SPLITS: tl.constexpr,
    M2_CTAS: tl.constexpr,
    M2_PARTS: tl.constexpr,
    M2_WALK_ROWS: tl.constexpr,
    M2_TOPK: tl.constexpr,
    M2_CHUNK: tl.constexpr,
    M2_SPLIT_FROM: tl.constexpr,
    M2_SPLIT_UNIT: tl.constexpr,
    M2_SPLIT_BIT: tl.constexpr,
    M2_SPLIT_DEEP_ROWS: tl.constexpr,
    M2_SEG: tl.constexpr,
    M2_FAN: tl.constexpr,
    M2_PREFILTER_COLS: tl.constexpr,
    M2_PREFILTER_LONG: tl.constexpr,
    M2_SHARE0: tl.constexpr,
    M2_PREFILTER_AT: tl.constexpr,
    M2_BLOCK_ROWS: tl.constexpr,
    M2_BLOCK: tl.constexpr,
    M2_ITEMS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + W_ITEMS):
        h = (work - (0)) // 48
        swa = W_SWAS[0]
        for j in tl.static_range(1, W_LAYERS_):
            swa = tl.where(h == j, W_SWAS[j], swa)
        _windows_c(
            work - (0),
            swa,
            W_SLOT,
            W_IDS,
            W_LEN,
            W_POS,
            W_VIS,
            W_CUR,
            W_NEXT,
            W_OWN,
            W_SHARED,
            W_SEL,
            W_REL,
            W_ABS,
            W_META,
            W_BOUND,
            W_BAD,
            V2_SRC,
            V2_SLOT,
            W_NPAGE,
            W_B,
            W_STRIDE,
            W_MAXPOS,
            W_LAYERS_,
            W_ROWS_,
            V2_COLUMNS,
            V2_MAXPOS,
            16,
        )
    if (work >= W_ITEMS) & (work < W_ITEMS + R_ITEMS):
        _rows_at(
            work - (W_ITEMS),
            R_REQ,
            R_RAW,
            R_ILOC,
            R_POS,
            R_BOUND,
            R_CL,
            R_SL,
            R_SLOTS,
            R_RO,
            R_LO,
            R_IO,
            R_VIS,
            R_WP,
            R_FLAGS,
            R_ERR,
            R_SEEN,
            R_NREQ,
            R_RING,
            R_RECORDS,
            R_KEYS,
            R_COLUMNS,
            R_MAXPOS,
            R_RECORD,
        )
    if (work >= W_ITEMS + R_ITEMS) & (work < W_ITEMS + R_ITEMS + P2_ITEMS):
        _pages_at_2(
            work - (W_ITEMS + R_ITEMS),
            P2_PAGE,
            P2_SAFETABLE,
            P2_CAP,
            P2_BAD,
            V2_SRC,
            V2_SLOT,
            P2_PAGES,
            P2_STRIDE,
            P2_COLS,
            V2_COLUMNS,
            V2_MAXPOS,
        )
    if (work >= W_ITEMS + R_ITEMS + P2_ITEMS) & (
        work < W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS
    ):
        _step_meta_at_2(
            work - (W_ITEMS + R_ITEMS + P2_ITEMS),
            M2_batch_ids,
            M2_slots,
            M2_positions,
            M2_ring_rel,
            M2_key_meta,
            M2_walk_plans,
            M2_walk_lo,
            M2_walk_hi,
            M2_table_stride,
            M2_slot_rows,
            M2_ring_slots,
            M2_window_size,
            M2_n,
            M2_rank,
            V2_SRC,
            V2_SLOT,
            M2_WORDS,
            M2_RATIOS,
            M2_TP,
            M2_SPLITS,
            M2_CTAS,
            M2_PARTS,
            M2_WALK_ROWS,
            M2_TOPK,
            M2_CHUNK,
            M2_SPLIT_FROM,
            M2_SPLIT_UNIT,
            M2_SPLIT_BIT,
            M2_SPLIT_DEEP_ROWS,
            M2_SEG,
            M2_FAN,
            M2_PREFILTER_COLS,
            M2_PREFILTER_LONG,
            M2_SHARE0,
            M2_PREFILTER_AT,
            M2_BLOCK_ROWS,
            M2_BLOCK,
            V2_COLUMNS,
            V2_MAXPOS,
        )


@triton.jit
def _one_c(
    G_SWAS,
    G_SLOT,
    G_IDS,
    G_LEN,
    G_POS,
    G_RAW,
    G_ILOC,
    G_BOUND_IN,
    G_CAP,
    G_CUR,
    G_OWN,
    G_SHARED,
    G_SEL,
    G_REL,
    G_ABS,
    G_META,
    G_BOUND,
    G_LO,
    G_IO,
    G_VIS,
    G_WP,
    G_SEEN,
    G_FLAGS,
    G_BAD,
    G_ERR,
    P1_PAGE,
    P1_SAFETABLE,
    P1_CAP,
    P1_BAD,
    V1_SRC,
    V1_SLOT,
    M1_batch_ids,
    M1_slots,
    M1_positions,
    M1_ring_rel,
    M1_key_meta,
    M1_walk_plans,
    M1_walk_lo,
    M1_walk_hi,
    M1_table_stride,
    M1_slot_rows,
    M1_ring_slots,
    M1_window_size,
    M1_n,
    M1_rank,
    G_NPAGE: tl.constexpr,
    G_B: tl.constexpr,
    G_STRIDE: tl.constexpr,
    G_MAXPOS: tl.constexpr,
    G_RECORDS: tl.constexpr,
    G_COLUMNS: tl.constexpr,
    G_LAYERS_: tl.constexpr,
    G_ROWS_: tl.constexpr,
    G_STATUS_: tl.constexpr,
    G_ITEMS: tl.constexpr,
    P1_PAGES: tl.constexpr,
    P1_STRIDE: tl.constexpr,
    P1_COLS: tl.constexpr,
    V1_COLUMNS: tl.constexpr,
    V1_MAXPOS: tl.constexpr,
    P1_ITEMS: tl.constexpr,
    M1_WORDS: tl.constexpr,
    M1_RATIOS: tl.constexpr,
    M1_TP: tl.constexpr,
    M1_SPLITS: tl.constexpr,
    M1_CTAS: tl.constexpr,
    M1_PARTS: tl.constexpr,
    M1_WALK_ROWS: tl.constexpr,
    M1_TOPK: tl.constexpr,
    M1_CHUNK: tl.constexpr,
    M1_SPLIT_FROM: tl.constexpr,
    M1_SPLIT_UNIT: tl.constexpr,
    M1_SPLIT_BIT: tl.constexpr,
    M1_SPLIT_DEEP_ROWS: tl.constexpr,
    M1_SEG: tl.constexpr,
    M1_FAN: tl.constexpr,
    M1_PREFILTER_COLS: tl.constexpr,
    M1_PREFILTER_LONG: tl.constexpr,
    M1_SHARE0: tl.constexpr,
    M1_PREFILTER_AT: tl.constexpr,
    M1_BLOCK_ROWS: tl.constexpr,
    M1_BLOCK: tl.constexpr,
    M1_ITEMS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + G_ITEMS):
        h = (work - (0)) // 48
        swa = G_SWAS[0]
        for j in tl.static_range(1, G_LAYERS_):
            swa = tl.where(h == j, G_SWAS[j], swa)
        _groups_c(
            work - (0),
            swa,
            G_SLOT,
            G_IDS,
            G_LEN,
            G_POS,
            G_RAW,
            G_ILOC,
            G_BOUND_IN,
            G_CAP,
            G_CUR,
            G_OWN,
            G_SHARED,
            G_SEL,
            G_REL,
            G_ABS,
            G_META,
            G_BOUND,
            G_LO,
            G_IO,
            G_VIS,
            G_WP,
            G_SEEN,
            G_FLAGS,
            G_BAD,
            G_ERR,
            G_NPAGE,
            G_B,
            G_STRIDE,
            G_MAXPOS,
            G_RECORDS,
            G_COLUMNS,
            G_LAYERS_,
            G_ROWS_,
            G_STATUS_,
            16,
        )
    if (work >= G_ITEMS) & (work < G_ITEMS + P1_ITEMS):
        _pages_at_1(
            work - (G_ITEMS),
            P1_PAGE,
            P1_SAFETABLE,
            P1_CAP,
            P1_BAD,
            V1_SRC,
            V1_SLOT,
            P1_PAGES,
            P1_STRIDE,
            P1_COLS,
            V1_COLUMNS,
            V1_MAXPOS,
        )
    if (work >= G_ITEMS + P1_ITEMS) & (work < G_ITEMS + P1_ITEMS + M1_ITEMS):
        _step_meta_at_1(
            work - (G_ITEMS + P1_ITEMS),
            M1_batch_ids,
            M1_slots,
            M1_positions,
            M1_ring_rel,
            M1_key_meta,
            M1_walk_plans,
            M1_walk_lo,
            M1_walk_hi,
            M1_table_stride,
            M1_slot_rows,
            M1_ring_slots,
            M1_window_size,
            M1_n,
            M1_rank,
            V1_SRC,
            V1_SLOT,
            M1_WORDS,
            M1_RATIOS,
            M1_TP,
            M1_SPLITS,
            M1_CTAS,
            M1_PARTS,
            M1_WALK_ROWS,
            M1_TOPK,
            M1_CHUNK,
            M1_SPLIT_FROM,
            M1_SPLIT_UNIT,
            M1_SPLIT_BIT,
            M1_SPLIT_DEEP_ROWS,
            M1_SEG,
            M1_FAN,
            M1_PREFILTER_COLS,
            M1_PREFILTER_LONG,
            M1_SHARE0,
            M1_PREFILTER_AT,
            M1_BLOCK_ROWS,
            M1_BLOCK,
            V1_COLUMNS,
            V1_MAXPOS,
        )


@triton.jit
def _start_short(
    F_SWAS,
    F_IDS,
    F_LEN,
    F_SLOT,
    F_POS,
    F_CUR,
    F_TAB,
    F_SEL,
    F_META,
    F_REL,
    F_ABS,
    F_BAD,
    F_SEEN,
    F_SRC,
    F_DST,
    F_MIXED,
    W_SWAS,
    W_SLOT,
    W_IDS,
    W_LEN,
    W_POS,
    W_VIS,
    W_CUR,
    W_NEXT,
    W_OWN,
    W_SHARED,
    W_SEL,
    W_REL,
    W_ABS,
    W_META,
    W_BOUND,
    W_BAD,
    V2_SRC,
    V2_SLOT,
    R_REQ,
    R_RAW,
    R_ILOC,
    R_POS,
    R_BOUND,
    R_CL,
    R_SL,
    R_SLOTS,
    R_RO,
    R_LO,
    R_IO,
    R_VIS,
    R_WP,
    R_FLAGS,
    R_ERR,
    R_SEEN,
    P2_PAGE,
    P2_SAFETABLE,
    P2_CAP,
    P2_BAD,
    M2_batch_ids,
    M2_slots,
    M2_positions,
    M2_ring_rel,
    M2_key_meta,
    M2_walk_plans,
    M2_walk_lo,
    M2_walk_hi,
    M2_table_stride,
    M2_slot_rows,
    M2_ring_slots,
    M2_window_size,
    M2_n,
    M2_rank,
    F_N: tl.constexpr,
    F_B: tl.constexpr,
    F_P: tl.constexpr,
    F_STRIDE: tl.constexpr,
    F_LIMIT: tl.constexpr,
    F_LAYERS_: tl.constexpr,
    F_WIDTH: tl.constexpr,
    F_ITEMS: tl.constexpr,
    W_NPAGE: tl.constexpr,
    W_B: tl.constexpr,
    W_STRIDE: tl.constexpr,
    W_MAXPOS: tl.constexpr,
    W_LAYERS_: tl.constexpr,
    W_ROWS_: tl.constexpr,
    V2_COLUMNS: tl.constexpr,
    V2_MAXPOS: tl.constexpr,
    W_ITEMS: tl.constexpr,
    R_NREQ: tl.constexpr,
    R_RING: tl.constexpr,
    R_RECORDS: tl.constexpr,
    R_KEYS: tl.constexpr,
    R_COLUMNS: tl.constexpr,
    R_MAXPOS: tl.constexpr,
    R_RECORD: tl.constexpr,
    R_ITEMS: tl.constexpr,
    P2_PAGES: tl.constexpr,
    P2_STRIDE: tl.constexpr,
    P2_COLS: tl.constexpr,
    P2_ITEMS: tl.constexpr,
    M2_WORDS: tl.constexpr,
    M2_RATIOS: tl.constexpr,
    M2_TP: tl.constexpr,
    M2_SPLITS: tl.constexpr,
    M2_CTAS: tl.constexpr,
    M2_PARTS: tl.constexpr,
    M2_WALK_ROWS: tl.constexpr,
    M2_TOPK: tl.constexpr,
    M2_CHUNK: tl.constexpr,
    M2_SPLIT_FROM: tl.constexpr,
    M2_SPLIT_UNIT: tl.constexpr,
    M2_SPLIT_BIT: tl.constexpr,
    M2_SPLIT_DEEP_ROWS: tl.constexpr,
    M2_SEG: tl.constexpr,
    M2_FAN: tl.constexpr,
    M2_PREFILTER_COLS: tl.constexpr,
    M2_PREFILTER_LONG: tl.constexpr,
    M2_SHARE0: tl.constexpr,
    M2_PREFILTER_AT: tl.constexpr,
    M2_BLOCK_ROWS: tl.constexpr,
    M2_BLOCK: tl.constexpr,
    M2_ITEMS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + F_ITEMS):
        _spans_at(
            work - (0),
            F_SWAS,
            F_IDS,
            F_LEN,
            F_SLOT,
            F_POS,
            F_CUR,
            F_TAB,
            F_SEL,
            F_META,
            F_REL,
            F_ABS,
            F_BAD,
            F_SEEN,
            F_SRC,
            F_DST,
            F_MIXED,
            F_N,
            F_B,
            F_P,
            F_STRIDE,
            F_LIMIT,
            F_LAYERS_,
            F_WIDTH,
            16,
        )
    if (work >= F_ITEMS) & (work < F_ITEMS + W_ITEMS):
        h = (work - (F_ITEMS)) // 48
        swa = W_SWAS[0]
        for j in tl.static_range(1, W_LAYERS_):
            swa = tl.where(h == j, W_SWAS[j], swa)
        _windows_c(
            work - (F_ITEMS),
            swa,
            W_SLOT,
            W_IDS,
            W_LEN,
            W_POS,
            W_VIS,
            W_CUR,
            W_NEXT,
            W_OWN,
            W_SHARED,
            W_SEL,
            W_REL,
            W_ABS,
            W_META,
            W_BOUND,
            W_BAD,
            V2_SRC,
            V2_SLOT,
            W_NPAGE,
            W_B,
            W_STRIDE,
            W_MAXPOS,
            W_LAYERS_,
            W_ROWS_,
            V2_COLUMNS,
            V2_MAXPOS,
            16,
        )
    if (work >= F_ITEMS + W_ITEMS) & (work < F_ITEMS + W_ITEMS + R_ITEMS):
        _rows_at(
            work - (F_ITEMS + W_ITEMS),
            R_REQ,
            R_RAW,
            R_ILOC,
            R_POS,
            R_BOUND,
            R_CL,
            R_SL,
            R_SLOTS,
            R_RO,
            R_LO,
            R_IO,
            R_VIS,
            R_WP,
            R_FLAGS,
            R_ERR,
            R_SEEN,
            R_NREQ,
            R_RING,
            R_RECORDS,
            R_KEYS,
            R_COLUMNS,
            R_MAXPOS,
            R_RECORD,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS
    ):
        _pages_at_2(
            work - (F_ITEMS + W_ITEMS + R_ITEMS),
            P2_PAGE,
            P2_SAFETABLE,
            P2_CAP,
            P2_BAD,
            V2_SRC,
            V2_SLOT,
            P2_PAGES,
            P2_STRIDE,
            P2_COLS,
            V2_COLUMNS,
            V2_MAXPOS,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS
    ):
        _step_meta_at_2(
            work - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS),
            M2_batch_ids,
            M2_slots,
            M2_positions,
            M2_ring_rel,
            M2_key_meta,
            M2_walk_plans,
            M2_walk_lo,
            M2_walk_hi,
            M2_table_stride,
            M2_slot_rows,
            M2_ring_slots,
            M2_window_size,
            M2_n,
            M2_rank,
            V2_SRC,
            V2_SLOT,
            M2_WORDS,
            M2_RATIOS,
            M2_TP,
            M2_SPLITS,
            M2_CTAS,
            M2_PARTS,
            M2_WALK_ROWS,
            M2_TOPK,
            M2_CHUNK,
            M2_SPLIT_FROM,
            M2_SPLIT_UNIT,
            M2_SPLIT_BIT,
            M2_SPLIT_DEEP_ROWS,
            M2_SEG,
            M2_FAN,
            M2_PREFILTER_COLS,
            M2_PREFILTER_LONG,
            M2_SHARE0,
            M2_PREFILTER_AT,
            M2_BLOCK_ROWS,
            M2_BLOCK,
            V2_COLUMNS,
            V2_MAXPOS,
        )


@triton.jit
def _start_long(
    F_SWAS,
    F_IDS,
    F_LEN,
    F_SLOT,
    F_POS,
    F_CUR,
    F_TAB,
    F_SEL,
    F_META,
    F_REL,
    F_ABS,
    F_BAD,
    F_SEEN,
    F_SRC,
    F_DST,
    F_MIXED,
    W_SWAS,
    W_SLOT,
    W_IDS,
    W_LEN,
    W_POS,
    W_VIS,
    W_CUR,
    W_NEXT,
    W_OWN,
    W_SHARED,
    W_SEL,
    W_REL,
    W_ABS,
    W_META,
    W_BOUND,
    W_BAD,
    V2_SRC,
    V2_SLOT,
    R_REQ,
    R_RAW,
    R_ILOC,
    R_POS,
    R_BOUND,
    R_CL,
    R_SL,
    R_SLOTS,
    R_RO,
    R_LO,
    R_IO,
    R_VIS,
    R_WP,
    R_FLAGS,
    R_ERR,
    R_SEEN,
    P2_PAGE,
    P2_SAFETABLE,
    P2_CAP,
    P2_BAD,
    M2_batch_ids,
    M2_slots,
    M2_positions,
    M2_ring_rel,
    M2_key_meta,
    M2_walk_plans,
    M2_walk_lo,
    M2_walk_hi,
    M2_table_stride,
    M2_slot_rows,
    M2_ring_slots,
    M2_window_size,
    M2_n,
    M2_rank,
    G_SWAS,
    G_SLOT,
    G_IDS,
    G_LEN,
    G_POS,
    G_RAW,
    G_ILOC,
    G_BOUND_IN,
    G_CAP,
    G_CUR,
    G_OWN,
    G_SHARED,
    G_SEL,
    G_REL,
    G_ABS,
    G_META,
    G_BOUND,
    G_LO,
    G_IO,
    G_VIS,
    G_WP,
    G_SEEN,
    G_FLAGS,
    G_BAD,
    G_ERR,
    P1_PAGE,
    P1_SAFETABLE,
    P1_CAP,
    P1_BAD,
    V1_SRC,
    V1_SLOT,
    M1_batch_ids,
    M1_slots,
    M1_positions,
    M1_ring_rel,
    M1_key_meta,
    M1_walk_plans,
    M1_walk_lo,
    M1_walk_hi,
    M1_table_stride,
    M1_slot_rows,
    M1_ring_slots,
    M1_window_size,
    M1_n,
    M1_rank,
    F_N: tl.constexpr,
    F_B: tl.constexpr,
    F_P: tl.constexpr,
    F_STRIDE: tl.constexpr,
    F_LIMIT: tl.constexpr,
    F_LAYERS_: tl.constexpr,
    F_WIDTH: tl.constexpr,
    F_ITEMS: tl.constexpr,
    W_NPAGE: tl.constexpr,
    W_B: tl.constexpr,
    W_STRIDE: tl.constexpr,
    W_MAXPOS: tl.constexpr,
    W_LAYERS_: tl.constexpr,
    W_ROWS_: tl.constexpr,
    V2_COLUMNS: tl.constexpr,
    V2_MAXPOS: tl.constexpr,
    W_ITEMS: tl.constexpr,
    R_NREQ: tl.constexpr,
    R_RING: tl.constexpr,
    R_RECORDS: tl.constexpr,
    R_KEYS: tl.constexpr,
    R_COLUMNS: tl.constexpr,
    R_MAXPOS: tl.constexpr,
    R_RECORD: tl.constexpr,
    R_ITEMS: tl.constexpr,
    P2_PAGES: tl.constexpr,
    P2_STRIDE: tl.constexpr,
    P2_COLS: tl.constexpr,
    P2_ITEMS: tl.constexpr,
    M2_WORDS: tl.constexpr,
    M2_RATIOS: tl.constexpr,
    M2_TP: tl.constexpr,
    M2_SPLITS: tl.constexpr,
    M2_CTAS: tl.constexpr,
    M2_PARTS: tl.constexpr,
    M2_WALK_ROWS: tl.constexpr,
    M2_TOPK: tl.constexpr,
    M2_CHUNK: tl.constexpr,
    M2_SPLIT_FROM: tl.constexpr,
    M2_SPLIT_UNIT: tl.constexpr,
    M2_SPLIT_BIT: tl.constexpr,
    M2_SPLIT_DEEP_ROWS: tl.constexpr,
    M2_SEG: tl.constexpr,
    M2_FAN: tl.constexpr,
    M2_PREFILTER_COLS: tl.constexpr,
    M2_PREFILTER_LONG: tl.constexpr,
    M2_SHARE0: tl.constexpr,
    M2_PREFILTER_AT: tl.constexpr,
    M2_BLOCK_ROWS: tl.constexpr,
    M2_BLOCK: tl.constexpr,
    M2_ITEMS: tl.constexpr,
    G_NPAGE: tl.constexpr,
    G_B: tl.constexpr,
    G_STRIDE: tl.constexpr,
    G_MAXPOS: tl.constexpr,
    G_RECORDS: tl.constexpr,
    G_COLUMNS: tl.constexpr,
    G_LAYERS_: tl.constexpr,
    G_ROWS_: tl.constexpr,
    G_STATUS_: tl.constexpr,
    G_ITEMS: tl.constexpr,
    P1_PAGES: tl.constexpr,
    P1_STRIDE: tl.constexpr,
    P1_COLS: tl.constexpr,
    V1_COLUMNS: tl.constexpr,
    V1_MAXPOS: tl.constexpr,
    P1_ITEMS: tl.constexpr,
    M1_WORDS: tl.constexpr,
    M1_RATIOS: tl.constexpr,
    M1_TP: tl.constexpr,
    M1_SPLITS: tl.constexpr,
    M1_CTAS: tl.constexpr,
    M1_PARTS: tl.constexpr,
    M1_WALK_ROWS: tl.constexpr,
    M1_TOPK: tl.constexpr,
    M1_CHUNK: tl.constexpr,
    M1_SPLIT_FROM: tl.constexpr,
    M1_SPLIT_UNIT: tl.constexpr,
    M1_SPLIT_BIT: tl.constexpr,
    M1_SPLIT_DEEP_ROWS: tl.constexpr,
    M1_SEG: tl.constexpr,
    M1_FAN: tl.constexpr,
    M1_PREFILTER_COLS: tl.constexpr,
    M1_PREFILTER_LONG: tl.constexpr,
    M1_SHARE0: tl.constexpr,
    M1_PREFILTER_AT: tl.constexpr,
    M1_BLOCK_ROWS: tl.constexpr,
    M1_BLOCK: tl.constexpr,
    M1_ITEMS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + F_ITEMS):
        _spans_at(
            work - (0),
            F_SWAS,
            F_IDS,
            F_LEN,
            F_SLOT,
            F_POS,
            F_CUR,
            F_TAB,
            F_SEL,
            F_META,
            F_REL,
            F_ABS,
            F_BAD,
            F_SEEN,
            F_SRC,
            F_DST,
            F_MIXED,
            F_N,
            F_B,
            F_P,
            F_STRIDE,
            F_LIMIT,
            F_LAYERS_,
            F_WIDTH,
            16,
        )
    if (work >= F_ITEMS) & (work < F_ITEMS + W_ITEMS):
        h = (work - (F_ITEMS)) // 48
        swa = W_SWAS[0]
        for j in tl.static_range(1, W_LAYERS_):
            swa = tl.where(h == j, W_SWAS[j], swa)
        _windows_c(
            work - (F_ITEMS),
            swa,
            W_SLOT,
            W_IDS,
            W_LEN,
            W_POS,
            W_VIS,
            W_CUR,
            W_NEXT,
            W_OWN,
            W_SHARED,
            W_SEL,
            W_REL,
            W_ABS,
            W_META,
            W_BOUND,
            W_BAD,
            V2_SRC,
            V2_SLOT,
            W_NPAGE,
            W_B,
            W_STRIDE,
            W_MAXPOS,
            W_LAYERS_,
            W_ROWS_,
            V2_COLUMNS,
            V2_MAXPOS,
            16,
        )
    if (work >= F_ITEMS + W_ITEMS) & (work < F_ITEMS + W_ITEMS + R_ITEMS):
        _rows_at(
            work - (F_ITEMS + W_ITEMS),
            R_REQ,
            R_RAW,
            R_ILOC,
            R_POS,
            R_BOUND,
            R_CL,
            R_SL,
            R_SLOTS,
            R_RO,
            R_LO,
            R_IO,
            R_VIS,
            R_WP,
            R_FLAGS,
            R_ERR,
            R_SEEN,
            R_NREQ,
            R_RING,
            R_RECORDS,
            R_KEYS,
            R_COLUMNS,
            R_MAXPOS,
            R_RECORD,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS
    ):
        _pages_at_2(
            work - (F_ITEMS + W_ITEMS + R_ITEMS),
            P2_PAGE,
            P2_SAFETABLE,
            P2_CAP,
            P2_BAD,
            V2_SRC,
            V2_SLOT,
            P2_PAGES,
            P2_STRIDE,
            P2_COLS,
            V2_COLUMNS,
            V2_MAXPOS,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS
    ):
        _step_meta_at_2(
            work - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS),
            M2_batch_ids,
            M2_slots,
            M2_positions,
            M2_ring_rel,
            M2_key_meta,
            M2_walk_plans,
            M2_walk_lo,
            M2_walk_hi,
            M2_table_stride,
            M2_slot_rows,
            M2_ring_slots,
            M2_window_size,
            M2_n,
            M2_rank,
            V2_SRC,
            V2_SLOT,
            M2_WORDS,
            M2_RATIOS,
            M2_TP,
            M2_SPLITS,
            M2_CTAS,
            M2_PARTS,
            M2_WALK_ROWS,
            M2_TOPK,
            M2_CHUNK,
            M2_SPLIT_FROM,
            M2_SPLIT_UNIT,
            M2_SPLIT_BIT,
            M2_SPLIT_DEEP_ROWS,
            M2_SEG,
            M2_FAN,
            M2_PREFILTER_COLS,
            M2_PREFILTER_LONG,
            M2_SHARE0,
            M2_PREFILTER_AT,
            M2_BLOCK_ROWS,
            M2_BLOCK,
            V2_COLUMNS,
            V2_MAXPOS,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS
    ):
        h = (work - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS)) // 48
        swa = G_SWAS[0]
        for j in tl.static_range(1, G_LAYERS_):
            swa = tl.where(h == j, G_SWAS[j], swa)
        _groups_c(
            work - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS),
            swa,
            G_SLOT,
            G_IDS,
            G_LEN,
            G_POS,
            G_RAW,
            G_ILOC,
            G_BOUND_IN,
            G_CAP,
            G_CUR,
            G_OWN,
            G_SHARED,
            G_SEL,
            G_REL,
            G_ABS,
            G_META,
            G_BOUND,
            G_LO,
            G_IO,
            G_VIS,
            G_WP,
            G_SEEN,
            G_FLAGS,
            G_BAD,
            G_ERR,
            G_NPAGE,
            G_B,
            G_STRIDE,
            G_MAXPOS,
            G_RECORDS,
            G_COLUMNS,
            G_LAYERS_,
            G_ROWS_,
            G_STATUS_,
            16,
        )
    if (work >= F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS) & (
        work < F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS + P1_ITEMS
    ):
        _pages_at_1(
            work - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS),
            P1_PAGE,
            P1_SAFETABLE,
            P1_CAP,
            P1_BAD,
            V1_SRC,
            V1_SLOT,
            P1_PAGES,
            P1_STRIDE,
            P1_COLS,
            V1_COLUMNS,
            V1_MAXPOS,
        )
    if (
        work >= F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS + P1_ITEMS
    ) & (
        work
        < F_ITEMS
        + W_ITEMS
        + R_ITEMS
        + P2_ITEMS
        + M2_ITEMS
        + G_ITEMS
        + P1_ITEMS
        + M1_ITEMS
    ):
        _step_meta_at_1(
            work
            - (F_ITEMS + W_ITEMS + R_ITEMS + P2_ITEMS + M2_ITEMS + G_ITEMS + P1_ITEMS),
            M1_batch_ids,
            M1_slots,
            M1_positions,
            M1_ring_rel,
            M1_key_meta,
            M1_walk_plans,
            M1_walk_lo,
            M1_walk_hi,
            M1_table_stride,
            M1_slot_rows,
            M1_ring_slots,
            M1_window_size,
            M1_n,
            M1_rank,
            V1_SRC,
            V1_SLOT,
            M1_WORDS,
            M1_RATIOS,
            M1_TP,
            M1_SPLITS,
            M1_CTAS,
            M1_PARTS,
            M1_WALK_ROWS,
            M1_TOPK,
            M1_CHUNK,
            M1_SPLIT_FROM,
            M1_SPLIT_UNIT,
            M1_SPLIT_BIT,
            M1_SPLIT_DEEP_ROWS,
            M1_SEG,
            M1_FAN,
            M1_PREFILTER_COLS,
            M1_PREFILTER_LONG,
            M1_SHARE0,
            M1_PREFILTER_AT,
            M1_BLOCK_ROWS,
            M1_BLOCK,
            V1_COLUMNS,
            V1_MAXPOS,
        )
