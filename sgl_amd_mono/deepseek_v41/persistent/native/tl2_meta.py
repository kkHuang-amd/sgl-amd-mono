# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The programs of win_meta, c2_meta, mono_meta, window and of ATOM's step_meta joined into the step's folded launches (host side: tl2.py)."""

import triton
import triton.language as tl


@triton.jit
def _visible_2(SRC, SLOT, t, COLUMNS: tl.constexpr, MAXPOS: tl.constexpr):
    # ``_rows``: what it stores as VIS
    bound = tl.load(SRC + t).to(tl.int64)
    live = tl.load(SLOT + t) >= 0
    return tl.where(live & (bound >= 0) & (bound <= COLUMNS * 64), bound, 0).to(
        tl.int32
    )


@triton.jit
def _visible_1(SRC, SLOT, t, COLUMNS: tl.constexpr, MAXPOS: tl.constexpr):
    # ``_groups``: what it stores as VIS
    pos = tl.load(SRC + t).to(tl.int64)
    live = tl.load(SLOT + t).to(tl.int64) >= 0
    return tl.where(
        live & (pos >= 0) & (pos < MAXPOS) & (pos < COLUMNS * 64), pos + 1, 0
    ).to(tl.int32)


@triton.jit
def _walked_2(SRC, SLOT, t, m, COLUMNS: tl.constexpr, MAXPOS: tl.constexpr):
    # ``_rows``: what it stores as WP, rows ``t`` where ``m``
    bound = tl.load(SRC + t, mask=m, other=0).to(tl.int64)
    live = tl.load(SLOT + t, mask=m, other=-1).to(tl.int64) >= 0
    visible = tl.where(live & (bound >= 0) & (bound <= COLUMNS * 64), bound, 0)
    return tl.where(m, 2 * visible - 1, 0)


@triton.jit
def _walked_1(SRC, SLOT, t, m, COLUMNS: tl.constexpr, MAXPOS: tl.constexpr):
    # ``_groups``: what it stores as WP
    pos = tl.load(SRC + t, mask=m, other=0).to(tl.int64)
    live = tl.load(SLOT + t, mask=m, other=-1).to(tl.int64) >= 0
    seen = live & (pos >= 0) & (pos < MAXPOS) & (pos < COLUMNS * 64)
    return tl.where(m, tl.where(seen, pos + 1, 0).to(tl.int32).to(tl.int64) - 1, 0)


@triton.jit
def _windows_at(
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
):
    work = WORK
    h = work // 768
    task = work % 768
    t = task // 128
    k = task % 128
    swa = SWA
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


@triton.jit
def _rows_at(
    WORK,
    REQ,
    RAW,
    ILOC,
    POS,
    BOUND,
    CL,
    SL,
    SLOTS,
    RO,
    LO,
    IO,
    VIS,
    WP,
    FLAGS,
    ERR,
    SEEN,
    NREQ: tl.constexpr,
    RING: tl.constexpr,
    RECORDS: tl.constexpr,
    KEYS: tl.constexpr,
    COLUMNS: tl.constexpr,
    MAXPOS: tl.constexpr,
    RECORD: tl.constexpr,
):
    t = WORK
    req = tl.load(REQ + t).to(tl.int64)
    raw = tl.load(RAW + t).to(tl.int64)
    idx = tl.load(ILOC + t).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    bound = tl.load(BOUND + t).to(tl.int64)
    cap = tl.load(CL + t)
    count = tl.load(SL + t)
    live = tl.load(SLOTS + t) >= 0
    in_range = (pos >= 0) & (pos < MAXPOS) & (req >= 0) & (req < NREQ)
    safe = live & in_range & (raw > 0) & (raw < RECORDS * 2)
    odd = (pos % 2) == 1
    write_idx = odd & (idx > 0) & (idx < KEYS)
    invalid = live & (
        (~safe)
        | (odd & (~write_idx))
        | (count <= 0)
        | (count > 128)
        | (bound < 0)
        | (bound > COLUMNS * 64)
        | (bound != (pos + 1) // 2)
        | (tl.minimum(bound, 512) != tl.minimum(cap, 512))
    )
    # One static six-row request. An even row parks an FP32 pair, the
    # preceding ring read for row zero must not alias that write.
    lane = tl.arange(0, 8)
    active = (lane < 6) & (tl.load(SLOTS + lane, mask=lane < 6, other=-1) >= 0)
    dst = tl.load(RAW + lane, mask=active, other=0).to(tl.int64)
    other = tl.load(ILOC + lane, mask=active, other=0).to(tl.int64)
    rp = tl.load(REQ + lane, mask=active, other=-1).to(tl.int64)
    pp = tl.load(POS + lane, mask=active, other=-1).to(tl.int64)
    mismatch = (rp != req) | (pp - pos != lane - t)
    collision = odd & ((pp % 2) == 1) & ((dst // 2 == raw // 2) | (idx == other))
    invalid = invalid | (
        live
        & (tl.max((active & (lane != t) & (mismatch | collision)).to(tl.int32), 0) != 0)
    )
    tl.store(RO + t, tl.where(safe, req, 0))
    tl.store(LO + t, tl.where(safe & (~invalid), raw, 0))
    tl.store(IO + t, tl.where(safe & write_idx & (~invalid), idx, 0))
    visible = tl.where(live & (bound >= 0) & (bound <= COLUMNS * 64), bound, 0)
    tl.store(VIS + t, visible)
    tl.store(WP + t, 2 * visible - 1)
    tl.store(FLAGS + t, invalid)
    # Do not mask an unissued final selector. Every place must publish a
    # zero or an error; the four quarter readers report bad FP8 separately.
    j = tl.arange(0, 2048)
    # One independently armed plane for each of the three producers.
    for h in tl.static_range(3):
        tl.store(ERR + h * 15360 + 6 * 512 + t * 2048 + j, 0)
        tl.store(ERR + h * 15360 + t * 512 + j, 1, mask=j < 512)
    if RECORD:
        tl.store(SEEN + t, pos)


@triton.jit
def _pages_at_2(
    WORK,
    PAGE,
    SAFETABLE,
    CAP,
    BAD,
    V_SRC,
    V_SLOT,
    PAGES: tl.constexpr,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    TILES: tl.constexpr = (COLS + 255) // 256
    row = WORK // TILES
    tile = WORK % TILES
    indices = tile * 256 + tl.arange(0, 256)
    present = indices < COLS
    needed = indices * 64 < _visible_2(V_SRC, V_SLOT, row, V_COLUMNS, V_MAXPOS)
    page = tl.load(PAGE + row * STRIDE + indices, mask=present, other=0)
    valid = (page >= 0) & (page < PAGES)
    tl.store(SAFETABLE + row * COLS + indices, tl.where(valid, page, 0), mask=present)
    tl.store(
        BAD + row * TILES + tile, tl.max((present & needed & (~valid)).to(tl.int32), 0)
    )


@triton.jit
def _running_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _tree_depth(n, SEG: tl.constexpr, FAN: tl.constexpr):
    """``index_plan.tree_depth``: up to three levels (FAN^3 segments)."""
    m = (n + SEG - 1) // SEG
    depth = tl.zeros_like(m)
    for _ in tl.static_range(3):
        deeper = m > 1
        depth += deeper.to(depth.dtype)
        m = tl.where(deeper, (m + FAN - 1) // FAN, m)
    return depth


@triton.jit
def _walk_plan_2(
    plan,
    batch_ids,
    positions,
    lo,
    hi,
    rank,
    part,
    RATIO: tl.constexpr,
    TP: tl.constexpr,
    SPLIT: tl.constexpr,
    CTAS: tl.constexpr,
    PART_CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    SPLIT_BIT: tl.constexpr,
    SPLIT_DEEP_ROWS: tl.constexpr,
    SEG: tl.constexpr,
    FAN: tl.constexpr,
    PREFILTER_COLS: tl.constexpr,
    PREFILTER_LONG: tl.constexpr,
    SHARE0: tl.constexpr,
    PREFILTER_AT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    V_SRC,
    V_SLOT,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    """``index_plan.fill_walk_plan`` over ``index_plan.walk_pieces`` of rows lo
    .. hi, each row's bound its visible columns at ``RATIO`` and its share on
    ``rank`` (``index_plan.row_shares``; ``SPLIT``: ``index_plan.splits``):
    ``plan`` [CTAS + rows, 4] gets a (lead, span, ch0, ch1) a task, piece after
    piece, zeros past the last, then from row ``SHARE0`` a row's (first column,
    ``share_word``, 0, 0), and word ``PREFILTER_AT`` the step's
    ``index_plan.prefilter_step`` (``index_plan.fill_shares``). Program
    ``part`` writes the tasks of CTAs part PART_CTAS .. (part + 1) PART_CTAS,
    part 0 the shares and the prefilter word too."""
    t = lo + tl.arange(0, BLOCK)
    m = t < hi
    owner = tl.load(batch_ids + t, mask=m, other=0)
    prev = tl.load(batch_ids + t - 1, mask=m & (t > lo), other=0)
    run_start = m & ((t == lo) | (owner != prev))
    run_first = tl.associative_scan(tl.where(run_start, t, 0), 0, _running_max)
    lead = m & (run_start | ((t - run_first) % WALK_ROWS == 0))
    # a lead's piece runs to the next lead
    after = t[None, :] > t[:, None]
    end = tl.min(tl.where(lead[None, :] & after, t[None, :], hi), 1)
    pos = _walked_2(V_SRC, V_SLOT, t, m, V_COLUMNS, V_MAXPOS)
    bound = ((pos + 1) // RATIO).to(tl.int32)
    # a row's share: its request's largest bound decides the split
    same = (owner[None, :] == owner[:, None]) & m[None, :]
    whole = tl.max(tl.where(same, bound[None, :], 0), 1)
    q = (whole + TP * SPLIT_UNIT - 1) // (TP * SPLIT_UNIT) * SPLIT_UNIT
    # ``index_plan.split_gains``: a split keeps the levels, or the step is wide
    keeps = _tree_depth(q, SEG, FAN) + 1 <= _tree_depth(whole, SEG, FAN)
    gains = keeps | (hi - lo >= SPLIT_DEEP_ROWS)
    split = (whole > SPLIT_FROM) & gains & SPLIT
    col0 = tl.where(split, rank * q, 0)
    cols = tl.where(split, tl.minimum(tl.maximum(bound - col0, 0), q), bound)
    # ``index_plan.prefilter_step``: the step's longest row
    longest = tl.max(tl.where(m, bound, 0), 0)
    segs = (longest + SEG - 1) // SEG
    block_segs = ((longest + BLOCK_ROWS - 1) // BLOCK_ROWS + SEG - 1) // SEG
    prefilter = (
        (longest <= PREFILTER_COLS)
        | ((segs > 1) & (block_segs <= 1))
        | ((hi - lo) * segs > CTAS)
        | (longest > PREFILTER_LONG)
    )
    if part == 0:
        share = (SHARE0 + t) * 4
        tl.store(plan + share, col0, mask=m)
        tl.store(plan + share + 1, cols | (split.to(tl.int32) << SPLIT_BIT), mask=m)
        for w in tl.static_range(2, 4):
            tl.store(plan + share + w, 0, mask=m & (share + w != PREFILTER_AT))
        tl.store(plan + PREFILTER_AT, prefilter.to(tl.int32))
    inside = (t[None, :] >= t[:, None]) & (t[None, :] < end[:, None])
    top = tl.max(tl.where(inside, bound[None, :], 0), 1)
    top_cols = tl.max(tl.where(inside, cols[None, :], 0), 1)
    need = tl.where(lead & (top > TOPK), (top_cols + CHUNK - 1) // CHUNK, 0)
    first_chunk = col0 // CHUNK
    # the narrowest width a chunk run that leaves every piece a task fits in CTAS
    total = tl.sum(need, 0)
    width = tl.maximum((total + CTAS - 1) // CTAS, 1)
    while tl.sum((need + width - 1) // width, 0) > CTAS:
        width += 1
    k = (need + width - 1) // width
    first = tl.cumsum(k, 0) - k
    # this part's CTA rows of the task table
    cta = part * PART_CTAS + tl.arange(0, PART_CTAS)
    s = cta[:, None]
    hit = (s >= first[None, :]) & (s < (first + k)[None, :])
    task_lead = tl.sum(tl.where(hit, t[None, :], 0), 1)
    task_span = tl.sum(tl.where(hit, (end - t)[None, :], 0), 1)
    task_need = tl.sum(tl.where(hit, need[None, :], 0), 1)
    task_k = tl.maximum(tl.sum(tl.where(hit, k[None, :], 0), 1), 1)
    task_chunk = tl.sum(tl.where(hit, first_chunk[None, :], 0), 1)
    i = cta - tl.sum(tl.where(hit, first[None, :], 0), 1)
    live = tl.sum(hit.to(tl.int32), 1) > 0
    row = plan + cta * 4
    tl.store(row, tl.where(live, task_lead, 0))
    tl.store(row + 1, tl.where(live, task_span, 0))
    tl.store(row + 2, tl.where(live, task_chunk + i * task_need // task_k, 0))
    tl.store(row + 3, tl.where(live, task_chunk + (i + 1) * task_need // task_k, 0))


@triton.jit
def _step_meta_at_2(
    WORK,
    batch_ids,
    slots,
    positions,
    ring_rel,
    key_meta,
    walk_plans,
    walk_lo,
    walk_hi,
    table_stride,
    slot_rows,
    ring_slots,
    window_size,
    n,
    rank,
    V_SRC,
    V_SLOT,
    WORDS: tl.constexpr,
    RATIOS: tl.constexpr,
    TP: tl.constexpr,
    SPLITS: tl.constexpr,
    CTAS: tl.constexpr,
    PARTS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    SPLIT_BIT: tl.constexpr,
    SPLIT_DEEP_ROWS: tl.constexpr,
    SEG: tl.constexpr,
    FAN: tl.constexpr,
    PREFILTER_COLS: tl.constexpr,
    PREFILTER_LONG: tl.constexpr,
    SHARE0: tl.constexpr,
    PREFILTER_AT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    # program 0 the per-token integers; programs 1 + r PARTS .. ratio r's walk
    # plan, each its CTAS / PARTS rows of the task table
    # (program 0's -1 would divide to ratio 0 too: integer division truncates)
    walk = WORK - 1
    for r in tl.static_range(len(RATIOS)):
        if (walk >= r * PARTS) & (walk < (r + 1) * PARTS):
            _walk_plan_2(
                walk_plans,
                batch_ids,
                positions,
                walk_lo,
                walk_hi,
                rank,
                walk % PARTS,
                RATIOS[r],
                TP,
                SPLITS[r],
                CTAS,
                CTAS // PARTS,
                WALK_ROWS,
                TOPK,
                CHUNK,
                SPLIT_FROM,
                SPLIT_UNIT,
                SPLIT_BIT,
                SPLIT_DEEP_ROWS,
                SEG,
                FAN,
                PREFILTER_COLS,
                PREFILTER_LONG,
                SHARE0,
                PREFILTER_AT,
                BLOCK_ROWS,
                BLOCK,
                V_SRC,
                V_SLOT,
                V_COLUMNS,
                V_MAXPOS,
            )
    if WORK == 0:
        i = tl.arange(0, BLOCK)
        m = i < n
        batch = tl.load(batch_ids + i, mask=m, other=-1).to(tl.int64)
        live = batch >= 0
        row = tl.maximum(batch, 0)
        slot = tl.load(slots + row, mask=m, other=0).to(tl.int64)
        pos = _walked_2(V_SRC, V_SLOT, i, m, V_COLUMNS, V_MAXPOS)
        # the bf16 pool's WindowParams: slot * slot_rows + pos % ring_slots; -1 a pad
        rel = slot * slot_rows + pos % ring_slots
        tl.store(ring_rel + i, tl.where(live, rel, -1).to(tl.int32), mask=m)
        # the original index build's (indices._indices) integers for a decode
        first = tl.maximum(pos - window_size + 1, 0)
        count = tl.where(live, pos + 1 - first, 0)
        tl.store(key_meta + i * WORDS, first.to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 1, count.to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 2, (row * table_stride).to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 3, (slot * slot_rows).to(tl.int32), mask=m)


@triton.jit
def _groups_at(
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
):
    work = WORK
    h = work // 768
    task = work % 768
    t = task // 128
    k = task % 128
    swa = SWA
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


@triton.jit
def _pages_at_1(
    WORK,
    PAGE,
    SAFETABLE,
    CAP,
    BAD,
    V_SRC,
    V_SLOT,
    PAGES: tl.constexpr,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    TILES: tl.constexpr = (COLS + 255) // 256
    row = WORK // TILES
    tile = WORK % TILES
    indices = tile * 256 + tl.arange(0, 256)
    present = indices < COLS
    needed = indices * 64 < _visible_1(V_SRC, V_SLOT, row, V_COLUMNS, V_MAXPOS)
    page = tl.load(PAGE + row * STRIDE + indices, mask=present, other=0)
    valid = (page >= 0) & (page < PAGES)
    tl.store(SAFETABLE + row * COLS + indices, tl.where(valid, page, 0), mask=present)
    tl.store(
        BAD + row * TILES + tile, tl.max((present & needed & (~valid)).to(tl.int32), 0)
    )


@triton.jit
def _walk_plan_1(
    plan,
    batch_ids,
    positions,
    lo,
    hi,
    rank,
    part,
    RATIO: tl.constexpr,
    TP: tl.constexpr,
    SPLIT: tl.constexpr,
    CTAS: tl.constexpr,
    PART_CTAS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    SPLIT_BIT: tl.constexpr,
    SPLIT_DEEP_ROWS: tl.constexpr,
    SEG: tl.constexpr,
    FAN: tl.constexpr,
    PREFILTER_COLS: tl.constexpr,
    PREFILTER_LONG: tl.constexpr,
    SHARE0: tl.constexpr,
    PREFILTER_AT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    V_SRC,
    V_SLOT,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    """``index_plan.fill_walk_plan`` over ``index_plan.walk_pieces`` of rows lo
    .. hi, each row's bound its visible columns at ``RATIO`` and its share on
    ``rank`` (``index_plan.row_shares``; ``SPLIT``: ``index_plan.splits``):
    ``plan`` [CTAS + rows, 4] gets a (lead, span, ch0, ch1) a task, piece after
    piece, zeros past the last, then from row ``SHARE0`` a row's (first column,
    ``share_word``, 0, 0), and word ``PREFILTER_AT`` the step's
    ``index_plan.prefilter_step`` (``index_plan.fill_shares``). Program
    ``part`` writes the tasks of CTAs part PART_CTAS .. (part + 1) PART_CTAS,
    part 0 the shares and the prefilter word too."""
    t = lo + tl.arange(0, BLOCK)
    m = t < hi
    owner = tl.load(batch_ids + t, mask=m, other=0)
    prev = tl.load(batch_ids + t - 1, mask=m & (t > lo), other=0)
    run_start = m & ((t == lo) | (owner != prev))
    run_first = tl.associative_scan(tl.where(run_start, t, 0), 0, _running_max)
    lead = m & (run_start | ((t - run_first) % WALK_ROWS == 0))
    # a lead's piece runs to the next lead
    after = t[None, :] > t[:, None]
    end = tl.min(tl.where(lead[None, :] & after, t[None, :], hi), 1)
    pos = _walked_1(V_SRC, V_SLOT, t, m, V_COLUMNS, V_MAXPOS)
    bound = ((pos + 1) // RATIO).to(tl.int32)
    # a row's share: its request's largest bound decides the split
    same = (owner[None, :] == owner[:, None]) & m[None, :]
    whole = tl.max(tl.where(same, bound[None, :], 0), 1)
    q = (whole + TP * SPLIT_UNIT - 1) // (TP * SPLIT_UNIT) * SPLIT_UNIT
    # ``index_plan.split_gains``: a split keeps the levels, or the step is wide
    keeps = _tree_depth(q, SEG, FAN) + 1 <= _tree_depth(whole, SEG, FAN)
    gains = keeps | (hi - lo >= SPLIT_DEEP_ROWS)
    split = (whole > SPLIT_FROM) & gains & SPLIT
    col0 = tl.where(split, rank * q, 0)
    cols = tl.where(split, tl.minimum(tl.maximum(bound - col0, 0), q), bound)
    # ``index_plan.prefilter_step``: the step's longest row
    longest = tl.max(tl.where(m, bound, 0), 0)
    segs = (longest + SEG - 1) // SEG
    block_segs = ((longest + BLOCK_ROWS - 1) // BLOCK_ROWS + SEG - 1) // SEG
    prefilter = (
        (longest <= PREFILTER_COLS)
        | ((segs > 1) & (block_segs <= 1))
        | ((hi - lo) * segs > CTAS)
        | (longest > PREFILTER_LONG)
    )
    if part == 0:
        share = (SHARE0 + t) * 4
        tl.store(plan + share, col0, mask=m)
        tl.store(plan + share + 1, cols | (split.to(tl.int32) << SPLIT_BIT), mask=m)
        for w in tl.static_range(2, 4):
            tl.store(plan + share + w, 0, mask=m & (share + w != PREFILTER_AT))
        tl.store(plan + PREFILTER_AT, prefilter.to(tl.int32))
    inside = (t[None, :] >= t[:, None]) & (t[None, :] < end[:, None])
    top = tl.max(tl.where(inside, bound[None, :], 0), 1)
    top_cols = tl.max(tl.where(inside, cols[None, :], 0), 1)
    need = tl.where(lead & (top > TOPK), (top_cols + CHUNK - 1) // CHUNK, 0)
    first_chunk = col0 // CHUNK
    # the narrowest width a chunk run that leaves every piece a task fits in CTAS
    total = tl.sum(need, 0)
    width = tl.maximum((total + CTAS - 1) // CTAS, 1)
    while tl.sum((need + width - 1) // width, 0) > CTAS:
        width += 1
    k = (need + width - 1) // width
    first = tl.cumsum(k, 0) - k
    # this part's CTA rows of the task table
    cta = part * PART_CTAS + tl.arange(0, PART_CTAS)
    s = cta[:, None]
    hit = (s >= first[None, :]) & (s < (first + k)[None, :])
    task_lead = tl.sum(tl.where(hit, t[None, :], 0), 1)
    task_span = tl.sum(tl.where(hit, (end - t)[None, :], 0), 1)
    task_need = tl.sum(tl.where(hit, need[None, :], 0), 1)
    task_k = tl.maximum(tl.sum(tl.where(hit, k[None, :], 0), 1), 1)
    task_chunk = tl.sum(tl.where(hit, first_chunk[None, :], 0), 1)
    i = cta - tl.sum(tl.where(hit, first[None, :], 0), 1)
    live = tl.sum(hit.to(tl.int32), 1) > 0
    row = plan + cta * 4
    tl.store(row, tl.where(live, task_lead, 0))
    tl.store(row + 1, tl.where(live, task_span, 0))
    tl.store(row + 2, tl.where(live, task_chunk + i * task_need // task_k, 0))
    tl.store(row + 3, tl.where(live, task_chunk + (i + 1) * task_need // task_k, 0))


@triton.jit
def _step_meta_at_1(
    WORK,
    batch_ids,
    slots,
    positions,
    ring_rel,
    key_meta,
    walk_plans,
    walk_lo,
    walk_hi,
    table_stride,
    slot_rows,
    ring_slots,
    window_size,
    n,
    rank,
    V_SRC,
    V_SLOT,
    WORDS: tl.constexpr,
    RATIOS: tl.constexpr,
    TP: tl.constexpr,
    SPLITS: tl.constexpr,
    CTAS: tl.constexpr,
    PARTS: tl.constexpr,
    WALK_ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    SPLIT_UNIT: tl.constexpr,
    SPLIT_BIT: tl.constexpr,
    SPLIT_DEEP_ROWS: tl.constexpr,
    SEG: tl.constexpr,
    FAN: tl.constexpr,
    PREFILTER_COLS: tl.constexpr,
    PREFILTER_LONG: tl.constexpr,
    SHARE0: tl.constexpr,
    PREFILTER_AT: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    # program 0 the per-token integers; programs 1 + r PARTS .. ratio r's walk
    # plan, each its CTAS / PARTS rows of the task table
    # (program 0's -1 would divide to ratio 0 too: integer division truncates)
    walk = WORK - 1
    for r in tl.static_range(len(RATIOS)):
        if (walk >= r * PARTS) & (walk < (r + 1) * PARTS):
            _walk_plan_1(
                walk_plans,
                batch_ids,
                positions,
                walk_lo,
                walk_hi,
                rank,
                walk % PARTS,
                RATIOS[r],
                TP,
                SPLITS[r],
                CTAS,
                CTAS // PARTS,
                WALK_ROWS,
                TOPK,
                CHUNK,
                SPLIT_FROM,
                SPLIT_UNIT,
                SPLIT_BIT,
                SPLIT_DEEP_ROWS,
                SEG,
                FAN,
                PREFILTER_COLS,
                PREFILTER_LONG,
                SHARE0,
                PREFILTER_AT,
                BLOCK_ROWS,
                BLOCK,
                V_SRC,
                V_SLOT,
                V_COLUMNS,
                V_MAXPOS,
            )
    if WORK == 0:
        i = tl.arange(0, BLOCK)
        m = i < n
        batch = tl.load(batch_ids + i, mask=m, other=-1).to(tl.int64)
        live = batch >= 0
        row = tl.maximum(batch, 0)
        slot = tl.load(slots + row, mask=m, other=0).to(tl.int64)
        pos = _walked_1(V_SRC, V_SLOT, i, m, V_COLUMNS, V_MAXPOS)
        # the bf16 pool's WindowParams: slot * slot_rows + pos % ring_slots; -1 a pad
        rel = slot * slot_rows + pos % ring_slots
        tl.store(ring_rel + i, tl.where(live, rel, -1).to(tl.int32), mask=m)
        # the original index build's (indices._indices) integers for a decode
        first = tl.maximum(pos - window_size + 1, 0)
        count = tl.where(live, pos + 1 - first, 0)
        tl.store(key_meta + i * WORDS, first.to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 1, count.to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 2, (row * table_stride).to(tl.int32), mask=m)
        tl.store(key_meta + i * WORDS + 3, (slot * slot_rows).to(tl.int32), mask=m)


@triton.jit
def _two(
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
    P_PAGE,
    P_SAFETABLE,
    P_CAP,
    P_BAD,
    M_batch_ids,
    M_slots,
    M_positions,
    M_ring_rel,
    M_key_meta,
    M_walk_plans,
    M_walk_lo,
    M_walk_hi,
    M_table_stride,
    M_slot_rows,
    M_ring_slots,
    M_window_size,
    M_n,
    M_rank,
    V_SRC,
    V_SLOT,
    W_NPAGE: tl.constexpr,
    W_B: tl.constexpr,
    W_STRIDE: tl.constexpr,
    W_MAXPOS: tl.constexpr,
    W_LAYERS_: tl.constexpr,
    W_ROWS_: tl.constexpr,
    W_N: tl.constexpr,
    R_NREQ: tl.constexpr,
    R_RING: tl.constexpr,
    R_RECORDS: tl.constexpr,
    R_KEYS: tl.constexpr,
    R_COLUMNS: tl.constexpr,
    R_MAXPOS: tl.constexpr,
    R_RECORD: tl.constexpr,
    R_N: tl.constexpr,
    P_PAGES: tl.constexpr,
    P_STRIDE: tl.constexpr,
    P_COLS: tl.constexpr,
    P_N: tl.constexpr,
    M_WORDS: tl.constexpr,
    M_RATIOS: tl.constexpr,
    M_TP: tl.constexpr,
    M_SPLITS: tl.constexpr,
    M_CTAS: tl.constexpr,
    M_PARTS: tl.constexpr,
    M_WALK_ROWS: tl.constexpr,
    M_TOPK: tl.constexpr,
    M_CHUNK: tl.constexpr,
    M_SPLIT_FROM: tl.constexpr,
    M_SPLIT_UNIT: tl.constexpr,
    M_SPLIT_BIT: tl.constexpr,
    M_SPLIT_DEEP_ROWS: tl.constexpr,
    M_SEG: tl.constexpr,
    M_FAN: tl.constexpr,
    M_PREFILTER_COLS: tl.constexpr,
    M_PREFILTER_LONG: tl.constexpr,
    M_SHARE0: tl.constexpr,
    M_PREFILTER_AT: tl.constexpr,
    M_BLOCK_ROWS: tl.constexpr,
    M_BLOCK: tl.constexpr,
    M_N: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + W_N):
        h = (work - (0)) // 768
        swa = W_SWAS[0]
        for j in tl.static_range(1, W_LAYERS_):
            swa = tl.where(h == j, W_SWAS[j], swa)
        _windows_at(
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
            V_SRC,
            V_SLOT,
            W_NPAGE,
            W_B,
            W_STRIDE,
            W_MAXPOS,
            W_LAYERS_,
            W_ROWS_,
            V_COLUMNS,
            V_MAXPOS,
        )
    if (work >= W_N) & (work < W_N + R_N):
        _rows_at(
            work - (W_N),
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
    if (work >= W_N + R_N) & (work < W_N + R_N + P_N):
        _pages_at_2(
            work - (W_N + R_N),
            P_PAGE,
            P_SAFETABLE,
            P_CAP,
            P_BAD,
            V_SRC,
            V_SLOT,
            P_PAGES,
            P_STRIDE,
            P_COLS,
            V_COLUMNS,
            V_MAXPOS,
        )
    if (work >= W_N + R_N + P_N) & (work < W_N + R_N + P_N + M_N):
        _step_meta_at_2(
            work - (W_N + R_N + P_N),
            M_batch_ids,
            M_slots,
            M_positions,
            M_ring_rel,
            M_key_meta,
            M_walk_plans,
            M_walk_lo,
            M_walk_hi,
            M_table_stride,
            M_slot_rows,
            M_ring_slots,
            M_window_size,
            M_n,
            M_rank,
            V_SRC,
            V_SLOT,
            M_WORDS,
            M_RATIOS,
            M_TP,
            M_SPLITS,
            M_CTAS,
            M_PARTS,
            M_WALK_ROWS,
            M_TOPK,
            M_CHUNK,
            M_SPLIT_FROM,
            M_SPLIT_UNIT,
            M_SPLIT_BIT,
            M_SPLIT_DEEP_ROWS,
            M_SEG,
            M_FAN,
            M_PREFILTER_COLS,
            M_PREFILTER_LONG,
            M_SHARE0,
            M_PREFILTER_AT,
            M_BLOCK_ROWS,
            M_BLOCK,
            V_COLUMNS,
            V_MAXPOS,
        )


@triton.jit
def _one(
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
    P_PAGE,
    P_SAFETABLE,
    P_CAP,
    P_BAD,
    M_batch_ids,
    M_slots,
    M_positions,
    M_ring_rel,
    M_key_meta,
    M_walk_plans,
    M_walk_lo,
    M_walk_hi,
    M_table_stride,
    M_slot_rows,
    M_ring_slots,
    M_window_size,
    M_n,
    M_rank,
    V_SRC,
    V_SLOT,
    G_NPAGE: tl.constexpr,
    G_B: tl.constexpr,
    G_STRIDE: tl.constexpr,
    G_MAXPOS: tl.constexpr,
    G_RECORDS: tl.constexpr,
    G_COLUMNS: tl.constexpr,
    G_LAYERS_: tl.constexpr,
    G_ROWS_: tl.constexpr,
    G_STATUS_: tl.constexpr,
    G_N: tl.constexpr,
    P_PAGES: tl.constexpr,
    P_STRIDE: tl.constexpr,
    P_COLS: tl.constexpr,
    P_N: tl.constexpr,
    M_WORDS: tl.constexpr,
    M_RATIOS: tl.constexpr,
    M_TP: tl.constexpr,
    M_SPLITS: tl.constexpr,
    M_CTAS: tl.constexpr,
    M_PARTS: tl.constexpr,
    M_WALK_ROWS: tl.constexpr,
    M_TOPK: tl.constexpr,
    M_CHUNK: tl.constexpr,
    M_SPLIT_FROM: tl.constexpr,
    M_SPLIT_UNIT: tl.constexpr,
    M_SPLIT_BIT: tl.constexpr,
    M_SPLIT_DEEP_ROWS: tl.constexpr,
    M_SEG: tl.constexpr,
    M_FAN: tl.constexpr,
    M_PREFILTER_COLS: tl.constexpr,
    M_PREFILTER_LONG: tl.constexpr,
    M_SHARE0: tl.constexpr,
    M_PREFILTER_AT: tl.constexpr,
    M_BLOCK_ROWS: tl.constexpr,
    M_BLOCK: tl.constexpr,
    M_N: tl.constexpr,
    V_COLUMNS: tl.constexpr,
    V_MAXPOS: tl.constexpr,
):
    work = tl.program_id(0)
    if (work >= 0) & (work < 0 + G_N):
        h = (work - (0)) // 768
        swa = G_SWAS[0]
        for j in tl.static_range(1, G_LAYERS_):
            swa = tl.where(h == j, G_SWAS[j], swa)
        _groups_at(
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
        )
    if (work >= G_N) & (work < G_N + P_N):
        _pages_at_1(
            work - (G_N),
            P_PAGE,
            P_SAFETABLE,
            P_CAP,
            P_BAD,
            V_SRC,
            V_SLOT,
            P_PAGES,
            P_STRIDE,
            P_COLS,
            V_COLUMNS,
            V_MAXPOS,
        )
    if (work >= G_N + P_N) & (work < G_N + P_N + M_N):
        _step_meta_at_1(
            work - (G_N + P_N),
            M_batch_ids,
            M_slots,
            M_positions,
            M_ring_rel,
            M_key_meta,
            M_walk_plans,
            M_walk_lo,
            M_walk_hi,
            M_table_stride,
            M_slot_rows,
            M_ring_slots,
            M_window_size,
            M_n,
            M_rank,
            V_SRC,
            V_SLOT,
            M_WORDS,
            M_RATIOS,
            M_TP,
            M_SPLITS,
            M_CTAS,
            M_PARTS,
            M_WALK_ROWS,
            M_TOPK,
            M_CHUNK,
            M_SPLIT_FROM,
            M_SPLIT_UNIT,
            M_SPLIT_BIT,
            M_SPLIT_DEEP_ROWS,
            M_SEG,
            M_FAN,
            M_PREFILTER_COLS,
            M_PREFILTER_LONG,
            M_SHARE0,
            M_PREFILTER_AT,
            M_BLOCK_ROWS,
            M_BLOCK,
            V_COLUMNS,
            V_MAXPOS,
        )


@triton.jit
def _window_at(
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
):
    pid = WORK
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


@triton.jit
def _lead_at(WORK, SRC, DST, BAD, WIDTH: tl.constexpr):
    """Copy lane 0 of an HC embedding; flag a row whose four lanes differ."""
    t = WORK // 5
    tile = WORK % 5
    col = tile * 1024 + tl.arange(0, 1024)
    base = SRC + t * 4 * WIDTH + col
    x = tl.load(base)
    bad = tl.full((), 0, tl.int32)
    for h in tl.static_range(1, 4):
        y = tl.load(base + h * WIDTH)
        same = x.to(tl.float32) == y.to(tl.float32)
        bad = bad | tl.max((~same).to(tl.int32), 0)
    tl.store(DST + t * WIDTH + col, x)
    tl.store(BAD + t * 5 + tile, bad)


@triton.jit
def _spans(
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
):
    """Work item h * span + w: item w of layer h's ``_window``, its table and status
    plane apart from the others'; past them ``_lead``'s."""
    span: tl.constexpr = N * (128 if N == 6 else 192)
    work = tl.program_id(0)
    if work < LAYERS_ * span:
        h = work // span
        swa = SWAS[0]
        for j in tl.static_range(1, LAYERS_):
            swa = tl.where(h == j, SWAS[j], swa)
        _window_at(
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
            BAD + h * span,
            SEEN,
            N,
            B,
            P,
            STRIDE,
            LIMIT,
            False,
            True,
        )
    if WIDTH > 0:
        if work >= LAYERS_ * span:
            _lead_at(work - LAYERS_ * span, SRC, DST, MIXED, WIDTH)


@triton.jit
def _land(EVERY, HIDDEN, PACKED):
    """Gathered rows [rows, 4 x 5120]: the normed part and the three taps, each to its own buffer."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * 1024 + tl.arange(0, 1024)
    x = tl.load(EVERY + row * 20480 + col)
    if tile < 5:
        tl.store(HIDDEN + row * 5120 + col, x)
    else:
        tl.store(PACKED + row * 15360 + col - 5120, x)


NAMES = {
    "_windows": (
        "SWAS",
        "SLOT",
        "IDS",
        "LEN",
        "POS",
        "VIS",
        "CUR",
        "NEXT",
        "OWN",
        "SHARED",
        "SEL",
        "REL",
        "ABS",
        "META",
        "BOUND",
        "BAD",
        "NPAGE",
        "B",
        "STRIDE",
        "MAXPOS",
        "LAYERS_",
        "ROWS_",
    ),
    "_rows": (
        "REQ",
        "RAW",
        "ILOC",
        "POS",
        "BOUND",
        "CL",
        "SL",
        "SLOTS",
        "RO",
        "LO",
        "IO",
        "VIS",
        "WP",
        "FLAGS",
        "ERR",
        "SEEN",
        "NREQ",
        "RING",
        "RECORDS",
        "KEYS",
        "COLUMNS",
        "MAXPOS",
        "RECORD",
    ),
    "_checked_pages": ("PAGE", "SAFETABLE", "CAP", "BAD", "PAGES", "STRIDE", "COLS"),
    "_step_meta_kernel": (
        "batch_ids",
        "slots",
        "positions",
        "ring_rel",
        "key_meta",
        "walk_plans",
        "walk_lo",
        "walk_hi",
        "table_stride",
        "slot_rows",
        "ring_slots",
        "window_size",
        "n",
        "rank",
        "WORDS",
        "RATIOS",
        "TP",
        "SPLITS",
        "CTAS",
        "PARTS",
        "WALK_ROWS",
        "TOPK",
        "CHUNK",
        "SPLIT_FROM",
        "SPLIT_UNIT",
        "SPLIT_BIT",
        "SPLIT_DEEP_ROWS",
        "SEG",
        "FAN",
        "PREFILTER_COLS",
        "PREFILTER_LONG",
        "SHARE0",
        "PREFILTER_AT",
        "BLOCK_ROWS",
        "BLOCK",
    ),
    "_groups": (
        "SWAS",
        "SLOT",
        "IDS",
        "LEN",
        "POS",
        "RAW",
        "ILOC",
        "BOUND_IN",
        "CAP",
        "CUR",
        "OWN",
        "SHARED",
        "SEL",
        "REL",
        "ABS",
        "META",
        "BOUND",
        "LO",
        "IO",
        "VIS",
        "WP",
        "SEEN",
        "FLAGS",
        "BAD",
        "ERR",
        "NPAGE",
        "B",
        "STRIDE",
        "MAXPOS",
        "RECORDS",
        "COLUMNS",
        "LAYERS_",
        "ROWS_",
        "STATUS_",
    ),
    "_window": (
        "SWA",
        "OUT",
        "IDS",
        "LEN",
        "SLOT",
        "POS",
        "CUR",
        "TAB",
        "SEL",
        "META",
        "REL",
        "ABS",
        "BAD",
        "SEEN",
        "N",
        "B",
        "P",
        "STRIDE",
        "LIMIT",
        "PRIVATE",
        "RECORD",
    ),
    "_lead": ("SRC", "DST", "BAD", "WIDTH"),
}
WRITES = {
    "_windows": ("OWN", "SHARED", "SEL", "REL", "ABS", "META", "BOUND", "BAD"),
    "_rows": ("RO", "LO", "IO", "VIS", "WP", "FLAGS", "ERR", "SEEN"),
    "_checked_pages": ("SAFETABLE", "BAD"),
    "_step_meta_kernel": ("ring_rel", "key_meta", "walk_plans"),
    "_groups": (
        "OWN",
        "SHARED",
        "SEL",
        "REL",
        "ABS",
        "META",
        "BOUND",
        "LO",
        "IO",
        "VIS",
        "WP",
        "SEEN",
        "FLAGS",
        "BAD",
        "ERR",
    ),
    "_window": ("TAB", "SEL", "META", "REL", "ABS", "BAD", "SEEN"),
    "_lead": ("DST", "BAD"),
}
