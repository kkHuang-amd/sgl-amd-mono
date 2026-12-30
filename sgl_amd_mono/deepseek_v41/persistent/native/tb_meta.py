# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The programs of w4_meta, of ATOM's step_meta and of engram_rows joined into a wide step's table launch (host side: tb_live.py)."""

import triton
import triton.language as tl

from ..engram_rows import _dequant_rows, _hash_id, _owner
from .tl2_meta import _running_max, _tree_depth
from .w4_meta import _part, _tile


@triton.jit
def _walked_w(SRC, SLOT, t, m, COLUMNS: tl.constexpr, MAXPOS: tl.constexpr):
    # ``w4_meta._part``: what it stores as WALK, rows ``t`` where ``m``
    pos = tl.load(SRC + t, mask=m, other=0).to(tl.int64)
    live = tl.load(SLOT + t, mask=m, other=-1).to(tl.int64) >= 0
    seen = live & (pos >= 0) & (pos < MAXPOS) & (pos < COLUMNS)
    return tl.where(m, tl.where(seen, pos + 1, 0).to(tl.int32).to(tl.int64) - 1, 0)


@triton.jit
def _tables_at(
    WORK,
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
    work = WORK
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


@triton.jit
def _walk_plan_w(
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
    pos = _walked_w(V_SRC, V_SLOT, t, m, V_COLUMNS, V_MAXPOS)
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
def _step_meta_at_w(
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
            _walk_plan_w(
                walk_plans[r],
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
        pos = _walked_w(V_SRC, V_SLOT, i, m, V_COLUMNS, V_MAXPOS)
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
def _peer_row_at(WORK,H,hs0,hs1,hs2,T,HEADS,C0,C1,TAB,OUT,XQ,XS,IDS,POS,SLOTS,HIST,TMAP,MULT,PRIMES,OFFS,IDS_OUT,pad_id,image_token_id,mm_pad_shift,DIM:tl.constexpr,BLK:tl.constexpr,E8M0_ZERO:tl.constexpr,MX:tl.constexpr,WORLD:tl.constexpr,ROWS:tl.constexpr,QUANT:tl.constexpr,HASH:tl.constexpr,VB:tl.constexpr,N:tl.constexpr,HH:tl.constexpr,HAS_IMAGE:tl.constexpr,WRITE_IDS:tl.constexpr):  # fmt: skip
    # a (layer, token, column) row a program, from the rank that owns it: the owner's
    # bits, as SGLang's full-table gather (and its integer all-reduce) leave them
    pid = WORK.to(tl.int64)
    per = T * HEADS
    k = pid // per
    r = pid % per
    t, j = r // HEADS, r % HEADS
    c = tl.where(k == 0, C0, C1)
    if HASH:
        idx = _hash_id(
            IDS, POS, SLOTS, HIST, TMAP, MULT, PRIMES, OFFS, t, c, j, pad_id,
            image_token_id, mm_pad_shift, VB, N, HH, HAS_IMAGE,
        ).to(tl.int64)  # fmt: skip
    else:
        idx = tl.load(H + t * hs0 + c * hs1 + j * hs2).to(tl.int64)
    if WRITE_IDS:
        tl.store(IDS_OUT + pid, idx)
    owned, wb, sb = _owner(TAB, k, idx, WORLD)
    offs = tl.arange(0, DIM)
    vals = _dequant_rows(wb, sb, idx, offs, owned, DIM, BLK, E8M0_ZERO, MX)
    row = tl.where(owned, vals, 0.0).to(tl.bfloat16)
    if ROWS:
        tl.store(OUT + pid * DIM + offs, row)
    if QUANT:
        # _mxfp8_quant_rows_kernel's groups of 32 on the bf16 row (wkv's input)
        xg = tl.reshape(row.to(tl.float32), (DIM // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-30)
        scale_biased = tl.ceil(tl.log2(amax / 448.0)) + 127.0
        scale_biased = tl.minimum(tl.maximum(scale_biased, 0.0), 254.0)
        descale = tl.exp2(scale_biased - 127.0)
        xq = tl.clamp(xg / descale[:, None], -448.0, 448.0).to(XQ.dtype.element_ty)
        tl.store(XQ + pid * DIM + offs, tl.reshape(xq, (DIM,)))
        tl.store(
            XS + pid * (DIM // 32) + tl.arange(0, DIM // 32), scale_biased.to(tl.uint8)
        )


@triton.jit
def _tables_walk(
    T_SWAS,
    T_SLOT,
    T_IDS,
    T_LEN,
    T_POS,
    T_REQ,
    T_RAW,
    T_ILOC2,
    T_ILOC1,
    T_BOUND2,
    T_BOUND1,
    T_CAP2,
    T_CAP1,
    T_PAGE2,
    T_PAGE1,
    T_CUR,
    T_TABLES,
    T_REL,
    T_ABS,
    T_META,
    T_BOUND,
    T_VIS,
    T_WALK,
    T_RO,
    T_LO2,
    T_IO2,
    T_LO1,
    T_IO1,
    T_CONTEXT,
    T_FLAGS,
    T_BAD,
    T_ERR,
    T_SAFE2,
    T_SAFE1,
    T_PBAD,
    T_LO,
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
    T_FIRST: tl.constexpr,
    T_COUNT: tl.constexpr,
    T_GROUPS: tl.constexpr,
    T_G: tl.constexpr,
    T_NPAGE: tl.constexpr,
    T_B: tl.constexpr,
    T_STRIDE: tl.constexpr,
    T_MAXPOS: tl.constexpr,
    T_TOKENS: tl.constexpr,
    T_R: tl.constexpr,
    T_PART_: tl.constexpr,
    T_PAIRS: tl.constexpr,
    T_ONES: tl.constexpr,
    T_NREQ: tl.constexpr,
    T_RECORDS2: tl.constexpr,
    T_RECORDS1: tl.constexpr,
    T_PSTRIDE2: tl.constexpr,
    T_PSTRIDE1: tl.constexpr,
    T_OWN: tl.constexpr,
    T_TILES2: tl.constexpr,
    T_C2: tl.constexpr,
    T_TILES1: tl.constexpr,
    T_C1: tl.constexpr,
    T_ITEMS: tl.constexpr,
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
    M_ITEMS: tl.constexpr,
    MIX: tl.constexpr,
):
    at = tl.program_id(0)
    work = at
    own: tl.constexpr = T_ITEMS
    few: tl.constexpr = own if own < M_ITEMS else M_ITEMS
    rest: tl.constexpr = 0 if own < M_ITEMS else M_ITEMS
    if MIX:
        work = tl.where(
            at < 2 * few, tl.where(at % 2 == 0, at // 2, own + at // 2), at - rest
        )
    if work >= T_ITEMS:
        _step_meta_at_w(
            work - (T_ITEMS),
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
            T_POS,
            T_SLOT,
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
            T_TOKENS,
            T_MAXPOS,
        )
    else:
        _tables_at(
            work - (0),
            T_SWAS,
            T_SLOT,
            T_IDS,
            T_LEN,
            T_POS,
            T_REQ,
            T_RAW,
            T_ILOC2,
            T_ILOC1,
            T_BOUND2,
            T_BOUND1,
            T_CAP2,
            T_CAP1,
            T_PAGE2,
            T_PAGE1,
            T_CUR,
            T_TABLES,
            T_REL,
            T_ABS,
            T_META,
            T_BOUND,
            T_VIS,
            T_WALK,
            T_RO,
            T_LO2,
            T_IO2,
            T_LO1,
            T_IO1,
            T_CONTEXT,
            T_FLAGS,
            T_BAD,
            T_ERR,
            T_SAFE2,
            T_SAFE1,
            T_PBAD,
            T_LO,
            T_FIRST,
            T_COUNT,
            T_GROUPS,
            T_G,
            T_NPAGE,
            T_B,
            T_STRIDE,
            T_MAXPOS,
            T_TOKENS,
            T_R,
            T_PART_,
            T_PAIRS,
            T_ONES,
            T_NREQ,
            T_RECORDS2,
            T_RECORDS1,
            T_PSTRIDE2,
            T_PSTRIDE1,
            T_OWN,
            T_TILES2,
            T_C2,
            T_TILES1,
            T_C1,
        )


@triton.jit
def _step_tables(
    T_SWAS,
    T_SLOT,
    T_IDS,
    T_LEN,
    T_POS,
    T_REQ,
    T_RAW,
    T_ILOC2,
    T_ILOC1,
    T_BOUND2,
    T_BOUND1,
    T_CAP2,
    T_CAP1,
    T_PAGE2,
    T_PAGE1,
    T_CUR,
    T_TABLES,
    T_REL,
    T_ABS,
    T_META,
    T_BOUND,
    T_VIS,
    T_WALK,
    T_RO,
    T_LO2,
    T_IO2,
    T_LO1,
    T_IO1,
    T_CONTEXT,
    T_FLAGS,
    T_BAD,
    T_ERR,
    T_SAFE2,
    T_SAFE1,
    T_PBAD,
    T_LO,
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
    R_H,
    R_hs0,
    R_hs1,
    R_hs2,
    R_T,
    R_HEADS,
    R_C0,
    R_C1,
    R_TAB,
    R_OUT,
    R_XQ,
    R_XS,
    R_IDS,
    R_POS,
    R_SLOTS,
    R_HIST,
    R_TMAP,
    R_MULT,
    R_PRIMES,
    R_OFFS,
    R_IDS_OUT,
    R_pad_id,
    R_image_token_id,
    R_mm_pad_shift,
    T_FIRST: tl.constexpr,
    T_COUNT: tl.constexpr,
    T_GROUPS: tl.constexpr,
    T_G: tl.constexpr,
    T_NPAGE: tl.constexpr,
    T_B: tl.constexpr,
    T_STRIDE: tl.constexpr,
    T_MAXPOS: tl.constexpr,
    T_TOKENS: tl.constexpr,
    T_R: tl.constexpr,
    T_PART_: tl.constexpr,
    T_PAIRS: tl.constexpr,
    T_ONES: tl.constexpr,
    T_NREQ: tl.constexpr,
    T_RECORDS2: tl.constexpr,
    T_RECORDS1: tl.constexpr,
    T_PSTRIDE2: tl.constexpr,
    T_PSTRIDE1: tl.constexpr,
    T_OWN: tl.constexpr,
    T_TILES2: tl.constexpr,
    T_C2: tl.constexpr,
    T_TILES1: tl.constexpr,
    T_C1: tl.constexpr,
    T_ITEMS: tl.constexpr,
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
    M_ITEMS: tl.constexpr,
    R_DIM: tl.constexpr,
    R_BLK: tl.constexpr,
    R_E8M0_ZERO: tl.constexpr,
    R_MX: tl.constexpr,
    R_WORLD: tl.constexpr,
    R_ROWS: tl.constexpr,
    R_QUANT: tl.constexpr,
    R_HASH: tl.constexpr,
    R_VB: tl.constexpr,
    R_N: tl.constexpr,
    R_HH: tl.constexpr,
    R_HAS_IMAGE: tl.constexpr,
    R_WRITE_IDS: tl.constexpr,
    R_ITEMS: tl.constexpr,
    MIX: tl.constexpr,
):
    at = tl.program_id(0)
    work = at
    own: tl.constexpr = T_ITEMS + M_ITEMS
    few: tl.constexpr = own if own < R_ITEMS else R_ITEMS
    rest: tl.constexpr = 0 if own < R_ITEMS else R_ITEMS
    if MIX:
        work = tl.where(
            at < 2 * few, tl.where(at % 2 == 0, at // 2, own + at // 2), at - rest
        )
    if work >= T_ITEMS + M_ITEMS:
        _peer_row_at(
            work - (T_ITEMS + M_ITEMS),
            R_H,
            R_hs0,
            R_hs1,
            R_hs2,
            R_T,
            R_HEADS,
            R_C0,
            R_C1,
            R_TAB,
            R_OUT,
            R_XQ,
            R_XS,
            R_IDS,
            R_POS,
            R_SLOTS,
            R_HIST,
            R_TMAP,
            R_MULT,
            R_PRIMES,
            R_OFFS,
            R_IDS_OUT,
            R_pad_id,
            R_image_token_id,
            R_mm_pad_shift,
            R_DIM,
            R_BLK,
            R_E8M0_ZERO,
            R_MX,
            R_WORLD,
            R_ROWS,
            R_QUANT,
            R_HASH,
            R_VB,
            R_N,
            R_HH,
            R_HAS_IMAGE,
            R_WRITE_IDS,
        )
    elif work >= T_ITEMS:
        _step_meta_at_w(
            work - (T_ITEMS),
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
            T_POS,
            T_SLOT,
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
            T_TOKENS,
            T_MAXPOS,
        )
    else:
        _tables_at(
            work - (0),
            T_SWAS,
            T_SLOT,
            T_IDS,
            T_LEN,
            T_POS,
            T_REQ,
            T_RAW,
            T_ILOC2,
            T_ILOC1,
            T_BOUND2,
            T_BOUND1,
            T_CAP2,
            T_CAP1,
            T_PAGE2,
            T_PAGE1,
            T_CUR,
            T_TABLES,
            T_REL,
            T_ABS,
            T_META,
            T_BOUND,
            T_VIS,
            T_WALK,
            T_RO,
            T_LO2,
            T_IO2,
            T_LO1,
            T_IO1,
            T_CONTEXT,
            T_FLAGS,
            T_BAD,
            T_ERR,
            T_SAFE2,
            T_SAFE1,
            T_PBAD,
            T_LO,
            T_FIRST,
            T_COUNT,
            T_GROUPS,
            T_G,
            T_NPAGE,
            T_B,
            T_STRIDE,
            T_MAXPOS,
            T_TOKENS,
            T_R,
            T_PART_,
            T_PAIRS,
            T_ONES,
            T_NREQ,
            T_RECORDS2,
            T_RECORDS1,
            T_PSTRIDE2,
            T_PSTRIDE1,
            T_OWN,
            T_TILES2,
            T_C2,
            T_TILES1,
            T_C1,
        )


NAMES = {
    "T": (
        "SWAS",
        "SLOT",
        "IDS",
        "LEN",
        "POS",
        "REQ",
        "RAW",
        "ILOC2",
        "ILOC1",
        "BOUND2",
        "BOUND1",
        "CAP2",
        "CAP1",
        "PAGE2",
        "PAGE1",
        "CUR",
        "TABLES",
        "REL",
        "ABS",
        "META",
        "BOUND",
        "VIS",
        "WALK",
        "RO",
        "LO2",
        "IO2",
        "LO1",
        "IO1",
        "CONTEXT",
        "FLAGS",
        "BAD",
        "ERR",
        "SAFE2",
        "SAFE1",
        "PBAD",
        "LO",
        "FIRST",
        "COUNT",
        "GROUPS",
        "G",
        "NPAGE",
        "B",
        "STRIDE",
        "MAXPOS",
        "TOKENS",
        "R",
        "PART_",
        "PAIRS",
        "ONES",
        "NREQ",
        "RECORDS2",
        "RECORDS1",
        "PSTRIDE2",
        "PSTRIDE1",
        "OWN",
        "TILES2",
        "C2",
        "TILES1",
        "C1",
    ),
    "M": (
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
    "R": (
        "H",
        "hs0",
        "hs1",
        "hs2",
        "T",
        "HEADS",
        "C0",
        "C1",
        "TAB",
        "OUT",
        "XQ",
        "XS",
        "IDS",
        "POS",
        "SLOTS",
        "HIST",
        "TMAP",
        "MULT",
        "PRIMES",
        "OFFS",
        "IDS_OUT",
        "pad_id",
        "image_token_id",
        "mm_pad_shift",
        "DIM",
        "BLK",
        "E8M0_ZERO",
        "MX",
        "WORLD",
        "ROWS",
        "QUANT",
        "HASH",
        "VB",
        "N",
        "HH",
        "HAS_IMAGE",
        "WRITE_IDS",
    ),
}
