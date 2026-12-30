# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Host-checked metadata for w6 FULL/ratio-2. Not a decode/prefill path."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl


def workspace(device):
    def buf(n, dtype=torch.int64):
        return torch.zeros(n, device=device, dtype=dtype)

    # Selection errors and four separate quarter-reader flags for each
    # compressed winner. All metadata and sentinels are owned across replay.
    return SimpleNamespace(
        req=buf(6),
        loc=buf(6),
        iloc=buf(6),
        walk_pos=buf(6),
        bounds=buf(6, torch.int32),
        flags=buf(6, torch.bool),
        errors=buf((3, 6 * 512 * 5), torch.int32),
        owner=buf(6, torch.int32),
        batch=torch.arange(6, device=device, dtype=torch.int32),
        ring=buf(6, torch.int32),
        meta=buf((6, 4), torch.int32),
    )


def walk(info, table, plan, rank):
    """Build original ATOM device-resident split shares from actual visibility.

    A single w6 request has a common task owner. The physical scorer table,
    unlike the scheduling owner array, is indexed by the individual lead.
    """
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import (
        write_step_meta,
    )

    assert rank in range(4) and plan.dtype == torch.int32 and plan.shape[1] == 4
    assert plan.is_contiguous() and plan.shape[0] >= 262
    step = SimpleNamespace(
        batch_ids=info.owner,
        slots=info.owner,
        positions=info.walk_pos,
        block_tables=table,
    )
    write_step_meta(
        step,
        SimpleNamespace(window_size=128),
        SimpleNamespace(slot_rows=128, ring_slots=128),
        # never shared over the ranks: ``ixsel`` is the followers' table here, not a peer region
        info.ring,
        info.meta,
        {2: plan},
        (0, 6),
        tp=1,
        rank=0,
    )


@triton.jit
def _rows(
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
    t = tl.program_id(0)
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


def materialize(
    state, meta, layer, keys, slots, pos, plan_rows, device, limit, seen=None
):
    """Prepare only scalar launch metadata. No projected/selected-row copies."""
    req = meta.low_ratio_req_indices
    raw = meta.core_metadata.raw_out_loc
    idx = meta.core_metadata.c2_out_loc
    desc = meta.low_ratio_indexer_metadata(2)
    bounds = desc.compressed_seq_lens
    page = desc.page_table
    ring = state.kv_score_buffer.kv_score
    # Use precisely the owner's usable_slots. Allocator padding is variable
    # (82 rows, 8 per request on the observed pool); neither a partial last
    # ring nor any of its trailing rows is exposed through this view.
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
            (
                "C2 FP32 ring geometry",
                state.ring_size,
                tuple(ring.shape),
                str(ring.dtype),
            )
        )
    nreq = ring.numel() // (state.ring_size * 1024)
    usable = ring.view(-1, 1024).narrow(0, 0, nreq * state.ring_size)
    if usable.shape[0] != nreq * state.ring_size or usable.numel() > ring.numel():
        raise ValueError("invalid complete ring span")
    if (
        page.ndim != 2
        or page.shape[0] != 6
        or page.dtype != torch.int32
        or page.device != device
        or page.stride(1) != 1
        or not 0 < page.shape[1] <= page.stride(0) <= 32768
        or desc.compressed_page_size != 64
    ):
        raise ValueError("C2 page table")
    if layer.ratio != 2 or layer.i not in (2, 8, 14) or layer.cw is None:
        raise ValueError("not a C2 producer")
    for a in (req, raw, idx, pos, bounds, keys[3], keys[1], slots):
        if (
            a.device != device
            or a.dtype not in (torch.int32, torch.int64)
            or not a.is_contiguous()
            or a.numel() < 6
        ):
            raise ValueError("C2 input metadata extent")
    pay, scale = layer.plane
    capacity = layer.comp.shape[0] * layer.comp_block
    # Independent allocator rounding: 64 FP4 keys per page, 128 V4 records
    # per block. The smaller plane bounds shared IDs, never the larger one.
    index_rows = pay.numel() // 64
    if (
        capacity <= 0
        or capacity >= 2**30
        or pay.nbytes >= 2**32
        or capacity % 64
        or pay.numel() % 4096
        or not 0 < index_rows <= capacity
        or capacity - index_rows >= layer.comp_block
        or scale.numel() != index_rows * 4
        or layer.comp.dtype != torch.uint8
        or layer.comp.device != device
        or layer.comp.stride(1) != 1
        or layer.comp.stride(0) < layer.comp_block * 584
        or layer.comp.stride(0) % 8
    ):
        raise ValueError(
            (
                "C2 KV/index capacity",
                capacity,
                tuple(layer.comp.shape),
                layer.comp_block,
                tuple(pay.shape),
                tuple(scale.shape),
            )
        )
    for buf in (pay, scale):
        if (
            buf.device != device
            or not buf.is_contiguous()
            or buf.element_size() != 1
            or buf.data_ptr() % 16
        ):
            raise ValueError("C2 FP4 key region")
    assert nreq > 0 and 0 < limit < 2**31 and pos.numel() == slots.numel() == 6
    if plan_rows.errors.shape != (3, 15360) or not plan_rows.errors.is_contiguous():
        raise ValueError("C2 status planes")
    if seen is not None and (
        seen.shape != (6,) or seen.dtype != torch.int64 or seen.device != device
    ):
        raise ValueError("C2 replay identity")
    _rows[(6,)](
        req,
        raw,
        idx,
        pos,
        bounds,
        keys[3],
        keys[1],
        slots,
        plan_rows.req,
        plan_rows.loc,
        plan_rows.iloc,
        plan_rows.bounds,
        plan_rows.walk_pos,
        plan_rows.flags,
        plan_rows.errors,
        pos if seen is None else seen,
        nreq,
        state.ring_size,
        index_rows,
        index_rows,
        page.shape[1],
        limit,
        seen is not None,
        num_warps=4,
    )


@triton.jit
def _checked_pages(
    PAGE,
    SAFETABLE,
    CAP,
    BAD,
    PAGES: tl.constexpr,
    STRIDE: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    indices = tile * 256 + tl.arange(0, 256)
    present = indices < COLS
    needed = indices * 64 < tl.load(CAP + row)
    page = tl.load(PAGE + row * STRIDE + indices, mask=present, other=0)
    valid = (page >= 0) & (page < PAGES)
    tl.store(SAFETABLE + row * COLS + indices, tl.where(valid, page, 0), mask=present)
    tl.store(
        BAD + row * tl.num_programs(1) + tile,
        tl.max((present & needed & (~valid)).to(tl.int32), 0),
    )


def checked_pages(table, info, storage, pages, status):
    """Isolated diagnostic mapping. No device address from unvalidated metadata."""
    assert storage.shape == table.shape and storage.dtype == table.dtype == torch.int32
    assert table.shape[0] == 6 and pages > 0 and storage.is_contiguous()
    assert storage.device == table.device == status.device
    grid = (6, triton.cdiv(table.shape[1], 256))
    assert (
        status.numel() == grid[0] * grid[1]
        and status.is_contiguous()
        and status.dtype == torch.bool
    )
    _checked_pages[grid](
        table,
        storage,
        info.bounds,
        status,
        pages,
        table.stride(0),
        table.shape[1],
        num_warps=2,
    )
