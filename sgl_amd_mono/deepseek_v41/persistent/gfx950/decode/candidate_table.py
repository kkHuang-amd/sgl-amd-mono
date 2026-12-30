# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/model_ops/deepseek_v41/candidate_table.py
"""Score inside one layer's candidate blocks instead of masking a full width.

A request's blocks are its PAGE table, each entry `units_per_page` blocks; this
narrows them to the blocks an earlier layer kept, so a consumer scores
`topk_blocks` blocks and not a whole context.

A candidate id IS a logical block id, so the translation is block `c % units`
of the PAGE its request's column `c // units` names -- true only while a
candidate block and an index block are the same length, which is why
`V41PoolGeometry.index_block_rows` is declared rather than derived.

Candidates are valid logical blocks, ascending with a `-1` tail. Only the
newest visible block can be partly filled, and it is last if selected, so a
plain length describes the compacted visibility exactly. Selection normally
pins that block; the length remains valid if it is absent and all kept blocks
are full.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def kept_context(cand, seen, ROWS: tl.constexpr):
    """Columns a row's kept blocks `cand` (ascending, `-1` tail) cover once
    compacted, the row seeing `seen` of its own: every kept block whole but
    the last, which runs to `seen`.

    A kept block before the request's newest block is full, not the entire
    gap to `seen`. Its contribution is bounded by one block even if the pin
    was lost upstream; empty rows still have no visible columns.
    """
    live = cand >= 0
    kept = tl.sum(live.to(tl.int32), axis=0)
    last_selected = tl.max(tl.where(live, cand, -1), axis=0)
    last_span = tl.minimum(tl.maximum(seen - last_selected * ROWS, 0), ROWS)
    return tl.where(kept > 0, (kept - 1) * ROWS + last_span, 0)


@triton.jit
def _candidate_table_kernel(
    candidates,
    block_tables,
    batch_ids,
    visible,
    table,
    context,
    candidate_stride,
    page_stride,
    batch_stride,
    topk_blocks,
    UNITS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per token: translate its kept blocks, then bound them.

    A slot past the row's kept count, and every slot of a padding token (batch
    id -1, its PAGE table never read), is written as block 0 rather than left
    at `-1`: `context` stops short of it so the scorer never reads it, and a
    negative id would be a real out-of-bounds read if anything ever did.
    """
    token = tl.program_id(0)
    batch = tl.load(batch_ids + token * batch_stride)
    slots = tl.arange(0, BLOCK)
    mask = slots < topk_blocks
    cand = tl.load(candidates + token * candidate_stride + slots, mask=mask, other=-1)
    live = cand >= 0

    page = tl.load(
        block_tables + batch * page_stride + cand // UNITS,
        mask=live & (batch >= 0),
        other=0,
    )
    unit = tl.where(live & (batch >= 0), page * UNITS + cand % UNITS, 0)
    tl.store(table + token * candidate_stride + slots, unit, mask=mask)

    seen = tl.load(visible + token).to(tl.int32)
    tl.store(context + token, kept_context(cand, seen, ROWS))


def candidate_block_table(
    candidates, block_tables, batch_ids, units_per_page, visible, *, rows_per_block
):
    """`(table, context)` for scoring only the blocks `candidates` kept.

    `candidates` are each token's logical blocks, `block_tables` [B, columns]
    its request's PAGE table (`batch_ids` the token's request, -1 a padding
    token), a PAGE `units_per_page` blocks. `table` is `[tokens, topk_blocks]`
    physical block ids and `context` how far into `topk_blocks *
    rows_per_block` columns each row may read. Both are fresh allocations, so
    a caller inside a graph capture gets the address the replay will read.
    """
    tokens, topk_blocks = candidates.shape
    table = torch.empty_like(candidates)
    context = torch.empty(tokens, dtype=torch.int32, device=candidates.device)
    if tokens:
        _candidate_table_kernel[(tokens,)](
            candidates,
            block_tables,
            batch_ids,
            visible,
            table,
            context,
            candidates.stride(0),
            block_tables.stride(0),
            batch_ids.stride(0),
            topk_blocks,
            UNITS=units_per_page,
            ROWS=rows_per_block,
            BLOCK=triton.next_power_of_2(topk_blocks),
        )
    return table, context
