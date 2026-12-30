# SPDX-License-Identifier: Apache-2.0
"""Fast metadata only. Do not change scoring, tie handling or either top-k."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
    CandidateBlocks,
    candidate_block_scores,
    topk_transform_paged_hip,
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/attention/dsv4/candidate_blocks_hip.py": (
        "CandidateBlocks",
        "candidate_block_scores",
        "topk_transform_paged_hip",
    ),
}


@triton.jit
def _plan2(bounds, plan, lengths, compact, TWO: tl.constexpr):
    # Whole requests, six rows per owner. One piece per request, even with padding.
    t = tl.arange(0, 8)
    a = tl.load(bounds + t, t < 6, 0)
    la = (a + 7) // 8
    tl.store(lengths + t, la, t < 6)
    tl.store(compact + t, tl.minimum(la, 2048) * 8, t < 6)
    ma = tl.max(a, 0)
    x = tl.where(ma > 512, (ma + 127) // 128, 0)
    if TWO:
        b = tl.load(bounds + 6 + t, t < 6, 0)
        lb = (b + 7) // 8
        tl.store(lengths + 6 + t, lb, t < 6)
        tl.store(compact + 6 + t, tl.minimum(lb, 2048) * 8, t < 6)
        mb = tl.max(b, 0)
        y = tl.where(mb > 512, (mb + 127) // 128, 0)
    else:
        y = 0
    # 2 * ceil(2^21 / 128) chunks at most: ceil(total/255) <= lo+1.
    # The two piecewise ceilings can add at most one task to ceil(total/w).
    lo = tl.maximum(1, (x + y + 255) // 256)
    if TWO:
        fits = (x + lo - 1) // lo + (y + lo - 1) // lo <= 256
        w = tl.where(fits, lo, lo + 1)
    else:
        w = lo
    nx = (x + w - 1) // w
    ny = (y + w - 1) // w
    j = tl.arange(0, 256)
    first = j < nx
    live = j < nx + ny
    n = tl.maximum(1, tl.where(first, nx, ny))
    need = tl.where(first, x, y)
    i = tl.where(first, j, j - nx)
    tl.store(plan + j * 4, tl.where(live & ~first, 6, 0))
    tl.store(plan + j * 4 + 1, tl.where(live, 6, 0))
    tl.store(plan + j * 4 + 2, tl.where(live, i * need // n, 0))
    tl.store(plan + j * 4 + 3, tl.where(live, (i + 1) * need // n, 0))


def metadata(bounds, plan):
    assert bounds.shape in ((6,), (12,)) and plan.shape == (256, 4)
    assert bounds.is_contiguous() and plan.is_contiguous()
    lengths, compact = torch.empty_like(bounds), torch.empty_like(bounds)
    _plan2[(1,)](bounds, plan, lengths, compact, bounds.numel() == 12, num_warps=1)
    return lengths, compact


def publish(logits, bounds, lengths, compact, zero_table):
    scores = candidate_block_scores(logits, bounds, block_size=8, fill_tail=False)
    ids = torch.empty((len(bounds), 2048), dtype=torch.int32, device=bounds.device)
    topk_transform_paged_hip(scores, lengths, None, ids, 1, None)
    return CandidateBlocks(ids, compact, zero_table, 16384, 8)
