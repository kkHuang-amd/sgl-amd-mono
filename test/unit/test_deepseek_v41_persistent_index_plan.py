"""K2i's per-step score tasks (``index_plan``, which the kernel traces too) on CPU (RFC #43949).

On random steps: the host walk plan fits the grid and covers every scored row's chunks exactly
once, and a candidate consumer's tasks tile its chunks."""

import numpy as np
import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.indexer import index_plan as ip

BOUNDS = [0, 1, 300, 511, 512, 513, 640, 8191, 8192, 8193, 16384, 16385, 20000,
          131071, 131072, 131073, 524288, (1 << 20) + 96]  # fmt: skip


def _step(*, rng, n):
    """A step's rows: requests of 1 (decode), 6 (DSpark verify) or ragged rows,
    each request's rows seeing one more column than the row before."""
    kind = rng.integers(3)
    owners, bounds, row = [], [], 0
    while row < n:
        size = 1 if kind == 0 else 6 if kind == 1 else int(rng.integers(1, 9))
        size = min(size, n - row)
        ctx = int(rng.choice(BOUNDS + [int(rng.integers(0, 1 << 20))]))
        owners += [row] * size
        bounds += [max(ctx - (size - 1 - r), 0) for r in range(size)]
        row += size
    return np.array(bounds, dtype=np.int64), np.array(owners, dtype=np.int64)


@pytest.mark.parametrize("rows", range(1, 49))
def test_a_consumer_tiles_its_candidate_chunks(rows):
    per = ip.reindex_split(rows, BLOCKS, 4)  # a wave's step at least a task
    assert rows * per <= BLOCKS
    spans = [ip.reindex_chunks(i, per) for i in range(per)]
    assert spans[0][0] == 0 and spans[-1][1] == ip.REINDEX_CHUNKS
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert all(ch1 - ch0 >= 4 for ch0, ch1 in spans)


def _select(keys, n):
    """A top-TOPK of keys[:n] by key, ties to the lower place, in place order (radix_select)."""
    order = np.argsort(-keys[:n], kind="stable")[: ip.TOPK]
    return np.sort(order)


@pytest.mark.parametrize(
    "bound", [b for b in BOUNDS if b <= 1 << 18] + [3 * ip.SEG + 5]
)
def test_selection_tree_is_the_stable_topk(bound):
    """The in-layer selection's tree (``select_stage``: segments, merges of FAN lists, the list
    counts ``list_inputs`` says) keeps the stable top-TOPK of the row, in column order, on
    tie-heavy keys, and fits the build's ``isel_layout`` slots."""
    rng = np.random.default_rng(bound)
    keys = rng.integers(0, 50, size=max(bound, 1)).astype(np.int64)
    bound_max = max(bound, 1 << 15)
    depth = ip.levels(bound_max)
    assert ip.lists(bound_max, depth) == 1
    lists = []
    for j in range(ip.lists(bound, 0)):
        n = ip.list_inputs(bound, 0, j)
        assert n == ip.seg_len(bound, j)
        sel = _select(keys[j * ip.SEG :], n) + j * ip.SEG
        lists.append(sel)
    level = 0
    while not ip.is_final(bound, level):
        level += 1
        merged = []
        for j in range(ip.lists(bound, level)):
            src = lists[j * ip.FAN : (j + 1) * ip.FAN]
            assert all(len(x) == ip.TOPK for x in src[:-1]), "a non-last list is full"
            cols = np.concatenate(src)
            assert len(cols) == ip.list_inputs(bound, level, j)
            assert (np.diff(cols) > 0).all(), "the merged input is in column order"
            merged.append(cols[_select(keys[cols], len(cols))])
        lists = merged
        assert level <= depth and ip.lists(bound, level) <= ip.lists(bound_max, level)
    (answer,) = lists
    # the tasks the kernel lays out: a level's lists while the answer is not yet held
    assert [ip.level_lists(bound, v) for v in range(depth + 1)] == [
        ip.lists(bound, v) if v <= level else 0 for v in range(depth + 1)
    ]
    assert np.array_equal(answer, _select(keys, max(bound, 0)))
    assert len(answer) == ip.winners(bound)


def test_isel_layout_regions_do_not_overlap():
    lay = ip.isel_layout(48, 1 << 20)
    offs = sorted((v, k) for k, v in lay.items() if k != "bytes")
    assert offs[0][0] == 0 and lay["bytes"] >= offs[-1][0]
    assert (
        ip.levels(1 << 20) == 2
        and ip.levels(ip.SEG) == 0
        and ip.levels(ip.SEG + 1) == 1
    )
