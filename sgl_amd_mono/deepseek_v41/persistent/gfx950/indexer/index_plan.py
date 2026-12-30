# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 68506823, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/index_plan.py (the FP4 plane's parts), by way of
# sgl-project/sglang#43984 at 134919476c
"""The FP4 scorer's tasks of a step, defined once.

The kernel calls these on traced Int32 and the CPU test on Python ints, so the test checks what
the kernel runs; only non-negative operands reach ``//`` and ``%``, where Python's floor and the
device's truncation agree. A token's ``bound`` is the columns its scorer may read.
"""

from sgl_amd_mono.common.plan import cdiv, sel

CHUNK = 128  # columns a score task: 16 tiles of 8 rows
TOPK = 512
TOPK_BLOCKS = 2048
BLOCK_ROWS = 8  # a candidate block, and an index tile (an FP4 plane's page)
STEP = 64  # keys an FP4 walk step: a wave's 4 MFMA tiles, 8 pages
WALK_ROWS = 6  # query rows an FP4 walk scores off each key load
HEADS = 32  # the indexer's heads (``index_n_heads``)
DIM = 128  # an index head's dims (``index_head_dim``)


def scored(bound):
    """Whether the scorer runs for a token.

    At ``bound <= TOPK`` SGLang's top-k takes every column and reads no logits."""
    return bound > TOPK


def score_chunks(bound):
    """A token's scored chunks; chunk ch covers columns [CHUNK ch, CHUNK (ch + 1))."""
    return sel(scored(bound), cdiv(bound, CHUNK), 0)


def chunks(bound):
    """Chunks covering ``bound`` columns, scored or not (a row's ISF cells)."""
    return cdiv(bound, CHUNK)


# The in-layer selection (``select_stage``) is a tree a token (ROCm/ATOM 55f811b4c
# ``index_plan``). Level 0: segment j of SEG columns -> its top-TOPK list (a token with no
# column still one empty list, so its row is written). Level l > 0: list j merges the level
# l - 1 lists [FAN j, FAN (j + 1)), laid end to end: every list but a level's last holds
# exactly TOPK valid entries, so the merged input is dense and in column order. A winner is
# in its own list's top-TOPK, so each level keeps every winner; the tree ends at one list.
SEG = 8192  # columns a level-0 select ranks: 32 keys a thread
FAN = SEG // TOPK


def _imin(a, b):
    return sel(a < b, a, b)


def _imax(a, b):
    return sel(a > b, a, b)


def segments(bound):
    """A token's level-0 lists: one at least."""
    return _imax(cdiv(_imax(bound, 0), SEG), 1)


def seg_len(bound, j):
    """Columns of segment j."""
    return _imax(_imin(bound - j * SEG, SEG), 0)


def seg_chunks(bound, j):
    """(first chunk, scored chunks) of segment j: the ISF cells its select polls."""
    c0 = j * (SEG // CHUNK)
    return c0, _imax(_imin(score_chunks(bound) - c0, SEG // CHUNK), 0)


def winners(n):
    """Valid entries a top-TOPK of n values emits."""
    return _imin(_imax(n, 0), TOPK)


def lists(bound, level):
    """Lists at ``level`` (static: callers loop over levels in Python)."""
    n = segments(bound)
    for _ in range(level):
        n = cdiv(n, FAN)
    return n


def list_inputs(bound, level, j):
    """Values list j of ``level`` ranks: a segment's columns at level 0, else the valid
    entries of the lists it merges."""
    if level == 0:
        return seg_len(bound, j)
    below = lists(bound, level - 1)
    first = j * FAN
    count = _imin(below - first, FAN)
    last = first + count - 1
    return _imax(count - 1, 0) * TOPK + winners(list_inputs(bound, level - 1, last))


def level_lists(bound, level):
    """Lists a token ranks at ``level``: none once an earlier level held its answer."""
    if level == 0:
        return lists(bound, 0)
    return sel(is_final(bound, level - 1), 0, lists(bound, level))


def is_final(bound, level):
    """Is ``level``'s list the token's answer (its level has one list)?"""
    return lists(bound, level) <= 1


def levels(bound_max):
    """Merge levels a build needs for bounds up to ``bound_max`` (a Python int)."""
    level, n = 0, lists(bound_max, 0)
    while n > 1:
        n, level = cdiv(n, FAN), level + 1
    return level


def isel_layout(tokens, bound_max):
    """Byte offsets of the in-layer selection's buffer (``K2iRunner.iscr``) for ``tokens``
    rows: ISF a (token, chunk) pair, each level below the top's lists (TOPK (key, column)
    word pairs a list, a token's ``lists(bound_max, level)`` slots) and a flag pair a list."""
    out, off = {}, 0

    def put(name, nbytes):
        nonlocal off
        out[name] = off
        off += -(-nbytes // 256) * 256

    put("isf", tokens * chunks(bound_max) * 8)
    for level in range(levels(bound_max)):
        slots = lists(bound_max, level)
        put(f"il{level}", tokens * slots * TOPK * 8)
        put(f"ilf{level}", tokens * slots * 8)
    out["bytes"] = off
    return out


# a REINDEX token's chunks at most: its candidate blocks' rows
REINDEX_CHUNKS = TOPK_BLOCKS * BLOCK_ROWS // CHUNK


def reindex_split(tokens, ctas, least):
    """A REINDEX layer's tasks a token, at least ``least`` chunks each.

    Fixed by the step's width alone, so a CTA finds its task from its index with no plan."""
    return max(1, min(ctas // tokens, REINDEX_CHUNKS // least))


def reindex_chunks(i, per):
    """Chunks [ch0, ch1) of a REINDEX token's task i of ``per``."""
    return i * REINDEX_CHUNKS // per, (i + 1) * REINDEX_CHUNKS // per
