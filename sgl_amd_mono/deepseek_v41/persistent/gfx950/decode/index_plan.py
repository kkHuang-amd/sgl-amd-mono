# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/index_plan.py
"""Every per-step decision of which mailbox cells the indexer writes and reads,
defined once (DESIGN_v3 4.9, I3).

Each function takes a token's ``bound`` -- how many columns its scorer may read:
``step.visible[ratio]``, or the candidate table's context on a REINDEX layer --
and is called both by the kernel (on traced Int32) and by the CPU property test
(on Python ints), so the test checks what the kernel runs. Only non-negative
operands reach ``//`` and ``%``, where Python's floor and the device's
truncation agree; ``i32`` asserts the device's range on the CPU side.
"""

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.arith import sel

CHUNK = 128  # columns a score task: 16 tiles of 8 rows
SEG = 8192  # values a select task ranks: its LDS-resident keys (K2a's LDS budget)
TOPK = 512
TOPK_BLOCKS = 2048
BLOCK_ROWS = 8  # a candidate block, and an index tile (an FP4 plane's page)
STEP = 64  # keys an FP4 walk step: a wave's 4 MFMA tiles, 8 pages
WALK_ROWS = 6  # query rows an FP4 walk scores off each key load
HEADS = 32  # the indexer's heads (``index_n_heads``)
DIM = 128  # an index head's dims (``index_head_dim``)
# the selections: a token's top rows, on a candidate-producing layer its top
# blocks, and on a prefiltering FULL layer (``prefilters``) the blocks its rows
# are ranked within -- each a tree over its own bound (``kind_bound``)
KINDS = {"sel": TOPK, "blk": TOPK_BLOCKS, "bsel": TOPK}
# a prefiltering row's columns ranked: its TOPK best blocks' rows
PREFILTER_COLS = TOPK * BLOCK_ROWS


def region_kind(kind):
    """The kind whose mailbox regions a ``kind`` tree's lists go to: the
    prefilter's ("bsel") the candidate blocks' -- a FULL layer never runs a
    candidate producer's tree, and a bsel level's lists (as many as a blk
    level's: the same segments of blocks) are a quarter of its size."""
    return "blk" if kind == "bsel" else kind


def imin(a, b):
    return sel(a < b, a, b)


def imax(a, b):
    return sel(a > b, a, b)


def i32(x):
    """``x``, asserted inside the device's Int32 range when it is a Python int."""
    if isinstance(x, int):
        assert -(2**31) <= x < 2**31, x
    return x


def cdiv(a, b):
    """ceil(a / b) for a >= 0, b > 0."""
    return i32((a + b - 1) // b)


def chunks(bound):
    """Chunks of a token's columns: chunk ch covers [CHUNK ch, CHUNK (ch + 1))."""
    return cdiv(imax(bound, 0), CHUNK)


def scored(bound):
    """Does the score stage run for a token? Not while its selection is every
    column it sees (bound <= TOPK: the top-k takes them all, in column order,
    and so does the candidate-block top-k, its blocks <= TOPK_BLOCKS)."""
    return bound > TOPK


def score_chunks(bound):
    """The chunks the score stage scores for a token."""
    return sel(scored(bound), chunks(bound), 0)


def chunk_written(bound, ch):
    """Does the score stage write chunk ch's flag (and logits)?"""
    return scored(bound) & (ch * CHUNK < bound)


def segments(bound, seg=SEG):
    """Select segments of a token: segment s covers columns [seg s, seg (s + 1))."""
    return cdiv(imax(bound, 0), seg)


def seg_len(bound, s, seg=SEG):
    """Columns in segment s."""
    return imax(imin(bound - s * seg, seg), 0)


def share_chunks(any_scored, cols, s, seg=SEG):
    """The chunk flags segment s of a row's share polls, ``cols`` its columns
    (``row_shares``): ``any_scored`` the row's, by its whole bound (a split
    row's always)."""
    return sel(any_scored, cdiv(seg_len(cols, s, seg), CHUNK), 0)


def winners(n, k):
    """Valid entries a top-k of n values emits (the rest are -1)."""
    return imin(imax(n, 0), k)


# The selection is a tree. Level 0: segment s of ``seg`` values -> its top-k
# list. Level l > 0: list j merges the level l - 1 lists [FAN j, FAN (j + 1)),
# FAN = seg // k, laid end to end: every list but a level's last holds exactly
# k valid entries (its inputs held >= k), so the merged input is dense and in
# index order. A global winner is in its own list's top-k (fewer than k beat it
# there), so each level keeps every winner. The tree ends at a level of one list.
# ``seg`` is SEG but for a REINDEX row (REINDEX_SEG): its at most REINDEX_CHUNKS
# x CHUNK columns as four lists and one merge, each a quarter of SEG's keys.

# a REINDEX row's segment
REINDEX_SEG = 4096


def fan(k, seg=SEG):
    return seg // k


def lists(bound, level, k, seg=SEG):
    """Lists at ``level`` (static unroll: callers loop over levels in Python)."""
    n = segments(bound, seg)
    for _ in range(level):
        n = cdiv(n, fan(k, seg))
    return n


def list_inputs(bound, level, j, k, seg=SEG):
    """Values list j of ``level`` ranks: a segment's columns at level 0, else the
    valid entries of the lists it merges."""
    if level == 0:
        return seg_len(bound, j, seg)
    below = lists(bound, level - 1, k, seg)
    first = j * fan(k, seg)
    count = imin(below - first, fan(k, seg))
    last = first + count - 1
    return i32(imax(count - 1, 0) * k + list_valid(bound, level - 1, last, k, seg))


def list_valid(bound, level, j, k, seg=SEG):
    """Valid entries of list j at ``level``."""
    return winners(list_inputs(bound, level, j, k, seg), k)


def levels(bound_max, k, seg=SEG):
    """Merge levels a build needs for bounds up to ``bound_max`` (Python ints):
    the depth at which one list remains."""
    level, n = 0, segments(bound_max, seg)
    while n > 1:
        n = cdiv(n, fan(k, seg))
        level += 1
    return level


def per_thread(level, bound_max, k, threads, seg=SEG):
    """Values a thread holds in a ``level`` list of a build for bounds up to
    ``bound_max`` (Python ints): a segment at level 0, else the most the list
    can merge (min(lists below, FAN) x k), over ``threads`` in whole quads. A
    select's cost follows its per-thread capacity, not its inputs."""
    if level == 0:
        most = seg
    else:
        most = min(lists(bound_max, level - 1, k, seg), fan(k, seg)) * k
    return cdiv(cdiv(most, threads), 4) * 4


def is_final(bound, level, k, seg=SEG):
    """Is ``level``'s list the token's answer (one list or none): the selection
    publishes IRDY from it (a split row's share: its answer to every rank's
    merge)."""
    return lists(bound, level, k, seg) <= 1


def selected(bound, k=TOPK):
    """Valid ids in the final selection, which the attention reads as its first
    keys (the rest of the ``k`` slots are -1)."""
    return winners(bound, k)


def candidate_offset(t, ident):
    """Candidate address inside token t's row, including FULL and padding.

    A live REINDEX column is in [0, TOPK_BLOCKS * BLOCK_ROWS), so its block
    slot is unchanged. FULL history rows and negative padding may lie outside
    that range: clamp the speculative address, not the selected row. The
    caller discards the candidate value for FULL and padding.
    """
    slot = imin(imax(ident, 0) // BLOCK_ROWS, TOPK_BLOCKS - 1)
    return i32(t * TOPK_BLOCKS + slot)


def blocks(bound):
    """Candidate blocks a candidate-producing layer ranks: the blocks holding
    visible rows, the newest pinned."""
    return cdiv(imax(bound, 0), BLOCK_ROWS)


def selects_within_candidates(cols):
    """Does a candidate-producing layer's row rank only its candidate blocks'
    rows (its selection's lists reading them by block,
    ``index_score._candidate_column``)? Once its newest block is block
    ``TOPK_BLOCKS - 1`` or later; ``cols`` its bound or its
    ``candidate_bound``, the same answer. Its selection is the same for finite
    scores: every top-``TOPK`` row lies in a block whose maximum is at least
    that row's score, so among the top-``TOPK_BLOCKS`` blocks (ties: the lower
    column, the lower block, in both trees). With exactly ``TOPK_BLOCKS``
    blocks its candidates are every block, in place."""
    return cols > (TOPK_BLOCKS - 1) * BLOCK_ROWS


def prefilters(bound):
    """Does a FULL row rank only the rows of its ``TOPK`` best blocks (the
    "bsel" tree over its block maxima, whose final list then ranks those
    blocks' ``PREFILTER_COLS`` rows in block order,
    ``index_score._select_within_blocks``)? Once it has more than ``TOPK``
    blocks. Its selection is the unfiltered one for any values: a block's
    maximum is its best visible row under the selection's own order
    (``order_key``: NaN, the infinities and -0 / +0 as the select ranks them),
    so every block ranked above a selected row's holds a row ranked above it
    -- the lower column first on ties, as the lower block -- selected too,
    one a block: fewer than ``TOPK`` blocks can. A partly visible newest
    block's rows past the bound rank lowest and last: never taken, the row
    holding more than ``TOPK`` visible ones."""
    return blocks(bound) > TOPK


def ranks_whole(bound):
    """Does a FULL row of a prefiltering step rank every column itself (at
    most ``PREFILTER_COLS``: one ``REINDEX_SEG`` list), not ``prefilters``?"""
    return blocks(bound) <= TOPK


# a step whose longest FULL row passes this ranks its rows prefiltered
# (``prefilter_step``): the whole-row tree's levels cost more past it
PREFILTER_LONG = 1 << 17


def candidate_bound(bound):
    """The columns a candidate-producing layer's row ranks: its candidate
    blocks' rows in block order (place p's at 8p ..), the newest block
    (pinned, partly visible: its ``(bound - 1) % BLOCK_ROWS + 1`` rows) last;
    every column while it has at most ``TOPK_BLOCKS`` blocks."""
    newest = (TOPK_BLOCKS - 1) * BLOCK_ROWS + ((bound - 1) & (BLOCK_ROWS - 1)) + 1
    return imin(bound, newest)


# the widest candidate-producing build whose selection ranks every column
# (``producer_ranks_every_column``)
PRODUCER_EVERY_COLUMN_ROWS = 12


def producer_ranks_every_column(rows: int) -> bool:
    """Does a candidate-producing build of ``rows`` rows rank a short row's
    every column with a FULL row's tree, beside its blocks' tree, rather than
    its ``candidate_bound`` columns? The same selection either way
    (``selects_within_candidates``); a narrow build ranks every column, a wide
    one its candidates."""
    return rows <= PRODUCER_EVERY_COLUMN_ROWS


def block_chunks(bound, j):
    """(first chunk, chunk count) whose logits hold the rows of block segment j
    (blocks [SEG j, SEG (j + 1))): the flags that segment's task polls."""
    rows = SEG * BLOCK_ROWS
    first = j * (rows // CHUNK)
    count = cdiv(imax(imin(bound, (j + 1) * rows) - j * rows, 0), CHUNK)
    return first, sel(scored(bound), count, 0)


def flat_total(counts):
    """Tasks of a stage whose token t has ``counts[t]``: laid token after token."""
    total = 0
    for n in counts:
        total = total + n
    return total


def flat_task(counts, task):
    """(token, its index) of flat task ``task`` < ``flat_total(counts)``."""
    # task's own type for the accumulators: a select needs a traced operand
    t, start, running = task * 0, task * 0, 0
    for i, n in enumerate(counts[:-1]):
        running = running + n
        past = task >= running
        t = sel(past, i + 1, t)
        start = sel(past, running, start)
    return t, task - start


def score_tasks(bounds, owners, ctas, width_log2_max):
    """(counts, spans, width_log2): flat task (t, i) scores chunks
    [i << width_log2, (i + 1) << width_log2) of the ``spans[t]`` tokens from t.
    Adjacent tokens of one owner (one tile table) share a task, then chunk
    groups widen, each only while the step keeps a task for each of ``ctas``."""
    n = len(bounds)
    own = [score_chunks(b) for b in bounds]
    same = [owners[t] == owners[t + 1] for t in range(n - 1)]
    one = bounds[0] * 0 + 1  # the bounds' type: a select operand
    run, widest = [one] * n, list(own)
    for t in range(n - 2, -1, -1):
        run[t] = sel(same[t], run[t + 1] + 1, one)
        widest[t] = sel(same[t], imax(own[t], widest[t + 1]), own[t])
    shared = widest[:1] + [sel(s, 0, w) for s, w in zip(same, widest[1:])]
    together = flat_total(shared) >= ctas
    need = [sel(together, s, o) for s, o in zip(shared, own)]
    spans = [sel(together, r, 1) for r in run]
    total, width_log2 = flat_total(need), one - 1
    for g in range(1, width_log2_max + 1):
        width_log2 = sel((total >> g) >= ctas, g, width_log2)
    counts = [(c + (one << width_log2) - 1) >> width_log2 for c in need]
    return counts, spans, width_log2


# A FULL layer's request whose rows' largest bound m is past SPLIT_FROM columns
# is scored and ranked in shares over
# the TP ranks (``splits``): rank r its columns [r Q, r Q + Q), Q =
# ``share_len(m)``. Each rank's top-k goes to every rank as (value, column)
# pairs, and every rank's merge (``index_score.stage_imerge``) ranks the tp x k
# of them: a winner is in its own rank's top-k (fewer than k beat it there,
# ties to the lower column in both, and rank order is column order), so the
# same ids in the same order as one tree over every column. A shorter request
# is ranked whole on every rank, with no hand-off.
SPLIT_FROM = 32768
SPLIT_UNIT = CHUNK
# a step of this many index rows splits a request even where a share's tree
# then takes a level more (``split_gains``)
SPLIT_DEEP_ROWS = 16


def split_tp(tp):
    """Can a selection split over ``tp`` ranks? The merge's tp x TOPK keys
    must be whole quads a thread (tp 4 or 8)."""
    return tp > 1 and tp % 4 == 0


def splits(tp, ratio):
    """Do a FULL layer's long requests split over ``tp`` ranks? The candidate
    producer (ratio 1) ranks blocks over every column, so it stays whole."""
    return ratio > 1 and split_tp(tp)


SPLIT_BIT = 30  # a share word's split flag, above any column count


def word_cols(word):
    return word & ((1 << SPLIT_BIT) - 1)


def word_split(word):
    return word >> SPLIT_BIT


def share_row(ctas, t):
    """The step plan's row of step row t's share: past its ``ctas`` task rows
    (``fill_walk_plan``), a row each (``fill_shares``)."""
    return ctas + t


# the word of the plan's share row of step row 0 (``share_row``) that holds
# ``prefilter_step``, whichever rows the plan covers
PREFILTER_WORD = 2


def prefilter_at(ctas):
    """The step plan's int32 word that holds ``prefilter_step``."""
    return share_row(ctas, 0) * 4 + PREFILTER_WORD


# a REINDEX token's chunks at most: its candidate blocks' rows
REINDEX_CHUNKS = TOPK_BLOCKS * BLOCK_ROWS // CHUNK


def reindex_split(tokens, ctas, least):
    """FP4 plane, a REINDEX layer: tasks a token (each its own piece on its own
    candidate table), REINDEX_CHUNKS shared over them -- fixed by the step's
    width, so a CTA finds its task from its index alone. At least ``least``
    chunks a task."""
    return max(1, min(ctas // tokens, REINDEX_CHUNKS // least))


def reindex_chunks(i, per):
    """Chunks [ch0, ch1) of a REINDEX token's task i of ``per``."""
    return i * REINDEX_CHUNKS // per, (i + 1) * REINDEX_CHUNKS // per


def task_writes(bound, ch0, width, m):
    """Does a score task over chunks [ch0, ch0 + width) write its chunk ch0 + m
    for a token whose scorer reads ``bound`` columns?"""
    return (m < width) & chunk_written(bound, ch0 + m)


def list_count(bound, level, k, seg=SEG):
    """Lists a token runs at ``level``: level 0 always one (so a token that sees
    nothing still emits its -1s), a higher level only while the one below had
    more than one."""
    if level == 0:
        return imax(lists(bound, 0, k, seg), 1)
    return sel(lists(bound, level - 1, k, seg) > 1, lists(bound, level, k, seg), 0)


def kind_bound(kind, bound):
    """The values a ``kind`` selection ranks for a token whose scorer reads
    ``bound`` columns: the columns, or the blocks holding them."""
    return bound if kind == "sel" else blocks(bound)


def kind_lists(kind, share, level, seg=SEG, gate=None):
    """Lists a token whose ``kind`` tree reads ``share`` (raw bound, columns,
    split) runs at ``level`` (``list_count``); ``gate(raw bound)``: none on a
    row it refuses (the prefilter's blocks' tree on the rows it takes)."""
    n = list_count(kind_bound(kind, share[1]), level, KINDS[kind], seg)
    return n if gate is None else sel(gate(share[0]), n, 0)


def top_level(kind, bound_max, seg=SEG):
    """A ``kind`` selection tree's last level for bounds up to ``bound_max``."""
    return levels(kind_bound(kind, bound_max), KINDS[kind], seg)


def list_slots(kind, level, bound_max, seg=SEG):
    """Lists a token can have at ``level`` of one tree."""
    return lists(kind_bound(kind, bound_max), level, KINDS[kind], seg)


def reindex_bound(bound_max):
    """A REINDEX row's columns at most, in a build for bounds up to
    ``bound_max``: its candidate blocks' rows."""
    return min(bound_max, REINDEX_CHUNKS * CHUNK)


def trees(kind, bound_max):
    """The (bound, seg) of each ``kind`` tree a build for bounds up to
    ``bound_max`` runs: the columns', and for the selection a REINDEX row's
    (a row ranking its candidates' columns too: a candidate producer's, a
    prefiltering one's)."""
    if kind != "sel":
        return ((bound_max, SEG),)
    return ((bound_max, SEG), (reindex_bound(bound_max), REINDEX_SEG))


def region_levels(kind, bound_max):
    """Levels with a ``kind`` region: those below some tree's top level."""
    return max(top_level(kind, b, s) for b, s in trees(kind, bound_max))


def region_slots(kind, level, bound_max):
    """Lists a token's ``level`` region holds: the most of the trees that put
    lists at that level (a tree's top level puts none)."""
    return max(
        list_slots(kind, level, b, s)
        for b, s in trees(kind, bound_max)
        if level < top_level(kind, b, s)
    )
