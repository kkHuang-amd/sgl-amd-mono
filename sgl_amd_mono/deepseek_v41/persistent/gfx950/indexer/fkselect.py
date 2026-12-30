# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 55f811b4c, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/index_score.py (``run_indexer``'s FULL path:
# ISF, ``stage_ilist``, ``_run_tree``)
"""An index source's top-512 inside K2, on a FULL step.

Every CTA first scores its walk-plan task (``score_fp4.run_scores4``, K2i's arithmetic, into the
runner's ``ilog``), drains, and flags each (token, chunk) cell it wrote (ISF). Then each token's
selection tree (``index_plan.lists``): a level-0 task ranks a segment's logits once its chunks'
flags land, a level-l task merges FAN lists of level l - 1 once theirs land, each a
``common.select.radix_select`` (ties to the lower column). A token's last list is its answer:
SGLang's raw and paged sparse indices (positions, and slots through the row's page table, -1
past the selected), then K2's key table from them and KRDY, which the attention polls. Every
list is in column order, so the answer is ascending by column: SGLang's set where no tie sits
at the 512th value (its tie choice is arbitrary), not SGLang's order (its winners land in LDS
atomic order). Tasks of a level run from CTA 0 a round of BLOCKS at a time; a task waits only
on the level below or on the scorer, which every CTA runs first, so no wait cycles."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    ballot,
    ld_i32,
    popcount,
    readlane,
    rsrc,
    uniform,
    wave_prefix_dpp,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, first_task
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.select import (
    order_key,
    radix_select,
    radix_slot,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.stamps import stamp

from . import index_plan as ip
from .score_fp4 import _sload4, run_scores4

PER = ip.SEG // THREADS  # keys a thread holds
PAGE = 64  # SGLang's index plane page: the page table's rows


def _drain():
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()


@flyc.jit
def publish_isf(c, bid, max_chunks):
    """This CTA's walk-plan task's (token, chunk) cells flagged, once its logits are out."""
    a = c["args"]
    task = _sload4(a["iplan"] + fx.Int64(bid) * 16)
    lead, span, ch0, ch1 = task[0], task[1], task[2], task[3]
    width = ch1 - ch0
    n = span * width
    _drain()
    tid = c["tid"]
    for i in range(tid, n, THREADS):
        t = lead + i // width
        c["mb"].put(c["isf"], t * max_chunks + ch0 + i % width, Int32(1))


@flyc.jit
def _await(c, region, first, n):
    """Thread u < n polls flag ``first + u`` (n <= THREADS); then the CTA proceeds."""
    tid = c["tid"]
    if tid < n:
        c["mb"].poll([(region, first + fx.min(tid, n - 1), 1)])
    gpu.barrier()


@flyc.jit
def await_k1(c, lead, span, ch1):
    """K12 (``index_query.k12_scratch``; ``c["k1"]``: K1's tag, regions and width): what a
    FULL piece of ``span`` rows from ``lead`` reads of K1 in this launch -- its rows'
    quantized queries (``run_iquant``'s tasks, HEADS // WAVES a row, wave 0), head weights
    (a (token tile, 16-head tile) each, wave 1) and, where K1 ran the compressor, every
    row's index key once the walk up to chunk ``ch1`` reaches a column it may write (wave
    2) -- then an agent acquire. Before the stage: the walk's first pages issue ahead of
    its rows' barrier."""
    k = c["k1"]
    tid, s = c["tid"], k["S"]
    per = ip.HEADS // WAVES
    nq = span * per
    if tid < nq:
        k["mb"].poll([(k["iqd"], lead * per + fx.min(tid, nq - 1), 1)])
    p0 = 2 * (lead // 16)
    nw = 2 * ((lead + span - 1) // 16 + 1) - p0
    w = tid - 64
    if (w >= 0) & (w < nw):
        k["mb"].poll([(k["iwd"], p0 + fx.min(fx.max(w, 0), nw - 1), 1)])
    if const_expr(k["cidx"] is not None):
        bound = c["args"]["ibound"]
        top = ld_i32(bound, lead)
        for r in range_constexpr(1, ip.WALK_ROWS):
            top = fx.max(top, ld_i32(bound, lead + fx.min(fx.Int32(r), span - 1)))
        # a request's new entries lie within its rows' count of columns below its largest
        # bound (a row adds one at most), its rows within the step's
        reached = ch1 * ip.CHUNK > top - (s + 2)
        r = tid - 128
        if reached & (r >= 0) & (r < s):
            k["mb"].poll([(k["cidx"], fx.min(fx.max(r, 0), s - 1), 1)])
    gpu.barrier()
    if tid < 64:
        fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="agent")
    gpu.barrier()
    stamp(c, 55)


def _row_words(c, s):
    """Lane t's row bound (t < s; a lane past the rows reads the last's)."""
    return ld_i32(c["args"]["ibound"], fx.min(c["lane"], fx.Int32(s - 1)))


@flyc.jit
def _final(c, t, n_out, ident_of):
    """Token t's answer from the select's slots: raw positions, paged slots, then its key
    table and KRDY."""
    ref = c["refresh"]()
    a = {
        **c["args"],
        "itab": ref.itab,
        "itab_stride": ref.itab_stride,
        "itab_len": ref.itab_len,
        "raw_out": ref.raw_out,
    }
    kt_args = {
        "slot": ref.slot,
        "slot_words": ref.slot_words,
        "swa_idx": ref.swa_idx,
        "swa_lens": ref.swa_lens,
        "topk": ref.topk,
        "topk_lens": ref.topk_lens,
        "kt": ref.kt,
        "klen": ref.klen,
    }
    tid = c["tid"]
    tab = a["itab"] + fx.Int64(t) * fx.Int64(a["itab_stride"]) * 4
    assert ip.TOPK == THREADS
    _, place = radix_slot(c["isel_lds"], tid, n_out, ip.TOPK)
    col = (place >= 0).select(ident_of(place), Int32(-1))
    page = ld_i32(tab, fx.min(fx.max(col, 0) // PAGE, a["itab_len"] - 1))
    slot = (col >= 0).select(page * PAGE + col % PAGE, Int32(-1))
    bo.buffer_store(col, rsrc(a["raw_out"]), t * ip.TOPK + tid, cache_modifier=CM_DEV)
    bo.buffer_store(
        slot, rsrc(kt_args["topk"]), t * ip.TOPK + tid, cache_modifier=CM_DEV
    )
    # No read-after-write of page: publish still drains the whole CTA before KRDY.
    c["stage_kt"](t, slot, kt_args)
    c["publish"](t)
    stamp(c, 54)


@flyc.jit
def _put_list(c, region, flags, li, n_out, ident_of):
    """A non-final list: (key, column) pairs into slot ``li`` of ``region``, then its flag."""
    tid = c["tid"]
    for r in range_constexpr(ip.TOPK // THREADS):
        p = tid + THREADS * r
        key, place = radix_slot(c["isel_lds"], p, n_out, ip.TOPK)
        col = (place >= 0).select(ident_of(place), Int32(-1))
        bo.buffer_store(
            fx.Vector.from_elements([key, col], Int32),
            rsrc(region),
            (li * ip.TOPK + p) * 2,
            cache_modifier=CM_DEV,
        )
    _drain()
    if tid == 0:
        c["mb"].put(flags, li, Int32(1))


@flyc.jit
def _level0(c, t, j, bound, max_chunks, final, top):
    """Segment j of token t: its chunks' flags, its logits as order keys, the select."""
    a = c["args"]
    tid = c["tid"]
    c0, nch = ip.seg_chunks(bound, j)
    _await(c, c["isf"], t * max_chunks + c0, nch)
    n = ip.seg_len(bound, j)
    # the row's lstride columns (a whole page's multiple: no vector load straddles its end);
    # loads past it read 0, and nothing past the bound ranks (n)
    row = rsrc(a["ilog"] + fx.Int64(t) * fx.Int64(a["lstride"]) * 4, a["lstride"] * 4)
    base = tid * PER
    keys = []
    scored = ip.scored(bound)
    for q in range_constexpr(PER // 4):
        v = fx.Vector(
            bo.buffer_load(
                row,
                j * ip.SEG + base + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )  # fmt: skip
        )
        keys += [scored.select(order_key(fx.Int32(v[e])), Int32(0)) for e in range(4)]
    n_out = radix_select(c["isel_lds"], tid, keys, base, n, ip.TOPK)
    stamp(c, 50)

    def ident(place):
        return place + j * ip.SEG

    if const_expr(top):
        _final(c, t, n_out, ident)
    else:
        if final:
            _final(c, t, n_out, ident)
        else:
            li = t * ip.lists(c["bound_max"], 0) + j
            _put_list(c, c["il"][0], c["ilf"][0], li, n_out, ident)
    stamp(c, 51)


@flyc.jit
def _rank_lists(lds, tid, src, n, per):
    """Keep place order (including ties); n excludes holes in the final input list."""
    base = tid * per
    keys = []
    for q in range_constexpr(per // 2):
        v = fx.Vector(
            bo.buffer_load(
                src, (base + 2 * q) * 2, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
            )  # fmt: skip
        )
        keys += [fx.Int32(v[0]), fx.Int32(v[2])]
    return radix_select(lds, tid, keys, base, n, ip.TOPK)


@flyc.jit
def _merge(c, t, j, bound, level, final, top):
    """List j of ``level`` for token t: the FAN lists below it, merged by one select."""
    tid = c["tid"]
    below = ip.lists(bound, level - 1)
    first = j * ip.FAN
    cnt = fx.min(below - first, fx.Int32(ip.FAN))
    slots = ip.lists(c["bound_max"], level - 1)
    li0 = t * slots + first
    _await(c, c["ilf"][level - 1], li0, cnt)
    n = ip.list_inputs(bound, level, j)
    # the merged lists' slots (whole lists: no vector load straddles their end); entries past
    # the n valid ones rank nowhere
    src = rsrc(c["il"][level - 1] + fx.Int64(li0) * (ip.TOPK * 8), cnt * (ip.TOPK * 8))
    lds = c["isel_lds"]
    n_out = Int32(0)
    if cnt == 2:
        n_out = _rank_lists(lds, tid, src, n, 2 * ip.TOPK // THREADS)
    else:
        n_out = _rank_lists(lds, tid, src, n, PER)
    stamp(c, 52)

    def ident(place):
        return fx.Int32(
            bo.buffer_load(
                src,
                fx.max(place, 0) * 2 + 1,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )  # fmt: skip
        )

    if const_expr(top):
        _final(c, t, n_out, ident)
    else:
        if final:
            _final(c, t, n_out, ident)
        else:
            li = t * ip.lists(c["bound_max"], level) + j
            _put_list(c, c["il"][level], c["ilf"][level], li, n_out, ident)
    stamp(c, 53)


@flyc.jit
def _level(c, s, bid, level, max_chunks, top):
    """Every token's lists of ``level``, laid token after token from CTA 0. Lane t holds row
    t's count, so a task finds its token by a ballot (no SGPR a row)."""
    lane = c["lane"]
    bound_l = _row_words(c, s)
    count = (lane < s).select(ip.level_lists(bound_l, level), Int32(0))
    through = wave_prefix_dpp(count)
    total = readlane(through, 63)
    for task in range(first_task(bid, 0), total, BLOCKS):
        t = uniform(popcount(ballot(through <= task)))
        j = task - readlane(through - count, t)
        bound = ld_i32(c["args"]["ibound"], t)
        final = ip.is_final(bound, level)
        if const_expr(level == 0):
            _level0(c, t, j, bound, max_chunks, final, top)
        else:
            _merge(c, t, j, bound, level, final, top)


def isel_lds(bound_max):
    """K2's LDS member for the in-layer selection: the scorer's rows, then the select's
    (a placeholder word where a build has none)."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.select import select_words

    from .score_fp4 import ROWS_LDS_WORDS

    n_rows = ROWS_LDS_WORDS if bound_max else 4
    n_sel = (select_words(ip.TOPK) + 3) // 4 * 4 if bound_max else 4

    @fx.struct
    class IselLds:
        rows: fx.Array[fx.Int32, n_rows, 16]
        sel: fx.Array[fx.Int32, n_sel, 16]

    return IselLds


def run_isel(c, s, bid, bound_max):
    """The in-layer selection of a FULL step: score, flag, then the trees' levels."""
    max_chunks = ip.chunks(bound_max)
    depth = ip.levels(bound_max)
    run_scores4(c, s, bid)
    stamp(c, 48)
    publish_isf(c, bid, max_chunks)
    stamp(c, 49)
    for level in range_constexpr(depth + 1):
        _level(c, s, bid, level, max_chunks, level == depth)


@flyc.jit
def run_or_kt(c, s, bid, bound_max, iact, kt_all):
    """K2's index stage: the in-layer selection where ``iact`` (a FULL step), else the key
    table from SGLang's top-k (``kt_all``)."""
    if iact != 0:
        run_isel(c, s, bid, bound_max)
    else:
        kt_all()
    gpu.barrier()
