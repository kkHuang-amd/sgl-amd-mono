# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/mla_rowgroup_stage.py
"""K2a's attention core as a stage of its own launch (``AttnPostBuild.attn_mla_rowgroup``):
``sparse_mla_rowgroup``'s unit (a row's 16 heads, or one key half of them) a CTA,
the launch's 512 threads its waves (``sparse_mla_rowgroup.PAIRED_WAVES``).

A unit reads the step's own keys -- a row's first ``index_plan.selected`` of
its selection, then its window oldest first (``attention._keys`` /
``_window_row``); in the layer kernel its window rows of this step
from ``kvrow`` (past KRDY) and q from K1's tagged pairs (QP), else q from
K1's plain rows. It writes its rows plain into the XO / XOS regions (row-major
E4M3 and E8M0 rows) past the XCD's L2, then its item's flag (MRF). A
unit's two halves meet on MRT and exchange partials through MRP. wo_a polls
the flags of its group's units (``await_units``) before it reads the rows at
device scope (``rows_in``)."""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import index_plan as ip
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
    sparse_mla_rowgroup as rgk,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.attention import (
    _new_rows,
    _q_load4,
    _sgl_addresses,
    _sgl_key,
    await_selection,
    fresh_entry,
    fresh_span,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.attn_pre import (
    WQB_LAYER0,
    token_tiles,
    wqb_ring,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.dims import kvrow_scale0
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import KMETA
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    CM_DEV,
    ld_dev,
    ld_i32,
    traced,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import publish
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    BLOCKS,
    THREADS,
    WAVES,
    XCDS,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.shard import cdiv

assert THREADS == 64 * rgk.PAIRED_WAVES
POS_BYTES = 8  # the launch's positions are int64
COS_STRIDE = rgk.ROPE // 2  # a cos / sin row's elements


def parallel(s: int, heads: int) -> bool:
    """A CTA a key half (``sparse_mla_rowgroup.plan_parallel``): its units' halves
    fit the CTAs."""
    return rgk.plan_parallel(s, heads)


def items(s: int, heads: int) -> int:
    """The step's items: a unit, or a unit's key half."""
    return s * rgk.group_count(heads) * (rgk.SPLITS if parallel(s, heads) else 1)


def cta_count(s: int, heads: int) -> int:
    """The CTAs the units take, from CTA 0 (an XCD's items on its CTAs)."""
    return XCDS * rgk.plan_items_x(s, parallel(s, heads), heads)


def fits(s: int, heads: int) -> bool:
    """Whether every item has its own CTA (one round; the halves of a unit
    meet, so both must be resident)."""
    return cta_count(s, heads) <= BLOCKS


def scratch_pairs(s: int, heads: int) -> dict[str, int]:
    """The stage's regions (pairs): an item's flag (MRF); with key halves, an
    item's meeting flag (MRT) and its partial (MRP, ``ITEM_B`` bytes)."""
    n = items(s, heads)
    pairs = {"mrf": n}
    if parallel(s, heads):
        pairs["mrt"] = n
        pairs["mrp"] = n * rgk.ITEM_B // 8
    return pairs


def lds_fields(paged=False) -> dict:
    """The stage's LDS struct fields: the unit's
    (``sparse_mla_rowgroup.lds_fields``). No ``red``: the unit's LDS overlays
    it (no stage holds it across)."""
    return rgk.lds_fields(paged)


def rows_in(c):
    """The attention's output rows wo_a reads plain: the XO / XOS regions the
    units write (E4M3 [token][head x dim], E8M0 bytes [token][(head x dim) /
    32])."""
    return c["xo"].value, c["xos"].value


class StepKeys:
    """The step's keys of a unit (``UnitSource.keys``)."""

    def __init__(self, c):
        self.c = c

    def row(self, rowc):
        if const_expr(not self.c["kv_fp8"]):
            return PagedRow(self.c, rowc)
        return StepRow(self.c, rowc)


class StepRow:
    """Row t's keys: its selection's valid ones (``n_pre``, awaited where this
    launch selects them; in a compressing layer kernel the entries this
    launch's compressor writes from ``kvrow``, ``fresh_entry``), then its
    window's ``n_ext`` rows: a ring row (row base plus the ring slot from its
    first position's on, wrapped) or, in the layer kernel, the last
    ``_new_rows`` of them this step's ``kvrow`` rows (written past KRDY, which
    every token's lane awaits here): its request's rows to its own, or a DSpark
    draft block's every row (``block_rows``). A build without a selection (the
    draft's: its ``sbound`` 0) has no selected key."""

    def __init__(self, c, t):
        a = c["args"]
        await_selection(c, t)
        if c["fused"]:
            c["k1_poll"]([(c["krdy"], c["lane"] % c["S"], 1)])
        self.a, self.t = a, t
        self.n_pre = ip.selected(fx.Int32(ld_dev(a["sbound"], t)))
        self.first = ld_i32(a["kmeta"], t * KMETA + 0) % a["ring_slots"]
        self.n_ext = ld_i32(a["kmeta"], t * KMETA + 1)
        self.base = ld_i32(a["kmeta"], t * KMETA + 3)
        self.new = _new_rows(c, t)
        # a compressing layer kernel: the selected entries this launch writes,
        # read from ``kvrow`` past CRDY (``await_selection``)
        self.fresh = fresh_span(c, t, self.new)

    def word(self, ka, in_pre, valid, n_pre):
        """Key ka's word (``sparse_mla_rowgroup.KEY_ROW``): its selection's pool row
        (loaded at device scope: written in this launch; masked where < 0),
        or its window row; ``KEY_DEAD`` and not live where not ``valid``."""
        a = self.a
        topk = a["topk"]
        at = self.t * topk + fx.min(ka, topk - 1)
        sel = fx.Int32(ld_dev(a["sel"], at))
        w = fx.max(ka - n_pre, 0)
        slot = self.first + w
        slot = (slot >= a["ring_slots"]).select(slot - a["ring_slots"], slot)
        win = (self.base + slot) | fx.Int32(rgk.KEY_RING)
        if self.new is not None:
            # this step's rows: kvrow row last - (count - 1 - w)
            n_new, last = self.new
            count = self.n_ext
            step = (w >= count - n_new) & (w < count)
            row = last - (count - 1 - w)
            win = step.select(row | fx.Int32(rgk.KEY_STEP), win)
        if self.fresh is None:
            ok = valid & (~in_pre | (sel >= 0))
            word = in_pre.select(sel & rgk.KEY_ROW, win)
            return ok.select(word, fx.Int32(rgk.KEY_DEAD)), ok
        # this launch's entry: its ``kvrow`` row (``fresh_entry``)
        ci = fx.Int32(ld_dev(a["isel"], at))
        this_step, step_row = fresh_entry(self.fresh, self.t, ci)
        ok = valid & (~in_pre | (sel >= 0) | this_step)
        kv = -1 - step_row
        pre = this_step.select(kv | fx.Int32(rgk.KEY_STEP), sel & rgk.KEY_ROW)
        word = in_pre.select(pre, win)
        return ok.select(word, fx.Int32(rgk.KEY_DEAD)), ok


class PagedRow:
    """Row t's keys in SGLang's address table: entry t x 640 + ka is key ka's
    (data, scales) addresses -- a pool, ring or ``kvrow`` record alike, a dead
    entry the zero record. As ``attention._keys`` counts them: ``sbound``'s
    first 512, then the rest; the entries are in that order without a gap.
    Any key may be a row of this step, so every token's KRDY comes first."""

    def __init__(self, c, t):
        a = c["args"]
        # (rs 1) the unit asks for the selection itself (``await_selected``), past q
        # and past what is read here
        self.selects = bool(c.get("rs", 0) & 1)
        if const_expr(not self.selects):
            await_selection(c, t)
        if const_expr(not c.get("kf", 0) & 1):
            if c["fused"]:  # a back launch: the front has written this step's rows
                c["k1_poll"]([(c["krdy"], c["lane"] % c["S"], 1)])
        self.c, self.a, self.t = c, a, t
        if const_expr(c["sel_slots"] == 0):
            # the draft: no selection, the window's keys from entry 0 on. A
            # count past them would read entries that hold the zero record
            self.n_pre = fx.Int32(0)
            self.n_ext = ld_i32(a["kmeta"], t * KMETA + 1)
            return
        total = fx.Int32(ld_dev(a["sbound"], t))
        self.n_pre = ip.selected(total)
        self.n_ext = fx.max(total - ip.TOPK, 0)

    def await_selected(self):
        """The row's selection written (``selects``: nobody waited for it yet)."""
        await_selection(self.c, self.t)

    def word(self, ka, in_pre, valid, n_pre):
        """Key ka's (data, scales) addresses, and whether it is a key."""
        if self.c.get("sgl_wide", False):
            return _sgl_key(self.c, self.t, fx.min(ka, rgk.TABLE_KEYS - 1)), valid
        at = self.t * rgk.TABLE_KEYS + fx.min(ka, rgk.TABLE_KEYS - 1)
        return _sgl_addresses(self.a["pool"], at), valid

    def new_row(self, data):
        """Whether a key's record is one this launch writes: the table gives
        those, and only those, an address in ``kvrow`` (1024 bytes a row)."""
        at = fx.Int64(data) - fx.Int64(self.a["kvrow"])
        return (at >= fx.Int64(0)) & (at < fx.Int64(2048 * self.c["S"]))

    def await_rows(self):
        """Every row of this step written."""
        self.c["k1_poll"]([(self.c["krdy"], self.c["lane"] % self.c["S"], 1)])


class MailboxPair:
    """A unit's halves meet on MRT: each puts its item's tagged flag and polls
    the other's (no zeroing between launches)."""

    def __init__(self, c):
        self.c = c

    def meet(self, item, other):
        self.c["put"](self.c["mrt"], item, 1)
        self.c["poll"]([(self.c["mrt"], other, 1)])


class TaggedQ:
    """q from K1's tagged pairs (the layer kernel's QP, ``attention._q_load4``):
    awaited, so after the keys' staging (``late``)."""

    late = True

    def __init__(self, c, heads):
        self.c, self.heads = c, heads

    def words(self, row, head, dim0):
        at = ((row * self.heads + head) * rgk.D + dim0) // 2
        return [_q_load4(self.c, at + 4 * j) for j in range_constexpr(2)]


def unit_source(c, key):
    """The stage's ``UnitSource`` over K2a's context ``c``."""
    a, s, heads = c["args"], key.tokens, c["d"].heads
    par = parallel(s, heads)
    paged = not c["kv_fp8"]
    if paged:
        # the target's ordinary layer kernel, a workgroup a key half
        # or the draft's, whose block rows the table lists like any other key
        # or the back of a wide compressing layer, behind its front and compressor
        assert (c["fused"] or c.get("sgl_full", False)) and par
        assert c["sel_slots"] == (0 if c["block_rows"] else ip.TOPK)
        assert not c.get("cp_ratio") and ("irdy" in c) == c.get("sgl_wide", False)

    def done(item, live, tx):
        # the rows' stores drained, then the item's flag
        publish(c["put"], c["mrf"], item, 1, (tx == 0) & live)

    if c["fused"]:
        q = TaggedQ(c, heads)
        kv = a["kvrow"]
        step_planes = (kv, kv + fx.Int64(kvrow_scale0(s)))
    else:
        q = rgk.PlainQ(a["q"], fx.Int32(s), heads)
        step_planes = (a["pool"], a["pool_scale"])
    # a selecting layer's units on SGLang's records, never with KF's
    assert not c.get("sq", 0) or paged and par and not c.get("kf", 0) & 1
    out, osc = rows_in(c)
    return rgk.UnitSource(
        rows=fx.Int32(s),
        items_x=fx.Int32(rgk.plan_items_x(s, par, heads)),
        par=fx.Int32(int(par)) != 0,
        cs_stride=fx.Int32(COS_STRIDE),
        keys=StepKeys(c),
        planes=(
            a["pool"],
            a["window"],
            step_planes[0],
            a["pool_scale"],
            a["window_scale"],
            step_planes[1],
        ),
        q=q,
        sink=a["sink"],
        pos=a["pos"],
        pos_bytes=fx.Int32(POS_BYTES),
        cos=a["cos"],
        sin=a["sin"],
        out=rgk.PlainOut(out, osc, fx.Int32(s), heads, CM_DEV),
        scale=fx.Int32(a["qk_scale"]).bitcast(fx.Float32),
        part=c["mrp"].value if par else fx.Int64(0),
        pair=MailboxPair(c),
        on_done=done,
        paged=paged,
        early=bool(c.get("kf", 0) & 1),
        sq=c.get("sq", 0),
    )


def wqb_place(s: int, d, fused: bool, index: bool, ring: bool) -> tuple[int, int]:
    """The layer kernel's plain layer, K1's wq_b beside the units: (wq_b's
    first CTA, ``attn_pre.run_attn_pre``'s ``wqb0``; the CTAs the units past
    ``WQB_LAYER0`` move on). Only where units sit on the CTAs from
    ``WQB_LAYER0`` (not ``ring``: wq_b a ring on every CTA,
    ``attn_pre.wqb_ring``, each unit past its CTA's task alike), else
    (``WQB_LAYER0``, 0). Past the units' CTAs where wq_b's tasks a CTA stay
    those it takes from ``WQB_LAYER0``: every unit on a CTA free of wq_b, its
    keys landed before q's wait. Else the units past ``WQB_LAYER0`` move on, a
    multiple of 8 (an item's XCD kept), onto wq_b's CTAs of a single task past
    wo_a's units (from the units' end, ``attn_post.attn_woa0``: their weights'
    loads not held behind a unit) -- on a two-task CTA a unit started only
    past both, its keys' loads with it; 0 where no CTA past wo_a's is left."""
    n = cta_count(s, d.heads)
    if not fused or index or ring or n <= WQB_LAYER0:
        return WQB_LAYER0, 0
    per = cdiv(d.wqb_tasks, BLOCKS - WQB_LAYER0)
    if n < BLOCKS and cdiv(d.wqb_tasks, BLOCKS - n) <= per:
        return n, 0
    # wq_b's CTA j holds tasks j, j + its CTAs: two below the overflow
    two_task = max(d.wqb_tasks - (BLOCKS - WQB_LAYER0), 0)
    first = max(WQB_LAYER0 + two_task, n + d.woa_tasks * len(token_tiles(s)))
    shift = -(-(first - WQB_LAYER0) // XCDS) * XCDS
    return WQB_LAYER0, shift if n + shift <= BLOCKS else 0


def unit_cta(bid, n, shift):
    """CTA ``bid``'s item index for the emitter (``wqb_place``): the units
    from ``WQB_LAYER0`` on the CTAs ``shift`` on, the CTAs they leave
    without one (an index past every XCD's items: a dead unit)."""
    if shift == 0:
        return bid
    left = (bid >= WQB_LAYER0) & (bid < n)
    moved = (bid >= WQB_LAYER0 + shift) & (bid < n + shift)
    return left.select(bid + BLOCKS, moved.select(bid - shift, bid))


def units_place(key, d, fused) -> tuple[int, int]:
    """(the CTA past the last that holds a unit, K1's wq_b first CTA): the
    units and wq_b as ``wqb_place`` sets them in the layer kernel."""
    s = key.tokens
    wqb0, shift = wqb_place(s, d, fused, key.index_bound_max > 0, wqb_ring(key))
    return cta_count(s, d.heads) + shift, wqb0


def run_units(c, key, bid, lds):
    """CTA ``bid``'s item, if the step has one (``fits``: one round), placed
    off wq_b's two-task CTAs in the layer kernel (``wqb_place``)."""
    s, heads = key.tokens, c["d"].heads
    assert fits(s, heads), f"attn_mla_rowgroup: {items(s, heads)} items past one round"
    ring = wqb_ring(key)
    _, shift = wqb_place(s, c["d"], c["fused"], key.index_bound_max > 0, ring)
    emit = rgk.unit_emitter(heads)
    emit(lds, unit_cta(bid, cta_count(s, heads), shift), c["tid"], unit_source(c, key))


@traced
def await_units(c, key, g, t0, n):
    """wo_a group g's rows t0 .. t0 + n of the attention output written: the
    flags of the unit holding the group's heads, both halves of a row where
    they split, polled by wave 0 alone (a lane an item, in turns past a
    wave's lanes), then the CTA's barrier -- the CTA's every thread spinning
    loads the memory system the units still write."""
    s, d = key.tokens, c["d"]
    per_row = rgk.SPLITS if parallel(s, d.heads) else 1
    group = g * (d.heads // d.groups) // rgk.GROUP_HEADS
    rows = n if isinstance(n, int) else s
    lanes = THREADS // WAVES
    if c["wave"] == 0:
        for i in range_constexpr(-(-rows * per_row // lanes)):
            j = fx.min(c["lane"] + lanes * i, rows * per_row - 1)
            t = fx.min(t0 + j // per_row, s - 1)
            unit = t * rgk.group_count(d.heads) + group
            item = unit * per_row + j % per_row
            c["poll"]([(c["mrf"], item, 1)])
    gpu.barrier()
