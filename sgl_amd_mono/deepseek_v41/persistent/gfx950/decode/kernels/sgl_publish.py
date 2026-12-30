# SPDX-License-Identifier: Apache-2.0
"""A wide selecting layer's order for the three layers behind it.

A CTA a row, every row on every rank: the row's 512 winner words (IROW, past
IRDY) -> (data, scales) addresses in this rank's pool -> places t * 640 + p of
three address tables (``ixsel``, one table apart), and one status word a place
(``window_scale``). A place past the row's selection is left alone: with fewer
than 512 rows its table entry is a window key's. A winner that is not live or
whose record holds a malformed code is flagged; a refused place keeps the zero
record the step's metadata launch put there. The readers are later launches."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import index_plan as ip
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.attention import (
    _sgl_record,
    await_selection,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import KMETA
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    CM_DEV,
    global_load,
    ld_dev,
    ld_i32,
    rsrc,
    traced,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    BLOCKS,
    THREADS,
    first_task,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.trace import enter_stage

FOLLOWERS = 3
FOLLOWERS_FULL = 5  # behind a ratio-2 layer; a candidate producer has three
TABLE_PAD = 129  # a table: 640 S places, then the write addresses and the zero record
assert THREADS == ip.TOPK


def table_places(s):
    return 640 * s + TABLE_PAD


@traced
def _bad_codes(data, scales):
    """Nonzero where a byte of the 448 E4M3 is a NaN or one of the 7 codes is 0
    or 255 (``dynamic._range_addresses``' rule)."""
    nan = fx.Int32(0)
    bad = fx.Int32(0)
    for part in range_constexpr(4):
        quads = [
            fx.Vector(global_load(data + fx.Int64(16 * (7 * part + i)), 4))
            for i in range(7)
        ]
        for q in quads:
            for e in range(4):
                nan = nan | ((fx.Int32(q[e]) & 0x7F7F7F7F) + 0x01010101)
    words = fx.Vector(global_load(scales, 2))
    for i in range_constexpr(7):
        code = (fx.Int32(words[i // 4]) >> (8 * (i % 4))) & 255
        bad = bad | ((code == 0) | (code == 255)).select(fx.Int32(1), fx.Int32(0))
    return bad | (nan & fx.Int32(-2139062144))


@traced
def stage_publish(c, t):
    a, place = c["args"], c["tid"]
    full = c.get("sgl_full", False)
    await_selection(c, t)
    at = t * ip.TOPK + place
    word = fx.Int32(ld_dev(a["sel"], at))
    needed = place < ip.selected(ld_i32(a["kmeta"], t * KMETA + 2))
    live, data, scales = _sgl_record(c, word)
    status = fx.Int32((needed | (word != -1)).select(fx.Int32(1), fx.Int32(0)))
    if needed & live:
        status = _bad_codes(data, scales)
        status = fx.Int32((status != 0).select(fx.Int32(1), fx.Int32(0)))
        pair = fx.Vector.from_elements([data, scales], fx.Int64).bitcast(fx.Int32)
        for h in range_constexpr(FOLLOWERS):
            bo.buffer_store(
                pair, rsrc(a["ixsel"]),
                (h * table_places(c["S"]) + t * 640 + place) * 4, cache_modifier=CM_DEV,
            )  # fmt: skip
        if const_expr(full):  # noqa: SIM102
            if a["iprod"] == 0:
                for h in range_constexpr(FOLLOWERS, FOLLOWERS_FULL):
                    bo.buffer_store(
                        pair, rsrc(a["ixsel"]),
                        (h * table_places(c["S"]) + t * 640 + place) * 4,
                        cache_modifier=CM_DEV,
                    )  # fmt: skip
    bo.buffer_store(status, rsrc(a["window_scale"]), at, cache_modifier=CM_DEV)


@traced
def run_publish(c, bid, first):
    """Row t's task on CTA ``first`` + t."""
    assert c["S"] <= BLOCKS
    enter_stage("k2a.ixpub")
    for t in range(first_task(bid, first), c["S"], BLOCKS):
        if c["args"]["iact"] != 0:
            stage_publish(c, t)


@traced
def stage_followers(c, t):
    """A one-request selecting layer's row t: the winners' pool rows (IROW, past
    IRDY) -> (data, scales) addresses in the tables of the layers behind it, as
    ``index_score._sgl_selected`` would: a place past the selection or refused
    there is left alone. The readers are later launches."""
    a, place = c["args"], c["tid"]
    behind = 5 if c.get("cp_ratio") == 2 else 3
    await_selection(c, t)
    row = fx.Int32(ld_dev(a["irow"], t * ip.TOPK + place))
    needed = place < ip.selected(ld_i32(a["ibound"], t))
    if needed & (row >= 0):
        b = a["rows_per_page"]
        block = a["window"] + fx.Int64(row // b) * fx.Int64(a["page_rows"])
        off = row % b
        data = block + fx.Int64(off * 576)
        scales = block + fx.Int64(576 * b + off * 8)
        pair = fx.Vector.from_elements([data, scales], fx.Int64).bitcast(fx.Int32)
        for h in range_constexpr(behind):
            bo.buffer_store(
                pair, rsrc(a["ixsel"]),
                (h * table_places(c["S"]) + t * 640 + place) * 4, cache_modifier=CM_DEV,
            )  # fmt: skip


@traced
def run_followers(c, bid, first):
    """Row t's task on CTA ``first`` + t."""
    assert c["S"] <= BLOCKS
    enter_stage("k2a.ixfol")
    for t in range(first_task(bid, first), c["S"], BLOCKS):
        if c["args"]["iact"] != 0:
            stage_followers(c, t)
