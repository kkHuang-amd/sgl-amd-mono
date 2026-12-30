# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/device/select.py
"""An exact top-k for a small k, by counting: entry e of an LDS array is a
signed 64-bit sort key (a 32-bit key high, the entry's id low: key, then id,
descending), and an entry's rank is the count of entries that beat it -- no
order of arrival enters, so every CTA and rank agrees.

Counting every entry against every other is VALU-bound (one 64-bit compare an
entry pair). Past a few hundred entries, a floor first narrows the field to
the entries that can still be among the top k, and only those are counted
against each other. Two forms of the narrowing:

- a CTA's entries: ``group_floor`` and ``compact`` (barriers, an LDS slot
  counter);
- one wave's entries (an MoE route: a few hundred router logits, a few a
  lane): ``wave_floor`` and ``wave_compact`` (butterflies and ballots, no
  barrier), with ``wave_kth`` for the case of too many candidates.

A larger k (an indexer's top 512 of up to ``LDS_KEYS`` values) by radix passes
over the u32 order keys: ``lds_topk`` (keys in LDS) and ``radix_select`` /
``radix_slot`` (keys in registers).
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.lane_max import lane_max
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    pin_v,
    traced,
    uniform,
    wave_prefix_dpp,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    THREADS,
    WAVES,
)

INT_MIN = -(2**31)

KEY_LEAST = INT_MIN  # the 32-bit key of a dead entry: below every live one


def u32_lt(a, b):
    """a < b as unsigned 32-bit keys held in Int32s (FlyDSL's integer
    compares are signed): both sign bits flipped, compared signed."""
    return (a ^ fx.Int32(INT_MIN)) < (b ^ fx.Int32(INT_MIN))


def order_key(bits):
    """u32 order key of fp32 bits, held in an Int32."""
    return (bits < 0).select(~bits, bits | INT_MIN)


def key_bits(key):
    """The fp32 bits ``order_key`` came from."""
    return (key < 0).select(key ^ INT_MIN, ~key)


# ---------------------------------------------------------------- one wave
# A wave's entries: each lane holds a list of 32-bit keys (signed order), entry
# i of lane l is the wave's entry l + 64 i, which is also its tie order.


def f32_key(v):
    """An order-preserving signed 32-bit key of an f32 (larger float, larger
    key): a negative float's magnitude bits flipped."""
    b = v.bitcast(fx.Int32)
    return (b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b)


# ------------------------------------------------------------------ LDS top-k
# A CTA's exact top-k of up to ``LDS_KEYS`` fp32 values, the answer of aiter's
# ``top_k_per_row_decode(stable=True)``: ranked by the fp32 bits' u32 order key
# (-0 below +0, NaN above +inf), ties to the lowest index, emitted ascending by
# index, -1 padded. ``lds_topk_timing.py CHECK=1`` (skill mono-indexer) pins
# it against that rule on ties, +-0, NaN and +-inf at every edge n. Thread i
# holds ``per_thread`` consecutive indices from i x per_thread, as keys in LDS,
# so thread order is index order and one block scan places the winners. Four
# 8-bit radix passes find the k-th key; integer counts, so the answer does not
# depend on arrival order.
PER_THREAD = 64  # the largest a CTA's LDS takes alone: 32768 keys
# a histogram: 256 bins, then a dummy bin a lane: a key outside the pass's
# prefix counts there, so the adds need no branch and no two lanes share one
HIST_WORDS = 256 + 64


def lds_topk_words(per_thread: int = PER_THREAD) -> dict[str, int]:
    """The LDS ``lds_topk`` needs, in 32-bit words."""
    return {"keys": THREADS * per_thread, "hist": 3 * HIST_WORDS, "buf": WAVES}


# ---------------------------------------------------------------- radix select
# The same answer as ``lds_topk``, in order: keys in registers only, 8-bit
# passes over the u32 order key that
# end at the first pass whose digit's keys are all taken (the passes below
# decide nothing), the winners into slots by one CTA prefix sum in place order.
BINS = 256
COPIES = 8  # pass 0's histograms: lane l adds into copy l % COPIES
H0_STRIDE = BINS + 4  # the copies 4 words apart in bank
PASSES = 4


def _layout(k: int) -> dict[str, int]:
    """Word offsets of ``radix_select``'s LDS for top ``k``."""
    hist = COPIES * H0_STRIDE  # passes 1 ..: a histogram each
    cnt = hist + (PASSES - 1) * BINS  # the waves' prefix-sum totals
    slots = cnt + WAVES  # a winner a slot: (place, key)
    junk = slots + 2 * k  # a word a lane: the uncounted keys' adds
    return {"hist": hist, "cnt": cnt, "slots": slots, "junk": junk, "words": junk + 64}


def select_words(k: int) -> int:
    """The LDS words ``radix_select`` needs for top ``k``."""
    return _layout(k)["words"]


def _lds4(ptr, off):
    v = fx.Vector(fx.ptr_load(ptr + off, result_type=fx.Vector.make_type(4, Int32)))
    return [v[e] for e in range(4)]


def _count(lds, hoff, keys, base, n, lane, prefix, mask, shift, copies, junk):
    """Count the keys at places base .. below n matching ``prefix`` under the
    static ``mask`` by their digit at ``shift`` (``copies`` > 1: lane l's
    copy), then the barrier. A key that does not count adds to its lane's junk
    word: no branch a key, no two lanes on one word."""
    if const_expr(copies > 1):
        hoff = hoff + (lane % copies) * H0_STRIDE
    for e in range_constexpr(len(keys)):
        u = pin_v(keys[e])  # the masks rebuilt a pass, not held across passes
        m = (base + e) < n
        if const_expr(mask != 0):
            m = m & ((u & Int32(_signed(mask))) == prefix)
        at = m.select(hoff + ((u >> shift) & 255), junk + lane)
        fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
    gpu.barrier()


def _signed(m: int) -> int:
    return m - (1 << 32) if m >= 1 << 31 else m


def _digit(h, lane, copies, remain):
    """From histogram ``h`` (the sum of its ``copies``): the digit holding the
    ``remain``-th largest counted key, one uniform word ``hit << 25 | whole <<
    24 | digit << 16 | remain'`` (``remain'`` still to take in the digit,
    ``whole`` 1 if that is all of its keys; 0: fewer than ``remain`` counted)."""
    v = _lds4(h, 252 - 4 * lane)
    for c in range_constexpr(1, copies):
        w = _lds4(h + c * H0_STRIDE, 252 - 4 * lane)
        v = [a + b for a, b in zip(v, w)]
    cnt = [v[3], v[2], v[1], v[0]]  # digits 255 - 4 l .. 252 - 4 l
    tot = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3])
    above = wave_prefix_dpp(tot) - tot
    pick = Int32(0)
    for j in range_constexpr(4):
        here = (above < remain) & (above + cnt[j] >= remain)
        whole = (above + cnt[j] == remain).select(Int32(1 << 24), Int32(0))
        word = Int32(1 << 25) | whole | ((255 - 4 * lane - j) << 16) | (remain - above)
        pick = here.select(word, pick)
        above = above + cnt[j]
    return fx.Int32(lane_max(fx.Uint32(pick)))  # one lane at most holds the digit


@traced
def _cta_prefix(v, lane, wave, cnt):
    """(exclusive prefix of ``v`` in thread order, CTA total): one barrier. ``cnt``
    (WAVES words) is ``radix_select``'s own, read last before its ending
    barrier, so no barrier is needed before the waves' totals land there."""
    incl = wave_prefix_dpp(v)
    if lane == 63:
        fx.ptr_store(incl, cnt + wave)
    gpu.barrier()
    before = Int32(0)
    total = Int32(0)
    for w in range_constexpr(WAVES):
        c = fx.ptr_load(cnt + w)
        before = before + (wave > w).select(c, Int32(0))
        total = total + c
    return before + incl - v, total


@traced
def radix_select(lds, tid, keys, base, n, k):
    """The best min(k, n) of the CTA's order keys (thread ``tid``'s ``keys``
    at places ``base`` .., below ``n``; places in thread order, so ties go to
    the lower place) into LDS slots 0 .. n_out in place order; returns
    ``n_out`` (uniform). Every thread calls it; ``lds``: ``select_words(k)``
    words. Ends with a barrier (slots readable, ``radix_slot``)."""
    lay = _layout(k)
    tid = pin_v(tid)
    lane = tid % 64
    wave = uniform(tid // 64)
    for i in range_constexpr(-(-lay["cnt"] // THREADS)):
        if tid + i * THREADS < lay["cnt"]:
            fx.ptr_store(Int32(0), lds + (tid + i * THREADS))
    gpu.barrier()
    prefix, remain, live = Int32(0), Int32(k), Int32(1)
    mask = 0
    for p in range_constexpr(PASSES):
        shift = 24 - 8 * p
        copies = COPIES if p == 0 else 1
        hoff = 0 if p == 0 else lay["hist"] + BINS * (p - 1)
        if live != 0:
            _count(
                lds, hoff, keys, base, n, lane, prefix, mask, shift, copies, lay["junk"]
            )
            got = _digit(lds + hoff, lane, copies, remain)
            prefix = prefix | (((got >> 16) & 255) << shift)
            remain = (((got >> 25) & 1) != 0).select(got & 0xFFFF, remain)
            # none hit (fewer than k keys): prefix 0 keeps them all
            live = ((got >> 25) & 1) & (((got >> 24) & 1) ^ 1)
        mask = mask | (0xFF << shift)
    # a key above the k-th's prefix, or equal to it and among the first
    # ``remain`` such in place order: one prefix sum of the two counts
    # (16-bit halves: fewer than 2^16 keys a CTA)
    assert len(keys) * THREADS < 1 << 16
    count = Int32(0)
    for e in range_constexpr(len(keys)):
        ok = (base + e) < n
        gt = (ok & u32_lt(prefix, keys[e])).select(Int32(1), Int32(0))
        count = count + gt + (ok & (keys[e] == prefix)).select(Int32(1 << 16), Int32(0))
    before, total = _cta_prefix(count, lane, wave, lds + lay["cnt"])
    ab, tb = before & 0xFFFF, (before >> 16) & 0xFFFF
    for e in range_constexpr(len(keys)):
        u = pin_v(keys[e])  # the masks again, not held across the scan
        ok = (base + e) < n
        gt = ok & u32_lt(prefix, u)
        tie = ok & (u == prefix)
        if gt | (tie & (tb < remain)):
            fx.ptr_store(
                fx.Vector.from_elements([base + e, u], Int32),
                lds + (lay["slots"] + 2 * (ab + fx.min(tb, remain))),
            )
        ab = ab + gt.select(Int32(1), Int32(0))
        tb = tb + tie.select(Int32(1), Int32(0))
    gpu.barrier()
    return (total & 0xFFFF) + fx.min((total >> 16) & 0xFFFF, remain)


@traced
def radix_slot(lds, place, n_out, k):
    """Slot ``place`` of ``radix_select``: (order key, place), (0, -1) past
    ``n_out``."""
    lay = _layout(k)
    v = fx.Vector(
        fx.ptr_load(
            lds + (lay["slots"] + 2 * fx.min(place, k - 1)),
            result_type=fx.Vector.make_type(2, Int32),
        )
    )
    have = place < n_out
    return have.select(v[1], Int32(0)), have.select(v[0], Int32(-1))
