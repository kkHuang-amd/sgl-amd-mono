# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 55f811b4c, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.: atom/mono/device/select.py (the radix select)
"""An exact top-k of a CTA's keys by radix passes over u32 order keys, keys in registers.

``order_key`` maps fp32 bits to a u32 (held in an Int32) whose unsigned order is the float order
with -0 below +0 and a NaN by its bits (SGLang's ``extract_exact_bin``). ``radix_select`` finds the
k-th key by 8-bit passes, ending at the first pass whose digit's keys are all taken, then puts the
winners -- the keys above the k-th, then its ties lowest place first -- into LDS slots in place
order. Integer counts only, so every CTA and rank agrees on the answer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from sgl_amd_mono.common.ops import fresh, uniform, wave_prefix_dpp, wave_umax
from sgl_amd_mono.common.plan import THREADS, WAVES

INT_MIN = -(2**31)


def u32_lt(a, b):
    """a < b as unsigned 32-bit keys held in Int32s: both sign bits flipped, compared signed."""
    return (a ^ fx.Int32(INT_MIN)) < (b ^ fx.Int32(INT_MIN))


def order_key(bits):
    """u32 order key of fp32 bits, held in an Int32."""
    return (bits < 0).select(~bits, bits | INT_MIN)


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


def _signed(m: int) -> int:
    return m - (1 << 32) if m >= 1 << 31 else m


def _count(lds, hoff, keys, base, n, lane, prefix, mask, shift, copies, junk):
    """Count the keys at places base .. below n matching ``prefix`` under the static ``mask`` by
    their digit at ``shift`` (``copies`` > 1: lane l's copy), then the barrier. A key that does not
    count adds to its lane's junk word: no branch a key, no two lanes on one word."""
    if const_expr(copies > 1):
        hoff = hoff + (lane % copies) * H0_STRIDE
    for e in range_constexpr(len(keys)):
        u = fresh(keys[e])  # the masks rebuilt a pass, not held across passes
        m = (base + e) < n
        if const_expr(mask != 0):
            m = m & ((u & Int32(_signed(mask))) == prefix)
        at = m.select(hoff + ((u >> shift) & 255), junk + lane)
        fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
    gpu.barrier()


def _digit(h, lane, copies, remain):
    """From histogram ``h`` (the sum of its ``copies``): the digit holding the ``remain``-th
    largest counted key, one uniform word ``hit << 25 | whole << 24 | digit << 16 | remain'``
    (``remain'`` still to take in the digit, ``whole`` 1 if that is all of its keys; 0: fewer than
    ``remain`` counted)."""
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
    return wave_umax(pick)  # one lane at most holds the digit


@flyc.jit
def _cta_prefix(v, lane, wave, cnt):
    """(exclusive prefix of ``v`` in thread order, CTA total): one barrier. ``cnt`` (WAVES words)
    is ``radix_select``'s own, read last before its ending barrier."""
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


@flyc.jit
def radix_select(lds, tid, keys, base, n, k):
    """The best min(k, n) of the CTA's order keys (thread ``tid``'s ``keys`` at places ``base`` ..,
    below ``n``; places in thread order, so ties go to the lower place) into LDS slots 0 .. n_out in
    place order; returns ``n_out`` (uniform). Every thread calls it; ``lds``: ``select_words(k)``
    words. Ends with a barrier (slots readable, ``radix_slot``)."""
    lay = _layout(k)
    tid = fresh(tid)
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
    # a key above the k-th's prefix, or equal to it and among the first ``remain`` such in place
    # order: one prefix sum of the two counts (16-bit halves: fewer than 2^16 keys a CTA)
    assert len(keys) * THREADS < 1 << 16
    count = Int32(0)
    for e in range_constexpr(len(keys)):
        ok = (base + e) < n
        gt = (ok & u32_lt(prefix, keys[e])).select(Int32(1), Int32(0))
        count = count + gt + (ok & (keys[e] == prefix)).select(Int32(1 << 16), Int32(0))
    before, total = _cta_prefix(count, lane, wave, lds + lay["cnt"])
    ab, tb = before & 0xFFFF, (before >> 16) & 0xFFFF
    for e in range_constexpr(len(keys)):
        u = fresh(keys[e])  # the masks again, not held across the scan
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


def radix_slot(lds, place, n_out, k):
    """Slot ``place`` of ``radix_select``: (order key, place), (0, -1) past ``n_out``."""
    lay = _layout(k)
    v = fx.Vector(
        fx.ptr_load(
            lds + (lay["slots"] + 2 * fx.min(place, k - 1)),
            result_type=fx.Vector.make_type(2, Int32),
        )
    )
    have = place < n_out
    return have.select(v[1], Int32(0)), have.select(v[0], Int32(-1))
