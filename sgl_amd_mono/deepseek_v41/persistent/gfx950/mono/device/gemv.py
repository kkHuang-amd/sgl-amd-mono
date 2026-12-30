# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/device/gemv.py
"""bf16 GEMV pieces mono kernels share (K3's K1 / K2, the DSA indexer): 16
weight rows a task against up to 16 token rows in LDS, one
``mfma_f32_16x16x32_bf16`` per 32 K.

K is walked in 128-wide chunks, wave w taking chunks w, w + 8, ...; a lane reads
64 contiguous bytes of its row a chunk (4 dwordx4 at q 32 + g 8 elements: lane
group g = lane / 16), and the token rows are read at the same K. The K order
inside a chunk is a permutation both operands share, so the dot is unchanged.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    CM_NT,
    lds_dma,
    rsrc,
    traced,
    uniform,
    xshfl,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import WAVES

ROWS = 16
KCH = 128


def chunks(k):
    """A wave's K chunks for K = ``k``: (count a wave, total)."""
    n = k // KCH
    return (n + WAVES - 1) // WAVES, n


def loads(lane, wave, w, row0, k, nt=True, ldk=None, k0=0, paired=False):
    """This wave's operands of weight rows ``row0`` .. + 16 (row-major, ``ldk``
    bf16 a row at ``w``, K columns ``k0`` .. ``k0 + k``): a list a chunk
    (clamped into K: ``mfmas`` zeroes the extra), ``chunk_ops``' each."""
    per, n = chunks(k)
    ldk = k if ldk is None else ldk
    r_w = rsrc(w)
    cm = CM_NT if nt else 0
    return [
        chunk_ops(
            r_w, row0, ldk, k0 + fx.min(wave + WAVES * i, n - 1) * KCH, lane, paired, cm
        )
        for i in range(per)
    ]


def chunk_ops(r_w, row0, ldk, kcol, lane, paired=False, cm=CM_NT):
    """The four MFMA A operands of one 128-column chunk (columns ``kcol`` ..)
    of weight rows ``row0`` .. + 16 (``ldk`` bf16 a row): slab q's lane holds
    row lane % 16, 8 columns from 32 q + (lane / 16) 8.

    A load takes one slab of the 16 rows (64 B each, rows a row apart), or
    with ``paired`` two slabs of 8 rows -- whole 128 B lines: lane r < 8 the
    even slab of row r, lane r >= 8 the odd slab of row r - 8, and a lane ^ 8
    swap and a select put the layout back, the same values. Coalescing sees a
    load's addresses, not its lane order. It holds the pair's registers a
    while: a build at the VGPR edge spills with it (K3 K1 at S <= 16)."""
    r16 = lane % ROWS
    k = kcol + (lane // ROWS) * 8

    def load(row, col):
        return fx.Vector(
            bo.buffer_load(
                r_w, (row * ldk + col) // 2, vec_width=4, dtype=T.i32, cache_modifier=cm
            )
        )

    if not paired:
        return [load(row0 + r16, k + 32 * q) for q in range(4)]
    # slab pair p of rows 8 h .. 8 h + 7
    got = [
        [load(row0 + 8 * h + r16 % 8, k + 32 * (2 * p + r16 // 8)) for h in range(2)]
        for p in range(2)
    ]
    lo = r16 < 8
    ops = []
    for p in range(2):
        a, b = got[p]
        ops.append(_select4(lo, a, _swap8(b)))  # slab 2 p
        ops.append(_select4(lo, _swap8(a), b))  # slab 2 p + 1
    return ops


def _swap8(v):
    """A 4-dword operand from lane ^ 8 (within a 16-lane row)."""
    return fx.Vector.from_elements([xshfl(v[e], 8) for e in range(4)], fx.Int32)


def _select4(cond, a, b):
    return fx.Vector.from_elements(
        [cond.select(a[e], b[e]) for e in range(4)], fx.Int32
    )


# RED, a CTA's GEMV accumulators in LDS: each wave's 16x16 MFMA C, lane
# 16 g + col holding rows 4 g .. 4 g + 3 of token column col, and the reduction
# over the waves that reads them back a (row, token) a thread. A reduction's
# lanes walk the rows down a lane group and the tokens across the groups; in
# the C layout those rows sit a lane group (a multiple of the banks' words)
# apart, so they would read one bank. The column is swizzled within its group
# by the group: the same values, spread over the banks.


def acc_word(w, g, col):
    """RED's word of wave ``w``'s lane (g, col) C quad."""
    return (w * 64 + g * 16 + (col ^ (4 * g))) * 4


def acc_sum(red, r, t, waves=None):
    """Row r, token t of the waves' accumulators at ``red``, summed in wave
    order from 0 (``waves``: which, in order; all of them by default)."""
    tot = fx.Float32(0.0)
    for w in waves if waves is not None else range(WAVES):
        tot = tot + fx.ptr_load(red + (acc_word(w, r // 4, t) + r % 4))
    return tot


DMA_PIECE = 16  # bytes a lane of an LDS DMA copy
DMA_RUN = 64 * DMA_PIECE  # bytes a wave's copy
DMA_OFFSET_SPAN = 4096  # a buffer instruction's offset field: bytes 0 .. 4095


def dma_rows(
    r_src, wave, lane, rows, src_row_bytes, nbytes, lds, lds_row_words, aux=0, src_at=0
):
    """Bytes 0 .. ``nbytes`` (whole 16 B) of rows 0 .. rows - 1 of the
    resource ``r_src`` from its byte ``src_at`` (wave-uniform: one resource for
    every slice of a source), rows ``src_row_bytes`` apart, into LDS rows of
    ``lds_row_words`` words at the word pointer ``lds`` by LDS DMA, no VGPR
    holding them: a row in runs of 64 lanes' 16-byte pieces, a run one wave's
    copy -- the row's whole KBs, then its tail as the row's last KB (a whole
    run over bytes the one before copied too: source and LDS move alike, so
    the same bytes land on the same words); a row short of a KB one run
    whose lanes past its end are masked off (``_dma_lanes``). The rows are dealt over the
    waves, a wave every run of its rows: a row's address and LDS word once,
    its runs at build-time offsets from them (no division, no per-run read
    of a lane). A wave past the last row copies it again, the same bytes to
    the same place, so the dealing takes no branch. The caller waits for its
    wave's copies (``ring_copies_landed``) before the barrier that publishes
    them."""
    wide = nbytes // DMA_RUN * DMA_RUN
    runs = [(at, 64) for at in range(0, wide, DMA_RUN)]
    if const_expr(nbytes > wide > 0):
        runs.append((nbytes - DMA_RUN, 64))
    elif const_expr(nbytes > wide):
        runs.append((0, nbytes // DMA_PIECE))
    w = uniform(wave)
    piece = lane * DMA_PIECE
    first, dst0 = src_at + w * src_row_bytes, lds + uniform(w * lds_row_words)
    for i in range_constexpr(-(-rows // WAVES)):
        if const_expr((i + 1) * WAVES <= rows):
            # a whole group of rows: a build-time step from the first
            row_at = first + i * WAVES * src_row_bytes
            dst = dst0 + i * WAVES * lds_row_words
        else:
            row = fx.min(w + i * WAVES, fx.Int32(rows - 1))
            row_at = src_at + row * src_row_bytes
            dst = lds + uniform(row * lds_row_words)
        for at, lanes in runs:
            # the run's distance into the row: whole DMA_OFFSET_SPANs on the
            # row's address (wave uniform, the copy's SGPR offset: the lane's
            # piece one VGPR for every copy), the rest the copy's own offset
            # (source and LDS alike)
            span = at // DMA_OFFSET_SPAN * DMA_OFFSET_SPAN
            _dma_lanes(
                r_src, piece, row_at + span, dst + span // 4, lane, lanes, aux,
                at - span,
            )  # fmt: skip


@traced
def _dma_lanes(r_src, piece, base, dst, lane, lanes, aux, offset):
    """One wave's 16-byte LDS DMA copy by its lanes below ``lanes``, at
    ``offset`` bytes past ``base`` + ``piece`` / ``dst`` (``lds_dma``): lane l
    lands at a fixed l * 16 bytes past that, so a run short of 64 pieces masks
    its lanes past the end -- moved back over the bytes before, its pieces
    would land at the wrong LDS words."""
    if const_expr(lanes == 64):
        lds_dma(r_src, piece, dst, DMA_PIECE, aux, offset, base)
    else:
        if lane < lanes:
            lds_dma(r_src, piece, dst, DMA_PIECE, aux, offset, base)
