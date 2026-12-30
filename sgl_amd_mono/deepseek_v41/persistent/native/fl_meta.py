# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Which of the step's failure flags are raised, told to every rank (host side:
fl_live.py). Not a launch of its own in a served step: ``_flags_at`` runs as further
workgroups of the launch that commits the Engram history behind the acceptance (the kernels
``fl.py`` appends to this file); ``_collect`` is the launch for a step without that one.

``INFO`` holds a step's numbers in one word whose lowest and 40th bit are set, a value no
Triton specialisation tells from another: 1 | long tasks << 1 | short ones << 11 | kind of
step << 21 | rank << 27 | rows of the launch it rides on << 29 | 1 << 40.
"""

import triton
import triton.language as tl

UNITS, WORDS = 32, 64  # a long task: 32 pieces of 64 words, all in flight together
SMALL = 128  # most bytes of a short one


@triton.jit
def _flags_at(
    w,
    INFO,
    TASKS,
    OWN,
    PEERS,
    CELLS: tl.constexpr,
    HEAD: tl.constexpr,
    UNITS_: tl.constexpr,
    WORDS_: tl.constexpr,
    SMALL_: tl.constexpr,
    TP: tl.constexpr,
):
    """Task w reads its flag bytes; any that is not zero adds one to cell HEAD + w of this
    rank's part of every rank's box. Cells only ever grow and each has one writer, so nothing
    is cleared and no raised flag can be lost. Behind the tasks one program counts the step."""
    long = ((INFO >> 1) & 1023).to(tl.int32)
    items = long + ((INFO >> 11) & 1023).to(tl.int32)
    mine = ((INFO >> 27) & 3).to(tl.int32) * CELLS
    if w < items:
        bad = tl.full((), 0, tl.int32)
        if w < long:
            # sixteen byte aligned, which the host side has checked
            at = tl.load(TASKS + w * UNITS_ + tl.arange(0, UNITS_)) // 16 * 16
            x = tl.load(
                at[:, None].to(tl.pointer_type(tl.int32))
                + tl.arange(0, WORDS_)[None, :]
            )
            bad = tl.max(tl.max((x != 0).to(tl.int32), 1), 0)
        else:
            place = tl.load(TASKS + w * UNITS_)
            size = tl.load(TASKS + w * UNITS_ + 1)
            k = tl.arange(0, SMALL_)
            y = tl.load(place.to(tl.pointer_type(tl.uint8)) + k, mask=k < size, other=0)
            bad = tl.max((y != 0).to(tl.int32), 0)
        if bad != 0:
            n = tl.load(OWN + HEAD + w) + 1
            tl.store(OWN + HEAD + w, n)
            for r in tl.static_range(TP):
                tl.store(
                    (tl.load(PEERS + r) + (mine + HEAD + w) * 4).to(
                        tl.pointer_type(tl.int32)
                    ),
                    n,
                )
    else:
        step = tl.load(OWN) + 1
        tl.store(OWN, step)
        for r in tl.static_range(TP):
            box = (tl.load(PEERS + r) + mine * 4).to(tl.pointer_type(tl.int32))
            tl.store(box, step)
            tl.store(box + 1, ((INFO >> 21) & 63).to(tl.int32))


@triton.jit
def _collect(
    INFO,
    TASKS,
    OWN,
    PEERS,
    CELLS: tl.constexpr,
    HEAD: tl.constexpr,
    UNITS_: tl.constexpr,
    WORDS_: tl.constexpr,
    SMALL_: tl.constexpr,
    TP: tl.constexpr,
):
    _flags_at(
        tl.program_id(0),
        INFO,
        TASKS,
        OWN,
        PEERS,
        CELLS,
        HEAD,
        UNITS_,
        WORDS_,
        SMALL_,
        TP,
    )


@triton.jit
def _commit_relay_at(
    WORK,
    HIST,
    TOKENS,
    SLOTS,
    COMMIT,
    LIVE,
    GATE,
    LENS,
    BONUS,
    NEW_LENS,
    NEW_TOKENS,
    H_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    T_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """After the acceptance, in the verify graph: SGLang's ``_engram_commit_history_kernel``
    (gated) and the two scatters of ``_scatter_future_relay`` (not gated)."""
    row = WORK
    slot = tl.load(SLOTS + row).to(tl.int64)
    tl.store(NEW_LENS + slot, tl.load(LENS + row))
    tl.store(NEW_TOKENS + slot, tl.load(BONUS + row))
    live = (tl.load(LIVE + row) != 0) & (tl.load(GATE) != 0)
    col = tl.arange(0, BLOCK)
    src = tl.load(COMMIT + row) + col
    valid = live & (col < WIDTH)
    old = tl.load(HIST + slot * H_STRIDE + src, mask=valid & (src < WIDTH), other=0)
    new = tl.load(
        TOKENS + row * T_STRIDE + src - WIDTH, mask=valid & (src >= WIDTH), other=0
    )
    values = tl.where(src < WIDTH, old, new)
    # every lane has read the old row before any lane overwrites it
    tl.debug_barrier()
    tl.store(HIST + slot * H_STRIDE + col, values, mask=valid)


@triton.jit
def _relay_flags(
    HIST,
    TOKENS,
    SLOTS,
    COMMIT,
    LIVE,
    GATE,
    LENS,
    BONUS,
    NEW_LENS,
    NEW_TOKENS,
    INFO,
    TASKS,
    OWN,
    PEERS,
    H_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    T_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    CELLS: tl.constexpr,
    HEAD: tl.constexpr,
    UNITS_: tl.constexpr,
    WORDS_: tl.constexpr,
    SMALL_: tl.constexpr,
    TP: tl.constexpr,
):
    work = tl.program_id(0)
    rows = ((INFO >> 29) & 15).to(tl.int32)
    if work < rows:
        _commit_relay_at(
            work,
            HIST,
            TOKENS,
            SLOTS,
            COMMIT,
            LIVE,
            GATE,
            LENS,
            BONUS,
            NEW_LENS,
            NEW_TOKENS,
            H_STRIDE,
            WIDTH,
            T_STRIDE,
            BLOCK,
        )
    else:
        _flags_at(
            work - rows,
            INFO,
            TASKS,
            OWN,
            PEERS,
            CELLS,
            HEAD,
            UNITS_,
            WORDS_,
            SMALL_,
            TP,
        )


# the arguments of the launch the flags ride on, without the flags' own
NAMES = {
    "_relay_flags": (
        "HIST",
        "TOKENS",
        "SLOTS",
        "COMMIT",
        "LIVE",
        "GATE",
        "LENS",
        "BONUS",
        "NEW_LENS",
        "NEW_TOKENS",
        "H_STRIDE",
        "WIDTH",
        "T_STRIDE",
        "BLOCK",
    )
}
