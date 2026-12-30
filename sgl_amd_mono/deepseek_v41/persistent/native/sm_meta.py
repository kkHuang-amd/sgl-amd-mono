# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The step's small launches between acceptance and target, three kernels.

Each does what the launches it replaces do, a program a request, nothing more: no rule of
sampling or acceptance is in here, only the copies around them. ``sm.py`` launches them.
"""

import triton
import triton.language as tl


@triton.jit
def _commit_relay(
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
    row = tl.program_id(0)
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
def _step_inputs(
    INDEX,
    REL_LENS,
    REL_TOKENS,
    REQ,
    R2T,
    SEQ,
    BONUS,
    LOC,
    POS,
    BLOCK_IDS,
    S_IDS,
    S_POS,
    S_LOC,
    S_REQ,
    S_SEQ,
    RAW_REQ,
    RAW_SEQ,
    RAW_LOC,
    POOL: tl.constexpr,
    W: tl.constexpr,
    G: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    RAW_OWN: tl.constexpr,
):
    """Before the draft: the relay read back by request slot, the verify window (cache
    places, positions, anchor), the draft graph's five input slots and its raw metadata."""
    r = tl.program_id(0)
    i = tl.load(INDEX + r).to(tl.int64)
    seq = tl.load(REL_LENS + i)
    bonus = tl.load(REL_TOKENS + i)
    req = tl.load(REQ + r)
    tl.store(SEQ + r, seq)
    tl.store(BONUS + r, bonus)
    tl.store(S_REQ + r, req)
    tl.store(S_SEQ + r, seq)
    j = tl.arange(0, 8)
    window = j < W
    loc = tl.load(R2T + req.to(tl.int64) * POOL + seq + j, mask=window, other=0)
    pos = seq + j
    tl.store(LOC + r * W + j, loc.to(tl.int64), mask=window)
    tl.store(POS + r * W + j, pos, mask=window)
    # the draft reads the window's first G columns; its ids are the anchor, then mask tokens
    draft = j < G
    ids = tl.load(BLOCK_IDS + r * ID_STRIDE + j, mask=draft & (j > 0), other=0)
    tl.store(S_IDS + r * G + j, tl.where(j == 0, bonus, ids), mask=draft)
    tl.store(BLOCK_IDS + r * ID_STRIDE, bonus)
    tl.store(S_POS + r * G + j, pos, mask=draft)
    tl.store(S_LOC + r * G + j, loc.to(tl.int64), mask=draft)
    tl.store(RAW_LOC + r * G + j, loc.to(tl.int32), mask=draft)
    if RAW_OWN:
        tl.store(RAW_REQ + r, req)
        tl.store(RAW_SEQ + r, seq)


@triton.jit
def _verify_inputs(
    TEMPS_IN,
    OFFSET_IN,
    SIM_IN,
    IDS,
    POS,
    LOC,
    REQ,
    SEQ,
    TEMPS,
    OFFSET,
    SIM,
    LEN,
    SEED,
    S_IDS,
    S_POS,
    S_LOC,
    S_REQ,
    S_SEQ,
    RAW_REQ,
    RAW_SEQ,
    RAW_LOC,
    sim,
    W: tl.constexpr,
    TEMPERATURE: tl.constexpr,
    SIM_BONUS: tl.constexpr,
    SIM_LEN: tl.constexpr,
    RAW_OWN: tl.constexpr,
):
    """Between draft and target: the verify head's staged temperatures and noise counter,
    the simulated length and seed (benchmark mode; ``sim``: 1 | seed << 1 | length << 32 |
    1 << 40, a value no Triton specialisation tells from another), the verify graph's five
    input slots, its raw metadata."""
    r = tl.program_id(0)
    if TEMPERATURE:
        tl.store(TEMPS + r, tl.load(TEMPS_IN + r))
        if r == 0:
            tl.store(OFFSET, tl.load(OFFSET_IN))
    if SIM_BONUS:
        tl.store(SIM + r, tl.load(SIM_IN + r))
    if SIM_LEN:
        if r == 0:
            tl.store(LEN, ((sim >> 32) & 255).to(tl.int64))
            tl.store(SEED, ((sim >> 1) & 0x7FFFFFFF).to(tl.int32))
    req = tl.load(REQ + r)
    seq = tl.load(SEQ + r)
    tl.store(S_REQ + r, req)
    tl.store(S_SEQ + r, seq)
    j = tl.arange(0, 8)
    window = j < W
    at = r * W + j
    loc = tl.load(LOC + at, mask=window, other=0)
    tl.store(S_IDS + at, tl.load(IDS + at, mask=window, other=0), mask=window)
    tl.store(S_POS + at, tl.load(POS + at, mask=window, other=0), mask=window)
    tl.store(S_LOC + at, loc, mask=window)
    tl.store(RAW_LOC + at, loc.to(tl.int32), mask=window)
    if RAW_OWN:
        tl.store(RAW_REQ + r, req)
        tl.store(RAW_SEQ + r, seq)
