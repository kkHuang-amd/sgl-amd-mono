# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Engram's projection fetched by the rows' owners.

One kernel; the projection and the gate are
the installed ones.
"""

import triton
import triton.language as tl


@triton.jit
def _take(SRC, OUT, at, live, peer, SIZE: tl.constexpr, PLAIN: tl.constexpr):
    if PLAIN:
        v = tl.load(
            SRC + at, mask=live, other=0
        )  # the bench's: as aiter's gather reads
    else:
        v = tl.load(SRC + at, mask=live, other=0, cache_modifier=".cv", volatile=True)
    tl.store(OUT + peer * SIZE + at, v, mask=live)


@triton.jit
def _pull(
    P0,
    P1,
    P2,
    P3,
    BOXES,
    HERE,
    SEEN,
    OUT,
    ERR,
    spins,
    trap,
    RANK,
    SIZE: tl.constexpr,
    CHUNKS: tl.constexpr,
    B: tl.constexpr,
    WARPS: tl.constexpr,
    PLAIN: tl.constexpr,
):
    """This rank's own rows from every rank's projection: a program a (rank, chunk of B values).

    It first writes its step count into the cell program (this rank, chunk) of the other rank
    waits on. A launch starts only behind the one before it, so the count says that this rank's
    projection is written; the other rank's count, waited for here, says the same of its own.
    Only then the rows are read, past every cache. P0..P3: this rank's first row in each rank's
    projection. They are arguments, not addresses out of a table: Triton knows no alignment of a
    loaded address, reads 2 bytes at a time there and loops over the lanes for the address."""
    pid = tl.program_id(0)
    peer = pid // CHUNKS
    c = pid % CHUNKS
    count = tl.load(SEEN + pid) + 1
    tl.store(
        (tl.load(BOXES + peer) + (RANK * CHUNKS + c) * 4).to(tl.pointer_type(tl.int32)),
        count,
    )
    lane = tl.arange(0, 64 * WARPS)
    one = lane == 0
    cell = HERE + pid + lane * 0
    got = tl.load(cell, mask=one, other=0, cache_modifier=".cv", volatile=True)
    late = tl.max((one & (got != count)).to(tl.int32), 0)
    n = 0
    while (late > 0) & (n < spins):
        got = tl.load(cell, mask=one, other=0, cache_modifier=".cv", volatile=True)
        late = tl.max((one & (got != count)).to(tl.int32), 0)
        n += 1
    if late > 0:
        tl.atomic_cas(ERR, 0, 1)
        if trap > 0:
            # trap is 2 (Triton makes an argument of 1 a constant): the null page, the launch,
            # and with it the server, ends here (guard.stop_launch)
            tl.store((trap - 2).to(tl.int64).to(tl.pointer_type(tl.int32)), 1)
    at = c * B + tl.arange(0, B)
    live = at < SIZE
    if peer == 0:
        _take(P0, OUT, at, live, peer, SIZE, PLAIN)
    elif peer == 1:
        _take(P1, OUT, at, live, peer, SIZE, PLAIN)
    elif peer == 2:
        _take(P2, OUT, at, live, peer, SIZE, PLAIN)
    else:
        _take(P3, OUT, at, live, peer, SIZE, PLAIN)
    tl.store(SEEN + pid, count)
