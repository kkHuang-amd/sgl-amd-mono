# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/sgl_step_begins.py
"""Several owners' step begins in one launch.

``runtime.step_begin``'s kernel body, an owner every ``BLOCKS`` workgroups: each owner
has its own peers, state, epoch word, ranges and fence, and no workgroup of one waits on
another's. The arguments, constant once the owners are bound, come from a table in
memory: ``table`` [owners, WORDS] int64, a row the original's twenty, the owner's
rank among them. Two steps' begins never overlap (one stream), so neither do their fences.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    CM_DEV,
    CM_SYS,
    i64_of,
    kernel_symbol,
    launcher,
    rsrc,
    traced,
    uniform,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ranks import peer_bases
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key import (
    key_tuple,
    source_digest,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import (
    BLOCKS,
    THREADS,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.layout import EPOCH_MASK
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.abi import KernelAbi
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.kernels import builds
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_begin import (
    ARRIVED,
    EPOCH,
    EVERY_STEP,
    MAX_SCRATCH,
    _ld64,
    _zero,
    check_clear,
    fence_step,
)

_CURRENT_STREAM = fx.Stream(None)
WORDS = 2 * MAX_SCRATCH + 5 + 2 * EVERY_STEP + 1  # an owner's arguments, 20
NAMES = (
    "s0", "n0", "s1", "n1", "s2", "n2", "s3", "n3", "peers", "peer_n", "fence_off",
    "rank", "state", "a0", "m0", "a1", "m1", "a2", "m2", "epoch_off",
)  # fmt: skip
assert len(NAMES) == WORDS and (MAX_SCRATCH, EVERY_STEP) == (4, 3)
ABI = KernelAbi(("table",))


@dataclass(frozen=True)
class StepBeginsBuild:
    owners: int = 3
    tp: int = 4

    def __post_init__(self):
        assert 1 <= self.owners <= 4 and self.tp == 4


def arguments(peers, state, extents, epoch) -> list:
    """An owner's row: ``step_begin.step_begin``'s arguments, its checks included."""
    peer_n, ranges = extents
    epoch_off, every = epoch
    check_clear(
        peers.bytes.data_ptr(), peers.bytes.nbytes, peer_n, ranges, epoch_off, every
    )
    assert epoch_off >= 0
    row = [v for at_n in ranges for v in at_n] + [0, 0] * (MAX_SCRATCH - len(ranges))
    row += [peers.addresses.data_ptr(), peer_n, peers.bytes.nbytes, peers.rank]
    row += [state.data_ptr()]
    row += [v for at_n in every for v in at_n] + [0, 0] * (EVERY_STEP - len(every))
    return [*map(int, row), int(epoch_off)]


@traced
def begin(a, bid, tid, tp):
    """``step_begin``'s body for the owner of arguments ``a``, its workgroup ``bid``."""
    lane0, stride = bid * THREADS + tid, BLOCKS * THREADS
    bases = peer_bases(a["peers"], tp)
    rank = fx.Int32(a["rank"])
    own = bases[rank]
    state, epoch_off = a["state"], a["epoch_off"]
    e = _ld64(rsrc(state), EPOCH) + 1
    wraps = (fx.Int32((e - 1) & 0xFFFFFFFF) & EPOCH_MASK) == 0
    zero_n = lambda n: wraps.select(n, fx.Int64(0))
    _zero(own, zero_n(a["peer_n"]), lane0, stride, CM_SYS)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (bid != 0) & (tid == 0):
        bo.buffer_store(
            fx.Int32(e & 0xFFFFFFFF), rsrc(state), ARRIVED * 2 + bid,
            cache_modifier=CM_DEV,
        )  # fmt: skip
    if (bid == 0) & (tid < 64):

        def epoch_word():
            if tid == 0:
                bo.buffer_store(
                    fx.Int32(e & 0xFFFFFFFF), rsrc(own + epoch_off), 0,
                    cache_modifier=CM_DEV,
                )  # fmt: skip

        fence_step(bases, a["fence_off"], rank, state, e, tp, False, wraps, epoch_word)
    for k in range_constexpr(MAX_SCRATCH):
        _zero(a[f"s{k}"], zero_n(a[f"n{k}"]), lane0, stride)
    for k in range_constexpr(EVERY_STEP):
        _zero(a[f"a{k}"], a[f"m{k}"], lane0, stride)


@builds(StepBeginsBuild, ABI)
def build_step_begins(key: StepBeginsBuild):
    keyed = key_tuple(key, source_digest("mono"))
    name = kernel_symbol("v41_sgl_step_begins", n=key.owners, tp=key.tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def step_begins(table: Int64):
        tid, block = fx.thread_idx.x, fx.block_idx.x
        row = rsrc(table + fx.Int64(block // BLOCKS) * (WORDS * 8))
        a = {}
        for k in range_constexpr(0, WORDS, 2):
            w = fx.Vector(bo.buffer_load(row, k * 2, vec_width=4, dtype=T.i32))
            w = [uniform(w[e]) for e in range(4)]
            a[NAMES[k]], a[NAMES[k + 1]] = i64_of(w[0], w[1]), i64_of(w[2], w[3])
        begin(a, block % BLOCKS, tid, key.tp)
        _ = keyed

    @launcher(name)
    def launch(table: Int64, stream: fx.Stream = _CURRENT_STREAM):
        _ = keyed
        step_begins(table).launch(
            grid=(key.owners * BLOCKS,), block=(THREADS,), stream=stream
        )

    ABI.check(step_begins, launch)
    return launch
