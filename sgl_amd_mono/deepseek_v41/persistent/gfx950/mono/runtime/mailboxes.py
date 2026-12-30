# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/runtime/mailboxes.py
"""A runner's mailboxes and where a step begins with them.

A mailbox tag is a layer's, so a pair left from one step would pass for the
next step's unless something tells them apart. Without an epoch, every
buffer holding pairs is zeroed before a step's first kernel. With one
(``begin_step``'s ``epoch``), the tags carry the step's epoch, which tells a
step's pairs from every earlier step's until it wraps: the buffers are
zeroed only where it wraps, the words no tag guards every step. Either way
the peer fence then holds every rank until all of them zeroed, so no peer's
first push of the step lands on an unzeroed buffer or is wiped by a late
zeroing (``step_begin``, one launch). At the step's start, not its end: a
step that stopped half-way leaves nothing for the next one to trip on.
"""

import torch

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.peer_memory import (
    PeerBuffer,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_begin import (
    STATE_WORDS,
    step_begin,
)


class StepMailboxes:
    """``peers``' data region and this rank's ``scratch`` buffers, cleared
    together by ``begin_step``. ``debug``: a bounded fence wait, a rank that
    never arrived reported by ``missing_ranks``."""

    def __init__(
        self, peers: PeerBuffer, *scratch: torch.Tensor, debug: bool = False
    ) -> None:
        self.peers = peers
        self._scratch = scratch
        self._debug = debug
        self._state = torch.zeros(
            STATE_WORDS, dtype=torch.int64, device=peers.bytes.device
        )

    def begin_step(self, extents=None, epoch=None) -> None:
        """Before the step's first kernel, on its stream (a graph records it).
        ``extents``: only what this step's width uses (``step_begin``); every
        buffer whole by default. ``epoch``: the step's epoch word and the
        ranges zeroed every step (``step_begin``'s), the extents then zeroed
        only where the epoch wraps."""
        step_begin(self._scratch, self.peers, self._state, self._debug, extents, epoch)
