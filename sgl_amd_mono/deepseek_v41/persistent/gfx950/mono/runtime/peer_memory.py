# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/runtime/peer_memory.py
"""Symmetric peer memory for in-kernel TP reductions."""

from __future__ import annotations

import torch

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.consensus import (
    MonoUnsupported,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.group_agreement import (
    group_agree,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    DeviceBytes,
    alloc_uncached,
    ipc_heap,
)


class PeerBuffer:
    """One uncached buffer per rank, every rank holding every peer's address
    (``addresses``, int64, indexed by TP rank). What lives where, and why no rank
    overwrites a peer's unread data, is the model's layout's to say.

    ``bytes`` is the data region, the part zeroed between steps; the step
    fence's slots sit past it (``step_begin``), and past them ``plain``, never
    zeroed: words a step overwrites whole before any read.

    The constructor is collective over ``group`` (an agreement that every rank
    allocated and exported its buffer, the handle exchange, then an agreement
    that every rank mapped every peer): every rank must reach it, so a runner
    reaches it only after ``group_agree``. A failed allocation, export or
    mapping on any rank raises ``MonoUnsupported`` on all of them.
    """

    def __init__(
        self,
        nbytes: int,
        group,
        rank: int,
        npes: int,
        device: torch.device,
        plain_bytes: int = 0,
    ):
        # imported here, not at module scope: `step_begin` compiles FlyDSL on
        # the way in, and `SymmetricPeerBuffer` below needs neither.
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_begin import (
            FENCE_BYTES,
        )

        self.rank = rank
        self._opened: list[int] = []
        self.local, handle, failure = 0, None, None
        try:
            # kept until the process exits (``uncached``): close() only drops
            # the views
            self.local = alloc_uncached(nbytes + FENCE_BYTES + plain_bytes)
            self.bytes = torch.as_tensor(DeviceBytes(self.local, nbytes), device=device)
            self.plain = torch.as_tensor(
                DeviceBytes(self.local + nbytes + FENCE_BYTES, plain_bytes),
                device=device,
            )
            if npes > 1:
                handle = ipc_heap().get_mem_handle_bytes(self.local)
        except Exception as err:  # noqa: BLE001 - agreed by every rank below
            failure = err
        # a rank's failed allocation or export, agreed before any rank enters
        # the handle exchange
        allocated = failure is None
        if npes > 1:
            allocated = group_agree(allocated, group)
        if not allocated:
            raise MonoUnsupported(
                f"peer memory allocation failed on {'this' if failure else 'another'}"
                " TP rank"
            ) from failure
        addresses = [self.local]
        if npes > 1:
            handles = ipc_heap().gather_object_list_via_broadcast(group, handle)
            addresses, failure = [], None
            try:
                for peer, handle in enumerate(handles):
                    if peer == rank:
                        addresses.append(self.local)
                    else:
                        base = ipc_heap().open_mem_handle(handle)
                        self._opened.append(base)
                        addresses.append(base)
            except Exception as err:  # noqa: BLE001 - agreed by every rank below
                failure = err
            if not group_agree(failure is None, group):
                self.close()
                raise MonoUnsupported(
                    f"peer memory handshake failed on {'this' if failure else 'another'}"
                    " TP rank"
                ) from failure
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def check_ranks(self, ranks: int, what: str) -> None:
        """Refuse a build whose kernels read ``ranks`` peer bases from this
        buffer's table (``addresses``: one a rank of its group) unless the
        table holds exactly ``ranks``: with fewer entries the kernels would
        take the bytes past the table for peer addresses, with more they would
        leave ranks out. Once a build, not a launch."""
        held = self.addresses.numel()
        if ranks != held:
            raise ValueError(
                f"{what}: its kernels read {ranks} ranks' peer buffers, "
                f"the peer group holds {held}"
            )

    def kernel_args(self) -> dict:
        """A kernel's view of the group, by ABI name: this rank's buffer
        (``sym``), the table of every rank's (``peers``) and the TP ``rank``."""
        return {
            "sym": self.local,
            "peers": self.addresses.data_ptr(),
            "rank": self.rank,
        }

    def close(self) -> None:
        """Close the peer mappings and drop the local buffer's views; idempotent.
        Only once no kernel of any rank can still touch it (the runner is being
        dropped). The memory itself stays (``uncached``)."""
        opened, self._opened = self._opened, []
        for base in opened:
            ipc_heap().close_mem_handle(base)
        if self.local:
            self.bytes = self.plain = None
            self.local = 0


# ---------------------------------------------------------------------------
# A SECOND implementation of the same idea, used by GLM-5.2's kernel.
#
# Both take their memory from `uncached.alloc_uncached`; `PeerBuffer` above
# exchanges IPC handles through aiter (`UncachedIpcHeap`), `SymmetricPeerBuffer`
# below through `hip_ipc` and torch.distributed. They are not two copies of one
# routine -- they differ in how they exchange and close IPC handles -- so
# merging them is a behaviour change on a GPU, not a
# move, and a wrong merge is silent wrong numerics rather than a failing
# import. They sit together so the duplication is visible and the next person
# to touch peer memory has to decide, instead of finding the second one later.
# ---------------------------------------------------------------------------
