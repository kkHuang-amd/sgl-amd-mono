# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/debug.py
"""``MONO_MONO_DEBUG`` builds of the V4.1 kernels: every mailbox wait bounded
(``sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync._spin_bounded``), a wait that gives up recording its
region, pair index, tags and CTA in the scratch words at the build's
``diag_off``; the runner raises with the records after the step."""

import flydsl.expr as fx

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    PEER_REGIONS,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import Mailbox
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.debug import region_ids

# the peer regions and the merged K2's readiness flags, besides the scratch
# layouts' regions
OTHER_REGIONS = (*PEER_REGIONS, "xrdy")


def mailbox(layer, scratch, diag_off, regions, epoch) -> Mailbox:
    """The kernel's mailbox for tag ``layer``, the step's ``epoch``
    (``peer_layout.step_epoch``, read once a launch) in its tag: bounded
    waits recording into ``scratch`` at ``diag_off`` in a debug build
    (``diag_off`` >= 0)."""
    if diag_off < 0:
        return Mailbox(layer, epoch=epoch)
    ids = region_ids((*regions, *OTHER_REGIONS))
    return Mailbox(layer, scratch + fx.Int64(diag_off), ids, epoch=epoch)
