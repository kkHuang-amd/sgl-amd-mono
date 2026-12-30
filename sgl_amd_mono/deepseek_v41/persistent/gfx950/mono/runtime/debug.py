# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/runtime/debug.py
"""An ``MONO_MONO_DEBUG`` step's report: the mailbox waits that gave up
(``sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync._spin_bounded`` records, one a CTA) and the ranks the
step fence gave up on (``StepMailboxes.missing_ranks``). Synchronizes: eager only."""

import zlib

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import BLOCKS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.layout import DIAG_WORDS

DIAG_BYTES = BLOCKS * DIAG_WORDS * 4


def region_id(name: str) -> int:
    """A mailbox region's id in a wait record: its name's CRC-32 (31 bits), the
    same in every kernel and table that names it."""
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def region_ids(names) -> dict[str, int]:
    """name -> ``region_id``: a debug build's ``Mailbox`` table."""
    return {n: region_id(n) for n in names}
