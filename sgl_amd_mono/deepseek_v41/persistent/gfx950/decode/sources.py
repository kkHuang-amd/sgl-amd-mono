# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/sources.py
"""The V4.1 mono kernels' sources, in every build's JIT cache key
(``sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key``): this package and the shared framework."""

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key import (
    source_digest,
)

SOURCES = source_digest("mono", "decode")
