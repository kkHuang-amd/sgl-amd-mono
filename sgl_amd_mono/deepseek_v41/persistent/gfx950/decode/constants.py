# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/model_ops/{v4_kernels/paged_decode,deepseek_v41/index_plane}.py
"""Numbers and names the plans and the kernels share."""

LOG2E = 1.4426950408889634  # log2(e); folded into qk_scale so softmax can use exp2

# the FP4 index plane (E2M1, one E8M0 per 32 dims) as gfx950 reads it, a page of 8 rows: key t of a page, its K tile kt,
# its 32-dim chunk c and that chunk's byte b sit at values [kt][t % 4][c][t // 4][b] and scales [kt][c][t]
FP4_MFMA = "mfma"
