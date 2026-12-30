# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/config.py
"""The deployments V4.1 mono serves, and why any other is refused."""

# the rows a step at most, the kernels' widest build (``kernels.attn_pre``): past
# it TP2's shared expert outgrows one unit a CTA (72 tasks x 4 token tiles > 256
# CTAs) and K1 / K2 spill VGPRs. Every row carries its own metadata, so a
# target step is routed by its rows alone, however many requests they are and
# however many rows each holds
MAX_ROWS = 48
# the MoE's rows a build takes at most (``kernels.moe``): DP attention runs
# every rank's step through one MoE, expert parallel to MAX_ROWS a rank over
# eight ranks (its down by unit, contributions in device memory)
MAX_MOE_BUILD_ROWS = 384
# ... and a served step's: the widest step served; wider steps use MegaMoE
MAX_MOE_ROWS = 288
# ... the MoE TP over DP attention's ranks: past it its route table and down
# outgrow a CU's LDS
MAX_MOE_TP_ROWS = 96
# ... the DSpark draft's over DP attention's ranks: the widest draft step built
MAX_DRAFT_MOE_ROWS = 96
# the units' wo_a L2 warm-up (``attn_post.woa_warms``) on the CTAs without a
# unit while at most this many tasks a CTA (``woa_warm_share``), by whether the
# build runs the indexer: past it the warm-up outlasts the units and delays
# wo_a. Set from the layer kernel, which DP attention runs at every width
WOA_WARM_MAX_SHARE: dict[bool, int] = {False: 2, True: 3}


def max_moe_rows(expert_parallel: bool) -> int:
    """The MoE's rows at most over DP attention's ranks: expert parallel or
    its TP."""
    return MAX_MOE_ROWS if expert_parallel else MAX_MOE_TP_ROWS


def experts_mega(moe_rows: int, mega_moe: bool) -> bool:
    """Whether a step's MoE of ``moe_rows`` rows (every DP attention rank's) is
    the original path's MegaMoE (``moe_backend`` mega,
    ``LayerPostBuild.experts_mega``): past the mono MoE's widest step."""
    return mega_moe and moe_rows > MAX_MOE_ROWS


def max_step_rows(dp_ranks: int, expert_parallel: bool, mega_moe: bool) -> int:
    """A rank's rows at most in a mono step over ``dp_ranks`` DP attention
    ranks (0 or 1: none): the mono MoE's widest step over them, unless MegaMoE
    takes the MoE past it (``experts_mega``)."""
    if dp_ranks <= 1 or (expert_parallel and mega_moe):
        return MAX_ROWS
    return min(MAX_ROWS, max_moe_rows(expert_parallel) // dp_ranks)


# the DSpark draft's blocks a pass at most
MAX_REQUESTS = 8
# a token's keys at most: the window and the selection (128 + 512), every key's
# value slice in a merge task's LDS at once (``kernels.attention``)
ATTENTION_KEYS_MAX = 640
