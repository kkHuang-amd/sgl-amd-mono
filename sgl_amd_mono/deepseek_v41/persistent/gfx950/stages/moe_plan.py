# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/moe_plan.py
"""Which MID rows the ug stage writes and the down stage reads, defined once."""

from sgl_amd_mono.common.plan import cdiv

TILE = 16  # picks a pick tile: an MFMA's N


def pick_tiles(count):
    """A slot's pick tiles: its ``count`` picks, ``TILE`` a tile."""
    return cdiv(count, TILE)


def ug_parts(groups, ug_groups):
    """Return a unit's ug parts; a part wholly in the padding is not run."""
    return cdiv(groups, ug_groups)


def ug_tasks(units, ug_parts):
    """A step's ug tasks: every part of each of its ``units``."""
    return units * ug_parts


def tile_pick0(slot_first, tile, tile_first):
    """Return pick tile ``tile``'s first pick."""
    return slot_first + (tile - tile_first) * TILE
