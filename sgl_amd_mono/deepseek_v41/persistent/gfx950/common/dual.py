# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.: atom/mono/plan/layout.py
"""The layout of dual-copy regions (``common.numa``): copy 0 of a region in the even
8 KiB runs of a 2 MiB page from its offset, copy 1 in the odd ones (ROCm/ATOM #3736,
``atom.mono.plan.layout.dual_layout``)."""

NUMA_PAGE = 1 << 21
NUMA_RUN = 8192
RUN_WORDS = NUMA_RUN // 4
NUMA_PAGES = 8  # a copy word's 8 bits a page, in 64 bits


def dual_bytes(nbytes: int) -> int:
    """A region's two copies, rounded to runs."""
    return 2 * -(-nbytes // NUMA_RUN) * NUMA_RUN


def dual_layout(items, start: int = 0) -> tuple[tuple, int]:
    """``items`` (name, bytes) of regions kept in two copies, laid out in order
    from ``start`` (a page boundary): ((name, byte offset, page of the area),
    ...). A region takes twice its bytes rounded to runs, from an even run; none
    crosses a page (a page's run parity is its own). -> (the table, the area's
    bytes)."""
    assert start % NUMA_PAGE == 0, start
    out, off = [], 0
    for name, nbytes in items:
        need = dual_bytes(nbytes)
        assert need <= NUMA_PAGE, (name, need)
        if off % NUMA_PAGE + need > NUMA_PAGE:
            off = -(-off // NUMA_PAGE) * NUMA_PAGE
        out.append((name, start + off, off // NUMA_PAGE))
        off += need
    return tuple(out), off


def dual_word(w):
    """Copy 0's word of word ``w`` of a dual region: run k of the region at run 2 k.
    Copy 1 is ``NUMA_RUN`` bytes on."""
    return (w - (w & (RUN_WORDS - 1))) * 2 + (w & (RUN_WORDS - 1))
