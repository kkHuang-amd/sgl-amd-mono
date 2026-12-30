# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's sampled Markov steps on gfx950 (``markov.hip``): a step's bias
GEMV, scores, Gumbel-max pick and the ranks' bests swapped in two launches, every
rank's token alike without a collective."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
DIM = 256  # the Markov rank the kernels hold in registers
MAX_SEQUENCES = 4
BLOCK_ROWS = 64
# a sequence's 16 packet slots of 16 B (markov.hip's SLOTS)
EXCHANGE_BYTES = MAX_SEQUENCES * 16 * 16


@functools.cache
def ops(*, mh16: bool = False):
    """``torch.ops`` of ``markov.hip``, built at first use."""
    from sgl_amd_mono.common.hip_ext import load

    sources = {p.name: p.read_text() for p in sorted(_HERE.glob("*.hip"))}
    if mh16:
        sources["markov.hip"] = "#define DSV41_MH16 1\n" + sources["markov.hip"]
    return load("sgl_amd_mono_dsv41_markov", sources, "gfx950")


class Exchange:
    """One TP group's exchange: every rank's buffer address (int64 on the host), and
    the per-sequence call counters and last tokens (collective: every rank builds it
    together, ``group`` the gloo group)."""

    def __init__(self, group, rank: int, size: int, device: torch.device):
        from sgl_amd_mono.common.peer import PeerBuffer

        self.rank, self.size = rank, size
        self._buffer = PeerBuffer(EXCHANGE_BYTES, group, rank, size, device)
        self._buffer.bytes.zero_()
        self.peers = self._buffer.addresses.cpu()
        self.calls = torch.zeros(MAX_SEQUENCES, dtype=torch.int32, device=device)
        self.tok = torch.zeros(MAX_SEQUENCES, dtype=torch.int64, device=device)

    def close(self) -> None:
        self._buffer.close()


def blocks(width: int) -> int:
    return -(-width // BLOCK_ROWS)


@functools.cache
def _cus(index) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def block_rows(padded: int, device: torch.device) -> int:
    """Rows a CTA of the one-launch block (``markov_sample_block``) over a padded width: 128
    or 256 so its CTAs fit one a CU, else 0 (markov.hip's ``markov_block_rows``)."""
    cus = _cus(torch.device(device).index)
    for rows in (128, 256):
        if -(-padded // rows) <= cus:
            return rows
    return 0


def block_packets(padded: int, device: torch.device) -> torch.Tensor:
    """The one-launch block's per-CTA packets [2, MAX_SEQUENCES, ctas, 4] int32, zeroed."""
    ctas = -(-padded // block_rows(padded, device))
    return torch.zeros(2, MAX_SEQUENCES, ctas, 4, dtype=torch.int32, device=device)
