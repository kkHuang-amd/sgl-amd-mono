# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/mono/runtime/consensus.py
"""Decisions every TP rank must take alike.

A mono kernel waits in-kernel on every peer rank, so a rank that turned mono off
alone -- or failed to build what the others launch -- leaves the others spinning
on the GPU for ever. Each such decision is a local verdict agreed on over the TP
group's CPU group before anything collective (peer handshake, launch) follows.
"""

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.group_agreement import (
    group_agree,
)


class MonoUnsupported(Exception):
    """The loaded model or runtime configuration is outside what mono serves."""


def bind_agreed(bind, group) -> None:
    """``bind()`` on this rank (raising ``MonoUnsupported`` to refuse), then every
    rank's verdict agreed: a rank that raised re-raises, the others raise too."""
    try:
        bind()
    except MonoUnsupported:
        group_agree(False, group)
        raise
    except Exception as error:
        group_agree(False, group)
        # Peers see only `another TP rank refused mono`, a MonoUnsupported that
        # LazyRunner catches and falls back on. A rank that failed for some
        # other reason -- an OOM dequantizing latent-MoE weights, say -- has to
        # refuse the same way, or it alone propagates an exception nobody
        # catches and dies while every peer keeps serving. The original is
        # chained, and its type and message are in the refusal text.
        raise MonoUnsupported(f"{type(error).__name__}: {error}") from error
    if not group_agree(True, group):
        raise MonoUnsupported("another TP rank refused mono")
