# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/compress_launch.py
"""The mono decode's compressor (``kernels.compress``) between K1 and K2 of
the layers that compress: a layer's weights bound once, a step's launch from
its plans and the cache. A layer or a step the launch is not built for keeps
the original path (``DeepseekV41Attention._compress_batch``)."""

from typing import NamedTuple

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import AttentionMode


class CompressNorms(NamedTuple):
    """A compressing layer's ratio and its two norms' epsilons: what an S-row
    build of the launch is keyed by (``CompressBuild``)."""

    ratio: int
    eps: float
    k_eps: float


def config_compress_norms(config, spec) -> CompressNorms | None:
    """``compress_norms`` of layer ``spec`` as ``config`` builds it: a FULL
    layer's compressor and index key norm (``Attention``, ``Indexer``) at
    ``rms_norm_eps``; the weights' dtypes and shapes taken as the
    checkpoint's."""
    if spec.mode != AttentionMode.FULL or spec.ratio not in (1, 2):
        return None
    return CompressNorms(spec.ratio, config.rms_norm_eps, config.rms_norm_eps)


def served_norms(norms: dict) -> tuple[dict, dict]:
    """(ratio -> (eps, k_eps), layer id -> ratio) of the layers ``norms``
    (layer id -> ``CompressNorms`` or ``CompressWeights``) the launch serves:
    one build a ratio, at its first layer's epsilons (a model's one epsilon);
    a layer of other epsilons left to the original path."""
    eps = {}
    for w in norms.values():
        eps.setdefault(w.ratio, (w.eps, w.k_eps))
    served = {
        layer: w.ratio for layer, w in norms.items() if (w.eps, w.k_eps) == eps[w.ratio]
    }
    return eps, served
