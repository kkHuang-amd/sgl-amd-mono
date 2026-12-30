# SPDX-License-Identifier: Apache-2.0
"""The step and prefill glue of a server that runs the persistent kernels: ``deepseek_v41.glue``'s pieces, with this
package's own for the prefill and for the draft's sampling parameters."""

import hashlib
import importlib.util
import logging
import sys
from pathlib import Path

from sgl_amd_mono.deepseek_v41 import glue
from sgl_amd_mono.deepseek_v41.persistent.glue import draft_params, prefill

logger = logging.getLogger(__name__)


def install() -> None:
    """Once a process, before the DSpark worker and the graphs are built."""
    from sgl_amd_mono.deepseek_v41.glue import accept, draft_head, inject, metadata

    pieces = (metadata, accept, inject, draft_head, draft_params, prefill)
    if glue.install(pieces):
        _report()


def prewarm(device) -> None:
    prefill.prewarm(device)


def _report() -> None:
    """Whether the prefill's launches that follow the context's length have one build each."""
    if not isinstance(
        getattr(
            sys.modules.get("aiter.ops.flydsl"),
            "flydsl_pa_mqa_logits_fp4_prefill",
            None,
        ),
        prefill._Checked,
    ):
        spec = importlib.util.find_spec(prefill.AITER_MODULE)
        path = spec.origin if spec is not None else None
        logger.warning(
            "DeepSeek-V4.1 prefill: AITER's score kernel is not the one this package was made for, so every further 4,096 tokens "
            "of context cost one more compilation in the middle of a prefill. Found %s, sha256 %s.",
            path, hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else "-",
        )  # fmt: skip
    apart = [
        kernel
        for name, kernel, _ in prefill._COLUMNS
        if not isinstance(
            getattr(sys.modules.get(prefill._KERNELS + name), kernel, None),
            prefill._ByLength,
        )
    ]
    if apart:
        logger.warning(
            "DeepSeek-V4.1 prefill: a build for every context length stays, for SGLang's launches %s: this SGLang has other ones "
            "than the package was made for.", ", ".join(apart),
        )  # fmt: skip
