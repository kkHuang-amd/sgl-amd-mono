# SPDX-License-Identifier: Apache-2.0
"""Where this package builds its kernels, the checkpoint's own config, and its debug notes.

``builds``: a folder of this process alone, empty at its start and removed at its end, so that no launch comes from an
older build."""

import json
import logging
import tempfile
from pathlib import Path

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_server_args",),
}


logger = logging.getLogger(__name__)
_held = None


def builds():
    global _held
    if _held is None:
        _held = tempfile.TemporaryDirectory(prefix="mono_dsv41_")
    return Path(_held.name)


def config():
    """The checkpoint's config.json, by the model path SGLang was started with."""
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    if json.loads(args.json_model_override_args or "{}"):
        raise RuntimeError(
            "the persistent kernels are planned from the checkpoint's config.json: overrides of the model's config are not served"
        )
    path = Path(args.model_path) / "config.json"
    if not path.is_file():
        from transformers.utils import cached_file

        path = Path(cached_file(args.model_path, "config.json", revision=args.revision))
    return json.loads(path.read_text())


def note(name, row):
    logger.debug("%s %s", name, row)
