# SPDX-License-Identifier: Apache-2.0
"""Whether the persistent kernels serve a server at all: the launch's own facts, the same on every rank, asked before anything
is installed, for the target and again for the draft. Every other server builds the kernels of ``deepseek_v41/gfx950``."""

import logging

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_disagg", "get_spec"),
    "srt/arg_groups/fields/*.py": (
        "speculative_algorithm",
        "speculative_num_draft_tokens",
        "disaggregation_mode",
    ),
}


logger = logging.getLogger(__name__)

ISA = "gfx950"
TP = 4
TOKENS = 6  # rows a request verifies: the anchor and a block of five drafts


def serves(isa: str, tp_size: int) -> bool:
    from sglang.srt.kernel_plugins.amd import binding
    from sglang.srt.runtime_context import get_disagg, get_spec

    spec = get_spec()
    facts = {
        "ISA": (isa, ISA),
        "tensor parallel size": (tp_size, TP),
        "speculative algorithm": ((spec.speculative_algorithm or "").upper(), "DSPARK"),
        "tokens a request in a verify step": (
            spec.speculative_num_draft_tokens,
            TOKENS,
        ),
        "disaggregation": (get_disagg().disaggregation_mode or "null", "null"),
        # the decode round runs through SGLang's DSpark runtime seam
        "SGLang binds a monokernel's DSpark runtime": (
            hasattr(binding, "built_monokernel"),
            True,
        ),
    }
    unlike = [
        f"{k}: {got}, not {need}" for k, (got, need) in facts.items() if got != need
    ]
    if unlike:
        logger.info("DeepSeek-V4.1 persistent kernels: not used: %s", "; ".join(unlike))
    return not unlike
