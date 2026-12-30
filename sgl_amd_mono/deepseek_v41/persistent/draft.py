# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's DSpark draft on gfx950: its spec and forward (RFC #43949).

A routed draft step (a block of rows a request, run as a TARGET_VERIFY batch) runs
``_Draft.forward``, which takes and returns what ``DeepseekV4ForCausalLMDSpark.forward``
does. Each stage is the target's K1 and K2 on the draft's route (128 experts, top-3, a
FP4 group an ug task) and window (the 128-token window plus the block's keys); the
last stage settles its post with SGLang's ``hc_post`` and the head's combine reads its
pre, as SGLang's forward does. The stages' seams follow the fused mHC boundary's
arithmetic where SGLang's draft runs the unfused one; the two agree within the
kernels' bounds, so DSpark's acceptance with and without the switch is the gate.
"""

from __future__ import annotations

import logging

import torch

from sgl_amd_mono.deepseek_v41.persistent import draft_sampler
from sgl_amd_mono.deepseek_v41.persistent import forward as target
from sgl_amd_mono.deepseek_v41.persistent import fused

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/layernorm/mhc.py": ("mhc_combine",),
    "srt/layers/logits_processor.py": (
        "LogitsProcessorOutput",
        "next_token_logits",
        "hidden_states",
    ),
    "srt/models/deepseek_v4_dspark.py": (
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "stages",
        "forward_embed",
        "hc_mult",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_group"',
    ),
}


_LOGGER = logging.getLogger(__name__)


EXPERTS, TOPK, UG_GROUPS = 128, 3, 1  # the draft's route; a FP4 group an ug task
WINDOW, SWA_WIDTH = 128, 192  # a row's window index slots: the window + the block


# the last stage's post + combine and the draft's last norm in one launch
TAIL_KEY = "_sgl_amd_mono_draft_tail"


class _Draft:
    """One rank's draft monokernels: its runner, each stage's weights, the forward."""

    def __init__(self, lm, runner, stages: list, isa: str):
        self.lm, self.runner, self.stages, self.isa = lm, runner, stages, isa
        self.seen = set()

    def report(self, key) -> None:
        """Log each routed step's key in its first graph capture: SGLang reports
        the target's captured steps, not a draft runner's (sglang#53137)."""
        if key in self.seen or not torch.cuda.is_current_stream_capturing():
            return  # the runner's warmup runs, and any recapture
        self.seen.add(key)
        _LOGGER.info(
            "monokernel %s on %s runs %s steps of batch size %d x %d tokens in a "
            "captured graph",
            "the persistent draft",
            self.isa,
            key.forward_mode,
            key.batch_size,
            key.tokens_per_request,
        )

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **__
    ):
        """``DeepseekV4ForCausalLMDSpark.forward`` for a routed draft step."""
        from sglang.kernels.ops.layernorm.mhc import mhc_combine
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        self.report(plan.key)
        lm = self.lm
        x = input_embeds
        if x is None:  # ``forward_embed``, from the target's whole table
            if lm.embed_tokens is None:
                raise ValueError(
                    "DeepseekV4ForCausalLMDSpark requires the target embed_tokens "
                    "(call attach_shared_modules first)."
                )
            x = target.embed(lm.embed_tokens, input_ids).unsqueeze(1)
            x = x.repeat(1, lm.hc_mult, 1)
        # a stage's post folds into the next stage's K1, the last stage's into the head's
        # combine (``fused.post_combine``)
        pending, pre = (None, x, None, None), None
        for j, L in enumerate(self.stages):
            out = target._launch(
                self.runner, L, plan, positions, forward_batch, pending, pre
            )
            defer = True
            x, pre, post = target._boundary_out(L.module, defer, *out)
            pending = post if defer else (None, x, None, None)
        if pending[0] is None:
            # mhc_combine widens x on load: no f32 copy first
            x = mhc_combine(x.flatten(1), pre, lm.hc_mult, x.dtype)
        else:
            got = fused.post_combine_norm(
                self.stages[-1].module, pending, pre, lm.hc_mult, lm.stages[-1].norm
            )
            if got is None:
                _, x = fused.post_combine(
                    self.stages[-1].module, pending, pre, lm.hc_mult
                )
            else:
                # the draft sampler's base logits read ``normed`` (``draft_sampler._Sampler.step``)
                _, x, normed = got
                lm.__dict__[TAIL_KEY] = (x, normed)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)


def _build(model, hf_config, ctx) -> _Draft:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import DSV41MonoRunner

    first = len(target.ROPE_TABLES)
    stages = [
        target._weights(ctx.copies, target.ROPE_TABLES, stage, i)
        for i, stage in enumerate(model.stages)
    ]
    for n, (_, t) in enumerate(target.ROPE_TABLES[first:], first):
        ctx.copies["rope table", n] = t
    p = get_parallel()
    native = bool(target.shuffled_layout(s.self_attn for s in model.stages))
    pack = p.tp_size == 4 and not native and len(stages) == 3
    if pack:
        from aiter.ops.shuffle import shuffle_weight

        for i, stage in enumerate(stages):
            for obj, name in ((stage.k1, "wqkv"), (stage.k1, "wqb"), (stage.k2, "wob")):
                value = shuffle_weight(getattr(obj, name), (16, 16))
                setattr(
                    obj, name, target._keep(ctx.copies, value, "draft 16x16", i, name)
                )
            stage.ffn.pack_shared()
            ctx.copies["shared expert fp8", i, "gate_up", "weight"] = (
                stage.ffn.sgu.view(torch.uint8)
            )
            ctx.copies["shared expert fp8", i, "down_proj", "weight"] = (
                stage.ffn.sw2.view(torch.uint8)
            )
        _LOGGER.info("DSV41 draft layout AS TP rank %d", p.tp_rank)
    runner = DSV41MonoRunner(
        p.tp_size,
        p.tp_rank,
        p.tp_group.cpu_group,
        model.stages[0].input_layernorm.weight.device,
        experts=EXPERTS,
        topk=TOPK,
        ug_groups=UG_GROUPS,
        swa_width=SWA_WIDTH,
        shuffled=native or pack,
        shared_packed=pack,
    )
    runner.set_deadline(ctx.deadline_s)
    widths = list(ctx.widths)
    start = len(widths) * p.tp_rank // p.tp_size
    for m in widths[start:] + widths[:start]:
        # K1 with and without an owed post; K2 on the window: no index source, no top-k
        runner.precompile(m, k1={(False, False), (True, False)}, k2={(False, False)})
    draft_sampler.install(model, ctx.deadline_s)
    runner.persistent = True
    from .native.draft_unit import install

    install(stages, runner)
    return _Draft(model, runner, stages, ctx.isa)
