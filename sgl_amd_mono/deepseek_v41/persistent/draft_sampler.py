# SPDX-License-Identifier: Apache-2.0
"""A sampled DSpark draft's Markov block in two launches a step (``gfx950/markov``), offered
through SGLang's draft sampler entry; checked against SGLang's ``draft_markov_block`` before
capture on every rank."""

from __future__ import annotations

import functools
import logging

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py|kernels/plugin_kernels/nvidia/spec.py": (
        "draft_sampler",
        "graph_variants",
    ),
    "srt/kernel_plugins/nvidia/binding.py": (
        "built_megakernel",
        '"_megakernel"',
        # _InstalledMegakernel's fields, which _Entries stands in for
        "tensor_entry",
        "binding",
    ),
    "srt/models/deepseek_v4_dspark.py": (
        "DSparkV4MarkovHead",
        "compute_base_logits",
        "collapse_hc_head",
        "_use_fp32_lm_head",
        "_opt_markov_w2_tp_shard",
        "markov_head",
        "markov_w1",
        "markov_w2",
        "_tp_shard",
        "_shard_group",
        "org_vocab_start",
        "org_vocab_end",
        "_opt_markov_w2_bf16",
        "step_logits_dtype",
        "lm_head",
        "num_embeddings_per_partition",
    ),
    "srt/models/dspark.py": (
        "vocab_shard",
        "gather_and_crop_vocab",
        "project_through_lm_head",
    ),
    # ``_mxfp8_head``
    "kernels/ops/gemm/mxfp8_aiter_gfx95.py": ("aiter_mxfp8_blockscaled_linear",),
    "srt/runtime_context.py": ("get_spec",),
    "srt/arg_groups/fields/spec.py": ("speculative_dspark_lm_head_dtype",),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "draft_markov_block",
        "draft_markov_block(markov_head)",
        "draft_markov_block(base_logits)",
        "draft_markov_block(anchor_tokens)",
        "draft_markov_block(draft_hidden)",
        "draft_markov_block(step_temperatures)",
        "draft_markov_block(noise)",
        "draft_markov_block(tp_sync)",
        "draft_markov_block(logits_out)",
        "draft_markov_block(greedy_draft)",
        "draft_markov_block(sharded_accept)",
        "DraftNoise",
        "key",
        "offset",
    ),
}


_LOGGER = logging.getLogger(__name__)


class _Entries:
    """What SGLang reads of a built draft through ``built_megakernel``: the draft
    sampler only (no covered step, no graph variants, no EAGLE entries)."""

    widths: tuple = ()
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    # current SGLang reads .built and .prepare of the entry, older SGLang the entry itself
    prepare = None
    # SGLang's decode graph capture reads .tensor_entry (None: no tensor entry) and
    # prepare_megakernel .binding, as of _InstalledMegakernel's tensor_entry field
    tensor_entry = binding = None

    def __init__(self, draft_sampler):
        self.draft_sampler = draft_sampler

    @property
    def built(self):
        return self

    def summary(self) -> str:
        return "the sampled DSpark draft's Markov block"


# The draft's base logits from an MXFP8 copy of
# the target lm_head shard (32 x 32 blocks, E8M0 scales; aiter's blockscale GEMM) at up to
# this many rows: one 16-row tile of aiter's kernel, which reads half the bf16 head's
# bytes (MI355X TP4 24 vs 51-54 us, TP2 60-65 vs 95-100 at 5-16 rows; past 16 rows each
# tile re-reads the weight and it loses). Only the draft's proposals change; the verify
# head, and so the output distribution, keep the bf16 head.
DRAFT_HEAD_MXFP8_ROWS = 16
# ... in one launch (``head.draft_logits``: x quantized in the launch, the weight read once for
# up to this many rows)
DRAFT_LOGITS_ROWS = 24
# every step of the Markov block in one launch (markov.hip ``markov_sample_block``, the same
# tokens and step logits bit for bit)
# one sequence: its two hops a step cost what the two launches do (TP4 53 vs 52 us a block)
_ONE_LAUNCH_MIN_SEQ = 2


def _mxfp8_weight(weight: torch.Tensor, chunk: int = 4096):
    """bf16 [N, K] -> (e4m3 [N, K], E8M0 codes [N / 32, K / 32]): each 32 x 32 block
    scaled by the power of two that puts its largest magnitude at or below 448."""
    n, k = weight.shape
    q = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=weight.device)
    codes = torch.empty(n // 32, k // 32, dtype=torch.uint8, device=weight.device)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        blk = weight[r0:r1].float().view((r1 - r0) // 32, 32, k // 32, 32)
        amax = blk.abs().amax(dim=(1, 3)).clamp(min=2.0**-120)
        e = torch.ceil(torch.log2(amax / 448.0))
        q[r0:r1] = (
            (blk / torch.exp2(e)[:, None, :, None])
            .clamp(-448.0, 448.0)
            .view(r1 - r0, k)
            .to(torch.float8_e4m3fn)
        )
        codes[r0 // 32 : r1 // 32] = (e + 127).to(torch.uint8)
    return q, codes


def _mxfp8_head(hidden: torch.Tensor, lm_head) -> torch.Tensor | None:
    """``project_through_lm_head`` from the MXFP8 copy, or None where it does not apply
    (wider steps, a quantized or non-bf16 head, SGLang's own head dtype)."""
    rows = hidden.shape[0]
    one = hidden.dim() == 2 and hidden.shape[1] in (4096, 5120)
    if not 0 < rows <= (DRAFT_LOGITS_ROWS if one else DRAFT_HEAD_MXFP8_ROWS):
        return None
    from sglang.srt.runtime_context import get_spec

    w = lm_head.weight
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[0] % 32
        or w.shape[1] % 32
        or get_spec().speculative_dspark_lm_head_dtype is not None
    ):
        return None
    cache = lm_head.__dict__.get("_mono_mxfp8_head")
    if cache is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # quantized on an eager step, never in a graph
        cache = _mxfp8_weight(w)
        lm_head.__dict__["_mono_mxfp8_head"] = cache
    if one:
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        x = hidden.to(torch.bfloat16).contiguous()
        out = torch.empty(rows, w.shape[0], dtype=torch.bfloat16, device=w.device)
        head.ops().draft_logits(x, *cache, w.shape[0], out)
        return out
    from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
        aiter_mxfp8_blockscaled_linear,
    )

    return aiter_mxfp8_blockscaled_linear(hidden.to(torch.bfloat16), *cache)


def install(model, deadline_s: float) -> None:
    """Offer the kernels' Markov block to the DSpark draft ``model``'s sampler."""
    if "_megakernel" in model.__dict__:
        return
    model.__dict__["_megakernel"] = _Entries(
        functools.partial(_factory, model, deadline_s)
    )


def _why_not(model, step_logits) -> str | None:
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.markov import launch as markov

    head = getattr(model, "markov_head", None)
    if type(head).__name__ != "DSparkV4MarkovHead":
        return f"a {type(head).__name__}"
    shard, group = getattr(head, "_tp_shard", None), getattr(head, "_shard_group", None)
    if shard is None or group is None or head.vocab_shard is None:
        return "markov_w2 not TP-sharded"
    if not 1 < group.world_size <= 8:
        return f"TP {group.world_size}"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"markov weights {w1.dtype} / {w2.dtype}, not bf16"
    if w1.shape[1] != markov.DIM or w2.shape[1] != markov.DIM:
        return f"markov rank {w1.shape[1]}, the kernels' is {markov.DIM}"
    if head.step_logits_dtype(torch.bfloat16) != torch.float32:
        return "step logits not fp32"
    part = int(model.lm_head.num_embeddings_per_partition)
    if step_logits is None or step_logits.dtype != torch.float32:
        return "no fp32 step logits"
    if step_logits.shape[-1] != part:
        return "step logits gathered whole, not on the shards"
    return None


class _Sampler:
    def __init__(
        self, model, deadline_s, gamma, noise, draft_tokens, step_logits, temps
    ):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.markov import launch as markov

        head = model.markov_head
        shard, group = head._tp_shard, head._shard_group
        self.model, self.gamma, self.noise = model, gamma, noise
        self.out, self.step_logits, self.temps = draft_tokens, step_logits, temps
        self.deadline_s = float(deadline_s)
        self.vocab_start = int(shard.org_vocab_start)
        self.embed = head.markov_w1.weight.contiguous()
        self.head = head.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end]
        assert self.head.is_contiguous()
        device = self.head.device
        part = int(model.lm_head.num_embeddings_per_partition)
        self.part = torch.empty(
            markov.MAX_SEQUENCES,
            markov.blocks(part),
            2,
            dtype=torch.float32,
            device=device,
        )
        self.exchange = markov.Exchange(
            group.cpu_group, group.rank_in_group, group.world_size, device
        )
        self.ops = markov.ops()
        # the one-launch block, its packets sized past the padding
        self.packets = None
        if markov.block_rows(part + 256, device):
            self.packets = markov.block_packets(part + 256, device)
        self._planes = None
        if (
            self.packets is not None
            and group.world_size == 4
            and gamma == 5
            and part == 32320
            and self.vocab_start == 32320 * group.rank_in_group
            and self.embed.shape == (129280, 256)
            and self.head.shape == (32320, 256)
            and self.embed.dtype == self.head.dtype == torch.bfloat16
            and self._fits(part)
        ):
            # Immutable inference weights. Keep originals for step, padding and fallback.
            def plane(w):
                return (
                    w.detach()
                    .view(-1, 16, 2, 8)
                    .transpose(1, 2)
                    .contiguous()
                    .view_as(w)
                )

            self._planes = (markov.ops(mh16=True), plane(self.embed), plane(self.head))

    def block(self, base_logits, anchor, temps, noise, out, step_logits):
        """Every step of a [bs, gamma, padded] base logits block: tokens to ``out``
        ([bs * gamma]), the step logits to ``step_logits`` ([bs, gamma, padded])."""
        x = self.exchange
        if (
            self.packets is not None
            and base_logits.shape[0] >= _ONE_LAUNCH_MIN_SEQ
            and self._fits(base_logits.shape[-1])
        ):
            ops, embed, head = self.ops, self.embed, self.head
            if (
                self._planes is not None
                and base_logits.shape[0] in (2, 4)
                and base_logits.shape[1:] == (5, 32320)
            ):
                ops, embed, head = self._planes
            ops.markov_sample_block(
                base_logits, embed, head, anchor, step_logits, temps, noise.offset,
                int(noise.key), self.vocab_start, self.packets, out, self.gamma, x.tok, x.calls,
                x.peers, x.rank, True, self.deadline_s,
            )  # fmt: skip
            return
        for s in range(self.gamma):
            self.ops.markov_sample_step(
                base_logits[:, s], self.embed, self.head, anchor,
                None if step_logits is None else step_logits[:, s], temps, noise.offset,
                int(noise.key), self.vocab_start, s, self.part, out, self.gamma, x.tok,
                x.calls, x.peers, x.rank, s == self.gamma - 1, self.deadline_s,
            )  # fmt: skip

    def _fits(self, padded: int) -> bool:
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.markov import launch as markov

        # 128 rows a CTA only: at 256 (TP2) a CTA's dots take longer than the launches it saves
        rows = markov.block_rows(padded, self.head.device)
        return (
            rows == 128
            and -(-padded // rows) <= self.packets.shape[2]
            and self.gamma <= 8
        )

    def step(self, hidden_states, anchor_tokens):
        """SGLang's base logits and Markov block of a bs-row draft block."""
        base_logits, confidence_features = self._base_logits(hidden_states)
        bs = anchor_tokens.shape[0]
        base = base_logits.view(bs, self.gamma, -1)
        out = self.out[: bs * self.gamma]
        self.block(
            base, anchor_tokens.long(), self.temps[:bs], self.noise, out,
            self.step_logits[:bs],
        )  # fmt: skip
        return out.view(bs, self.gamma), confidence_features

    def _base_logits(self, hidden_states):
        """``compute_base_logits``; from the draft forward's normed rows when it left them
        (``draft.DRAFT_TAIL``) for these very rows."""
        from sgl_amd_mono.deepseek_v41.persistent.draft import TAIL_KEY

        model = self.model
        tail = model.__dict__.get(TAIL_KEY)
        if (
            tail is None
            or tail[0].data_ptr() != hidden_states.data_ptr()
            or tail[0].numel() != hidden_states.numel()
            or getattr(model, "_use_fp32_lm_head", False)
        ):
            return model.compute_base_logits(hidden_states)
        from sglang.srt.models.dspark import (
            gather_and_crop_vocab,
            project_through_lm_head,
        )

        x_post_hc = model.collapse_hc_head(hidden_states)
        normed = tail[1].view_as(x_post_hc)
        logits = _mxfp8_head(normed, model.lm_head)
        if logits is None:
            logits = project_through_lm_head(normed, model.lm_head)
        if not model._opt_markov_w2_tp_shard:
            logits = gather_and_crop_vocab(logits, model.lm_head)
        return logits, x_post_hc

    def disagrees(self, max_bs: int) -> str | None:
        """Why the kernels' block is not SGLang's on random inputs, or None."""
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftNoise,
            draft_markov_block,
        )

        class _NoSync:
            def sync(self, site, value):
                return value

        head, gamma = self.model.markov_head, self.gamma
        device = self.head.device
        width = int(self.model.lm_head.num_embeddings_per_partition)
        g = torch.Generator(device=device).manual_seed(1234)
        for bs in range(1, max_bs + 1):
            base = (
                torch.randn(bs, gamma, width, generator=g, device=device) * 3
            ).bfloat16()
            anchor = torch.randint(
                0, head.vocab_size, (bs,), generator=g, device=device
            ).long()
            temps = torch.tensor([1.0, 0.0, 0.7, 1.3][:bs], device=device)
            offset = torch.randint(0, 1 << 30, (1,), generator=g, device=device)
            want_logits = torch.empty(
                bs, gamma, width, dtype=torch.float32, device=device
            )
            want, _ = draft_markov_block(
                markov_head=head, base_logits=base, anchor_tokens=anchor,
                draft_hidden=None, step_temperatures=temps,
                noise=DraftNoise(key=int(self.noise.key), offset=offset.clone()),
                tp_sync=_NoSync(), logits_out=want_logits, greedy_draft=False,
                sharded_accept=True,
            )  # fmt: skip
            got_logits = torch.empty_like(want_logits)
            got = torch.empty(bs * gamma, dtype=torch.int64, device=device)
            noise = DraftNoise(key=int(self.noise.key), offset=offset.clone())
            self.block(base, anchor, temps, noise, got, got_logits)
            if not torch.equal(got.view(bs, gamma), want.long()):
                return f"{bs} rows: tokens {got.tolist()} vs SGLang's {want.tolist()}"
            # the bias GEMV sums in another order: a bf16 rounding flip of the bias now and then
            bias = (want_logits - base.float()).abs()
            apart = (got_logits - want_logits).abs()
            if not (apart <= bias * 2**-7 + 1e-6).all():
                return f"{bs} rows: step logits apart by {apart.max().item():.3g}"
            if int(noise.offset.item()) != int(offset.item()) + 1:
                return "the noise counter did not advance once"
        return None


def _factory(
    model, deadline_s, *, gamma, max_bs, greedy_draft, noise, draft_tokens,
    step_logits, step_temperatures,
):  # fmt: skip
    """SGLang's draft sampler factory: bs -> the kernels' step, or None (SGLang's)."""
    import torch.distributed as dist

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.markov import launch as markov

    def keep(why):
        _LOGGER.info("DSpark draft: SGLang's Markov block runs (%s)", why)
        return lambda bs: None

    if greedy_draft:
        return keep("a greedy draft")
    why = _why_not(model, step_logits)
    group = getattr(model.markov_head, "_shard_group", None)

    def agree(ok: bool) -> bool:
        if group is None:
            return ok
        flag = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item())

    if not agree(why is None):
        return keep(why or "another rank's Markov head")
    sampler = None
    try:
        sampler = _Sampler(
            model,
            deadline_s,
            gamma,
            noise,
            draft_tokens,
            step_logits,
            step_temperatures,
        )
    except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
        why = f"the kernels do not build: {type(e).__name__}: {e}"
    if not agree(sampler is not None):
        return keep(why or "the kernels did not build on another rank")
    top = min(max_bs, markov.MAX_SEQUENCES)
    why = sampler.disagrees(top)
    if not agree(why is None):
        sampler.exchange.close()
        return keep(why or "the kernels disagree with SGLang on another rank")
    if group.rank_in_group == 0:
        _LOGGER.info(
            "DSpark draft: the sampled Markov block in the gfx950 kernels at batch "
            "sizes 1 to %d",
            top,
        )
    return lambda bs: sampler.step if 1 <= bs <= top else None
