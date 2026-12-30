# SPDX-License-Identifier: Apache-2.0
"""The accept of our recorded verify step (``gfx950/head``): SGLang's greedy accept and its
all-sampled one (``accept_sampling_sharded``, the simulated bonus of benchmark mode too) in
four launches inside the graph, on this rank's vocab shard, the ranks' partials swapped
through peer buffers. The rule is SGLang's; ``native/round.py`` runs it in graphs of its own
and compares it with SGLang's functions before the first capture (``why``).

Under a simulated accept length, steps of at most ``head.GEMV_MAX_BS``
requests skip the LM head GEMM: one launch computes the simulated rows' logits from the final
normed rows and the LM head shard, the simulated bonus and the accept outputs."""

from __future__ import annotations

import logging

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/communication/dspark_sharded_accept.py": (
        "accept_sampling_sharded",
        "accept_sampling_sharded(target_sharded)",
    ),
    "kernels/ops/speculative/dspark/dspark_accept.py": ("AcceptGreedy", "execute"),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "build_block_accept",
        "build_block_accept(sync_site)",
        "_accepts_on_shards",
        "max_bs",
        "stride",
        "commit_ctx",
        "simulated_num_correct_drafts",
        "sim_seed_buf",
        "num_correct_drafts_buf",
        "bonus_buf",
        "cap_trim_lens_buf",
        "accept_lens_buf",
        "new_seq_lens_buf",
        "out_tokens_buf",
        "block_accept_lens_buf",
    ),
    "srt/layers/logits_processor.py": (
        "logit_scale",
        "use_fp32_lm_head",
        "use_fp32_lm_head_output",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftBlockResult",
        "corrected_logits",
        "temperatures",
        "greedy_draft",
        "vocab_shard",
        "noise",
    ),
    "srt/models/dspark.py": ("VocabShard", "start", "width", "markov_head"),
    "srt/distributed/parallel_state.py": (
        "get_tp_group",
        "cpu_group",
        "rank_in_group",
        "world_size",
    ),
    "srt/speculative/spec_tp_sync.py": ("SpecTpSyncSite", "DSPARK_ACCEPT_GRAPH"),
}


_LOGGER = logging.getLogger(__name__)

DEADLINE_S = 10.0
_OWN = object()


class Head:
    """One epilogue's head: its buffers, its exchange and the step's staged inputs."""

    def __init__(self, epi, io):
        from sglang.srt.distributed.parallel_state import get_tp_group

        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        group = get_tp_group()
        device = io.logits.device
        self.ops = head.ops()
        self.rank, self.tp = int(group.rank_in_group), int(group.world_size)
        shard = None
        ctx = epi.commit_ctx
        lm_head = getattr(ctx.draft_model, "lm_head", None) if ctx is not None else None
        # the first eager call may be on vocab shards: the vocabulary from the LM head
        self.vocab = int(getattr(lm_head, "org_vocab_size", io.logits.shape[1]))
        if ctx is not None:
            markov = getattr(ctx.draft_model, "markov_head", None)
            shard = getattr(markov, "vocab_shard", None)
        if shard is not None:
            self.start, self.width = int(shard.start), int(shard.width)
        else:
            assert self.vocab % (4 * self.tp) == 0, self.vocab
            self.width = self.vocab // self.tp
            self.start = self.rank * self.width
        assert self.start % 4 == 0 and self.start + self.width <= self.vocab
        self.max_bs, self.slots = int(epi.max_bs), int(epi.stride)
        assert self.max_bs <= head.MAX_BS and self.slots <= head.MAX_SLOTS
        self.padded = int(getattr(lm_head, "num_embeddings_per_partition", self.width))
        f32 = dict(dtype=torch.float32, device=device)
        self.part = torch.empty(
            head.part_words(self.max_bs, self.slots, self.width), **f32
        )
        self.temps = torch.zeros(self.max_bs, **f32)
        self.sim_temps = torch.zeros(self.max_bs, **f32)
        self.draft = torch.zeros(self.max_bs, self.slots - 1, self.padded, **f32)
        # the head reads the draft's logits where they are: their address, kept alive in _draft_ref
        self._draft_ptr = self.draft.data_ptr()
        self._draft_ref = self.draft
        self.draft_addr = torch.full(
            (1,), self._draft_ptr, dtype=torch.int64, device=device
        )
        self.key = torch.zeros(1, dtype=torch.int64, device=device)
        self.gemv_best = torch.zeros(
            head.gemv_best_words(head.GEMV_MAX_BS, self.width), **f32
        )
        self._gemv_checked = False
        self.offset = torch.zeros(1, dtype=torch.int64, device=device)
        self._key = None
        self._greedy_bs: int | None = None
        self.exchange = head.Exchange(group.cpu_group, self.rank, self.tp, device)

    def on_shard(self, io) -> bool:
        """Whether the target logits are this rank's vocab shard (else the full row)."""
        cols = int(io.logits.shape[1])
        if cols == self.vocab:
            return False
        if self.on_hidden(io):
            return True
        assert cols == self.width, (cols, self.width, self.vocab)
        return True

    def on_hidden(self, io) -> bool:
        """Whether ``io.logits`` holds the final normed rows (the GEMM skipped)."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        return (
            _GEMV["weight"] is not None
            and int(io.logits.shape[1]) in head.GEMV_KS
            and self.width not in head.GEMV_KS
        )

    def run_gemv(self, epi, io, verify_lens, gate, gated: bool):
        e, w = epi, _GEMV["weight"]
        if not self._gemv_checked:
            idx = _GEMV["shard"]
            assert (idx, w.shape[0] >= self.width) == ((self.start, self.width), True), (
                idx, tuple(w.shape), self.start, self.width,
            )  # fmt: skip
            self._gemv_checked = True
            if self.rank == 0:
                _LOGGER.info(
                    "DSpark verify head: one launch from the final rows and the LM head shard "
                    "(simulated accept, <= %d requests)", _GEMV["max_bs"],
                )  # fmt: skip
        self.ops.verify_head_gemv(
            io.logits, w, self.start, self.width, self.vocab, io.candidates, self.temps,
            self.sim_temps, epi.simulated_num_correct_drafts, epi.sim_seed_buf, io.seq_lens,
            verify_lens, gate, self.gemv_best, None, e.num_correct_drafts_buf,
            e.bonus_buf, e.cap_trim_lens_buf, e.accept_lens_buf, e.new_seq_lens_buf,
            e.out_tokens_buf, e.gated_commit_lens_buf if gated else None, e.block_accept_lens_buf,
            self.exchange.calls, self.exchange.peers, self.rank, DEADLINE_S,
        )  # fmt: skip
        bs = io.candidates.shape[0]
        return e.gated_commit_lens_buf[:bs] if gated else None

    def run(self, epi, io, verify_lens, gate, gated: bool, sim_len=_OWN):
        """``io``: logits, candidates, seq_lens. ``sim_len``: the epilogue's unless given."""
        if self.on_hidden(io):
            return self.run_gemv(epi, io, verify_lens, gate, gated)
        bs = io.candidates.shape[0]
        e = epi
        if sim_len is _OWN:
            sim_len = epi.simulated_num_correct_drafts
        col0 = 0 if self.on_shard(io) else self.start
        self.ops.verify_head(
            io.logits, col0, self.start, self.width, self.vocab, 0.0, self.draft,
            self.draft_addr, io.candidates, self.temps, self.sim_temps, sim_len,
            epi.sim_seed_buf, self.key, self.offset, io.seq_lens, verify_lens, gate,
            self.part, e.num_correct_drafts_buf, e.bonus_buf, e.cap_trim_lens_buf,
            e.accept_lens_buf, e.new_seq_lens_buf, e.out_tokens_buf,
            e.gated_commit_lens_buf if gated else None, e.block_accept_lens_buf,
            self.exchange.calls, self.exchange.peers, self.rank, DEADLINE_S,
        )  # fmt: skip
        return e.gated_commit_lens_buf[:bs] if gated else None

    def serves(self, draft_block) -> str | None:
        """Why the head cannot read this step's draft block, or None."""
        if draft_block.greedy_draft or draft_block.noise is None:
            return "a greedy draft"
        shard = draft_block.vocab_shard
        if shard is None or (int(shard.start), int(shard.width)) != (
            self.start,
            self.width,
        ):
            return "the draft's vocab is not this head's shard"
        logits = draft_block.corrected_logits
        if (
            logits is None
            or logits.dtype != torch.float32
            or logits.dim() != 3
            or logits.shape[1] != self.slots - 1
            or logits.shape[2] != self.padded
            or logits.shape[0] > self.max_bs
            or not logits.is_contiguous()
        ):
            return "draft logits not [bs, gamma, padded] f32"
        return None

    def stage(self, bs: int, sampled: bool, draft_block, sim_temps) -> tuple:
        """The step's inputs; -> (destinations, sources) of the copies that are left to
        the caller, none for a greedy step."""
        if not sampled:
            if self._greedy_bs != bs:
                self.temps.zero_()
                self.sim_temps.zero_()
                self._greedy_bs = bs
            return [], []
        self._greedy_bs = None
        logits = draft_block.corrected_logits
        if logits.data_ptr() != self._draft_ptr:
            self._draft_ptr = logits.data_ptr()
            self.draft_addr.fill_(self._draft_ptr)
        self._draft_ref = logits
        key = int(draft_block.noise.key)
        if key != self._key:
            self.key.fill_(key)
            self._key = key
        dsts = [self.temps[:bs], self.offset]
        srcs = [
            draft_block.temperatures.view(-1)[:bs],
            draft_block.noise.offset.view(-1)[:1],
        ]
        if sim_temps is not None:
            dsts.append(self.sim_temps[:bs])
            srcs.append(sim_temps.view(-1)[:bs])
        return dsts, srcs

    def why(self, epi, io) -> str | None:
        """This head against SGLang's own accept functions of today, on made-up logits of
        the step's types: greedy and sampled, drafts taken and refused, a request of NaN
        among good ones (a target's row of NaN, or the draft's alone). Collective."""
        from types import SimpleNamespace as NS

        import torch.distributed as dist
        from sglang.kernels.ops.communication.dspark_sharded_accept import (
            accept_sampling_sharded,
        )
        from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
        from sglang.srt.distributed.parallel_state import get_tp_group
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_block_accept,
        )
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        cpu = get_tp_group().cpu_group

        def gather(t):
            # SGLang's own all-gather only clears its output while a graph is warmed up
            mine = t.detach().cpu().contiguous()
            every = [torch.empty_like(mine) for _ in range(self.tp)]
            dist.all_gather(every, mine, group=cpu)
            return torch.cat(every).to(t.device)

        bs, slots, gamma = io.candidates.shape[0], self.slots, self.slots - 1
        dev, dtype = io.candidates.device, io.logits.dtype
        if dtype not in (torch.bfloat16, torch.float32) or self.on_hidden(io):
            dtype = torch.bfloat16
        own = torch.Generator(device=dev).manual_seed(101 + self.rank)
        common = torch.Generator().manual_seed(977)
        live = torch.full((bs,), slots, dtype=torch.int64, device=dev)
        gate = torch.ones(1, dtype=torch.int32, device=dev)
        seq = torch.randint(1, 60000, (bs,), generator=common).to(io.seq_lens)
        bufs = (
            epi.num_correct_drafts_buf, epi.bonus_buf, epi.cap_trim_lens_buf,
            epi.accept_lens_buf, epi.new_seq_lens_buf, epi.out_tokens_buf,
        )  # fmt: skip
        wrong, took = None, set()
        for turn, sampled in enumerate(
            (False, True, True, False, True, False, True, True)
        ):
            target = torch.randn(bs * slots, self.width, generator=own, device=dev) * 4
            draft = torch.full(
                (bs, gamma, self.padded), float("-inf"), dtype=torch.float32, device=dev
            )
            near = target.view(bs, slots, -1)[:, :gamma]
            draft[..., : self.width] = near + turn / 4 * torch.randn(
                near.shape, generator=own, device=dev
            )
            shard = target.to(dtype)
            top, at = (
                draft if sampled else shard.float().view(bs, slots, -1)[:, :gamma]
            ).max(-1)
            tops = gather(top[None])
            ids = gather((at + self.start)[None]).gather(0, tops.argmax(0)[None])[0]
            cand = torch.randint(0, self.vocab, (bs, slots), generator=common).to(dev)
            hit = (0.9, 0.95, 0.7, 1.1, 1.1, 1.1, 0.95, 0.7)[turn]
            keep = torch.rand(bs, gamma, generator=common) < hit
            cand[:, 1:] = torch.where(keep.to(dev), ids, cand[:, 1:])
            if turn >= 5:
                # the last request spoiled. Its target's rows (greedy: token 0 five times over, as
                # a spoiled draft proposes it), or its draft's alone: the bonus is the target's
                bad = (
                    draft[-1, :, : self.width]
                    if turn == 7
                    else shard.view(bs, slots, -1)[-1]
                )
                bad.fill_(float("nan"))
                if turn == 5:
                    cand[-1, 1:] = 0
            temps = (torch.rand(bs, generator=common) + 0.5).to(dev)
            noise = NS(
                key=int(torch.randint(0, 2**62, (1,), generator=common)),
                offset=torch.randint(0, 2**40, (1,), generator=common).to(dev),
            )
            if sampled:
                got = accept_sampling_sharded(
                    candidates=cand, target_logits=shard, draft_logits=draft,
                    temperatures=temps, vocab_start=self.start, width=self.width,
                    gather_stacked=gather, key=noise.key, offset=noise.offset,
                    target_sharded=True,
                )  # fmt: skip
            else:
                rows = (
                    gather(shard.float()[None]).permute(1, 0, 2).reshape(bs * slots, -1)
                )
                got = AcceptGreedy.execute(
                    candidates=cand, target_logits=rows.contiguous(),
                    verify_num_draft_tokens=slots,
                )  # fmt: skip
            want = build_block_accept(
                correct_len=got[0], bonus=got[1], cap_trim_lens=got[2], prefix_lens=seq,
                draft_tokens=cand[:, 1:].contiguous(), gamma=gamma,
                verify_num_draft_tokens=slots,
                tp_sync=NS(sync=lambda site, values: values),
                sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
            )  # fmt: skip
            block = NS(corrected_logits=draft, noise=noise, temperatures=temps)
            for d, s in zip(*self.stage(bs, sampled, block, None)):
                d.copy_(s)
            made = NS(logits=shard, candidates=cand, seq_lens=seq)
            self.run(epi, made, live, gate, True, sim_len=None)
            wants = (
                want.num_correct_drafts, want.bonus_tokens, want.cap_trim_lens,
                want.accept_lens, want.new_seq_lens, want.tokens,
            )  # fmt: skip
            took |= set(want.num_correct_drafts.tolist())
            same = [torch.equal(b[:bs].long(), w.long()) for b, w in zip(bufs, wants)]
            same.append(
                torch.equal(epi.gated_commit_lens_buf[:bs], want.accept_lens.int())
            )
            same.append(
                torch.equal(epi.block_accept_lens_buf[:bs], want.accept_lens.int())
            )
            if not all(same):
                wrong = wrong or f"case {turn} (sampled {sampled}): outputs {same}"
        # nothing of these cases stays behind: their draft logits are freed on return
        self._greedy_bs = self._key = None
        self._draft_ref, self._draft_ptr = self.draft, self.draft.data_ptr()
        self.draft_addr.fill_(self._draft_ptr)
        self.stage(bs, False, None, None)
        if wrong is None and len(took) < 2:
            wrong = f"the cases took {took} drafts alone"
        return wrong


# the shard steps whose LM head GEMM the head's one launch replaces (simulated accept)
_GEMV = {"stride": 0, "max_bs": 0, "weight": None, "shard": None}
_GEMV_REFUSED: set = set()


def _gemv_serves(lp, x, lm_head) -> bool:
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

    stride, w = _GEMV["stride"], getattr(lm_head, "weight", None)
    idx = getattr(lm_head, "shard_indices", None)
    return (
        stride > 0
        and x.dim() == 2
        and x.shape[0] % stride == 0
        and x.shape[0] // stride <= _GEMV["max_bs"]
        and x.shape[1] in head.GEMV_KS
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and w is not None
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and w.shape[1] == x.shape[1]
        and w.is_contiguous()
        and idx is not None
        and lp.logit_scale in (None, 1.0)
        and not lp.use_fp32_lm_head
        and not getattr(lp, "use_fp32_lm_head_output", False)
    )


def _gemv_refusal(lp, x, lm_head) -> str:
    w = getattr(lm_head, "weight", None)
    return (
        f"x {tuple(x.shape)} {x.dtype} stride {tuple(x.stride())}, weight "
        f"{None if w is None else (tuple(w.shape), w.dtype, w.is_contiguous())}, stride "
        f"{_GEMV['stride']} max_bs {_GEMV['max_bs']}, logit_scale {lp.logit_scale}, fp32 "
        f"{lp.use_fp32_lm_head} / {getattr(lp, 'use_fp32_lm_head_output', None)}, shard_indices "
        f"{getattr(lm_head, 'shard_indices', None) is not None}"
    )


def shard_logits(orig, processor, hidden_states, lm_head, logits_metadata):
    """``LogitsProcessor._get_shard_logits`` while our shard graphs are captured."""
    if _GEMV["stride"] > 0 and _gemv_serves(processor, hidden_states, lm_head):
        idx = lm_head.shard_indices
        _GEMV["weight"] = lm_head.weight
        _GEMV["shard"] = (int(idx.org_vocab_start_index), int(idx.num_org_elements))
        return hidden_states
    if _GEMV["stride"] > 0:
        why = _gemv_refusal(processor, hidden_states, lm_head)
        if why not in _GEMV_REFUSED:
            _GEMV_REFUSED.add(why)
            _LOGGER.info("DSpark verify head: the LM head GEMM stays (%s)", why)
    return orig(hidden_states, lm_head, logits_metadata)


def simulated_steps(epi) -> None:
    """Benchmark mode: the shard steps may skip the LM head GEMM."""
    if epi.simulated_num_correct_drafts is not None:
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        _GEMV["stride"] = int(epi.stride)
        _GEMV["max_bs"] = min(int(epi.max_bs), head.GEMV_MAX_BS)
