# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The draft's head and its five sampled tokens in one launch (kernels/sgl_draft_head).

Today, after the last draft layer: the landing of its columns, combine and norm, the
parameter vectors, the head product, then the Markov steps one by one. Here one
launch on the draft owner's epoch and peers does all of it, with SGLang's rule and
draws. It takes the place of ``land_head`` and of ``DsparkDraftSampler.__call__``,
in captured steps only: the last layer defers its landing (``land``), the draft's
forward hands on the rows the launch will write (``_tail``), and the sampler's call
launches (``_sample``).

The draft reads a request's temperature and top_k alone (``step_params``), so there
is no request this launch would draft otherwise than SGLang: grammar, penalties,
bias, top_p and min_p act in the verification, which is untouched. What can differ
is the setup (another head, sampler or table), and that is settled per width before
capture, on every rank together: ``refusal``, then ``disagrees``.
"""

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
    sgl_draft_head as sdh,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    EPOCH_AT,
    HEAD_TAG,
    peer_layout,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.layout import (
    EPOCH_MASK,
    STATIC_TAG_BITS,
)

from . import place

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/speculative/dspark_components/dspark_draft_sampler.py": (
        "DsparkDraftSampler",
        "__call__",
        "step_logits",
        "verify_ids",
        "params",
        "out",
    ),
    "srt/models/dspark.py": (
        "should_apply_lm_head_quant_method",
        "VocabShard",
        "project_through_lm_head",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftNoise",
        "DraftParams",
        "draft_markov_block",
        "resolve_draft_params_by_slot",
    ),
    "srt/sampling/sampling_params_pool.py": (
        "SamplingParamsTable",
        "TEMPERATURE",
        "TOP_K",
        "values",
    ),
    "kernels/ops/speculative/dspark/markov_sample.py": ("MarkovSampleStep", "_philox"),
    "srt/runtime_context.py": ("get_spec",),
}


GAMMA, HIDDEN, PART, RANK_R = 5, 5120, 32320, 256
_active = None


def install(pairs):
    global _active
    from importlib import import_module

    from sgl_amd_mono.deepseek_v41.glue import route
    from sgl_amd_mono.deepseek_v41.persistent import fused

    sampler = import_module(
        "sglang.srt.speculative.dspark_components.dspark_draft_sampler"
    )
    if _active is not None:
        raise RuntimeError("a second draft")
    _active = Head(pairs)
    route(fused, "post_combine_norm", _tail)
    route(sampler.DsparkDraftSampler, "__call__", _sample)


def land(pair, out):
    """After the last layer: SGLang's landing, or its shapes with the landing owed."""
    if _active is None or not _active.takes(pair.rows):
        return pair.r.unit.land_head(out)
    _active.pending = n = pair.rows
    zero, first, mix = pair.r.unit.landed
    return out.pending[0], zero, first.view(n, 4, 1), mix, first


def idle():
    if _active is not None and _active.pending is not None:
        raise RuntimeError("a captured draft step never sampled its tokens")


def _tail(orig, layer, pending, pre, hc, norm):
    h = _active
    if h.pending is None:
        return orig(layer, pending, pre, hc, norm)
    return pending[1], h.hidden[: h.pending], h.x[: h.pending]


def _sample(orig, self, hidden_states, input_ids, req_pool_indices):
    h = _active
    rows, h.pending = h.pending, None
    if rows is None:
        orig(self, hidden_states, input_ids, req_pool_indices)
        rows = hidden_states.shape[0]
        if (
            rows in h.pairs
            and self.model.markov_head is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            h.settle(self, hidden_states, input_ids, req_pool_indices)
        return
    if hidden_states.data_ptr() != h.hidden.data_ptr() or hidden_states.shape != (
        rows,
        HIDDEN,
    ):
        raise RuntimeError("the draft's rows are not the launch's")
    h.draw(self, rows, input_ids, req_pool_indices)


class HostGather:
    """``gather_stacked`` over the ranks' gloo group. SGLang's own all-gather only
    clears its output while a graph is being warmed up (``parallel_state``: "avoid a
    different host collective"), which is when this check runs: with it the reference
    picked token 0 at every position."""

    def __init__(self, group, ranks):
        self.group, self.ranks = group, ranks

    def gather_stacked(self, local):
        import torch.distributed as dist

        mine = local.detach().cpu().contiguous()
        every = [torch.empty_like(mine) for _ in range(self.ranks)]
        dist.all_gather(every, mine, group=self.group)
        return torch.cat(every).to(local.device)


def table_of(t, k):
    """SGLang's sampling table with these temperatures and top_ks, slot by slot. The real class, no stand-in: which
    of its fields ``resolve_draft_params_by_slot`` reads is SGLang's affair (``values``, since it has a kernel for it)."""
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable

    table = SamplingParamsTable(t.numel(), t.device)
    table.values.view(torch.float32)[table.TEMPERATURE] = t
    table.values[table.TOP_K] = k
    return table


class Head:
    def __init__(self, pairs):
        pair = next(iter(pairs.values()))
        self.pairs, self.r, self.rank = dict(pairs), pair.r, pair.rank
        assert all(p.r is self.r for p in pairs.values())
        dev, rows = self.r.scratch.device, max(pairs)
        # the collapsed rows (what the draft's forward returns) and the normed ones
        self.hidden, self.x = (
            torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
            for _ in range(2)
        )
        self.pending = None
        self.sampler = None

    def note(self, **kw):
        place.note("dh", kw)

    def takes(self, rows):
        from sgl_amd_mono.deepseek_v41.glue import verdict

        idle()
        return (
            torch.cuda.is_current_stream_capturing()
            and verdict(f"draft_head{rows}") is True
        )

    def refusal(self, s, rows, ids, slots):
        """Why SGLang's sampler ``s`` is not what the build serves; host facts only."""
        from sglang.srt.models.dspark import should_apply_lm_head_quant_method
        from sglang.srt.runtime_context import get_spec

        m, bs = s.model, rows // GAMMA
        unit = self.r._variants[rows][3]
        key = unit.draw
        head, markov, norm, table = (
            m.lm_head,
            m.markov_head,
            m.stages[-1].norm,
            s.sampling_params_table,
        )
        if self.r.rows != rows or key.rows != rows or rows % GAMMA or bs > s.max_bs:
            return "owner width"
        if (s.gamma, s.query_token_num, s.sample_from_anchor) != (
            GAMMA,
            GAMMA,
            True,
        ) or s.greedy_draft:
            return "block shape or a greedy draft"
        if (
            s.acceptance_estimator is not None
            or s.confidence_out is not None
            or s._markov_walker is not None
        ):
            return "an estimator, confidence head or walker"
        if (
            not s.sharded_accept
            or not getattr(m, "_opt_markov_w2_tp_shard", False)
            or getattr(m, "_use_fp32_lm_head", False)
        ):
            return "step logits not on the shards"
        shard = markov.vocab_shard
        if (
            type(markov).__name__ != "DSparkV4MarkovHead"
            or shard is None
            or (int(shard.start), int(shard.width)) != (PART * self.rank, PART)
        ):
            return "Markov head or its shard"
        if (
            markov.step_logits_activation,
            markov.step_softcap,
            markov.step_vocab_limit,
        ) != (None,) * 3:
            return "step logits edited after the bias"
        if (
            should_apply_lm_head_quant_method(head, head.quant_method)
            or get_spec().speculative_dspark_lm_head_dtype is not None
        ):
            return "another LM head"
        if getattr(head, "bias", None) is not None:
            return "an LM head bias"
        dev = self.hidden.device
        first = int(head.shard_indices.org_vocab_start_index)
        if first != PART * self.rank or (key.vocab, key.hidden, key.rank_r, key.tp) != (
            PART,
            HIDDEN,
            RANK_R,
            4,
        ):
            return "vocab shard"
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 0)))
        if type(norm).__name__ != "RMSNorm" or eps != key.eps:
            return f"final norm {type(norm).__name__} {eps}"
        v = table.values
        words = {torch.int32: 1, torch.int64: 2}
        if (
            v.dtype != torch.int32
            or v.dim() != 2
            or v.stride(1) != 1
            or not 0 < v.shape[1] < 2**28
            or slots.dtype not in words
        ):
            return "sampling table"
        flat = (
            (head.weight, (PART, HIDDEN), torch.bfloat16),
            (markov.markov_w1.weight, (4 * PART, RANK_R), torch.bfloat16),
            (markov.markov_w2.weight, (4 * PART, RANK_R), torch.bfloat16),
            (norm.weight, (HIDDEN,), torch.bfloat16),
            (s.out, (s.max_bs * GAMMA,), torch.int64),
            (s.verify_ids, (s.max_bs, GAMMA + 1), torch.int64),
            (s.step_logits, (s.max_bs, GAMMA, PART), torch.float32),
            (ids, (rows,), torch.int64),
            (s._force_greedy.flag, (1,), torch.bool),
            (s._noise.offset, (1,), torch.int64),
            (s.params.temperatures, (s.max_bs,), torch.float32),
            (s.params.step_temperatures, (s.max_bs,), torch.float32),
            (s.params.greedy_mask, (s.max_bs,), torch.bool),
        )
        for n, (t, shape, dtype) in enumerate(flat):
            if (
                t is None
                or tuple(t.shape) != shape
                or t.dtype != dtype
                or not t.is_contiguous()
                or t.device != dev
            ):
                return f"tensor {n}: {None if t is None else (tuple(t.shape), t.dtype)}"
            if (
                n in (0, 1, 2, 3, 6)
                and t.data_ptr() % 16
                or n in (4, 5, 7, 9)
                and t.data_ptr() % 8
                or t.data_ptr() % 4
            ):
                return f"tensor {n} not aligned"
        if (
            slots.dim() != 1
            or slots.numel() < bs
            or slots.stride(0) != 1
            or slots.device != dev
            or v.device != dev
        ):
            return "request slots"
        if not 0 <= int(s._noise.key) < 2**63:
            return "noise key"
        return None

    def args(self, s, rows, ids, slots):
        p = torch.Tensor.data_ptr
        m, v, q = s.model, s.sampling_params_table.values, s.params
        row = lambda n: p(v) + n * v.stride(0) * 4
        signed = lambda w: (w & 0xFFFFFFFF) - ((w & 0x80000000) << 1)
        key = int(s._noise.key)
        table = s.sampling_params_table
        return dict(
            x=p(self.x),
            w=p(m.lm_head.weight),
            w1=p(m.markov_head.markov_w1.weight),
            w2=p(m.markov_head.markov_w2.weight),
            anchor=p(ids),
            ids=p(s.out),
            verify=p(s.verify_ids),
            norm_w=p(m.stages[-1].norm.weight),
            hidden=p(self.hidden),
            logits=p(s.step_logits),
            trow=row(table.TEMPERATURE),
            krow=row(table.TOP_K),
            cols=v.shape[1],
            slots=p(slots),
            slot_w={torch.int32: 1, torch.int64: 2}[slots.dtype],
            force=p(s._force_greedy.flag),
            temps=p(q.temperatures),
            greedy=p(q.greedy_mask),
            step=p(q.step_temperatures),
            offset=p(s._noise.offset),
            key_lo=signed(key),
            key_hi=signed(key >> 32),
            first=PART * self.rank,
            **self.r.peers.kernel_args(),
        )

    def launch(self, rows, args):
        unit = self.r._variants[rows][3]
        _run_compiled(
            unit.held[unit.draw], *sdh.ABI.pack(args), torch.cuda.current_stream()
        )

    def draw(self, s, rows, ids, slots):
        why = self.refusal(s, rows, ids, slots)
        if why or s is not self.sampler:
            raise RuntimeError(f"the draft changed after it was checked: {why}")
        self.launch(rows, self.args(s, rows, ids, slots))
        self.note(rows=rows, captured=True)

    def settle(self, s, hidden, ids, slots):
        """This width's verdict, once, right after a whole eager draft step: the last
        layer's pushes are still this epoch's, and SGLang's own step is over."""
        from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

        rows = hidden.shape[0]
        if verdict(f"draft_head_fits{rows}") is None:
            why = []

            def fits():
                why.append(self.refusal(s, rows, ids, slots))
                return why[0]

            if not agreed(f"draft_head_fits{rows}", fits):
                self.note(rows=rows, fits=False, why=(why or ["error"])[0])
        if verdict(f"draft_head_fits{rows}") and verdict(f"draft_head{rows}") is None:
            self.sampler = self.sampler or s
            agreed(
                f"draft_head{rows}", lambda: self.disagrees(s, rows, hidden, ids, slots)
            )

    def push(self, key, rows, hidden):
        """``hidden`` into this rank's CG as the four ranks' last layers would."""
        at, size = peer_layout(key.peer)["cg"]
        whole = self.r.peers.bytes
        cg = (
            whole[at : at + size]
            .view(torch.int32)[: rows * 4 * (HIDDEN // 2) * 2]
            .view(rows, 4, HIDDEN // 2, 2)
        )
        epoch = whole[EPOCH_AT : EPOCH_AT + 4].view(torch.int32)
        cg[:, 0, :, 0] = hidden.contiguous().view(torch.int32)
        cg[:, 0, :, 1] = ((epoch & EPOCH_MASK) << STATIC_TAG_BITS) | (HEAD_TAG + 1)

    def disagrees(self, s, rows, hidden, ids, slots):
        """The launch against SGLang's own steps. Every launch and every collective of
        every case runs on every rank before anything is judged: a rank that stopped
        early would leave the others waiting inside a kernel."""
        dev, bs = hidden.device, rows // GAMMA
        key = self.r._variants[rows][3].draw
        g = torch.Generator(device=dev).manual_seed(41 + rows)
        f32 = dict(dtype=torch.float32, device=dev)
        big = 1 << 30
        pick = lambda v: torch.tensor([v[b % len(v)] for b in range(bs)], device=dev)
        mixed = lambda t, k, off, force=False, zero=False: dict(
            t=pick(t).float(), k=pick(k).int(), off=off, force=force, zero=zero
        )
        cases = [
            None,
            mixed([1.0], [big], 5),
            mixed([0.7, 1.3, 2.0, 0.3, 1.0], [big, 1, 20, big, 2], 2**32 - 1),
            mixed([1e-9, 100.0, 1e-5, 0.0], [big], 123456789),
            mixed([0.6, 1.0], [big, 1], 7, force=True),
            mixed([1.0, 0.8], [1, big], 2**33 + 3, zero=True),
        ]
        group = s.model.markov_head._shard_group
        gather = HostGather(group.cpu_group, group.world_size)
        known = gather.gather_stacked(torch.full((1, 4), float(self.rank), device=dev))[
            :, 0
        ].tolist()
        result = []
        for n, case in enumerate(cases):
            if case is None:
                # the step just taken: same rows, table, anchors; the counter it began with
                rows_in, at = hidden, ids
                raw = s.sampling_params_table.values
                t = raw[s.sampling_params_table.TEMPERATURE].view(torch.float32).clone()
                k = raw[s.sampling_params_table.TOP_K].clone()
                where, force, off = (
                    slots,
                    s._force_greedy.flag.clone(),
                    s._noise.offset - 1,
                )
            else:
                rows_in = (
                    torch.zeros_like(hidden)
                    if case["zero"]
                    else torch.randn(rows, HIDDEN, generator=g, **f32).bfloat16()
                )
                at = torch.randint(0, 4 * PART, (rows,), generator=g, device=dev)
                order = torch.randperm(bs + 3, generator=g, device=dev)[:bs]
                t, k = (
                    torch.ones(bs + 3, **f32),
                    torch.ones(bs + 3, dtype=torch.int32, device=dev),
                )
                t[order], k[order] = case["t"], case["k"]
                where = order.to(slots.dtype)
                force = torch.full((1,), case["force"], dtype=torch.bool, device=dev)
                off = torch.full((1,), case["off"], dtype=torch.int64, device=dev)
                self.r.begin()
                self.push(key, rows, rows_in)
            begin = off.clone()
            out = dict(
                ids=torch.full((rows,), -1, dtype=torch.int64, device=dev),
                verify=torch.full((bs, GAMMA + 1), -1, dtype=torch.int64, device=dev),
                logits=torch.full((bs, GAMMA, PART), float("nan"), **f32),
                temps=torch.empty(bs, **f32),
                step=torch.empty(bs, **f32),
                greedy=torch.empty(bs, dtype=torch.bool, device=dev),
                offset=off,
            )
            t, k = t.contiguous(), k.contiguous()
            args = self.args(s, rows, at, where)
            args.update({name: x.data_ptr() for name, x in out.items()})
            args.update(
                trow=t.data_ptr(),
                krow=k.data_ptr(),
                cols=t.numel(),
                force=force.data_ptr(),
            )
            self.launch(rows, args)
            torch.cuda.synchronize()
            result.append(
                self.judge(s, rows, rows_in, at, where, t, k, force, begin, out, gather)
            )
        bad = [(n, r["why"]) for n, r in enumerate(result) if r["why"]]
        if known != list(range(group.world_size)):
            bad.insert(0, ("the check's own gather", known))
        self.note(rows=rows, agree=not bad, cases=result)
        return str(bad[0]) if bad else None

    def judge(self, s, rows, hidden, ids, slots, t, k, force, begin, out, gather):
        """One case. The rule: SGLang's own step, given the logits the launch kept,
        must pick the same token everywhere. The logits: SGLang's head and bias
        after the launch's own tokens, up to rounding. For the record: the tokens, and
        in how many blocks they differ from today's whole path and from SGLang's bf16
        head. Where the rule fails, both tokens' scores and noise."""
        from types import SimpleNamespace as NS

        from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
        from sglang.srt.models.dspark import VocabShard, project_through_lm_head
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftNoise,
            DraftParams,
            draft_markov_block,
            resolve_draft_params_by_slot,
        )

        from sgl_amd_mono.deepseek_v41.persistent.draft_sampler import _mxfp8_head

        bs, m, dev = rows // GAMMA, s.model, hidden.device
        markov, noise = m.markov_head, int(s._noise.key)
        shard = markov.vocab_shard
        want = DraftParams(
            *(
                torch.empty(bs, dtype=d, device=dev)
                for d in (torch.float32, torch.bool, torch.float32)
            )
        )
        table = table_of(t, k)
        resolve_draft_params_by_slot(
            table, slots[:bs].long(), force_greedy=force, out=want
        )
        steps = want.step_temperatures
        got = out["ids"].view(bs, GAMMA)
        anchor = ids.view(bs, GAMMA)[:, 0].long()
        logits = out["logits"]
        rule = []
        for j in range(GAMMA):
            kept = torch.empty(bs, PART, dtype=torch.float32, device=dev)
            rule.append(
                MarkovSampleStep.execute(
                    base_logits=logits[:, j].contiguous(),
                    bias=torch.zeros(bs, PART, dtype=torch.bfloat16, device=dev),
                    temperatures=steps,
                    key=noise,
                    offset=begin.clone(),
                    step=j,
                    step_dtype=torch.float32,
                    logits_out=kept,
                    has_sampled_rows=None,
                    softcap=None,
                    vocab_limit=None,
                    vocab_start=int(shard.start),
                    gather=gather.gather_stacked,
                    gather_logits=None,
                )
            )
        rule = torch.stack(rule, 1)
        normed = m.stages[-1].norm(hidden)
        plain = project_through_lm_head(normed, m.lm_head)[:, :PART].view(
            bs, GAMMA, PART
        )
        served = _mxfp8_head(normed, m.lm_head)
        served = plain if served is None else served.view(bs, GAMMA, PART)
        walks = []
        markov.vocab_shard = VocabShard(
            start=int(shard.start), width=int(shard.width), gather=gather
        )
        try:
            for base in (served, plain):
                ref, _ = draft_markov_block(
                    markov_head=markov,
                    base_logits=base.contiguous(),
                    anchor_tokens=anchor,
                    draft_hidden=None,
                    step_temperatures=steps,
                    noise=DraftNoise(key=noise, offset=begin.clone()),
                    tp_sync=NS(sync=lambda site, v: v),
                    logits_out=torch.empty(
                        bs, GAMMA, PART, dtype=torch.float32, device=dev
                    ),
                    greedy_draft=False,
                    sharded_accept=True,
                )
                walks.append(ref)
        finally:
            markov.vocab_shard = shard
        prev = torch.cat((anchor[:, None], got.clamp(0, 4 * PART - 1)), 1)
        ref = torch.stack(
            [
                plain[:, j].float()
                + markov.step_bias(prev[:, j], hidden_states=None, state=None)[
                    0
                ].float()
                for j in range(GAMMA)
            ],
            1,
        )
        apart = (
            ((logits - ref).norm(dim=2) / ref.norm(dim=2).clamp(min=1e-6)).max().item()
        )
        finite = bool(hidden.isfinite().all())
        bits = lambda a, b: torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
        every = gather.gather_stacked(got).view(-1, bs, GAMMA)
        checks = dict(
            tokens=torch.equal(rule, got),
            ranks=bool((every == every[0]).all()),
            logits=not finite or apart < 0.02,
            rows=torch.equal(self.hidden[:rows], hidden)
            or not finite,  # SGLang's sum turns a -0 into 0
            temps=bits(out["temps"], want.temperatures)
            and bits(out["step"], steps)
            and bits(out["greedy"], want.greedy_mask),
            verify=torch.equal(out["verify"], prev),
            counter=int(out["offset"]) == int(begin) + 1,
        )
        record = dict(
            why=[n for n, ok in checks.items() if not ok],
            apart=apart if finite else None,
            today=int((walks[0] != got).any(1).sum()),
            bf16=int((walks[1] != got).any(1).sum()),
            blocks=bs,
            step=steps.tolist(),
            got=got.tolist(),
            rule=rule.tolist(),
        )
        # collective, so on every rank or on none: rank 0's verdict and tokens
        wrong = gather.gather_stacked((rule != got).view(1, -1).long())[0].view(
            bs, GAMMA
        )
        if wrong.any():
            pair = torch.stack(
                (every[0], gather.gather_stacked(rule).view(-1, bs, GAMMA)[0]), 2
            )
            record["wrong"] = self.explain(
                wrong, pair, logits, steps, int(shard.start), noise, int(begin), gather
            )
        return record

    def explain(self, wrong, pair, logits, steps, first, key, offset, gather):
        """Each block's first wrong position: (block, position, temperature, then for
        the launch's token and the rule's: id, kept logit, noise term, score)."""
        from sglang.kernels.ops.speculative.dspark.markov_sample import _philox

        rows = []
        for b in range(wrong.shape[0]):
            for j in wrong[b].nonzero().flatten()[:1].tolist():
                line = [b, j, float(steps[b])]
                for token in pair[b, j].tolist():
                    at = token - first
                    mine = float(logits[b, j, at]) if 0 <= at < PART else float("-inf")
                    value = (
                        gather.gather_stacked(
                            torch.tensor([[mine]], dtype=torch.float64)
                        )
                        .max()
                        .item()
                    )
                    word = int(
                        _philox(
                            key,
                            *(
                                torch.tensor([v])
                                for v in (token // 4, b, j, offset & 0xFFFFFFFF)
                            ),
                        )[token % 4]
                    )
                    u = (
                        torch.tensor(float(word), dtype=torch.float32) + 0.5
                    ) * 2.0**-32
                    term = float(torch.log(-torch.log1p(-u)))
                    line += [
                        token,
                        value,
                        term,
                        value / line[2] - term if line[2] else value,
                    ]
                rows.append(line)
        return rows
