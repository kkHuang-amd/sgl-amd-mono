# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The DSpark decode round around our recorded steps, through SGLang's own seams
(sgl-project/sglang#54361: ``kernel_plugins/nvidia/dspark_runtime_binding.py``).

The target's build names ``Round`` (``dspark_runtime``). SGLang's worker then asks ``decode_round``
for every decode step and takes our two ``DecodeCudaGraphRunner`` subclasses for its graphs.

Two target graphs a width, and never two accepts in one:
  logits on the vocab shards  ours: our verify head, the Engram commit with the relay's scatters,
                              the draft's context KV. Replayed by our round alone.
  full logits                 SGLang's: its own epilogue, unchanged. Replayed by SGLang's round.
``decode_round`` decides from the batch, before any launch and alike on every rank: a result (then
SGLang's round does not start), or None (then SGLang's whole round runs, in its own graph).

Our round makes the step's inputs in two launches, one before the draft and one before the target
(kernels in sm_meta.py), and tells the graph runners so by ``_take_staged_inputs``. Each merged
launch was first compared with SGLang's own copies at its width (``glue.agreed``).
"""

import contextlib
import dataclasses
import logging
from collections import deque
from types import SimpleNamespace

import torch

from . import fl_live, sm

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/dspark_runtime_binding.py": (
        "bind_dspark_runtime",
        "BINDINGS",
        "DSparkBinding",
        "pull",
        # its "verify_epilogue" and "verify_executor" come with sgl-project/sglang#63410, as what ``serves`` asks for
        "decode_round",
        "reset_cache",
        "target_graph_runner",
        "draft_graph_runner",
    ),
    "srt/speculative/dspark_components/dspark_worker_v2.py": (
        "bind_dspark_runtime",
        "_forward_decode",
        "_bind_runtime",
        "forward_batch_generation",
        "_simulate_acc_greedy",
        "draft_kv_ring",
    ),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "DsparkVerifyEpilogue",
        "__init__(sim_seed_buf)",
        "__init__(post_fold)",
        "_static_epilogue",
        "_accept",
        "_post_fold",
        "_commit_engram_history",
        "_scatter_future_relay",
        "engram_history",
        "folds_static_commit",
        "_draft_folds_static_commit",
        "begin_static_step",
        "verify_lens_buf",
        "inject_gate_buf",
        "read_accept",
        "future_relay",
        "simulate_fold",
        "capture_hook",
        "TargetVerifyExecutor",
        "begin_simulated_step",
        "run_non_compact",
        "resolve_engram_hasher",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftBlockProposer",
        "propose",
        "draft_block_ids_view",
        "query_token_num",
        "make_next_draft_input",
        "folded",
        "verify_ids",
    ),
    "srt/speculative/dspark_components/dspark_planner.py": (
        "alloc_verify_window",
        "VerifyWindow",
        "mode_value",
    ),
    "srt/speculative/dspark_components/dspark_kv_inject.py": (
        "inject_target_hidden",
        "swa_ring_size",
        "draft_kv_ring",
    ),
    "srt/speculative/dspark_components/dspark_observability.py": (
        "InfoSegment",
        "observe_verify_step",
        "begin_step",
        "segment",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "DecodeCudaGraphRunner",
        "capture",
        "_run_capture_tail_hooks",
        "_resolve_logits_variant",
        "_take_staged_inputs",
        "_init_replay_attn_metadata",
        "_process_output_after_replay",
        "_verify_logits_processor",
        "capture_bs",
        "captured_req_width",
    ),
    "srt/layers/logits_processor.py": (
        "LogitsProcessor",
        "sharded_verify",
        "_get_shard_logits",
        "VERIFY_VOCAB_SHARDS",
        "VERIFY_FULL_LOGITS",
        "vocab_slice",
        "do_tensor_parallel_all_gather",
        "use_attn_tp_group",
        "do_tensor_parallel_all_gather_dp_attn",
        "use_tp_lm_head_all_to_all",
        "_lm_head_vp_group",
        "final_logit_softcapping",
        "return_full_logits",
        "replace_next_token_logits",
    ),
    "srt/managers/utils.py": (
        "GenerationBatchResult",
        "copy_to_cpu",
        "copy_done",
        "block_accept_lens",
        "accept_lens",
    ),
    "srt/managers/overlap_utils.py": (
        "FutureRelayBuffers",
        "adopted",
        "published_seq_lens",
        "published_bonus",
    ),
    "srt/mem_cache/kv/alloc/iteration_ids.py": ("IterationIds", "_cols"),
    "srt/mem_cache/kv/alloc/runner_ids.py": ("reads_are_translated", "req_to_token"),
    "srt/sampling/sampling_batch_info.py": (
        "facts",
        "all_greedy",
        "any_greedy",
        "truncates",
        "seeded",
        "edits_logits",
        "sampling_mask_batch_indices",
    ),
    "srt/speculative/dflash_info_v2.py": (
        "DFlashDraftInputV2",
        "create_idle_input",
        "bonus_tokens",
    ),
    "srt/runtime_context.py": ("get_schedule", "get_spec"),
    "srt/environ.py": (
        "envs",
        "SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS",
        "SGLANG_DSPARK_STS_COLLECT_PATH",
        "SGLANG_SIMULATE_ACC_GREEDY",
    ),
}


logger = logging.getLogger(__name__)
IDS = frozenset(sm.IDS)
_active = None  # the bound round, for a forward outside its runners

# ---- our verify graph's tail ----


def epilogue_of(stock, head):
    """SGLang's epilogue class with our accept and our commit launch, on buffers of its own."""
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
    )

    class Epilogue(DsparkVerifyEpilogue):
        def __init__(self):
            dev = stock.accept_lens_buf.device
            super().__init__(
                max_bs=stock.max_bs,
                verify_num_draft_tokens=stock.stride,
                device=dev,
                tp_sync=stock._tp_sync,
                commit_ctx=stock.commit_ctx,
                simulated_num_correct_drafts=stock.simulated_num_correct_drafts,
                simulate_fold=False,
                post_fold=True,
                sim_seed_buf=stock.sim_seed_buf,
            )
            self.head = head
            self.recorded = set()  # widths with a graph of ours
            self.gated_commit_lens_buf = torch.zeros(
                self.max_bs, dtype=torch.int32, device=dev
            )
            self._seat(dev)

        def _seat(self, dev):
            """The step's results in one buffer, behind the KV flags' box where there is one: one copy to the host takes
            all of them. Each step writes them whole before it reads them."""
            tokens, lens = self.max_bs * self.stride * 8, self.max_bs * 4
            r = fl_live._reader
            home = None if r is None else r.seat(tokens + 2 * lens)
            if home is None:
                home = torch.zeros(tokens + 2 * lens, dtype=torch.uint8, device=dev)
            self.out_tokens_buf = (
                home[:tokens].view(torch.int64).view(self.max_bs, self.stride)
            )
            self.accept_lens_buf = home[tokens : tokens + lens].view(torch.int32)
            self.block_accept_lens_buf = home[tokens + lens : tokens + 2 * lens].view(
                torch.int32
            )

        def _static_epilogue(self, out, forward_batch):
            """SGLang's sequence (accept, Engram commit, relay, context KV) for our graph."""
            bs = forward_batch.batch_size
            io = SimpleNamespace(
                candidates=forward_batch.input_ids.view(bs, self.stride),
                logits=out.next_token_logits,
                seq_lens=forward_batch.seq_lens,
            )
            live, gate = self.verify_lens_buf[:bs], self.inject_gate_buf
            gated = self.head.run(self, io, live, gate, True)
            self._commit_and_relay(
                io.candidates,
                forward_batch.req_pool_indices,
                self.accept_lens_buf[:bs],
                live,
                gate,
                bs,
            )
            injector = self.commit_ctx.kv_injector
            slot = None
            if injector.swa_ring_size is not None:
                slot = (
                    forward_batch.req_pool_indices.view(-1, 1)
                    .expand(bs, self.stride)
                    .reshape(-1)
                    .contiguous()
                )
            loc, before = forward_batch.out_cache_loc, fl_live.waits
            injector.inject_target_hidden(
                target_hidden=out.hidden_states,
                cache_loc=loc,
                cache_loc_2d=loc.view(bs, self.stride),
                positions=forward_batch.positions,
                commit_lens=gated,
                state_slot=slot,
            )
            # the flags ride on the commit: a graph without a launch behind it that waits for every rank is not served
            if sm.capturing() and (fl_live._reader is None or fl_live.waits > before):
                self.recorded.add(bs)

        def _commit_and_relay(self, ids, slots, accepted, live, gate, bs):
            self._one_relay()
            call = (self.engram_history(), ids, slots, accepted, live, gate)
            piece = f"sm_cm{bs}"
            fits = self.future_relay is not None and sm.commit_fits(self, *call)
            if fits and not sm.capturing() and sm.verdict(piece) is None:
                fl_live.alone()  # this step's flags are not for the launches compared
                sm.agreed(piece, lambda: sm.commit_why(self, call, bs))
            if fits and sm.verdict(piece) is True:
                r = self.future_relay
                sm.commit_relay(
                    *call,
                    self.new_seq_lens_buf[:bs],
                    self.bonus_buf[:bs],
                    r.new_seq_lens,
                    r.output_tokens,
                )
                sm.note(piece=f"cm{bs}", captured=sm.capturing())
                return
            self._commit_engram_history(ids, slots, accepted, live, gate)
            self._scatter_future_relay(slots, bs)
            self._one_relay()

        def _one_relay(self):
            """One pair of relay buffers for both epilogues: SGLang's FutureMap adopts the last pair offered."""
            if self.future_relay is None:
                self.future_relay = stock.future_relay
            elif stock.future_relay is None:
                stock.future_relay = self.future_relay
            elif stock.future_relay is not self.future_relay:
                raise RuntimeError("two pairs of relay buffers")

    return Epilogue()


# ---- the graph runners ----


def target_runner(rnd):
    from sglang.srt.layers.logits_processor import (
        VERIFY_FULL_LOGITS,
        VERIFY_VOCAB_SHARDS,
    )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    from . import wp_live

    class TargetRunner(DecodeCudaGraphRunner):
        def __init__(self, model_runner, *args, **kwargs):
            with rnd.both_formats():
                super().__init__(model_runner, *args, **kwargs)
            wp_live.checked(self, model_runner)

        def capture(self):
            with rnd.both_formats():
                super().capture()

        def _run_capture_tail_hooks(self, out, forward_batch, num_tokens):
            super()._run_capture_tail_hooks(out, forward_batch, num_tokens)
            rnd.tail(self, out, forward_batch, num_tokens)
            fl_live.alone()  # a graph without a commit launch: the flags' own as its last

        def _resolve_logits_variant(self, forward_batch, *, padded=False):
            if self._verify_logits_processor is None:
                return None
            return VERIFY_FULL_LOGITS if rnd.now is None else VERIFY_VOCAB_SHARDS

        def _take_staged_inputs(
            self, forward_batch, *, raw_bs, bs, is_ragged, glue_key
        ):
            if rnd.now is not None and rnd.now.verify(self, forward_batch, raw_bs, bs):
                return IDS
            return super()._take_staged_inputs(
                forward_batch,
                raw_bs=raw_bs,
                bs=bs,
                is_ragged=is_ragged,
                glue_key=glue_key,
            )

        def _init_replay_attn_metadata(self, forward_batch, **kwargs):
            n = rnd.now
            if n is not None and n.verified is not None:
                self.attn_backend.forward_metadata = n.verified
                return
            super()._init_replay_attn_metadata(forward_batch, **kwargs)
            if n is not None:
                n.verify_check(self, forward_batch, kwargs["raw_bs"], kwargs["bs"])

        def _process_output_after_replay(self, output, forward_batch):
            output = super()._process_output_after_replay(output, forward_batch)
            rnd.replayed(self.bs)
            return output

    return TargetRunner


def draft_runner(rnd):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    from . import dh, wp_live

    class DraftRunner(DecodeCudaGraphRunner):
        def __init__(self, model_runner, *args, **kwargs):
            super().__init__(model_runner, *args, **kwargs)
            wp_live.checked(self, model_runner)

        def _run_capture_tail_hooks(self, out, forward_batch, num_tokens):
            super()._run_capture_tail_hooks(out, forward_batch, num_tokens)
            dh.idle()  # a recorded draft step that never sampled its tokens is refused

        def _take_staged_inputs(
            self, forward_batch, *, raw_bs, bs, is_ragged, glue_key
        ):
            if rnd.now is not None and rnd.now.drafted is not None:
                if raw_bs != bs or is_ragged or rnd.now.drafted.runner is not self:
                    raise RuntimeError("the draft's inputs were made for another graph")
                return IDS
            return super()._take_staged_inputs(
                forward_batch,
                raw_bs=raw_bs,
                bs=bs,
                is_ragged=is_ragged,
                glue_key=glue_key,
            )

        def _init_replay_attn_metadata(self, forward_batch, **kwargs):
            n = rnd.now
            if n is not None and n.drafted is not None:
                self.attn_backend.forward_metadata = n.drafted.raw
                return
            super()._init_replay_attn_metadata(forward_batch, **kwargs)
            if n is not None:
                n.draft_check(self, kwargs["raw_bs"], kwargs["bs"])

    return DraftRunner


# ---- one step's inputs ----


def window_plan(ids, held, **kw):
    """SGLang's plan of the step's write window, whose draft columns are in the draft graph's slot already."""
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds

    class Plan(IterationIds):
        def _cols(self, rows, cols):
            if (
                rows is self.write_virtual
                and isinstance(cols, slice)
                and cols == held[0]
            ):
                return held[1]
            return super()._cols(rows, cols)

    return Plan(source=ids, translated_writes=None, **kw)


class Step:
    """A step of our round under way, from the relay's gathers (SGLang's) to the target's replay."""

    def __init__(self, rnd, batch, bs, lens, bonus):
        self.r, self.batch, self.bs, self.lens, self.bonus = rnd, batch, bs, lens, bonus
        self.drafted = None  # the draft graph's places, once our launch filled them
        self.verified = None  # the target's raw metadata, once our launch filled it
        self.compare = None
        self.staged = ([], [])
        self.sampled = self.simulated = False

    # before the draft

    def window(self, block):
        """The verify window and the draft graph's inputs in one launch, or None: SGLang's way."""
        r, bs = self.r, self.bs
        ids = r.runner_ids
        if (
            bs not in sm.WIDTHS
            or not sm.window_fits(ids, self.batch.req_pool_indices, block, r.width)
            or not sm.dense(self.lens, torch.int64, bs)
            or not sm.dense(self.bonus, torch.int64, bs)
            or block.shape[1] != r.query
        ):
            return None
        if sm.verdict(f"sm_pr{bs}") is not True:
            return None
        p = sm.places(r.draft_model_runner.decode_cuda_graph_runner, bs, r.query)
        if isinstance(p, str):
            return None
        from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow

        new = lambda *shape: torch.empty(
            shape, dtype=torch.int64, device=self.lens.device
        )
        loc, pos = new(bs * r.width), new(bs, r.width)
        self.launch_draft(p, loc, pos, block, new(bs), new(bs))
        self.drafted = p
        plan = window_plan(
            ids,
            (slice(0, r.query), p.slots["out_cache_loc"]),
            req_pool_indices=self.batch.req_pool_indices,
            seq_lens=self.lens,
            seq_lens_cpu=self.batch.seq_lens_cpu,
            write_virtual=loc,
            read_extent=r.width,
        )
        sm.note(once=f"pr{bs}", piece=f"pr{bs}", used=True)
        return VerifyWindow(
            positions_2d=pos,
            verify_cache_loc=loc,
            verify_cache_loc_2d=loc.view(bs, r.width),
            iteration_ids=plan,
        )

    def launch_draft(self, p, loc, pos, block, seq, bonus):
        sm.step_inputs(
            self.r.rows[: self.bs],
            self.lens,
            self.bonus,
            self.batch.req_pool_indices,
            self.r.runner_ids.req_to_token,
            seq,
            bonus,
            loc,
            pos,
            block,
            p,
            self.r.width,
            block.shape[1],
        )

    def draft_check(self, runner, raw_bs, bs):
        """Behind SGLang's own way of filling the draft graph's inputs: the merged launch must leave the same."""
        seen, self.compare = self.compare, None
        if (
            seen is None
            or raw_bs != bs
            or bs not in sm.WIDTHS
            or sm.verdict(f"sm_pr{bs}") is not None
        ):
            return
        sm.agreed(f"sm_pr{bs}", lambda: self.draft_why(runner, *seen))

    def draft_why(self, runner, window, block):
        r, bs = self.r, self.bs
        p = sm.places(runner, bs, r.query)
        if isinstance(p, str):
            return p
        ids, loc, pos = r.runner_ids, window.verify_cache_loc, window.positions_2d
        if (
            not sm.window_fits(ids, self.batch.req_pool_indices, block, r.width)
            or block.shape[1] != r.query
        ):
            return "a window the kernel does not read"
        if not all(
            sm.dense(t, torch.int64, n)
            for t, n in (
                (loc, bs * r.width),
                (pos, bs * r.width),
                (self.lens, bs),
                (self.bonus, bs),
            )
        ):
            return "a window of another shape"
        seq, bonus = self.lens.clone(), self.bonus.clone()
        outputs = [seq, bonus, loc, pos, block[:, 0], *sm.written(p)]
        reads = [
            r.rows[:bs],
            self.lens,
            self.bonus,
            self.batch.req_pool_indices,
            ids.req_to_token,
        ]
        if not sm.apart([t for t in outputs if t.is_contiguous()], reads):
            return "an output over an input"
        return sm.compare(
            f"pr{bs}",
            outputs,
            lambda: self.launch_draft(p, loc, pos, block, seq, bonus),
        )

    # before the target

    def stage(self, sampled, draft_block, sim_temps):
        self.sampled, self.simulated = sampled, sampled and sim_temps is not None
        self.staged = self.r.epi.head.stage(self.bs, sampled, draft_block, sim_temps)

    def flush(self):
        """What the head still needs, copied one by one."""
        for d, s in zip(*self.staged):
            d.copy_(s)
        self.staged = ([], [])

    def piece(self):
        return f"sm_vs{self.bs}_{int(self.sampled)}{int(self.simulated)}"

    def verify(self, runner, fb, raw_bs, bs):
        """The target graph's input slots, its raw metadata and the head's staged values in one launch. -> whether it ran"""
        if raw_bs == bs and bs in sm.WIDTHS and sm.verdict(self.piece()) is True:
            got = self.verify_arguments(runner, fb, bs)
            if not isinstance(got, str):
                self.launch_verify(*got[:2])
                self.staged, self.verified = ([], []), got[3]
                sm.note(once=self.piece(), piece=self.piece()[3:], used=True)
                return True
            sm.note(once=self.piece() + got, piece=self.piece()[3:], refused=got)
        self.compare = self.staged
        self.flush()
        return False

    def verify_check(self, runner, fb, raw_bs, bs):
        self.staged, self.compare = self.compare or ([], []), None
        if raw_bs == bs and bs in sm.WIDTHS and sm.verdict(self.piece()) is None:
            sm.agreed(self.piece(), lambda: self.verify_why(runner, fb, bs))
        self.staged = ([], [])

    def verify_why(self, runner, fb, bs):
        got = self.verify_arguments(runner, fb, bs)
        if isinstance(got, str):
            return got
        args, own, outs, _ = got
        return sm.compare(self.piece()[3:], outs, lambda: self.launch_verify(args, own))

    def launch_verify(self, args, own):
        from .sm_meta import _verify_inputs

        _verify_inputs[(self.bs,)](
            *args,
            W=self.r.width,
            TEMPERATURE=self.sampled,
            SIM_BONUS=self.simulated,
            SIM_LEN=False,
            RAW_OWN=own,
            num_warps=1,
        )

    def verify_arguments(self, runner, fb, bs):
        """(arguments, whether the raw metadata has tensors of its own, outputs, the raw metadata), or why not."""
        p = sm.places(runner, bs, self.r.width)
        if isinstance(p, str):
            return p
        got = {k: getattr(fb, k) for k in sm.IDS}
        if not all(sm.dense(got[k], torch.int64, p.slots[k].numel()) for k in sm.IDS):
            return "inputs of another type"
        unused = got["seq_lens"]
        temps = offset = sim = temps_in = offset_in = sim_in = unused
        outs, reads = sm.written(p), list(got.values())
        d, s = self.staged
        if len(d) != (2 + self.simulated if self.sampled else 0):
            return "not the staged values of such a step"
        if self.sampled:
            floats = (0, 2) if self.simulated else (0,)
            if not all(
                sm.dense(x, torch.float32, bs) for i in floats for x in (d[i], s[i])
            ) or not all(sm.dense(x, torch.int64, 1) for x in (d[1], s[1])):
                return "other staged values"
            temps, offset, temps_in, offset_in = d[0], d[1], s[0], s[1]
            if self.simulated:
                sim, sim_in = d[2], s[2]
            outs, reads = outs + list(d), reads + list(s)
        if not sm.apart(outs, reads):
            return "an output over an input"
        raw = (p.raw.req_pool_indices, p.raw.seq_lens, p.raw.out_cache_loc)
        # the length and the seed of a simulated acceptance are SGLang's own copy (SIM_LEN off)
        args = (
            temps_in,
            offset_in,
            sim_in,
            *(got[k] for k in sm.IDS),
            temps,
            offset,
            sim,
            unused,
            unused,
            *(p.slots[k] for k in sm.IDS),
            *raw,
            sm.simulated(0, 0),
        )
        return args, p.own, outs, p.raw


# ---- the round ----


class Round:
    iteration = 0  # SGLang's number of the step under way (``Sent.iteration``)
    bindings = frozenset(
        (
            "device",
            "gamma",
            "verify_num_draft_tokens",
            "target_worker",
            "target_model_runner",
            "draft_model_runner",
            "draft_model",
            "kv_injector",
            "verify_planner",
            "observers",
            "simulated_correct_len",
            "proposer",
            "sharded_accept",
            "draft_context",
            "commit_target_mamba_states",
            "verify_epilogue",
            "verify_executor",
        )
    )

    def __init__(self, binding, built):
        global _active
        pull = binding.pull
        self.device, self.width, self.gamma = (
            pull("device"),
            pull("verify_num_draft_tokens"),
            pull("gamma"),
        )
        self.target_worker, self.model_runner = (
            pull("target_worker"),
            pull("target_model_runner"),
        )
        self.draft_model_runner, self.draft_model = (
            pull("draft_model_runner"),
            pull("draft_model"),
        )
        self.planner, self.observers, self.proposer = (
            pull("verify_planner"),
            pull("observers"),
            pull("proposer"),
        )
        self.draft_context, self.commit_mamba = (
            pull("draft_context"),
            pull("commit_target_mamba_states"),
        )
        self.stock, self.executor, self.injector = (
            pull("verify_epilogue"),
            pull("verify_executor"),
            pull("kv_injector"),
        )
        self.simulated = pull("simulated_correct_len") is not None
        self.query = self.proposer.query_token_num
        self.now = self.epi = self.processor = None
        self.pending = deque()  # boxes of KV flags on their way to the host
        self.ordered = (
            set()
        )  # widths whose graph of SGLang's waits for every rank behind the flags
        self.asked = ()  # the requests of the round under way
        self.off = self.refusal(pull("sharded_accept"))
        self.target_graph_runner = self.draft_graph_runner = None
        self.said = set()
        if self.off is None:
            self.target_graph_runner, self.draft_graph_runner = (
                target_runner(self),
                draft_runner(self),
            )
            _active = self
            logger.info(
                "DSV4.1 round: ours for greedy and temperature-only steps, SGLang's for the others"
            )
        else:
            logger.warning("DSV4.1 round: SGLang's for every step: %s", self.off)

    def refusal(self, sharded_accept):
        """Why this server's rounds are all SGLang's, or None. Facts of the set-up, the same on every rank."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.runtime_context import get_schedule, get_spec

        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        from . import publish

        stock = self.stock
        if publish._active is None:
            return "no persistent kernels"
        if stock is None or self.planner.mode_value != "static":
            return "no verify graph with an accept"
        ctx = stock.commit_ctx
        if (
            ctx is None
            or ctx.resolve_engram_hasher is None
            or not stock._post_fold
            or stock.simulate_fold
        ):
            return "the relay's scatter and the Engram commit are not in the graph (SGLANG_OPT_DSV41_DSPARK_POST_FOLD, _POST_FORWARD_CUDA_GRAPH)"
        if (
            self.width != self.gamma + 1
            or self.width > head.MAX_SLOTS
            or stock.max_bs > head.MAX_BS
        ):
            return f"{self.width} tokens a request, {stock.max_bs} requests"
        if not get_schedule().launches_before_result:
            return "no overlap of rounds"
        if (
            get_spec().speculative_use_block_verification
            or not sharded_accept
            or self.injector.draft_kv_ring is not None
        ):
            return "block verification, a ring of draft KV or no accept on vocab shards"
        # the settings, not the observers' own copies: a copy may be set on the recording rank alone
        if (
            envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
            or envs.SGLANG_DSPARK_STS_COLLECT_PATH.get()
        ):
            return "an observer reads the whole vocabulary"
        found = [
            m
            for m in self.model_runner.model.modules()
            if isinstance(m, LogitsProcessor)
        ]
        if len(found) != 1:
            return f"{len(found)} logits processors"
        p = self.processor = found[0]
        if (
            not p.do_tensor_parallel_all_gather
            or p.use_attn_tp_group
            or p.do_tensor_parallel_all_gather_dp_attn
            or p.use_tp_lm_head_all_to_all
            or p.return_full_logits
            or p._lm_head_vp_group is not None
            or p.final_logit_softcapping
        ):
            return "another layout of the LM head"
        return None

    # the graphs

    @contextlib.contextmanager
    def both_formats(self):
        """The target's graphs are recorded once with the logits on the vocab shards and once whole. Outside, the logits
        processor is SGLang's as it was: a step outside a graph gives whole logits."""
        from functools import partial

        from sgl_amd_mono.deepseek_v41.persistent.glue import verify_head

        p = self.processor
        before = p.sharded_verify
        if before and "_get_shard_logits" in p.__dict__:
            yield  # inside the runner's own __init__
            return
        orig = p._get_shard_logits
        p.sharded_verify = True
        p.__dict__["_get_shard_logits"] = partial(verify_head.shard_logits, orig, p)
        verify_head.simulated_steps(self.stock)
        try:
            yield
        finally:
            p.sharded_verify = before
            del p.__dict__["_get_shard_logits"]

    def tail(self, runner, out, fb, num_tokens):
        """The recorded end of a target step: ours behind logits on the shards, SGLang's epilogue behind whole ones."""
        if getattr(out, "vocab_slice", None) is None:
            # the flags ahead of SGLang's epilogue: the draft context written in there waits for a part of every rank, which
            # a rank sends behind this launch. As the graph's last launch nothing waited for them, and the box could be
            # copied before a slower rank had filled its part ("out of step")
            fl_live.alone()
            before = fl_live.waits
            self.stock.capture_hook(runner, out, fb, num_tokens)
            if sm.capturing() and fl_live.waits > before:
                self.ordered.add(fb.batch_size)
            return
        if (
            self.off is not None
            or out.hidden_states is None
            or not fb.forward_mode.is_target_verify()
        ):
            return
        if self.epi is None:
            with torch.inference_mode(
                False
            ):  # its buffers are written by every later step
                self.off = self.make(out, fb)
            if self.off is not None:
                logger.warning("DSV4.1 round: SGLang's for every step: %s", self.off)
                return
        self.epi._static_epilogue(out, fb)

    def make(self, out, fb):
        """Our epilogue and its head, at the first warm-up step; the head against SGLang's accept functions. Collective."""
        from sgl_amd_mono.deepseek_v41.glue import agreed
        from sgl_amd_mono.deepseek_v41.persistent.glue import verify_head

        if sm.capturing():
            raise RuntimeError("a graph is recorded before any warm-up step")
        if self.stock.engram_history() is None:
            return "no Engram history"
        if not self.stock.folds_static_commit or self.stock._draft_folds_static_commit:
            return "the context KV is not written in the graph"
        bs = fb.batch_size
        io = SimpleNamespace(
            candidates=fb.input_ids.view(bs, self.width),
            logits=out.next_token_logits,
            seq_lens=fb.seq_lens,
        )
        made = {}

        def build():
            made["head"] = verify_head.Head(self.stock, io)

        if not agreed("verify_head_build", build):
            return "the verify head was not built"
        self.epi = epilogue_of(self.stock, made["head"])
        self.rows = torch.arange(
            self.epi.max_bs, dtype=torch.int64, device=fb.seq_lens.device
        )
        fl_live.alone()
        if not agreed("verify_head", lambda: made["head"].why(self.epi, io)):
            made["head"].exchange.close()
            return "the verify head's accept is not SGLang's"
        return None

    # the steps

    @property
    def runner_ids(self):
        return self.model_runner.runner_ids

    def refuses(self, batch):
        """Why SGLang's round takes this step, or None. Facts of the batch alone: every rank says the same."""
        from sglang.srt.environ import envs
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        if self.off is not None or self.epi is None:
            return "off"
        if (
            batch.forward_mode.is_idle()
            or not isinstance(batch.spec_info, DFlashDraftInputV2)
            or batch.spec_info.bonus_tokens is None
        ):
            return "no plain decode step"
        info = batch.sampling_info
        facts = info.facts
        if not facts.all_greedy and (
            facts.any_greedy or facts.truncates or facts.seeded
        ):
            return "mixed, truncated or seeded sampling"
        if (
            facts.edits_logits
            or batch.return_logprob
            or batch.return_hidden_states
            or info.sampling_mask_batch_indices is not None
        ):
            return "logits are edited or read"
        if (
            batch.has_grammar
            or batch.hisparse_coordinator is not None
            or batch.beam_tail is not None
        ):
            return "grammar, host KV or beams"
        if (
            self.simulated
            and not facts.all_greedy
            and envs.SGLANG_SIMULATE_ACC_GREEDY.get()
        ):
            return "simulated greedy acceptance"
        bs = len(batch.seq_lens)
        for runner in (
            self.model_runner.decode_cuda_graph_runner,
            self.draft_model_runner.decode_cuda_graph_runner,
        ):
            sizes = getattr(runner, "capture_bs", None) or ()
            if (
                not isinstance(
                    runner, (self.target_graph_runner, self.draft_graph_runner)
                )
                or not sizes
                or bs > max(sizes)
                or (runner.disable_padding and bs not in sizes)
            ):
                return f"no graph for {bs} requests"
        if fl_live.graph_width(self.model_runner, bs, True) not in self.epi.recorded:
            return "no graph of ours at this width"
        return None

    def decode_round(self, batch, *, on_publish):
        if fl_live._reader is not None:
            fl_live._reader.start()
            if fl_live.MODE == "log":
                fl_live.judged(
                    self.pending
                )  # else with the step's own result (``kv_end.py``)
        self.asked, self.iteration = (
            tuple(batch.reqs or ()),
            int(batch.forward_iter or 0),
        )
        why = self.refuses(batch)
        if why is not None:
            if why not in self.said:
                self.said.add(why)
                logger.info("DSV4.1 round: SGLang's (%s)", why)
            return None
        bs, di = len(batch.seq_lens), batch.spec_info
        n = self.now = Step(self, batch, bs, batch.seq_lens, di.bonus_tokens.view(-1))
        try:
            return self.step(n, batch, di, bs, on_publish)
        finally:
            self.now = None

    def step(self, n, batch, di, bs, on_publish):
        """``DSparkWorkerV2._forward_decode`` for a step our graph serves."""
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            make_next_draft_input,
        )
        from sglang.srt.speculative.dspark_components.dspark_observability import (
            InfoSegment,
        )
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            alloc_verify_window,
        )

        prefix = batch.seq_lens
        prefix.record_stream(torch.cuda.current_stream())
        info = batch.sampling_info
        self.observers.begin_step()
        block = self.proposer.draft_block_ids_view(bs=bs, device=prefix.device)
        window = n.window(block)
        if window is None:
            window = alloc_verify_window(
                batch=batch,
                bs=bs,
                device=self.device,
                verify_num_draft_tokens=self.width,
                block_pos_offsets=self.stock.commit_ctx.block_pos_offsets,
                model_runner=self.model_runner,
                seq_lens_cpu=batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else di.nxt_kv_lens_cpu,
                bonus=n.bonus,
                anchor_ids=block,
            )
            n.compare = (window, block)
        ahead = window
        if n.drafted is not None:
            import msgspec

            # the draft's positions are in its slot already
            ahead = msgspec.structs.replace(
                window, positions_2d=n.drafted.slots["positions"].view(bs, -1)
            )
        with self.draft_context(), self.observers.segment(InfoSegment.DRAFT):
            made = self.proposer.propose(
                batch=batch,
                draft_input=di,
                verify_window=ahead,
                bs=bs,
                device=self.device,
                target_model=self.target_worker.model_runner.model,
                sampling_info=info,
                anchor_prepared=True,
            )
        n.drafted = n.compare = None
        sampled = not info.facts.all_greedy
        why = (
            "the draft ran outside its graph"
            if not made.folded
            else self.epi.head.serves(made.draft_block)
            if sampled
            else None
        )
        if why is not None:
            # facts of the set-up, alike on every rank. SGLang's round drafts this step again, in full
            self.off = why
            logger.warning("DSV4.1 round: SGLang's from here on: %s", why)
            return None
        ids = made.verify_ids
        if ids is None:
            ids = torch.cat(
                [made.draft_block_ids[:, :1], made.draft_block.draft_tokens], dim=1
            ).contiguous()
        n.stage(
            sampled,
            made.draft_block,
            info.temperatures[:bs] if sampled and self.simulated else None,
        )
        self.executor.begin_simulated_step()
        self.epi.begin_static_step(bs, True)
        with self.observers.segment(InfoSegment.TARGET_VERIFY):
            target = self.executor.run_non_compact(
                batch=batch, draft_input=di, verify_ids_2d=ids, verify_window=window
            )
        out = target.logits_output
        if not target.can_run_cuda_graph or out.vocab_slice is None:
            raise RuntimeError("our verify graph was not the one replayed")
        accept = self.epi.read_accept(bs)
        # the logits stay on the shards, and nobody behind the accept reads them
        out.replace_next_token_logits(None)
        relay = self.epi.future_relay
        relay = relay if relay is not None and relay.adopted else None
        if relay is not None:
            relay.published_seq_lens = accept.new_seq_lens
        if on_publish is not None:
            on_publish(accept.new_seq_lens)
        self.commit_mamba(
            batch=batch,
            seq_lens_pre_verify=prefix,
            seq_lens_post_verify=accept.new_seq_lens,
            accept_lens=accept.accept_lens,
        )
        out.hidden_states = None
        self.observers.observe_verify_step(
            forward_ct=int(batch.forward_iter),
            reqs=batch.reqs,
            bs=bs,
            proposal_folded=True,
            verify_ids_2d=ids,
            target_logits=None,
            layout=None,
            confidence=made.confidence,
            confidence_raw=made.confidence_raw,
            prefix_lens=prefix,
            draft_tokens=made.draft_block.draft_tokens,
            draft_block=made.draft_block,
            sampling_info=info,
            facts=info.facts,
            num_correct_drafts=accept.num_correct_drafts,
            cap_trim_lens=accept.cap_trim_lens,
            bonus_tokens=accept.bonus_tokens,
            accept_lens=accept.accept_lens,
            verify_token_budget=None,
            req_pool_indices=batch.req_pool_indices,
            verify_tier_num_tokens=int(batch.spec_verify_tier_num_tokens),
            dp_tier_num_tokens=None,
        )
        following = make_next_draft_input(
            bonus_tokens=accept.bonus_tokens, new_seq_lens=accept.new_seq_lens
        )
        if relay is not None:
            relay.published_bonus = following.bonus_tokens
        self.evidence(batch, bs)
        return result_of(self)(
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            block_accept_lens=self.epi.block_accept_lens_buf[:bs],
            logits_output=out,
            can_run_cuda_graph=True,
            next_draft_input=following,
            speculative_num_draft_tokens=int(self.width),
            new_seq_lens=accept.new_seq_lens,
        )

    def evidence(self, batch, bs):
        from . import wp_live

        width = fl_live.graph_width(self.model_runner, bs, True)
        wp_live.stepped(bs, width, True)

    # the KV flags

    def replayed(self, width):
        """Behind every replay of a target graph, ours or SGLang's."""
        r = fl_live._reader
        if r is None:
            return
        if width not in fl_live.WIDTHS:
            return  # no launch of ours in this graph: no rank's box changes, so there is nothing to wait for or to copy
        r.replayed += 1
        if self.now is None:
            self.box_alone(width)

    def box_alone(self, width=None):
        """Behind a target step of SGLang's round: the box by a copy of its own."""
        r = fl_live._reader
        if r is None or not self.asked:
            return
        if width not in self.ordered:
            fl_live.settle()
        host = torch.empty(r.box.shape, dtype=r.box.dtype, pin_memory=True)
        host.copy_(r.box, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        r.apart += 1
        self.pending.append(
            fl_live.Sent(host, done, self.asked, r.count(), width, self.iteration)
        )

    def reset_cache(self):
        if fl_live._reader is not None:
            fl_live.judged(self.pending, wait=True)
            if fl_live.MODE == "end":
                from .kv_end import retired

                retired.known.clear()  # the cache is empty: nothing in it is to be passed by


_results = {}


def result_of(rnd):
    """SGLang's result of a step, whose tokens, lengths and KV flags go to the host in one copy."""
    if id(rnd) not in _results:
        from sglang.srt.managers.utils import GenerationBatchResult

        @dataclasses.dataclass
        class Result(GenerationBatchResult):
            def copy_to_cpu(self, *args, **kwargs):
                sent = one_copy(rnd, self)
                super().copy_to_cpu(
                    *args, **kwargs
                )  # what is on the host already it passes by
                if sent is not None:
                    rnd.pending.append(dataclasses.replace(sent, done=self.copy_done))

            def __post_init__(self):
                r = fl_live._reader
                self.kv_sent = (
                    None
                    if r is None
                    else fl_live.Sent(
                        None,
                        None,
                        rnd.asked,
                        r.count(),
                        fl_live.graph_width(
                            rnd.model_runner, self.accept_lens.shape[0], True
                        ),
                        rnd.iteration,
                    )
                )

        _results[id(rnd)] = Result
    return _results[id(rnd)]


def one_copy(rnd, result):
    """-> the KV flags' part, or None without a reader. All of them are views of one buffer (``Epilogue._seat``)."""
    names = ("next_token_ids", "accept_lens", "block_accept_lens")
    r = fl_live._reader
    parts = [getattr(result, n) for n in names]
    if parts[0].device.type == "cpu":
        return None
    seated = (
        r is not None
        and parts[0].untyped_storage().data_ptr() == r.box.untyped_storage().data_ptr()
    )
    if seated:
        parts.append(r.box)
    first = min(t.data_ptr() for t in parts)
    size = max(t.data_ptr() + t.nbytes for t in parts) - first
    lead = parts[0]
    whole = torch.empty(0, dtype=torch.uint8, device=lead.device)
    whole.set_(
        lead.untyped_storage(), first - lead.untyped_storage().data_ptr(), (size,)
    )
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    host.copy_(whole, non_blocking=True)  # the buffer lives as long as the process
    got = [
        host[t.data_ptr() - first :][: t.nbytes].view(t.dtype).view(t.shape)
        for t in parts
    ]
    for n, t in zip(names, got):
        setattr(result, n, t)
    if r is None:
        return None
    if not seated:
        box = torch.empty(r.box.shape, dtype=r.box.dtype, pin_memory=True)
        box.copy_(r.box, non_blocking=True)
        got.append(box)
        r.apart += 1
    else:
        r.joined += 1
        if r.joined == 1:
            logger.info("KV failure flags: in the tokens' copy, %d bytes", size)
    return dataclasses.replace(result.kv_sent, box=got[-1])
