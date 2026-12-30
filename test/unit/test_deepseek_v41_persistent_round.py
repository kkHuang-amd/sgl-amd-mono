# SPDX-License-Identifier: Apache-2.0
"""``native/round.py`` on the CPU: one accept a step, whoever runs it.

SGLang's worker, epilogue, runner and result classes are the installed ones; the GPU's part (our
head, the graphs) is replaced. SGLang's functions our round follows line by line are pinned by
digest (``FOLLOWED``): on a change read it beside ``round.py``, then put the new digest here."""

from collections import deque
from types import SimpleNamespace as NS

import ast_drift
import pytest
import torch

SPEC = "srt/speculative/dspark_components/"

FOLLOWED = {
    (SPEC + "dspark_worker_v2.py", "DSparkWorkerV2._forward_decode"): ("9a00739a7a5a0b27", "Round.step, Round.refuses"),
    (SPEC + "dspark_worker_v2.py", "DSparkWorkerV2._bind_runtime"): ("175ee49ae2e72c57", "which epilogue is hooked"),
    (SPEC + "dspark_worker_v2.py", "DSparkWorkerV2.forward_batch_generation"): ("dafffa6fedbd30fd", "decode_round's None"),
    # Read beside round.py, no change needed there:
    #   _static_epilogue     the gated lengths are written straight to int32 (min, then times the gate): the same numbers
    #   accept_draft_tokens  a rule of its own for seeded sampling, on CUDA only; ours refuses seeded steps
    (SPEC + "dspark_verify.py", "DsparkVerifyEpilogue._static_epilogue"): (
        "bc239e02f85cff32", "Epilogue._static_epilogue"),
    (SPEC + "dspark_verify.py", "DsparkVerifyEpilogue._accept"): ("95fc03ae939ba81f", "the head's accept"),
    (SPEC + "dspark_verify.py", "DsparkVerifyEpilogue.capture_hook"): ("ef2c33a530fe82b3", "Round.tail"),
    (SPEC + "dspark_verify.py", "accept_draft_tokens"): ("81ab5e27f5c03693", "which rule a batch takes"),
    (SPEC + "dspark_verify.py", "_accepts_on_shards"): ("a9f1f110577aed77", "which rule a batch takes"),
    (SPEC + "dspark_verify.py", "build_block_accept"): ("8192357991481755", "head_finish_kernel"),
    (SPEC + "dspark_verify.py", "sample_simulated_bonus"): ("b10666f3472cb7e4", "the simulated bonus"),
    ("kernels/ops/communication/dspark_sharded_accept.py", "_stats_kernel"): ("4fcd41ac45838cc9", "head_scan_kernel"),
    ("kernels/ops/communication/dspark_sharded_accept.py", "_accept_kernel"): ("c78b72dd9ebeee3b", "head_verdict / head_race"),
    ("kernels/ops/speculative/dspark/simulated_bonus.py", "_simulated_bonus_row_partial_kernel"): (
        "e68c6993a4c676b6", "head_scan_kernel"),
    ("kernels/ops/embeddings/engram_hash.py", "_engram_commit_history_kernel"): ("cba6baa918e9a17f", "sm_meta._commit_relay"),
    # two digests: SGLang's text of today and the one before it, both read, no change needed for either
    # FutureMap: the rows come from the batch, no longer from its draft input; lengths and bonus tokens are the same
    ("srt/managers/overlap_utils.py", "FutureMap.resolve_seq_lens_cpu"): (
        "d47ce7e7e8ad75f4|6dbedab1e0a8c6bf", "the lengths a step begins with"),
    ("srt/managers/overlap_utils.py", "FutureMap._stash"): ("425ba9b6b5c52d7a|05233b46416bd01c", "relay.published_bonus"),
    ("srt/managers/utils.py", "GenerationBatchResult.copy_to_cpu"): ("8559628b03828581|5d11e8b89449a14f", "result_of"),
    ("srt/model_executor/runner/decode_cuda_graph_runner.py", "DecodeCudaGraphRunner.load_batch"): (
        "6805466236b0748a|bca62efe223bb671", "the order of the seams"),
    ("srt/mem_cache/kv/alloc/iteration_ids.py", "IterationIds._cols"): ("1a95e1d3370038bb|45a3c3d712a493a4", "window_plan"),
}  # fmt: skip


@pytest.mark.parametrize("at", FOLLOWED, ids=lambda a: a[1])
def test_what_the_round_follows_is_unchanged(at):
    want, ours = FOLLOWED[at]
    assert ast_drift.ast_digest(*at) in want.split("|"), (
        f"{at[1]} changed: read it beside {ours}"
    )


BS, SLOTS, VOCAB = 2, 6, 64


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, pin_memory=False, **k: empty(*a, **k)
    )


class Injector:
    swa_ring_size = draft_kv_ring = None

    def __init__(self):
        self.calls = []

    def inject_target_hidden(self, **kw):
        self.calls.append(kw)


class FakeHead:
    """The verify head's outputs, from SGLang's greedy functions on the whole logits."""

    def __init__(self, whole):
        self.whole, self.runs, self.staged = whole, 0, []

    def run(self, epi, io, live, gate, gated, **kw):
        from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_block_accept,
        )

        self.runs += 1
        bs = io.candidates.shape[0]
        a = AcceptGreedy.execute(
            candidates=io.candidates,
            target_logits=self.whole,
            verify_num_draft_tokens=SLOTS,
        )
        build_block_accept(
            correct_len=a[0], bonus=a[1], cap_trim_lens=a[2], prefix_lens=io.seq_lens,
            draft_tokens=io.candidates[:, 1:].contiguous(), gamma=SLOTS - 1, verify_num_draft_tokens=SLOTS,
            tp_sync=NS(sync=lambda s, v: v), sync_site=None, out=epi.read_accept(bs),
            block_accept_lens_out=epi.block_accept_lens_buf[:bs],
        )  # fmt: skip
        epi.gated_commit_lens_buf[:bs] = (
            torch.minimum(epi.accept_lens_buf[:bs], live.int()) * gate
        )
        return epi.gated_commit_lens_buf[:bs]

    def stage(self, bs, sampled, block, sim):
        self.staged.append((bs, sampled))
        return [], []

    def serves(self, block):
        return None


def stock_epilogue(injector, history):
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        CommitInjectCtx,
        DsparkVerifyEpilogue,
    )

    pool = NS(set_swa_key_buffer_radix_fused_norm_rope=print, swa_req_ring_size=None)
    ctx = CommitInjectCtx(
        draft_model=NS(), block_pos_offsets=torch.arange(SLOTS), resolve_pool=lambda: pool,
        resolve_req_to_token=lambda: torch.zeros(9, 100, dtype=torch.int32), kv_injector=injector,
        resolve_engram_hasher=lambda: NS(history=history),
    )  # fmt: skip
    sync = NS(sync=lambda site, v: v, enabled=lambda site: False)
    return DsparkVerifyEpilogue(
        max_bs=4,
        verify_num_draft_tokens=SLOTS,
        device="cpu",
        tp_sync=sync,
        commit_ctx=ctx,
        post_fold=True,
    )


def step_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(BS * SLOTS, VOCAB, generator=g)
    ids = torch.randint(0, VOCAB, (BS, SLOTS), generator=g)
    ids[0, 1:3] = logits.view(BS, SLOTS, VOCAB)[0, :2].argmax(-1)
    fb = NS(
        batch_size=BS, input_ids=ids.view(-1), seq_lens=torch.tensor([10, 20]), req_pool_indices=torch.tensor([3, 5]),
        positions=torch.arange(BS * SLOTS), out_cache_loc=torch.arange(BS * SLOTS) + 50,
        forward_mode=NS(is_target_verify=lambda: True),
    )  # fmt: skip
    return logits, fb


def logits_output(logits, on_shard):
    from sglang.srt.layers.logits_processor import (
        LogitsLayout,
        LogitsProcessorOutput,
        VocabSlice,
    )

    layout = (
        LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=VocabSlice(start=0, valid=VOCAB // 4, vocab_size=VOCAB),
        )
        if on_shard
        else None
    )
    return LogitsProcessorOutput(
        next_token_logits=logits[:, : VOCAB // 4] if on_shard else logits, next_token_logits_layout=layout,
        hidden_states=torch.zeros(BS * SLOTS, 8),
    )  # fmt: skip


@pytest.fixture
def rnd(host, monkeypatch):
    """A bound round without a GPU: SGLang's epilogue and ours, side by side."""
    import host_triton
    from sglang.kernels.ops.embeddings import engram_hash

    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live
    from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds

    source = host_triton.module(
        engram_hash.__file__, ("_engram_commit_history_kernel",)
    )
    monkeypatch.setattr(
        engram_hash,
        "_engram_commit_history_kernel",
        source._engram_commit_history_kernel,
    )
    monkeypatch.setattr(fl_live, "_reader", None)
    monkeypatch.setattr(rounds.sm, "verdict", lambda piece: False)
    logits, fb = step_batch()
    injector, history = Injector(), torch.randint(0, 9, (9, 2))
    r = object.__new__(rounds.Round)
    r.stock, r.injector, r.off = stock_epilogue(injector, history), injector, None
    r.stock.verify_lens_buf[:BS], r.stock.inject_gate_buf[:] = SLOTS, 1
    r.head = FakeHead(logits)
    r.epi = rounds.epilogue_of(r.stock, r.head)
    r.epi.begin_static_step(BS, True)
    r.now, r.asked, r.pending, r.said, r.simulated = None, (), deque(), set(), False
    r.width, r.query, r.gamma, r.device = SLOTS, SLOTS - 1, SLOTS - 1, "cpu"
    r.logits, r.fb, r.history = logits, fb, history
    return r


STATE = (
    "num_correct_drafts_buf", "bonus_buf", "cap_trim_lens_buf", "accept_lens_buf", "new_seq_lens_buf", "out_tokens_buf",
    "block_accept_lens_buf",
)  # fmt: skip


def test_each_graph_has_one_accept_and_one_commit(rnd, monkeypatch):
    """Behind whole logits SGLang's epilogue alone, behind shards ours alone; both leave the same."""
    if rnd.stock.block_accept_lens_buf is None:
        rnd.stock.block_accept_lens_buf = torch.zeros(4, dtype=torch.int32)
    before = rnd.history.clone()
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)
    rnd.tail(runner, logits_output(rnd.logits, False), rnd.fb, BS * SLOTS)
    assert rnd.head.runs == 0 and len(rnd.injector.calls) == 1
    stock = [getattr(rnd.stock, n)[:BS].clone() for n in STATE]
    assert stock[0].tolist()[0] == 2
    assert not any(getattr(rnd.epi, n).any() for n in STATE)
    after, relay = rnd.history.clone(), rnd.stock.future_relay
    seen = relay.new_seq_lens[[3, 5]].clone(), relay.output_tokens[[3, 5]].clone()
    assert not torch.equal(before, after)
    rnd.history.copy_(before)
    relay.new_seq_lens[:], relay.output_tokens[:] = 0, 0
    for n in STATE:
        getattr(rnd.stock, n).zero_()
    rnd.tail(runner, logits_output(rnd.logits, True), rnd.fb, BS * SLOTS)
    assert rnd.head.runs == 1 and len(rnd.injector.calls) == 2
    assert not any(getattr(rnd.stock, n).any() for n in STATE), (
        "SGLang's epilogue ran in our graph"
    )
    for n, want in zip(STATE, stock):
        assert torch.equal(getattr(rnd.epi, n)[:BS].long(), want.long()), n
    assert torch.equal(rnd.history, after)
    assert rnd.epi.future_relay is relay
    assert torch.equal(relay.new_seq_lens[[3, 5]], seen[0]) and torch.equal(
        relay.output_tokens[[3, 5]], seen[1]
    )
    a, b = rnd.injector.calls
    assert torch.equal(a["commit_lens"].long(), b["commit_lens"].long())
    for k in ("target_hidden", "cache_loc", "cache_loc_2d", "positions"):
        assert torch.equal(a[k], b[k]), k


def test_sglangs_own_hook_refuses_our_graph(rnd):
    """Even asked, SGLang's epilogue records nothing behind logits on the shards."""
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)
    rnd.stock.capture_hook(runner, logits_output(rnd.logits, True), rnd.fb, BS * SLOTS)
    assert not rnd.injector.calls and not rnd.stock.accept_lens_buf.any()


def test_a_bound_round_leaves_sglangs_hook_off():
    """SGLang's worker appends its epilogue's hook only where no runner class is set."""
    from unittest.mock import patch

    from sglang.srt.speculative.dspark_components import dspark_worker_v2 as home

    def bound(runtime):
        w = object.__new__(home.DSparkWorkerV2)
        w._verify_epilogue = NS(capture_hook="stock")
        w.model_runner = NS(
            model=None, decode_graph_runner_cls=None, capture_tail_hooks=[]
        )
        w.draft_model_runner = NS(decode_graph_runner_cls=None)
        with patch.object(home, "bind_dspark_runtime", return_value=runtime):
            w._bind_runtime()
        return w

    assert (
        bound(
            NS(target_graph_runner=int, draft_graph_runner=int)
        ).model_runner.capture_tail_hooks
        == []
    )
    # a round that refused the server at its start: SGLang's graphs with SGLang's hook
    assert bound(
        NS(target_graph_runner=None, draft_graph_runner=None)
    ).model_runner.capture_tail_hooks == ["stock"]


def served(rnd, bs=BS, **change):
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

    di = DFlashDraftInputV2.create_idle_input(device="cpu")
    di.bonus_tokens = torch.arange(bs)
    facts = change.pop("facts", SamplingFacts(all_greedy=True, any_greedy=True))
    batch = NS(
        forward_mode=NS(is_idle=lambda: False), spec_info=di, seq_lens=torch.tensor([10, 20, 30, 40, 50][:bs]), seq_lens_cpu=None,
        sampling_info=NS(facts=facts, sampling_mask_batch_indices=None, temperatures=torch.ones(bs)),
        return_logprob=False, return_hidden_states=False, has_grammar=False, hisparse_coordinator=None, beam_tail=None,
        reqs=[NS(rid=str(i)) for i in range(bs)], req_pool_indices=torch.arange(bs) + 1, forward_iter=1, spec_verify_tier_num_tokens=0,
    )  # fmt: skip
    vars(batch).update(change)

    class Runner:
        capture_bs, disable_padding = [1, 2, 4], False

    rnd.target_graph_runner = rnd.draft_graph_runner = Runner
    rnd.model_runner = NS(
        decode_cuda_graph_runner=Runner(),
        runner_ids=NS(
            reads_are_translated=False,
            req_to_token=torch.zeros(9, 100, dtype=torch.int32),
        ),
    )
    rnd.draft_model_runner = NS(decode_cuda_graph_runner=Runner())
    rnd.epi.recorded = {1, 2, 4}
    return batch


def facts(**kw):
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    return SamplingFacts(**kw)


def test_which_steps_are_ours(rnd):
    assert rnd.refuses(served(rnd)) is None
    assert rnd.refuses(served(rnd, facts=facts())) is None  # temperature alone
    for bs in (1, 3, 4):  # 3 is filled up to 4
        assert rnd.refuses(served(rnd, bs=bs)) is None


REFUSED = [
    dict(facts=dict(any_greedy=True)), dict(facts=dict(need_top_p=True)), dict(facts=dict(need_top_k=True)),
    dict(facts=dict(need_min_p=True)), dict(facts=dict(seeded=True)), dict(facts=dict(all_greedy=True, penalties=True)),
    dict(facts=dict(grammar=True)), dict(facts=dict(watermark=True)), dict(return_logprob=True), dict(return_hidden_states=True),
    dict(has_grammar=True), dict(hisparse_coordinator=1), dict(beam_tail=1), dict(bs=5), dict(spec_info=None),
    dict(forward_mode=NS(is_idle=lambda: True)),
]  # fmt: skip


# an address in a name would differ between the workers of pytest-xdist
@pytest.mark.parametrize("change", REFUSED, ids=lambda c: str(c).split(" at 0x")[0])
def test_a_step_we_refuse_is_sglangs_whole(rnd, change):
    """Refused before anything ran: SGLang's round starts from an untouched batch."""

    def never(*a, **k):
        raise AssertionError("our round launched something for a refused step")

    change = dict(change)
    if "facts" in change:
        change["facts"] = facts(**change["facts"])
    batch = served(rnd, **change)
    before = dict(vars(batch))
    rnd.proposer = NS(propose=never, draft_block_ids_view=never)
    rnd.executor = NS(run_non_compact=never, begin_simulated_step=never)
    rnd.observers = NS(begin_step=never)
    assert rnd.decode_round(batch, on_publish=never) is None
    assert rnd.now is None and vars(batch) == before and rnd.head.runs == 0


def test_sglangs_worker_takes_our_result_or_runs_its_round():
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    w = object.__new__(DSparkWorkerV2)
    w._hosts_draft, stock = True, []
    w._forward_decode = lambda batch, on_publish: stock.append(1) or "stock"
    batch = NS(forward_mode=NS(is_extend=lambda: False), is_extend_in_batch=False)
    w._runtime = NS(decode_round=lambda b, on_publish: "ours")
    assert w.forward_batch_generation(batch) == "ours" and not stock
    w._runtime = NS(decode_round=lambda b, on_publish: None)
    assert w.forward_batch_generation(batch) == "stock" and stock == [1]


def test_a_whole_step(rnd, monkeypatch):
    """Our round's result, publication and relay are those of SGLang's folded greedy step."""
    from contextlib import nullcontext

    from sglang.srt.speculative.dspark_components import dspark_planner
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        DraftBlockResult,
        DraftProposal,
    )

    batch = served(rnd)
    ids = rnd.fb.input_ids.view(BS, SLOTS)
    window = NS(positions_2d=None)
    monkeypatch.setattr(dspark_planner, "alloc_verify_window", lambda **kw: window)
    block = DraftBlockResult(
        ids[:, 1:], None, torch.ones(BS, dtype=torch.bool), torch.zeros(BS), False
    )
    order, published = [], []
    rnd.proposer = NS(
        draft_block_ids_view=lambda bs, device: torch.zeros(bs, SLOTS - 1, dtype=torch.int64), query_token_num=SLOTS - 1,
        propose=lambda **kw: order.append("draft") or DraftProposal(ids[:, :5], block, folded=True, verify_ids=ids),
    )  # fmt: skip
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)

    def verify(**kw):
        order.append("target")
        assert kw["verify_window"] is window and torch.equal(kw["verify_ids_2d"], ids)
        out = logits_output(rnd.logits, True)
        rnd.tail(
            runner, out, rnd.fb, BS * SLOTS
        )  # what the replayed graph has recorded
        return NS(logits_output=out, can_run_cuda_graph=True)

    rnd.executor = NS(
        begin_simulated_step=lambda: order.append("simulated"), run_non_compact=verify
    )
    rnd.observers = NS(
        begin_step=lambda: None,
        segment=lambda n: nullcontext(),
        observe_verify_step=lambda **kw: order.append("observed"),
    )
    rnd.draft_context, rnd.target_worker = nullcontext, NS(model_runner=NS(model=None))
    rnd.commit_mamba = lambda **kw: None
    monkeypatch.setattr(type(rnd), "evidence", lambda self, batch, bs: None)
    rnd.epi.future_relay = relay = NS(
        new_seq_lens=torch.zeros(9, dtype=torch.int64), output_tokens=torch.zeros(9, dtype=torch.int64), adopted=True,
        published_seq_lens=None, published_bonus=None,
    )  # fmt: skip
    rnd.stock.future_relay = relay
    got = rnd.decode_round(batch, on_publish=published.append)
    assert order == [
        "draft",
        "simulated",
        "target",
        "observed",
    ] and rnd.head.staged == [(BS, False)]
    # SGLang's FutureMap leaves its own scatters out for these very tensors
    assert published == [got.new_seq_lens] and relay.published_seq_lens is published[0]
    assert relay.published_bonus is got.next_draft_input.bonus_tokens
    runner_out = [getattr(rnd.epi, n)[:BS] for n in STATE]
    assert torch.equal(got.next_token_ids, runner_out[5].reshape(-1)) and torch.equal(
        got.accept_lens, runner_out[3]
    )
    assert torch.equal(got.block_accept_lens, runner_out[6]) and torch.equal(
        got.new_seq_lens, runner_out[4]
    )
    assert (
        got.can_run_cuda_graph
        and got.speculative_num_draft_tokens == SLOTS
        and got.cap_lens is None
    )
    assert (
        got.logits_output.next_token_logits is None
        and got.logits_output.hidden_states is None
    )
    assert rnd.now is None
    want = [
        t.clone() for t in (got.next_token_ids, got.accept_lens, got.block_accept_lens)
    ]
    from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds

    # one copy to the host takes the three of them
    monkeypatch.setattr(rounds, "HOST", None, raising=False)
    lead = got.next_token_ids.untyped_storage().data_ptr()
    assert {
        t.untyped_storage().data_ptr() for t in (got.accept_lens, got.block_accept_lens)
    } == {lead}
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            want, (got.next_token_ids, got.accept_lens, got.block_accept_lens)
        )
    )


def test_the_variant_follows_the_round(rnd):
    from sglang.srt.layers.logits_processor import (
        VERIFY_FULL_LOGITS,
        VERIFY_VOCAB_SHARDS,
    )

    from sgl_amd_mono.deepseek_v41.persistent.native.round import target_runner

    cls = target_runner(rnd)
    r = object.__new__(cls)
    r._verify_logits_processor = object()
    assert r._resolve_logits_variant(None, padded=True) == VERIFY_FULL_LOGITS
    rnd.now = object()
    assert r._resolve_logits_variant(None) == VERIFY_VOCAB_SHARDS
    r._verify_logits_processor = None
    assert r._resolve_logits_variant(None) is None


def test_both_formats_only_while_graphs_are_recorded(rnd):
    from sglang.srt.layers.logits_processor import LogitsProcessor

    p = rnd.processor = object.__new__(LogitsProcessor)
    torch.nn.Module.__init__(p)
    p.sharded_verify = False
    for _ in range(2):
        with rnd.both_formats():
            assert p.sharded_verify and "_get_shard_logits" in p.__dict__
            with rnd.both_formats():  # the runner's __init__ captures
                assert p.sharded_verify
            assert p.sharded_verify
        assert p.sharded_verify is False and "_get_shard_logits" not in p.__dict__


def test_the_flags_are_judged_in_order(monkeypatch):
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live

    seen = []
    monkeypatch.setattr(
        fl_live,
        "_reader",
        NS(judge=lambda box, bs, step, width: seen.append((step, bs, width)) or {}),
    )
    event = lambda ready: NS(query=lambda: ready, synchronize=lambda: None)
    sent = lambda step, ready: fl_live.Sent(None, event(ready), (NS(rid="a"),), step, 1)
    q = deque([sent(1, True), sent(2, False), sent(3, True)])
    fl_live.judged(q)
    assert [s for s, *_ in seen] == [1] and len(
        q
    ) == 2  # the second has not arrived: the third waits behind it
    q.append(sent(4, False))
    fl_live.judged(q)
    assert [s for s, *_ in seen] == [1, 2, 3] and len(q) == 1
    fl_live.judged(q, wait=True)
    assert [s for s, *_ in seen] == [1, 2, 3, 4] and not q


@pytest.fixture
def merged(rnd, monkeypatch):
    """The two merged launches of a step, run from their source; every width has agreed."""
    import host_triton

    from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds
    from sgl_amd_mono.deepseek_v41.persistent.native import sm, sm_meta

    host = host_triton.module(sm_meta.__file__)
    for name in ("_step_inputs", "_verify_inputs"):
        monkeypatch.setattr(sm_meta, name, getattr(host, name))
    monkeypatch.setattr(sm, "verdict", lambda piece: True)
    monkeypatch.setattr(sm, "note", lambda **kw: None)
    rnd.rows = torch.arange(4)
    g = torch.Generator().manual_seed(3)
    rnd.model_runner = NS(
        runner_ids=NS(
            reads_are_translated=False,
            req_to_token=torch.randint(1, 9999, (9, 100), generator=g).int(),
        )
    )

    def places(runner, bs, width):
        n = bs * width
        slots = dict(zip(sm.IDS, (torch.full((k,), -5) for k in (n, n, n, bs, bs))))
        raw = NS(
            req_pool_indices=torch.full((bs,), -5),
            seq_lens=torch.full((bs,), -5),
            out_cache_loc=torch.full((n,), -5).int(),
        )
        return NS(slots=slots, raw=raw, own=True, runner=runner)

    monkeypatch.setattr(sm, "places", places)
    return rounds


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_the_launch_before_the_draft(rnd, merged, monkeypatch, bs):
    """The window, the draft graph's inputs and its raw metadata, against SGLang's own window."""
    from sglang.srt.mem_cache.kv.alloc import iteration_ids

    lens, bonus, req = (
        torch.tensor([10, 25, 40, 3])[:bs],
        torch.tensor([7, 8, 9, 11])[:bs],
        torch.tensor([3, 5, 1, 8])[:bs],
    )
    rnd.draft_model_runner = NS(decode_cuda_graph_runner="draft graphs")
    monkeypatch.setattr(
        iteration_ids.IterationIds,
        "__init__",
        lambda self, **kw: self.__dict__.update(kw),
    )
    n = merged.Step(rnd, NS(req_pool_indices=req, seq_lens_cpu=None), bs, lens, bonus)
    block = torch.full((bs, SLOTS - 1), 63)
    window = n.window(block)
    offs = torch.arange(SLOTS)
    pos = lens[:, None] + offs
    loc = rnd.model_runner.runner_ids.req_to_token[req[:, None], pos].long()
    assert torch.equal(window.positions_2d, pos) and torch.equal(
        window.verify_cache_loc_2d, loc
    )
    assert torch.equal(block[:, 0], bonus) and (block[:, 1:] == 63).all()
    s, raw = n.drafted.slots, n.drafted.raw
    want = dict(
        input_ids=block,
        positions=pos[:, :5],
        out_cache_loc=loc[:, :5],
        req_pool_indices=req,
        seq_lens=lens,
    )
    for k, w in want.items():
        assert torch.equal(s[k], w.reshape(-1)), k
    assert (
        torch.equal(raw.out_cache_loc.long(), s["out_cache_loc"])
        and torch.equal(raw.seq_lens, lens)
        and torch.equal(raw.req_pool_indices, req)
    )
    plan = window.iteration_ids
    assert plan._cols(plan.write_virtual, slice(0, 5)) is s["out_cache_loc"]
    assert torch.equal(plan._cols(plan.write_virtual, None), loc.reshape(-1))


@pytest.mark.parametrize(
    "sampled,simulated", [(False, False), (True, False), (True, True)]
)
def test_the_launch_before_the_target(rnd, merged, sampled, simulated):
    bs, n = 2, 2 * SLOTS
    fb = NS(
        input_ids=torch.arange(n) + 100, positions=torch.arange(n) + 200, out_cache_loc=torch.arange(n) + 300,
        req_pool_indices=torch.tensor([3, 5]), seq_lens=torch.tensor([10, 20]),
    )  # fmt: skip
    temps, offset, sim = (
        torch.zeros(bs),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(bs),
    )
    given = [
        torch.tensor([0.5, 0.7]),
        torch.tensor([2**35 + 1]),
        torch.tensor([0.9, 1.1]),
    ]
    count = (2 + simulated) if sampled else 0
    rnd.head.stage = lambda *a: ([temps, offset, sim][:count], given[:count])
    rnd.epi.head = rnd.head
    step = merged.Step(rnd, NS(), bs, None, None)
    step.stage(sampled, None, given[2] if simulated else None)
    seen = {}
    places = merged.sm.places
    merged.sm.places = lambda *a: seen.setdefault("p", places(*a))
    try:
        assert step.verify("target graphs", fb, bs, bs)
    finally:
        merged.sm.places = places
    p = seen["p"]
    for k, t in p.slots.items():
        assert torch.equal(t, getattr(fb, k)), k
    assert (
        torch.equal(p.raw.out_cache_loc.long(), fb.out_cache_loc)
        and step.verified is p.raw
    )
    assert torch.equal(p.raw.seq_lens, fb.seq_lens) and torch.equal(
        p.raw.req_pool_indices, fb.req_pool_indices
    )
    if sampled:
        assert torch.equal(temps, given[0]) and torch.equal(offset, given[1])
    assert torch.equal(sim, given[2]) == simulated
    assert step.staged == ([], [])


def test_a_filled_up_step_is_loaded_by_sglang(rnd, merged):
    """3 requests in the graph of 4: SGLang's own copies and padding; the head's values are copied by us."""
    temps, given = torch.zeros(3), torch.tensor([0.5, 0.6, 0.7])
    rnd.head.stage = lambda *a: ([temps], [given])
    rnd.epi.head = rnd.head
    step = merged.Step(rnd, NS(), 3, None, None)
    step.stage(True, None, None)
    assert step.verify("target graphs", NS(), 3, 4) is False and step.verified is None
    assert torch.equal(temps, given)
    step.verify_check("target graphs", NS(), 3, 4)
    assert (
        step.window(torch.zeros(3, 5, dtype=torch.int64)) is None
        and step.drafted is None
    )


def test_the_flags_go_ahead_of_the_wait_for_every_rank(rnd, monkeypatch):
    """SGLang's graph: the flags' own launch, then its epilogue, whose draft context waits for every rank. As the graph's
    last launch nothing waited for a slower rank's flags ("out of step")."""
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live
    from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds

    order = []
    monkeypatch.setattr(fl_live, "_reader", NS(alone=lambda: order.append("flags")))
    monkeypatch.setattr(fl_live, "waits", 0, raising=False)
    monkeypatch.setattr(rounds.sm, "capturing", lambda: True)
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)
    rnd.ordered = set()

    def context(waits):
        def inject(**kw):
            order.append("context")
            fl_live.waits += waits

        return inject

    rnd.injector.inject_target_hidden = context(1)
    rnd.tail(runner, logits_output(rnd.logits, False), rnd.fb, BS * SLOTS)
    assert order == ["flags", "context"]
    assert rnd.ordered == {BS}
    # SGLang's own draft context waits for nobody: such a graph's box needs the wait on the host
    rnd.ordered.clear()
    rnd.injector.inject_target_hidden = context(0)
    rnd.tail(runner, logits_output(rnd.logits, False), rnd.fb, BS * SLOTS)
    assert rnd.ordered == set()


def test_our_graph_is_served_only_with_the_wait(rnd, monkeypatch):
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live
    from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds

    monkeypatch.setattr(fl_live, "_reader", NS(alone=lambda: None))
    monkeypatch.setattr(fl_live, "waits", 0, raising=False)
    monkeypatch.setattr(rounds.sm, "capturing", lambda: True)
    runner = NS(model_runner=NS(is_draft_worker=False), ragged_verify_mode=False)
    rnd.tail(runner, logits_output(rnd.logits, True), rnd.fb, BS * SLOTS)
    assert rnd.epi.recorded == set()

    def inject(**kw):
        fl_live.waits += 1

    rnd.injector.inject_target_hidden = inject
    rnd.tail(runner, logits_output(rnd.logits, True), rnd.fb, BS * SLOTS)
    assert rnd.epi.recorded == {BS}


@pytest.mark.parametrize("width, waited", [(BS, 0), (2 * BS, 1), (None, 1)])
def test_a_box_is_copied_behind_every_ranks_flags(rnd, monkeypatch, width, waited):
    """By the graph, or, where it holds no such wait or there is no graph, by a wait on the host."""
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live

    seen = []
    monkeypatch.setattr(
        fl_live,
        "_reader",
        NS(box=torch.arange(4, dtype=torch.int32), apart=0, count=lambda: 7),
    )
    monkeypatch.setattr(fl_live, "settle", lambda: seen.append(1), raising=False)
    monkeypatch.setattr(torch.cuda, "Event", lambda: NS(record=lambda: None))
    rnd.asked, rnd.ordered = ("a request",), {BS}
    rnd.box_alone(width)
    assert len(seen) == waited
    assert [(s.step, s.width, s.box.tolist()) for s in rnd.pending] == [
        (7, width, [0, 1, 2, 3])
    ]


@pytest.mark.parametrize("width, boxes", [(8, 1), (16, 0)])
def test_a_graph_without_our_launches_sends_no_box(rnd, monkeypatch, width, boxes):
    """Above 8 requests no launch of ours writes a flag: no wait on the host, no copy, no count."""
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live

    sent, reader = [], NS(replayed=0)
    monkeypatch.setattr(fl_live, "_reader", reader)
    monkeypatch.setattr(rnd, "box_alone", sent.append, raising=False)
    rnd.replayed(width)
    assert (len(sent), reader.replayed) == (boxes, boxes)


def test_settle_is_a_meeting_of_all_ranks(monkeypatch):
    from sgl_amd_mono.deepseek_v41 import glue
    from sgl_amd_mono.deepseek_v41.persistent.native import fl_live

    met = []
    monkeypatch.setattr(fl_live, "_reader", NS(device=torch.device("cpu")))
    monkeypatch.setattr(glue, "_on_every_rank", lambda ok: met.append(ok) or ok)
    fl_live.settle()
    assert met == [True]
