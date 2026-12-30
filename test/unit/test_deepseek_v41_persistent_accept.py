# SPDX-License-Identifier: Apache-2.0
"""The accept of our recorded DSpark step against the installed SGLang's functions, on the CPU.

Ours: the text of ``gfx950/head/head.hip`` compiled for this machine (``host_hip.py``), four
ranks with a vocabulary shard each. SGLang's: ``AcceptGreedy``, ``accept_sampling_sharded``,
``simulated_bonus`` and ``build_block_accept``; their Triton kernels run from their own source
(``host_triton.py``). Compared bit for bit: tokens, accepted lengths, new lengths, what the draft's
context KV and the Engram history commit, and what the next round reads from the relay.

A wrong accept would show as lower acceptance on a server, not as a crash."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import host_hip
import host_triton
import pytest
import torch

import sgl_amd_mono

ROOT = Path(find_spec("sglang").origin).resolve().parent
OURS = Path(sgl_amd_mono.__file__).resolve().parent / "deepseek_v41" / "persistent"
TP, WIDTH, VOCAB, SLOTS = 4, 5000, 20000, 6
GAMMA = SLOTS - 1
EOS = 7

pytestmark = pytest.mark.skipif(not Path(host_hip.CLANG).exists(), reason="no clang++")


@pytest.fixture(scope="module")
def head():
    return host_hip.Head(OURS / "gfx950/head/head.hip", TP)


@pytest.fixture(scope="module")
def upstream():
    ops = ROOT / "kernels/ops"
    finish = host_triton.module(
        ops / "speculative/dspark/markov_sample.py",
        ("_NO_INDEX", "_markov_sample_finish_kernel"),
    )
    sharded = host_triton.module(
        ops / "communication/dspark_sharded_accept.py",
        _markov_sample_finish_kernel=finish._markov_sample_finish_kernel,
    )
    bonus = host_triton.module(ops / "speculative/dspark/simulated_bonus.py")
    engram = host_triton.module(
        ops / "embeddings/engram_hash.py",
        ("_engram_commit_history_kernel", "engram_commit_history"),
    )
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        build_block_accept,
    )

    return SimpleNamespace(
        sampled=sharded.accept_sampling_sharded, bonus=bonus.simulated_bonus_sample_graph,
        greedy=AcceptGreedy.execute, build=build_block_accept, commit=engram.engram_commit_history,
    )  # fmt: skip


def every_rank(fn):
    """``fn(rank, gather)`` on all ranks, for a function that gathers a few times: each rank is
    run again with the gathers known so far, until none is missing."""

    class More(Exception):
        pass

    known = []
    while True:
        out, waiting = [], []
        for rank in range(TP):
            calls = iter(known)

            def gather(t):
                got = next(calls, None)
                if got is None:
                    waiting.append(t.clone())
                    raise More
                return got.clone()

            try:
                out.append(fn(rank, gather))
            except More:
                pass
        if not waiting:
            return out
        assert len(waiting) == TP and not out, "the ranks gather differently"
        known.append(torch.cat(waiting))


def case(seed, bs, *, hit, spread=4.0, dtype=torch.float32, eos=False):
    """One step's inputs, alike on every rank; the logits whole."""
    g = torch.Generator().manual_seed(seed)
    target = (torch.randn(bs * SLOTS, VOCAB, generator=g) * spread).to(dtype)
    near = target.float().view(bs, SLOTS, VOCAB)[:, :GAMMA]
    draft = near + torch.randn(near.shape, generator=g)
    cand = torch.randint(0, VOCAB, (bs, SLOTS), generator=g)
    keep = torch.rand(bs, GAMMA, generator=g) < hit
    cand[:, 1:] = torch.where(keep, near.argmax(-1), cand[:, 1:])
    if eos:
        # an end-of-text token in the middle, drafted and right: the accept does not look at it
        for row in (0, bs - 1):
            cand[row, 3] = EOS
            target.view(bs, SLOTS, VOCAB)[row, 2, EOS] = 60.0
            draft[row, 2, EOS] = 60.0
    return SimpleNamespace(
        bs=bs, target=target, draft=draft, cand=cand,
        temps=torch.rand(bs, generator=g) + 0.4, key=int(torch.randint(0, 2**62, (1,), generator=g)),
        offset=torch.randint(0, 2**33, (1,), generator=g), seq=torch.randint(1, 900000, (bs,), generator=g),
        slots=torch.randperm(30, generator=g)[:bs] + 1, seed=torch.randint(0, 2**31, (1,), generator=g).int(),
        history=torch.randint(1, VOCAB, (40, 3), generator=g),
    )  # fmt: skip


def shard(t, rank):
    return t[..., rank * WIDTH : (rank + 1) * WIDTH].contiguous()


def theirs(up, c, sampled, sim=None):
    """SGLang's outcome of the step, and the state it leaves for the next round."""
    draft_tokens = c.cand[:, 1:].contiguous()
    if sampled:
        got = every_rank(
            lambda rank, gather: up.sampled(
                candidates=c.cand, target_logits=shard(c.target, rank), draft_logits=shard(c.draft, rank),
                temperatures=c.temps, vocab_start=rank * WIDTH, width=WIDTH, gather_stacked=gather,
                key=c.key, offset=c.offset, target_sharded=True,
            )
        )  # fmt: skip
        assert all(torch.equal(a, b) for r in got[1:] for a, b in zip(got[0], r))
        # and on the whole vocabulary, as SGLang's own round calls it
        whole = every_rank(
            lambda rank, gather: up.sampled(
                candidates=c.cand, target_logits=c.target, draft_logits=shard(c.draft, rank),
                temperatures=c.temps, vocab_start=rank * WIDTH, width=WIDTH, gather_stacked=gather,
                key=c.key, offset=c.offset,
            )
        )  # fmt: skip
        assert all(torch.equal(a, b) for a, b in zip(got[0], whole[0]))
        correct, bonus, trim = got[0]
    else:
        correct, bonus, trim = up.greedy(
            candidates=c.cand, target_logits=c.target, verify_num_draft_tokens=SLOTS
        )
    length = None
    if sim is not None:
        # sample_simulated_bonus, for draft logits on the shards: a plain draw at the row
        length = torch.tensor([sim])
        bonus = up.bonus(
            target_logits=c.target, correct_len=length.expand(c.bs).contiguous(),
            temperatures=c.temps if sampled else torch.zeros(c.bs), seed=c.seed, bs=c.bs, rows_per_request=SLOTS,
        )  # fmt: skip
    a = up.build(
        correct_len=correct, bonus=bonus, cap_trim_lens=trim, prefix_lens=c.seq, draft_tokens=draft_tokens,
        gamma=GAMMA, verify_num_draft_tokens=SLOTS, tp_sync=SimpleNamespace(sync=lambda site, v: v), sync_site=None,
        simulated_num_correct_drafts=length,
    )  # fmt: skip
    history = c.history.clone()
    up.commit(history, c.cand, c.slots, a.accept_lens.contiguous())
    lens, tokens = torch.full((40,), -7), torch.full((40,), -7)
    lens[c.slots], tokens[c.slots] = a.new_seq_lens, a.bonus_tokens
    return dict(
        correct=a.num_correct_drafts, bonus=a.bonus_tokens, cap_trim=a.cap_trim_lens, commit=a.accept_lens,
        new_seq=a.new_seq_lens, tokens=a.tokens, gated=a.accept_lens, block=a.accept_lens + a.cap_trim_lens,
        history=history, relay_lens=lens, relay_tokens=tokens,
    )  # fmt: skip


def padded(t, n, fill=0):
    return torch.cat(
        (t, torch.full((n - t.shape[0], *t.shape[1:]), fill, dtype=t.dtype))
    )


def ours(head, c, sampled, width, sim=None, gate=1):
    """Our outcome in a graph of ``width`` requests, on every rank; the filled-up rows are SGLang's:
    slot 0, length 1, token ids 0, no verify length."""
    bs, n = c.bs, width
    cand, seq, slots = padded(c.cand, n), padded(c.seq, n, 1), padded(c.slots, n)
    target = padded(c.target.view(bs, SLOTS, VOCAB), n, 0.25).view(n * SLOTS, VOCAB)
    draft = padded(c.draft, n, 0.5)
    temps = padded(c.temps, n, 0.9) if sampled else torch.zeros(n)
    live = padded(torch.full((bs,), SLOTS), n)
    outs, ranks = [], []
    for rank in range(TP):
        o = {k: torch.full((n,), -9) for k in ("correct", "bonus", "new_seq")}
        o |= {
            k: torch.full((n,), -9, dtype=torch.int32)
            for k in ("cap_trim", "commit", "gated", "block")
        }
        o["tokens"] = torch.full((n, SLOTS), -9)
        t = shard(target, rank)
        ranks.append(dict(
            o, target=t, target_stride=t.stride(0), target_bf16=t.dtype == torch.bfloat16, col0=0,
            start=rank * WIDTH, width=WIDTH, vocab=VOCAB, draft=shard(draft, rank), draft_padded=WIDTH, gamma=GAMMA,
            cand=cand, slots=SLOTS, temps=temps, sim_temps=temps, sim_len=None if sim is None else torch.tensor([sim]),
            sim_seed=c.seed, key=torch.tensor([c.key]), offset=c.offset, seq_lens=seq, verify_lens=live,
            gate=torch.tensor([gate], dtype=torch.int32), calls=head.calls[rank],
        ))  # fmt: skip
        outs.append(o)
    head.run(ranks, n)
    apart = {
        k: [o[k].tolist() for o in outs]
        for k in outs[0]
        if any(not torch.equal(o[k], outs[0][k]) for o in outs)
    }
    assert not apart, ("the ranks disagree", apart)
    o = outs[0]
    # the launch behind it, as recorded: the Engram history and the relay
    sm = host_triton.module(OURS / "native/sm_meta.py")
    history, lens, tokens = (
        c.history.clone(),
        torch.full((40,), -7),
        torch.full((40,), -7),
    )
    sm._commit_relay[(n,)](
        history, cand, slots, o["commit"], live, torch.tensor([gate], dtype=torch.int32), o["new_seq"], o["bonus"],
        lens, tokens, H_STRIDE=3, WIDTH=3, T_STRIDE=SLOTS, BLOCK=4, num_warps=1,
    )  # fmt: skip
    return dict(o, history=history, relay_lens=lens, relay_tokens=tokens)


def same(want, got, bs):
    for k, w in want.items():
        g = got[k]
        if k in ("history", "relay_lens", "relay_tokens"):
            # row 0 is every pool's dummy row: the filled-up requests write there
            w, g = w[1:], g[1:]
        else:
            g = g[:bs]
        assert torch.equal(w.long(), g.long()), (k, w.tolist(), g.tolist())


SIZES = [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (6, 8), (7, 8), (8, 8)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bs,width", SIZES)
@pytest.mark.parametrize("sampled", [False, True])
def test_a_step(head, upstream, sampled, bs, width, dtype):
    took = set()
    for n, hit in enumerate((0.5, 0.8, 0.95)):
        c = case(1000 * bs + n, bs, hit=hit, dtype=dtype)
        want = theirs(upstream, c, sampled)
        got = ours(head, c, sampled, width)
        same(want, got, bs)
        assert not got["gated"][bs:].any()  # a filled-up row commits no KV
        took |= set(want["correct"].tolist())
    assert len(took) > 1, "every step took the same number of drafts"


@pytest.mark.parametrize("sampled", [False, True])
def test_all_and_none_accepted(head, upstream, sampled):
    c = case(5, 4, hit=1.1, spread=12.0)
    c.draft = c.target.view(4, SLOTS, VOCAB)[
        :, :GAMMA
    ].clone()  # p = q: every draft is taken
    want = theirs(upstream, c, sampled)
    assert want["correct"].tolist() == [GAMMA] * 4
    same(want, ours(head, c, sampled, 4), 4)
    c = case(6, 4, hit=0.0, spread=12.0)
    # the first draft is the draft model's sure choice and the target's least likely token
    c.cand[:, 1] = worst = c.target.view(4, SLOTS, VOCAB)[:, 0].argmin(-1)
    c.draft[torch.arange(4), 0, worst] = 80.0
    want = theirs(upstream, c, sampled)
    assert want["correct"].tolist() == [0] * 4
    same(want, ours(head, c, sampled, 4), 4)


@pytest.mark.parametrize("sampled", [False, True])
def test_end_of_text_inside(head, upstream, sampled):
    for seed in range(4):
        c = case(40 + seed, 3, hit=1.1, spread=12.0, eos=True)
        want = theirs(upstream, c, sampled)
        assert (want["tokens"] == EOS).any()
        same(want, ours(head, c, sampled, 4), 3)


def test_the_noise_matters(head, upstream):
    """Two block counters draw differently, and ours follows SGLang's in both."""
    c = case(77, 8, hit=0.7, spread=1.0)
    a = theirs(upstream, c, True)
    same(a, ours(head, c, True, 8), 8)
    c.offset = c.offset + 1
    b = theirs(upstream, c, True)
    same(b, ours(head, c, True, 8), 8)
    assert not torch.equal(a["tokens"], b["tokens"])


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("sim", [0, 3, 5])
def test_a_simulated_length(head, upstream, sampled, sim):
    c = case(60 + sim, 4, hit=0.8)
    want = theirs(upstream, c, sampled, sim=sim)
    same(want, ours(head, c, sampled, 4, sim=sim), 4)


def test_ties_go_to_the_lower_token(head, upstream):
    """Equal largest logits on two ranks' shards."""
    c = case(9, 2, hit=0.0)
    c.target[:] = -1.0
    c.target[:, [123, WIDTH + 5, 3 * WIDTH + 1]] = 2.0
    c.cand[:, 1:3] = 123
    want = theirs(upstream, c, False)
    assert want["correct"].tolist() == [2, 2] and want["bonus"].tolist() == [123, 123]
    same(want, ours(head, c, False, 2), 2)


NAN = float("nan")


def spoil(c, row, first=0):
    """The target's logits of request ``row`` NaN from its slot ``first`` on, as a bad KV record leaves them."""
    c.target.view(c.bs, SLOTS, VOCAB)[row, first:] = NAN


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bs,width", SIZES)
@pytest.mark.parametrize("sampled", [False, True])
def test_a_request_of_nan(head, upstream, sampled, bs, width, dtype):
    """One spoiled request among good ones commits token 0, as SGLang's, and changes no other."""
    row = bs // 2
    for first in (0, 2):
        c = case(300 + bs, bs, hit=1.1, spread=12.0, dtype=dtype)
        good = ours(head, c, sampled, width)
        spoil(c, row, first)
        want, got = theirs(upstream, c, sampled), ours(head, c, sampled, width)
        same(want, got, bs)
        assert 0 <= got["bonus"][:bs].min() and got["bonus"][:bs].max() < VOCAB
        assert first or (got["correct"][row], got["bonus"][row]) == (0, 0)
        others = [r for r in range(bs) if r != row]
        for k in ("correct", "bonus", "tokens", "new_seq"):
            assert torch.equal(good[k][others], got[k][others]), k


def test_nan_drafts_are_taken_as_token_0(head, upstream):
    """Greedy: the draft of a spoiled request proposes token 0, and the target's rows agree."""
    c = case(21, 4, hit=0.8)
    spoil(c, 1)
    c.draft[1], c.cand[1, 1:] = NAN, 0
    want = theirs(upstream, c, False)
    assert (want["correct"][1], want["bonus"][1]) == (GAMMA, 0)
    same(want, ours(head, c, False, 4), 4)


@pytest.mark.parametrize("spread", [1.0, 4.0])
def test_a_nan_draft_beside_a_good_target(head, upstream, spread):
    """The draft's own cache spoiled: its token is refused and the bonus drawn from the target's row."""
    for seed in range(6):
        c = case(500 + seed, 4, hit=0.8, spread=spread)
        c.draft[2], c.cand[2, 1:] = NAN, 0
        want = theirs(upstream, c, True)
        assert want["correct"][2] == 0 and want["bonus"][2] > 0
        same(want, ours(head, c, True, 4), 4)


@pytest.mark.parametrize("sampled", [False, True])
def test_nan_at_a_simulated_length(head, upstream, sampled):
    """Benchmark mode. SGLang's simulated draw says ``vocab`` for a row of NaN, one past the table: ours 0."""
    c = case(33, 4, hit=0.8)
    spoil(c, 2)
    want, got = theirs(upstream, c, sampled, sim=3), ours(head, c, sampled, 4, sim=3)
    assert want["bonus"][2] == VOCAB and got["bonus"][2] == 0
    others = [0, 1, 3]
    assert torch.equal(want["bonus"][others], got["bonus"][others])


def test_a_closed_gate_commits_nothing(head):
    c = case(10, 4, hit=0.8)
    got = ours(head, c, True, 4, gate=0)
    assert not got["gated"].any() and torch.equal(got["history"], c.history)


def test_a_wrong_rule_is_seen(head, upstream):
    """The comparison itself: another temperature, a shifted counter and swapped drafts fail it."""
    c = case(11, 8, hit=0.7, spread=1.5)
    want = theirs(upstream, c, True)
    for change in ("temps", "offset", "cand"):
        bad = SimpleNamespace(**vars(c))
        if change == "temps":
            bad.temps = c.temps * 1.3
        elif change == "offset":
            bad.offset = c.offset + 1
        else:
            bad.cand = c.cand.clone()
            bad.cand[:, 1:] = c.cand[:, 1:].flip(1)
        with pytest.raises(AssertionError):
            same(want, ours(head, bad, True, 8), 8)
