# SPDX-License-Identifier: Apache-2.0
"""``native/kv_end.py`` on the CPU: which request a raised KV flag ends, at which step, what of it still goes out, and which
cached prompts are passed by afterwards. SGLang's own result loop, finish state, radix cache and keys; only the GPU is made up."""

import random
from array import array
from collections import deque
from types import SimpleNamespace as NS

import pytest
import torch

from sgl_amd_mono.deepseek_v41.persistent.native import fl_live, kv_end
from sgl_amd_mono.deepseek_v41.persistent.native import round as rounds

PAGE = 4


class Request:
    """What SGLang's Req does about its end, by its own functions."""

    from sglang.srt.managers.req import Req

    request_finish, update_finish_state, finished = (
        Req.request_finish,
        Req.update_finish_state,
        Req.finished,
    )
    del Req

    def __init__(self, rid, tokens=(1, 2, 3, 4, 5), holds=False):
        self.rid, self.origin_input_ids, self.output_ids = (
            rid,
            array("q", tokens),
            array("q"),
        )
        self.to_finish = self.finished_reason = self.finished_len = self.lock = (
            self.grammar
        ) = self.beam_group = None
        self.extra_key = self.cache_salt = None
        self.skip_radix_cache_insert, self.kv = False, NS(holds_kv=holds)


class Event:
    """A copy's event. Whether it has arrived differs from rank to rank: nobody may ask."""

    def query(self):
        raise AssertionError("a decision by whether a copy has arrived")

    def synchronize(self):
        pass


@pytest.fixture
def server(monkeypatch):
    """SGLang's result loop over made-up steps: ``step(number, requests, {row: names})`` launches one, ``take()`` takes the oldest
    result up and returns the tokens each request got."""
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )

    monkeypatch.setattr(kv_end, "retired", kv_end.Retired())
    monkeypatch.setattr(kv_end, "_ended", 0)
    monkeypatch.setattr(fl_live, "_reader", NS(judge=lambda box, bs, step, width: box))
    monkeypatch.setattr(fl_live, "note", lambda **kw: None)
    active = NS(pending=deque())
    monkeypatch.setattr(rounds, "_active", active)
    p = object.__new__(SchedulerBatchResultProcessor)
    gone, under_way = set(), deque()
    for name, x in dict(
        still_in_batch=lambda r: r.rid not in gone,
        uocr_runtime=None,
        tree_cache=NS(page_size=PAGE),
    ).items():
        object.__setattr__(p, name, x)  # a frozen class

    def loop(self, batch, result):
        """The part of process_batch_result_decode that hands tokens on."""
        got = {}
        for req, tokens in zip(batch.reqs, self.resolve_output_ids(result, batch)):
            if self.still_in_batch(req):
                req.output_ids.extend(tokens)
                req.update_finish_state(len(tokens)) if req.to_finish else None
                got[req.rid] = list(tokens)
                if req.finished():
                    gone.add(req.rid)
        return got

    def step(number, reqs, raised=None):
        batch = NS(
            reqs=reqs,
            forward_iter=number,
            forward_mode=NS(is_decode=lambda: True),
            spec_algorithm=NS(is_none=lambda: False),
        )
        n = len(reqs)
        result = NS(
            output_ids=None,
            copy_done=None,
            next_token_ids=torch.arange(6 * n) + 100 * number,
            speculative_output_stride=6,
            accept_lens=torch.arange(n) % 6 + 1,
        )
        active.pending.append(
            fl_live.Sent(raised or {}, Event(), tuple(reqs), number, n, number)
        )
        under_way.append((batch, result))

    def take():
        return kv_end._decode(loop, p, *under_way.popleft())

    return NS(step=step, take=take, gone=gone, pending=active.pending, processor=p)


NAMES = ["target key (rank 2)"]


def test_log_leaves_sglang_as_it_is(monkeypatch):
    assert fl_live.MODE == "end"
    monkeypatch.setattr(fl_live, "MODE", "log")
    from sgl_amd_mono.deepseek_v41 import glue

    monkeypatch.setattr(
        glue, "route", lambda *a: pytest.fail("mode log changes SGLang")
    )
    kv_end.install()


def test_one_request_ends_and_its_step_is_dropped(server, caplog):
    a, b, c = (Request(x) for x in "abc")
    server.step(1, [a, b, c])
    server.step(2, [a, b, c], {1: NAMES})
    assert server.take() == {"a": [100], "b": [106, 107], "c": [112, 113, 114]}
    assert not b.finished() and len(server.pending) == 1, (
        "the flags of a later step were looked at"
    )
    server.step(3, [a, b, c], {1: NAMES})  # launched before step 2 was read
    assert server.take() == {"a": [200], "b": [], "c": [212, 213, 214]}
    assert list(b.output_ids) == [106, 107], "a token of the bad step went out"
    reason = b.finished_reason.to_json()
    assert (reason["type"], int(reason["status_code"]), reason["err_type"]) == (
        "abort",
        500,
        "InternalServerError",
    )
    assert (
        "send it again" in reason["message"] and "failed its check" in reason["message"]
    )
    assert b.skip_radix_cache_insert and server.gone == {"b"}
    assert server.take() == {"a": [300], "c": [312, 313, 314]}
    for r in (a, c):
        assert (
            not r.finished() and not r.skip_radix_cache_insert and r.to_finish is None
        )
    said = [r.getMessage() for r in caplog.records]
    assert (
        sum(x.startswith("KV failure flags raised for request b:") for x in said) == 1
        and kv_end._ended == 1
    )


def test_every_rank_ends_it_at_the_same_result(server):
    """The queue of a rank that is ahead holds one more step: it is not looked at (and ``Event.query`` never is)."""
    for ahead in (0, 1, 2):
        r = Request(f"r{ahead}")
        server.step(1, [r])
        server.step(2, [r], {0: NAMES})
        for k in range(ahead):
            server.step(3 + k, [r], {0: NAMES})
        assert server.take()[r.rid] and not r.finished()
        assert server.take() == {r.rid: []} and r.finished()
        for _ in range(ahead):
            assert server.take() == {}
        assert not server.pending
    assert kv_end._ended == 3


def test_several_in_one_step(server):
    rs = [Request(str(i), range(10 * i, 10 * i + 9)) for i in range(8)]
    server.step(1, rs, {2: NAMES, 5: NAMES})
    got = server.take()
    assert [k for k, v in got.items() if not v] == ["2", "5"] and server.gone == {
        "2",
        "5",
    }


def test_the_users_own_abort_stays(server):
    from sglang.srt.managers.req_types import FINISH_ABORT

    r = Request("a")
    r.request_finish(mine := FINISH_ABORT())
    server.step(1, [r], {0: NAMES})
    assert (
        server.take() == {"a": []}
        and r.finished_reason is mine
        and r.skip_radix_cache_insert
    )


def test_one_that_had_ended_well_keeps_its_answer(server):
    """Its last step was under way when it ended: the answer is good, its records are not read again."""
    r = Request("a", range(12))
    server.step(1, [r], {0: NAMES})
    r.finished_reason, _ = "stop", server.gone.add("a")
    assert server.take() == {} and r.finished_reason == "stop" and kv_end._ended == 0
    assert kv_end.retired.home(None, None, r.origin_input_ids) != None  # noqa: E711


def test_one_taken_back_goes_on(server):
    """Retracted for want of memory while the step ran: it computes its records anew, a later flag still ends it."""
    r = Request("a", range(12))
    server.step(1, [r], {0: NAMES})
    server.gone.add("a")
    assert (
        server.take() == {}
        and not r.finished()
        and r.to_finish is None
        and not r.skip_radix_cache_insert
    )
    server.gone.clear()
    server.step(2, [r], {0: NAMES})
    assert server.take() == {"a": []} and r.finished()


# ---- the cache ----


@pytest.fixture
def cache(monkeypatch):
    """SGLang's radix cache behind our look-up."""
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    monkeypatch.setattr(kv_end, "retired", kv_end.Retired())
    tree = RadixCache.create_simulated(page_size=PAGE)
    key = lambda r: RadixKey(r.origin_input_ids, r.extra_key, False, None, r.cache_salt)

    def look(r):
        return kv_end._match(
            RadixCache.match_prefix, tree, MatchPrefixParams(key=key(r), req=r)
        ).device_prefix_len

    def keep(r):
        tree.insert(InsertParams(key=key(r)))

    def fail(r):
        return kv_end.retired.retire(
            r.extra_key, r.cache_salt, r.origin_input_ids, PAGE
        )

    return NS(look=look, keep=keep, fail=fail, ask=lambda *tokens: Request("x", tokens))


SYSTEM = range(100, 100 + 4 * PAGE)


def test_nothing_changes_without_a_fault(cache):
    a = cache.ask(*SYSTEM, *range(8))
    assert cache.look(a) == 0
    cache.keep(a)
    assert cache.look(cache.ask(*SYSTEM, *range(8))) == 24 and a.extra_key is None


def test_the_same_prompt_is_computed_anew_and_the_shared_part_stays(cache):
    bad, other = cache.ask(*SYSTEM, *range(8)), cache.ask(*SYSTEM, *range(50, 58))
    cache.keep(bad), cache.keep(other)
    assert cache.fail(bad) == [24]
    again = cache.ask(*SYSTEM, *range(8))
    assert cache.look(again) == 0, "the retry read the ended request's records"
    cache.keep(again)
    follow = cache.ask(
        *SYSTEM, *range(8), *range(70, 78)
    )  # the next turn of that conversation
    assert cache.look(follow) == 24 and follow.extra_key == again.extra_key != None  # noqa: E711
    third = cache.ask(*SYSTEM, *range(60, 68))
    assert cache.look(third) == 16 and third.extra_key is None, (
        "a good shared part was given up"
    )


def test_a_bad_shared_part_ends_one_more_at_most(cache):
    first, second = cache.ask(*SYSTEM, *range(8)), cache.ask(*SYSTEM, *range(50, 58))
    cache.keep(first), cache.keep(second)
    cache.fail(first)
    assert cache.fail(second) == [16]  # its whole prompt begins with that
    for tail in (range(8), range(50, 58), range(60, 68)):
        r = cache.ask(*SYSTEM, *tail)
        assert (
            cache.look(r) == (0 if tail == range(8) else 16) and r.extra_key is not None
        )
        cache.keep(r)
    # what shares less than a page with it is not touched
    assert (
        cache.look(short := cache.ask(*SYSTEM[: PAGE - 1], 7, 8, 9)) == 0
        and short.extra_key is None
    )


def test_a_running_request_keeps_its_name_space(cache):
    """Its records are stored, and locked, under it."""
    r = cache.ask(*SYSTEM)
    cache.keep(r), cache.fail(r)
    r.kv.holds_kv = True
    assert cache.look(r) == 16 and r.extra_key is None
    r.kv.holds_kv, r.lock = False, object()
    assert cache.look(r) == 16 and r.extra_key is None


def test_a_fault_behind_a_fault(cache):
    r = cache.ask(*SYSTEM)
    keys = []
    for _ in range(3):
        cache.look(r)
        keys.append(r.extra_key)
        cache.keep(r), cache.fail(r)
        r = cache.ask(*SYSTEM)
    assert keys[0] is None and len(set(keys)) == 3 and cache.look(r) == 0


def test_name_spaces_and_salts_are_apart(cache):
    r = cache.ask(*SYSTEM)
    r.extra_key, r.cache_salt = "lora", "user"
    cache.fail(r)
    home = kv_end.retired.home
    assert home("lora", "user", r.origin_input_ids).startswith("lora#kv")
    assert (
        home(None, "user", r.origin_input_ids) is None
        and home("lora", None, r.origin_input_ids) == "lora"
    )


def test_too_many_retired_prompts_retire_the_name_space(cache):
    for i in range(kv_end.Retired.MOST + 1):
        cache.fail(cache.ask(*range(1000 * i, 1000 * i + 8)))
    ((_, starts),) = kv_end.retired.known.values()
    assert (
        starts == [array("q")]
        and cache.look(new := cache.ask(5, 5, 5, 5)) == 0
        and new.extra_key is not None
    )


def test_the_common_beginning():
    dice = random.Random(3)
    for _ in range(400):
        a = array("q", (dice.randrange(2) for _ in range(dice.randrange(12))))
        b = array("q", (dice.randrange(2) for _ in range(dice.randrange(12))))
        want = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        assert kv_end.same(a, b) == want, (a, b)
