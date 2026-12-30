# SPDX-License-Identifier: Apache-2.0
"""A request whose KV failure flags are raised ends, alone, and nobody reads its records again (``fl_live.py``'s mode ``end``).

WHEN. A step's flags come to the host in the copy of its tokens (``round.one_copy``). They are judged where SGLang takes that
  step's result up, before it hands a token on, and by the step's own number: every rank does it at the same step and with the
  same numbers. (By whether a copy has arrived, as ``fl_live.judged`` does for the log, the ranks could end a request a step
  apart and wait for each other for ever.) Nothing is waited for that SGLang does not wait for there itself.
WHAT GOES OUT. A flag and the tokens computed from the bad record are of one step: that step's tokens are dropped, so no token
  of a decode step goes out behind a bad record. A prefill has no check: if it read a bad record of a cached prompt, its one
  token is out before the first decode step raises the flag.
THE STEP UNDER WAY. One more step has been launched with the request in it. It is what SGLang runs behind every request that
  ends (end of text): its row is skipped, and what the request held is given to launches behind it on the same stream only.
THE CACHE. The request's records do not enter it. What is there already cannot be taken out while others read it, so it is
  left to age: later requests are sent past it, into a name space of its own beside it (``Retired``).
"""

import logging
from array import array

from . import fl_live

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/managers/scheduler_components/batch_result_processor.py": (
        "SchedulerBatchResultProcessor",
        "process_batch_result_decode(batch)",
        "process_batch_result_decode(result)",
        "emit_decode_output(result)",
        "emit_decode_output(batch)",
        "resolve_output_ids(result)",
        "resolve_output_ids(batch)",
        "output_ids",
        "still_in_batch",
        "tree_cache",
    ),
    "srt/managers/schedule_batch.py": ("forward_iter",),
    "srt/managers/req.py": (
        "request_finish",
        "to_finish",
        "finished",
        "skip_radix_cache_insert",
        "extra_key",
        "cache_salt",
        "origin_input_ids",
        "holds_kv",
        "lock",
    ),
    "srt/mem_cache/unified_radix_cache.py": (
        "UnifiedRadixCache",
        "match_prefix",
        "page_size",
    ),
    "srt/mem_cache/base_prefix_cache.py": ("MatchPrefixParams", "key", "req"),
    "srt/mem_cache/radix_cache.py": ("RadixKey", "extra_key"),
}


logger = logging.getLogger(__name__)


class Retired:
    """Which cached prompts nobody may read again. A cached prompt is found under a name space (SGLang's ``extra_key``) and its
    tokens; one that begins with a retired prompt is looked for, and stored, under the next name space instead.

    A flag does not say which record was bad. What the request shares with others is probably good, and stays:
      the first request that fails retires its own whole prompt (the same prompt again, and what follows it, is computed anew);
      a second one that fails in the same name space retires what the two prompts have in common: there the bad record lies.
    So a bad record in a shared prompt ends those that read it now and at most one more. Without a fault this holds nothing."""

    MOST = 64  # prompts of a name space; then all of it is retired

    def __init__(self):
        self.known, self.serial = (
            {},
            0,
        )  # (extra_key, salt) -> (the next extra_key, [beginnings])

    def home(self, key, salt, tokens):
        """The name space for ``tokens``."""
        while (key, salt) in self.known:
            to, starts = self.known[key, salt]
            if not any(len(s) <= len(tokens) and tokens[: len(s)] == s for s in starts):
                break
            key = to
        return key

    def retire(self, key, salt, tokens, page):
        """-> the lengths of the beginnings that are retired by this."""
        if (key, salt) not in self.known:
            self.serial += 1
            self.known[key, salt] = (f"{key or ''}#kv{self.serial}", [])
        starts = self.known[key, salt][1]
        # less than a page of the cache is nothing the two can have read together
        common = [n for s in starts if (n := same(s, tokens) // page * page)]
        new = []
        for n in sorted({min(common, default=len(tokens)), len(tokens)}):
            if not any(len(s) <= n and tokens[: len(s)] == s for s in starts):
                starts.append(tokens[:n])
                new.append(n)
        if len(starts) > self.MOST:
            starts[:] = [array("q")]
        return new


def same(a, b):
    """How many tokens two prompts have in common at their beginning."""
    low, high = 0, min(len(a), len(b))
    if a[:high] == b[:high]:
        return high
    while high - low > 1:
        mid = (low + high) // 2
        if a[low:mid] == b[low:mid]:
            low = mid
        else:
            high = mid
    return low


retired = Retired()
_ended = 0


def prompt(req):
    x = req.origin_input_ids
    return x if isinstance(x, array) else array("q", x)


def end(processor, batch, result, req, names):
    """One request whose flags were raised, before the tokens of ``result`` are handed on. -> whether it is ended by this."""
    global _ended
    if getattr(req, "kv_found_bad", False):
        return False  # the step that was under way when it ended
    ends = processor.still_in_batch(req) and not req.finished()
    # one that was taken back for want of memory computes its records anew and goes on
    req.kv_found_bad = ends or req.finished()
    _ended += ends
    if ends:
        req.skip_radix_cache_insert = True
        for row, other in enumerate(batch.reqs):
            if other is req:
                # SGLang's own list of what this result adds to each request: it commits as much KV as tokens
                processor.resolve_output_ids(result, batch)[row] = []
        if req.to_finish is None:
            req.request_finish(fl_live.reason(names))
    lengths = retired.retire(
        req.extra_key, req.cache_salt, prompt(req), processor.tree_cache.page_size
    )
    logger.error(
        "KV failure flags raised for request %s: %s", req.rid, "; ".join(names[:8])
    )
    logger.error(
        "KV failure: request %s %s; %d ended so far; cached prompts retired: their first %s tokens",
        req.rid,
        "ends with an error" if ends else "had left its batch",
        _ended,
        lengths or "(already)",
    )
    return ends


def settle(processor, batch, result):
    """The flags of every step up to this result's, before its tokens are handed on."""
    from . import round as rounds

    r = rounds._active
    if r is None or not r.pending or batch.forward_iter is None:
        return
    for req, names in fl_live.due(r.pending, batch.forward_iter):
        end(processor, batch, result, req, names)


def _decode(orig, self, batch, result):
    settle(self, batch, result)
    return orig(self, batch, result)


def _emit(orig, self, result, batch):
    settle(self, batch, result)
    return orig(self, result, batch)


def _match(orig, self, params):
    """A request that holds nothing yet looks its prompt up: past the retired ones. One that holds records keeps its name space,
    they are stored under it."""
    req = params.req
    if retired.known and req is not None and not req.kv.holds_kv and req.lock is None:
        to = retired.home(req.extra_key, req.cache_salt, prompt(req))
        if to != req.extra_key:
            req.extra_key = params.key.extra_key = to
    return orig(self, params)


def install():
    """Behind ``fl_live.install``."""
    if fl_live.MODE != "end":
        return
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    from sgl_amd_mono.deepseek_v41.glue import route

    route(SchedulerBatchResultProcessor, "process_batch_result_decode", _decode)
    route(SchedulerBatchResultProcessor, "emit_decode_output", _emit)
    route(UnifiedRadixCache, "match_prefix", _match)
    logger.info(
        "KV failure flags: a request whose cached record is bad ends with an error, alone"
    )
