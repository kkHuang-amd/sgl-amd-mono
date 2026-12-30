# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The step's small launches after the acceptance and its copies, merged (kernels in sm_meta.py).
``round.py`` launches them; here is what each reads and writes, and its comparison.

Its parts:
  cm  in the verify graph: the Engram history commit and the relay's two scatters
  pr  before the draft: the verify window, the draft graph's input slots, its raw metadata
  vs  before the target: the head's staged temperatures, the verify graph's input slots, its
      raw metadata

A merged launch is taken at a width (and a kind of sampling) only once it has left the same
bytes as SGLang's own launches in every output, on every rank (``glue.agreed``).
"""

import bisect
import logging
from types import SimpleNamespace

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/embeddings/engram_hash.py": (
        "engram_commit_history",
        "engram_commit_history(live_rows)",
        "engram_commit_history(gate)",
    ),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "cuda_graph_metadata_of_bucket_and_bs",
        "_GraphBucket",
        "TARGET_VERIFY",
        "DSV4RawDSparkDraftMetadata",
        "DSV4RawVerifyMetadata",
        "req_pool_indices",
        "seq_lens",
        "out_cache_loc",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "buffer_registry",
        "capture_bs",
        "captured_req_width",
        "ragged_verify_mode",
        "enable_two_batch_overlap",
        "require_mlp_tp_gather",
        "_metadata_glue",
    ),
    "srt/model_executor/cuda_graph_buffer_registry.py": ("get_slot", "buffer"),
    "srt/runtime_context.py": ("get_parallel",),
}


logger = logging.getLogger(__name__)
WIDTHS = (1, 2, 4, 8)
POISON = 0x5A5A5A5A
IDS = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens")
_noted = set()


def capturing():
    return torch.cuda.is_current_stream_capturing()


def verdict(piece):
    from sgl_amd_mono.deepseek_v41.glue import verdict as made

    return made(piece)


def agreed(piece, why):
    from sgl_amd_mono.deepseek_v41.glue import agreed as ask

    return ask(piece, why)


def note(once=None, **kw):
    """One line of evidence; ``once``: only the first of its kind."""
    if once is not None:
        if once in _noted:
            return
        _noted.add(once)
    logger.debug("sm %s", kw)


def key(t):
    """A dense tensor's place, type and shape."""
    if not t.is_contiguous():
        raise ValueError("a tensor with holes")
    return t.data_ptr(), t.dtype, tuple(t.shape)


def dense(t, dtype, n):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.numel() == n
        and t.is_contiguous()
        and not t.is_neg()
    )


def apart(writes, reads):
    """No written range meets another or a read one."""
    out = sorted((t.data_ptr(), t.nbytes) for t in writes)
    starts = [a for a, _ in out]
    if any(a + n > b for (a, n), b in zip(out, starts[1:])):
        return False
    for t in reads:
        at = t.data_ptr()
        k = bisect.bisect_right(
            starts, at
        )  # the written range before it, and the one behind
        if k and sum(out[k - 1]) > at or k < len(out) and starts[k] < at + t.nbytes:
            return False
    return True


def compare(piece, outputs, run):
    """``outputs`` hold what the old launches left: does ``run`` leave the same from poison?"""
    want = [t.clone() for t in outputs]
    # a value that is the poison would prove nothing
    idle = [n for n, t in enumerate(want) if bool((t == POISON).all())]
    try:
        for t in outputs:
            t.fill_(POISON)
        run()
        wrong = [
            n for n, (t, w) in enumerate(zip(outputs, want)) if not torch.equal(t, w)
        ]
    finally:
        for t, w in zip(outputs, want):
            t.copy_(w)
    note(
        piece=piece,
        agree=not wrong and not idle,
        outputs=len(want),
        wrong=wrong,
        idle=idle,
    )
    return f"outputs {wrong} differ, {idle} idle" if wrong or idle else None


# ---- cm: in the verify graph, after the acceptance ----


def commit_relay(
    history, candidates, slots, commit, live, gate, lens, bonus, new_lens, new_tokens
):
    import triton

    from .sm_meta import _commit_relay

    width = history.shape[1]
    _commit_relay[(slots.numel(),)](
        history,
        candidates,
        slots,
        commit,
        live,
        gate,
        lens,
        bonus,
        new_lens,
        new_tokens,
        H_STRIDE=history.stride(0),
        WIDTH=width,
        T_STRIDE=candidates.stride(0),
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
    )


def commit_fits(epi, history, candidates, slots, commit, live, gate):
    n = slots.numel()
    return bool(
        n
        and history.dim() == 2
        and history.shape[1] > 0
        and history.stride(1) == 1
        and candidates.stride(1) == 1
        and dense(slots, torch.int64, n)
        and dense(commit, torch.int32, n)
        and dense(live, torch.int64, n)
        and gate.dtype == torch.int32
        and epi.new_seq_lens_buf.dtype == epi.bonus_buf.dtype == torch.int64
    )


def commit_why(epi, call, bs):
    """Both ways on made-up rows of the step's own types and strides: every accepted length,
    a padded row, a closed gate."""
    from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history

    history, candidates, slots, commit, live, gate = call
    pool, stride = history.shape[0], candidates.shape[1]
    relay = epi.future_relay
    g = torch.Generator().manual_seed(17 + bs)
    fresh = lambda t, top: torch.randint(
        1, top, tuple(t.shape), generator=g, dtype=torch.int64
    ).to(t)
    lens, bonus, kept = epi.new_seq_lens_buf, epi.bonus_buf, epi.future_relay
    before = (lens.clone(), bonus.clone())
    why = None
    try:
        for turn in range(stride + 2):
            hist, ids = (
                fresh(history, 30000),
                torch.empty_like(candidates).copy_(fresh(candidates, 30000)),
            )
            rows = torch.randperm(min(pool, relay.new_seq_lens.shape[0]), generator=g)[
                :bs
            ].to(slots)
            took = ((torch.arange(bs) + turn) % stride + 1).to(commit)
            alive = torch.full((bs,), stride).to(live)
            if turn == stride:
                alive[bs // 2] = 0
            opened = torch.full_like(gate, int(turn <= stride))
            lens.copy_(fresh(lens, 60000))
            bonus.copy_(fresh(bonus, 30000))
            got = []
            for new in (False, True):
                h = hist.clone()
                r = SimpleNamespace(
                    new_seq_lens=torch.full_like(relay.new_seq_lens, -7),
                    output_tokens=torch.full_like(relay.output_tokens, -7),
                )
                if new:
                    commit_relay(
                        h,
                        ids,
                        rows,
                        took,
                        alive,
                        opened,
                        lens[:bs],
                        bonus[:bs],
                        r.new_seq_lens,
                        r.output_tokens,
                    )
                else:
                    engram_commit_history(
                        h, ids, rows, took, live_rows=alive, gate=opened
                    )
                    epi.future_relay = r
                    epi._scatter_future_relay(rows, bs)
                    epi.future_relay = kept
                got.append((h, r.new_seq_lens, r.output_tokens))
            moved = not torch.equal(got[0][0], hist)
            if moved != (turn < stride or turn == stride and bs > 1):
                why = why or f"turn {turn}: the reference moved nothing"
            if not all(torch.equal(a, b) for a, b in zip(*got)):
                why = why or f"turn {turn}: bytes differ"
    finally:
        epi.future_relay = kept
        lens.copy_(before[0])
        bonus.copy_(before[1])
    note(piece=f"cm{bs}", agree=why is None, why=why)
    return why


# ---- where a graph runner keeps its inputs ----

_kept = {}


def places(runner, bs, width):
    """``found``, kept while the runner's buffers are the same objects."""
    old = _kept.get((id(runner), bs, width))
    if old is not None:
        reg, meta = (
            runner.buffer_registry,
            runner.attn_backend.cuda_graph_metadata_of_bucket_and_bs[old.bucket],
        )
        if (
            old.runner is runner
            and meta.get(bs) is old.raw
            and all(getattr(old.raw, k) is t for k, t in old.held)
            and all(reg.get_slot(k).buffer is b for k, b in old.buffers)
        ):
            return old
    got = found(runner, bs, width)
    if not isinstance(got, str):
        _kept[id(runner), bs, width] = got
    return got


def found(runner, bs, width):
    """The runner's input slots and raw metadata at ``bs`` requests of ``width`` tokens, or
    the reason why a merged launch cannot fill them."""
    from importlib import import_module

    hip = import_module("sglang.srt.layers.attention.deepseek_v4_backend_hip_radix")
    if (
        runner is None
        or bs not in runner.capture_bs
        or runner.ragged_verify_mode
        or runner.enable_two_batch_overlap
    ):
        return "no graph of this width"
    if runner.require_mlp_tp_gather or runner.captured_req_width != width:
        return "another replay"
    if runner._metadata_glue is not None:
        return "a metadata graph"
    n = bs * width
    size = dict(zip(IDS, (n, n, n, bs, bs)))
    reg = runner.buffer_registry
    slots = {k: reg.get_slot(k).buffer[:m] for k, m in size.items()}
    if not all(dense(t, torch.int64, size[k]) for k, t in slots.items()):
        return "slots of another type"
    raw = runner.attn_backend.cuda_graph_metadata_of_bucket_and_bs[
        hip._GraphBucket.TARGET_VERIFY
    ].get(bs)
    if not isinstance(raw, (hip.DSV4RawDSparkDraftMetadata, hip.DSV4RawVerifyMetadata)):
        return "no raw metadata"
    if not (
        dense(raw.req_pool_indices, torch.int64, bs)
        and dense(raw.seq_lens, torch.int64, bs)
        and dense(raw.out_cache_loc, torch.int32, n)
    ):
        return "raw metadata of another type"
    own = [
        getattr(raw, k).data_ptr() != slots[k].data_ptr()
        for k in ("req_pool_indices", "seq_lens")
    ]
    if own[0] != own[1]:
        return "raw metadata half in the slots"
    return SimpleNamespace(
        slots=slots,
        raw=raw,
        own=own[0],
        runner=runner,
        bucket=hip._GraphBucket.TARGET_VERIFY,
        buffers=[(k, reg.get_slot(k).buffer) for k in IDS],
        held=[
            (k, getattr(raw, k))
            for k in ("req_pool_indices", "seq_lens", "out_cache_loc")
        ],
    )


def written(p):
    """What a merged launch writes for a runner."""
    raw = [p.raw.out_cache_loc] + (
        [p.raw.req_pool_indices, p.raw.seq_lens] if p.own else []
    )
    return [*p.slots.values(), *raw]


# ---- pr: before the draft ----


def step_inputs(index, lens, tokens, req, r2t, seq, bonus, loc, pos, block, p, w, g):
    """``index``: each request's row in ``lens`` and ``tokens``. One program a request."""
    from .sm_meta import _step_inputs

    s = p.slots
    _step_inputs[(index.numel(),)](
        index,
        lens,
        tokens,
        req,
        r2t,
        seq,
        bonus,
        loc,
        pos,
        block,
        s["input_ids"],
        s["positions"],
        s["out_cache_loc"],
        s["req_pool_indices"],
        s["seq_lens"],
        p.raw.req_pool_indices,
        p.raw.seq_lens,
        p.raw.out_cache_loc,
        POOL=r2t.shape[1],
        W=w,
        G=g,
        ID_STRIDE=block.stride(0),
        RAW_OWN=p.own,
        num_warps=1,
    )


def window_fits(ids, req, block, width):
    """No page translation, dense rows, the shapes the kernel reads."""
    return bool(
        not (req.is_cuda and ids.reads_are_translated)
        and ids.req_to_token.dim() == 2
        and ids.req_to_token.is_contiguous()
        and ids.req_to_token.dtype == torch.int32
        and dense(req, torch.int64, req.numel())
        and block.dtype == torch.int64
        and block.dim() == 2
        and block.stride(1) == 1
        and block.shape[1] <= width <= 8
    )


# ---- vs: before the target ----


def simulated(length, seed):
    """Both numbers in one word whose lowest and 40th bit are set."""
    return 1 << 40 | length << 32 | seed << 1 | 1
