# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Steps of 3, 5, 6 and 7 requests in the graphs of 4 and 8.

No kernel and no launch of ours changes: SGLang
records its decode graphs (target and draft) at 1, 2, 4 and 8 requests only, so its own ``load_batch`` fills
the batch up to the next of these, whose graph is made of our launches.

What a filled-up row holds (SGLang's registry, PaddingPolicy): request slot 0, position 0, cache place 0 (the sink), length 1.
SGLang's request pools give out slots from 1 on and every table by slot has a row 0 for these rows; ``refusal`` asks the pool
itself, since the relay of lengths and bonus tokens is written for all rows of the graph, these too, into slot 0.
Their six rows name one window place, so our tables
such rows by. SGLang zeroes their token ids too (six equal rows meet the same experts). Changed beside the graph sizes:
  judge   the raised flags of these rows are taken out in one operation, not one by one in Python (fl_live.py's
          ``judge``)

"""

import logging

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "get_batch_sizes_to_capture",
        "capture_bs",
        "captured_req_width",
    ),
    "srt/model_executor/cuda_graph_buffer_registry.py": (
        "PaddingPolicy",
        "ZERO",
        "FILL_SENTINEL",
        "get_slot",
        "padding_policy",
    ),
}


WIDTHS = (1, 2, 4, 8)
EVERY = 1024
logger = logging.getLogger(__name__)
_taken = set()  # the model runners whose sizes were cut (by id)
_steps = {}


def note(**kw):
    logger.debug("wp %s", kw)


# ---- which graphs ----


def sizes(captured):
    """``captured`` without the sizes a larger one of ours stands in for. What lies above our largest stays,
    or such a batch would have no graph at all."""
    most = max((n for n in captured if n in WIDTHS), default=0)
    return [n for n in captured if n in WIDTHS or n > most]


def refusal(runner, width, gathered, graph):
    """Why this runner keeps its sizes, or None. Facts of the set-up, the same on all ranks."""
    if not runner.spec_algorithm.is_dspark():
        return "not DSpark"
    if width != (5 if runner.is_draft_worker else 6):
        return f"{width} tokens a request"
    if graph.disable_cuda_graph_padding:
        return "the server was told not to pad"
    if gathered:
        return "rows gathered across ranks"
    # with a request in slot 0 the filled-up rows would overwrite its length and its next token
    free = getattr(runner.req_to_token_pool, "free_slots", None)
    if not free or min(free) < 1 or len(free) < runner.req_to_token_pool.size:
        return "request slot 0 may be a request's"
    return None


def _capture(orig, runner, captured_req_width=1, **kw):
    """``get_batch_sizes_to_capture``, as the decode graph runner asks it."""
    from importlib import import_module

    home = import_module("sglang.srt.model_executor.runner.decode_cuda_graph_runner")
    captured, compiled = orig(runner, captured_req_width, **kw)
    role = "draft" if runner.is_draft_worker else "target"
    why = refusal(
        runner,
        captured_req_width,
        kw.get("gathered_buffer_required"),
        home.get_exec().graph,
    )
    if why:
        logger.warning(
            "Steps of 3, 5, 6, 7 requests: %s graphs stay as they are: %s", role, why
        )
        note(role=role, refused=why)
        return captured, compiled
    kept = sizes(captured)
    _taken.add(id(runner))
    note(role=role, captured=list(captured), kept=kept)
    logger.info(
        "Steps of 3, 5, 6, 7 requests: %s graphs at %s requests, the others filled up",
        role,
        kept,
    )
    return kept, [n for n in compiled if n in kept]


def padding(registry):
    """What the text above says of a filled-up row must be what SGLang writes there."""
    from sglang.srt.model_executor.cuda_graph_buffer_registry import PaddingPolicy

    policy = {
        k: registry.get_slot(k).padding_policy
        for k in (
            "input_ids",
            "positions",
            "out_cache_loc",
            "req_pool_indices",
            "seq_lens",
        )
    }
    want = dict.fromkeys(policy, PaddingPolicy.ZERO)
    want["seq_lens"] = PaddingPolicy.FILL_SENTINEL
    if policy != want:
        raise RuntimeError(f"SGLang fills up a batch in another way: {policy}")


def checked(runner, model_runner):
    """Behind ``DecodeCudaGraphRunner.__init__`` of our runner classes (round.py)."""
    if id(model_runner) not in _taken:
        return
    if (
        runner.ragged_verify_mode
        or runner.enable_two_batch_overlap
        or runner.require_mlp_tp_gather
        or list(runner.capture_bs) != sizes(runner.capture_bs)
    ):
        raise RuntimeError(
            "Steps of 3, 5, 6, 7 requests: another way of recording graphs"
        )
    padding(runner.buffer_registry)


# ---- the flags ----


def filling(reader, kind, bs, width):
    """[ranks, cells]: the cells of a kind of step that belong to rows ``bs`` .. ``width`` - 1, which are no
    requests. A cell of no known task is not among them."""
    kept = reader.__dict__.setdefault("_wp_filling", {})
    if (kind, bs, width) not in kept:
        from .fl_live import HEAD

        out = torch.zeros(
            (reader.seen.shape[0], reader.seen.shape[1] - HEAD), dtype=torch.bool
        )
        for cell, (_, q) in enumerate(reader.cells[kind]):
            for src in range(out.shape[0]):
                # a page table's flags go by the rank's own rows, as in ``judge``
                row = (
                    (src * (6 * width // 4) + q[1]) // 6 if isinstance(q, tuple) else q
                )
                if row is not None and bs <= row < width:
                    out[src, cell] = True
        kept[kind, bs, width] = out
    return kept[kind, bs, width]


# ---- evidence ----


def stepped(bs, width, replayed):
    """How many steps of each number of requests our round ran in which graph."""
    key = (bs, width, replayed)
    n = _steps[key] = _steps.get(key, 0) + 1
    if n == 1 or n % EVERY == 0:
        note(requests=bs, graph=width, replayed=replayed, steps=n)


def install():
    """Before any graph runner is made."""
    from importlib import import_module

    from sgl_amd_mono.deepseek_v41.glue import route

    decode_cuda_graph_runner = import_module(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
    )
    route(decode_cuda_graph_runner, "get_batch_sizes_to_capture", _capture)
