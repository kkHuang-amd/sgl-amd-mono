# SPDX-License-Identifier: Apache-2.0
"""The MoE half of the first 20 layers of a short prefill, replayed from graphs.

SGLang replays the late layers of a prefill from row-bucket graphs (``RowBucketGraphRunner``,
``deepseek_v4_replay_tail.py``) and runs the layers ahead of them launch by launch. Here the second
half of each of these, from the FFN's mHC boundary to the MoE's all-reduce, goes through the same
runner class: some 16 launches become one graph. This half reads no KV, no page table and no context
length, so one graph a layer and bucket serves every context. The attention half stays SGLang's.

Which steps   an ordinary extend of 65 to 2,048 rows, once SGLang's own tail graphs may run (a full
              chunk has been seen). It is chosen at layer 0 for the whole step, from what every rank
              of the group has alike: the batch, its rows, and the two verdicts below.
Buckets       powers of two. AITER's MoE table is asked for the next power of two of the rows, so
              the live rows and their bucket get the same kernels; the router's tuned table sends
              each of these sizes to F.linear, as it does the sizes between them. 1,473 to 1,536
              rows have a router kernel of their own: SGLang's path. The router's sum over K is cut
              by the row count, so a logit may round differently than on the live rows alone.
Padding       the rows behind the live ones are zero: what a longer step left there is cleared, so a
              replay depends on its own step alone (a row of NaN is not routed again).
Memory        inputs and outputs once a bucket, shared by all layers: a layer's outputs are read by
              the next attention half, before the next replay writes them.
Refusal       at the start (``_unfit``: another text of what is wrapped or used, another layout) or
              at the first step it could serve (``_short``: memory). Each verdict is made once, on
              all ranks together: one rank's refusal is everybody's, and SGLang's path stays.

``_attention`` and ``_moe`` are SGLang's ``forward_hc_pre_from_prev_fused_boundary`` (Apache-2.0) in
two parts; ``PINS`` holds the text they were made from."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
from contextlib import nullcontext
from typing import NamedTuple

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v4_platform_stage.py": (
        "forward_hc_pre_from_prev_fused_boundary",
        "can_use_mega_mhc",
        "make_amd_hc_boundary",
        "mega_hc_boundary_input_norm",
        "mega_hc_boundary_post_attention_norm",
        "attention_mhc_fusion",
        "moe_mhc_fusion",
        "_gfx95_dense_post_attention_norm",
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync(input_ids)",
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync(input_ids_global)",
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync(return_moe_output)",
    ),
    "srt/models/deepseek_v4.py": (
        "layers",
        "start_layer",
        "late_layer_start",
        "decoder_replay_tail",
        "layer_id",
        "_input_norm(allow_aiter_quant)",
        "_input_norm(coefficients)",
        "maybe_use_decode_attn_tp",
        "hc_post",
    ),
    "srt/models/deepseek_v4_replay_tail.py": ("_can_capture_moe_bound", "runner"),
    "srt/model_executor/runner/row_bucket_graph_runner.py": (
        "RowBucketGraphRunner",
        "RowBucketGraphRunner.__init__(row_step)",
        "RowBucketGraphRunner.__init__(max_rows)",
        "RowBucketGraphRunner.__init__(label)",
        "RowBucketGraphRunner.run(key)",
        "RowBucketGraphRunner.run(live)",
        "RowBucketGraphRunner.run(forward_batch)",
        "RowBucketGraphRunner.run(body)",
        "RowBucketGraphRunner.run(context)",
        "warm",
        "_outputs",
        "_static",
    ),
    "srt/model_executor/runner_backend_utils/breakable_cuda_graph/context.py": (
        "is_in_breakable_cuda_graph",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": ("get_is_capture_mode",),
    "srt/model_executor/forward_batch_info.py": (
        "contains_image_inputs",
        "forward_mode",
    ),
    "srt/model_executor/forward_mode.py": ("is_extend_without_speculative",),
    "srt/eplb/expert_distribution.py": (
        "get_global_expert_distribution_recorder",
        "recording",
    ),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/layers/moe/utils.py": ("get_moe_a2a_backend", "is_none"),
    "srt/runtime_context.py": ("get_exec", "get_parallel"),
    "srt/environ.py": (
        "envs",
        "SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT",
        "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL",
    ),
}


_LOGGER = logging.getLogger(__name__)

STAGE = "sglang.srt.models.deepseek_v4_platform_stage"
RUNNER = "sglang.srt.model_executor.runner.row_bucket_graph_runner"
WRAPPED = "forward_hc_pre_from_prev_fused_boundary"
# sha256 of the source of what is wrapped and of the runner whose buffers are shared and cleared;
# "new|old" where the two halves hold for both texts. The runner, SGLang #63452: a lifecycle marker
# on ``_capture``, which hands the function back as it is.
PINS = {
    (
        STAGE,
        WRAPPED,
    ): "8ec96128323a7114b4d9086907ec1ce47bf51907e5ce34bfe8f9f55e930cc903",
    (RUNNER, "RowBucketGraphRunner"): (
        "54b5ea02829584a1b1908636103afd396727a2319b71ad5e20fdba5f9bbb46e8"
        "|2542ad7e0ae2a2cf04d248429f7f72994c0d7e91b039c642a6c9a8bcb06f6447"
    ),
}
ROWS = (128, 256, 512, 1024, 2048)
LEAST = 65
# the router's table rounds these up to 1,536, its one kernel without split-K up to 2,048
OWN = range(1473, 1537)
FREE = 8 << 30


class _Step(NamedTuple):
    """The prefill under way whose MoE halves are replayed."""

    batch: object
    rows: int


_ps = None  # SGLang's module of the wrapped function
_model = None  # the target's DeepseekV4Model
_step: _Step | None = None
_runners: dict = {}
_have: set = set()  # (bucket, key) recorded so far
# (bucket, shapes of the inputs) -> rows of its static inputs that may not be zero
_filled: dict = {}
_used: set = set()  # buckets this rank has said it replays


class _Shared(dict):
    """RowBucketGraphRunner keeps one set of outputs a key, and a key names a layer here: one set
    for all layers. graph_key = (key, inputs, counts)."""

    def get(self, key, default=None):
        return super().get(key[1:], default)

    def __getitem__(self, key):
        return super().__getitem__(key[1:])

    def __setitem__(self, key, value):
        super().__setitem__(key[1:], value)


def bucket(rows: int) -> int | None:
    """The bucket of a step, or None: SGLang's path."""
    if not LEAST <= rows <= ROWS[-1] or rows in OWN:
        return None
    return next(r for r in ROWS if r >= rows)


# ---- the verdicts ----


def _unfit(model) -> str | None:
    """Why this server keeps SGLang's path, or None. Nothing in it changes while a server runs."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    for (module, name), want in PINS.items():
        source = inspect.getsource(getattr(importlib.import_module(module), name))
        got = hashlib.sha256(source.encode()).hexdigest()
        if got not in want.split("|"):
            return f"another text of SGLang's {name}: {got[:16]}"
    p = get_parallel()
    if (p.tp_size, p.attn_tp_size, p.attn_dp_size) != (4, 4, 1):
        return "another layout than TP4"
    if not get_moe_a2a_backend().is_none():
        return "a MoE all-to-all"
    if get_exec().deterministic.enable_deterministic_inference:
        return "deterministic inference"
    if envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get():
        return (
            "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL runs prefills through another function"
        )
    if envs.SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT.get():
        return "SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT sorts in the router"
    if model.decoder_replay_tail is None or model.late_layer_start is None:
        return "SGLang has no tail graphs in this server"
    if not 0 == model.start_layer < model.late_layer_start:
        return "the target's first layers are not all here"
    return None


def _short() -> str | None:
    """Asked at the first step that could be served."""
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    free = torch.cuda.mem_get_info()[0] + cached
    return None if free >= FREE else f"{free / 2**30:.1f} GiB free"


def _choose(rows: int, positions, batch) -> _Step | None:
    """At layer 0: whether this step's MoE halves are replayed. Of the batch and the server alone,
    which are the same on every rank; no file, no clock and no other thread's state is asked."""
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    from sgl_amd_mono.deepseek_v41.glue import agreed

    if bucket(rows) is None or not batch.forward_mode.is_extend_without_speculative():
        return None
    tail = _model.decoder_replay_tail
    if (
        not tail.runner.warm
        or positions.shape[-1] != rows
        or batch.contains_image_inputs()
        or is_cp_active(batch)
        or torch.cuda.is_current_stream_capturing()
        or get_is_capture_mode()
        or is_in_breakable_cuda_graph()
        or get_global_expert_distribution_recorder().recording
        or not tail._can_capture_moe_bound(batch)
    ):
        return None
    return _Step(batch, rows) if agreed("prefill_moe_half", _short) else None


# ---- the function in two halves, SGLang's text (PINS) ----


def _attention(layer, positions, hidden_states, forward_batch, prev_pre, pending_post):
    ps = _ps
    if pending_post is None:
        pending_post = (None, hidden_states, None, None)
    weights = (layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)
    if ps.can_use_mega_mhc(layer, pending_post[1], pending_post[0], layer.hc_attn_fn):
        residual, (x, x_quant), coefficients = ps.mega_hc_boundary_input_norm(
            layer, *pending_post, prev_pre, *weights
        )
    else:
        residual, x, coefficients = ps.make_amd_hc_boundary(
            layer, *pending_post, prev_pre, *weights
        )
        x, x_quant = layer._input_norm(
            x, allow_aiter_quant=False, coefficients=coefficients
        )
    with layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
        # fused with the all-reduce in decode steps only (_can_fuse_mhc), and none comes here
        assert (
            ps.attention_mhc_fusion(layer, residual, coefficients, forward_batch)
            is None
        )
        x = layer.self_attn(
            x=x,
            positions=positions,
            forward_batch=forward_batch,
            x_quant=x_quant,
            defer_all_reduce=False,
        )
    return x, residual, coefficients.post, coefficients.comb, coefficients.pre


def _moe(layer, rows, ids, ids_global, forward_batch):
    """``rows``: x, residual, post, comb, pre behind the attention's all-reduce -> NAMES"""
    ps = _ps
    x, residual, post, comb, pre = rows
    boundary = (layer, x, residual, post, comb, pre)
    weights = (layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base)
    if ps.can_use_mega_mhc(layer, residual, x, layer.hc_ffn_fn):
        residual, x, coefficients = ps.mega_hc_boundary_post_attention_norm(
            *boundary, *weights
        )
    else:
        residual, x, coefficients = ps.make_amd_hc_boundary(*boundary, *weights)
        x = ps._gfx95_dense_post_attention_norm(layer, x, coefficients)
    assert ps.moe_mhc_fusion(layer, residual, coefficients, forward_batch) is None
    x = layer._run_moe_ffn_dp_sync(
        x,
        forward_batch,
        input_ids=ids,
        input_ids_global=ids_global,
        return_moe_output=False,
    )
    pre, post, comb = coefficients.tensors()
    return [x, residual, pre, post, comb]


# ---- the graphs ----


def _runner(rows: int):
    if rows not in _runners:
        from sglang.srt.model_executor.runner.row_bucket_graph_runner import (
            RowBucketGraphRunner,
        )

        r = RowBucketGraphRunner(
            row_step=rows, max_rows=rows, label="DSV4.1 prefill MoE half"
        )
        r._outputs = _Shared()
        _runners[rows] = r
    return _runners[rows]


def _clear_behind(rows: int, live) -> None:
    """The bucket's static inputs are zero behind the live rows. The runner writes the live rows
    only: what a longer step left is cleared at the first layer of a shorter one, five to seven
    small fills; the step's other layers find nothing to do."""
    n = live[0].shape[0]
    shapes = tuple(
        (t.dtype, t.shape[1:]) for t in live
    )  # the runner's own name for this set
    was = _filled.get((rows, shapes), 0)
    if was > n:
        for t in _runner(rows)._static.get(
            shapes, ()
        ):  # none yet where its first step failed
            t[n:was].zero_()
    _filled[rows, shapes] = n


def _replay(layer, rows, ids, ids_global, forward_batch):
    """The half from this step's bucket. The first step of a size records its bucket and every
    larger one that is missing, largest first: all ranks together (the runner's barriers)."""
    n = rows[0].shape[0]
    size = bucket(n)
    live = [*rows, *(t for t in (ids, ids_global) if t is not None)]

    def body(inputs, batch):
        more = list(inputs[5:])
        a = more.pop(0) if ids is not None else None
        b = more.pop(0) if ids_global is not None else None
        return _moe(layer, inputs[:5], a, b, batch)

    key, out = (layer.layer_id, ids is not None, ids_global is not None), None
    for r in reversed(ROWS):
        if r < size:
            break
        if r == size or (r, key) not in _have:
            _clear_behind(r, live)
            out = _runner(r).run(
                key=key,
                live=live,
                forward_batch=forward_batch,
                body=body,
                context=lambda batch: nullcontext(),
            )
            _have.add((r, key))
    if size not in _used:
        _used.add(size)
        _LOGGER.info(
            "DSV4.1 prefill MoE half: bucket %d in use, first at %d rows", size, n
        )
    return out


def _layer(
    orig,
    layer,
    positions,
    hidden_states,
    input_ids,
    forward_batch,
    input_ids_global,
    prev_pre,
    pending_post,
    defer_post,
):
    global _step
    i = layer.layer_id
    ours = 0 <= i < _model.late_layer_start and _model.layers[i] is layer
    if ours and i == 0:
        # decided anew at every layer 0: nothing of a step that ended early is left
        _step = None
        if hidden_states is not None:
            _step = _choose(hidden_states.shape[0], positions, forward_batch)
    step = _step
    if (
        not ours
        or step is None
        or step.batch is not forward_batch
        or positions.shape[-1] != step.rows
    ):
        return orig(
            layer,
            positions=positions,
            hidden_states=hidden_states,
            input_ids=input_ids,
            forward_batch=forward_batch,
            input_ids_global=input_ids_global,
            prev_pre=prev_pre,
            pending_post=pending_post,
            defer_post=defer_post,
        )
    try:
        rows = _attention(
            layer, positions, hidden_states, forward_batch, prev_pre, pending_post
        )
        del hidden_states, pending_post
        x, residual, pre, post, comb = _replay(
            layer, rows, input_ids, input_ids_global, forward_batch
        )
    except BaseException:
        _step = None
        raise
    if i + 1 == _model.late_layer_start:
        _step = None  # the batch is SGLang's to free
    if defer_post:
        return None, pre, (x, residual, post, comb)
    # Read by Engram or a DSpark capture: SGLang's launch into a tensor of its own. ``pre`` lives
    # until the next attention half only, as it does with a pending post.
    return layer.hc_post(x, residual, post, comb), pre, None


def install(model) -> None:
    """On the target (DeepseekV4ForCausalLM), before any forward. Collective."""
    global _ps, _model
    from sgl_amd_mono.deepseek_v41.glue import _on_every_rank, route

    if _model is not None:
        raise RuntimeError("the prefill's MoE half is bound to a target already")
    try:
        why = _unfit(model.model)
    except Exception as e:  # noqa: BLE001 (another SGLang than the one this was written for)
        why = f"{type(e).__name__}: {e}"
    if not _on_every_rank(why is None):
        _LOGGER.warning(
            "DSV4.1 prefill MoE half: REFUSED, SGLang's path stays: %s",
            why or "another rank refuses",
        )
        return
    _ps, _model = importlib.import_module(STAGE), model.model
    route(_ps, WRAPPED, _layer)
    _LOGGER.info(
        "DSV4.1 prefill MoE half: active for layers 0-%d at %d to %d rows, buckets %s",
        _model.late_layer_start - 1,
        LEAST,
        ROWS[-1],
        ROWS,
    )
