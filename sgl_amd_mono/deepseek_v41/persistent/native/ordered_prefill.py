# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 TP4 text prefill: a token's routing and expert sum bit for bit the same on every
rank and in every run, which aiter's atomic epilogues do not give.

router  the BF16 router GEMM without split-K where aiter's tuned one has it.
sum     the experts' second GEMM keeps one row per route,
and the seven BF16 rows are added in slot order.

``install`` wraps, on the model it is given, each MoE's and each gate's ``forward`` (nothing of
SGLang's classes), and aiter's ``fused_moe``, which takes the ordered sum only inside such a
forward. aiter's own ``deterministic=True`` also sums in order, with one K split for every size:
what it costs here is not measured."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache, partial, wraps

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "DeepseekV2MoE.forward(forward_batch)",
        "MoEGate",
        "rocm_router_max_tokens",
        "tiny_router_gemm_max_tokens",
        "is_deepseek_v4",
        "is_nextn",
        "is_hash",
        "tp_size",
        "moe_ep_size",
    ),
    "srt/layers/moe/moe_runner/aiter.py": ("fused_moe",),
    "srt/utils/aiter.py": ("use_aiter_gfx95",),
    "srt/model_executor/forward_batch_info.py": (
        "contains_image_inputs",
        "forward_mode",
    ),
    "srt/runtime_context.py": ("get_exec", "get_parallel"),
}


logger = logging.getLogger(__name__)

_EXPERTS, _DIM, _TOPK = 384, 5120, 7
# Whether the MoE forward under way is one of ours (scope)
_active: ContextVar[bool] = ContextVar("dsv41_ordered_prefill", default=False)


def _serves(moe) -> bool:
    from sglang.srt.utils.aiter import use_aiter_gfx95

    config = moe.config
    return bool(
        use_aiter_gfx95()
        and moe.is_deepseek_v4
        and not moe.is_nextn
        and not moe.is_hash
        and getattr(config, "model_type", None) == "deepseek_v41"
        and moe.tp_size == 4
        and moe.moe_ep_size == 1
        and (config.n_routed_experts, config.hidden_size) == (_EXPERTS, _DIM)
    )


@contextmanager
def scope(moe, forward_batch):
    """Around a DeepseekV2MoE's forward: arms router_logits and run for a text prefill."""
    if (
        forward_batch is None
        or forward_batch.forward_mode.name != "EXTEND"
        or not _serves(moe)
        or forward_batch.contains_image_inputs()
    ):
        yield
        return
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


@lru_cache(maxsize=512)
def _atomic_bf16_router(rows: int) -> bool:
    # Mirrors the tuned dispatcher. The FT BF16 split-K epilogue uses packed atomic
    # adds: different ranks may round different partial sums.
    from aiter.tuned_gemm import get_GEMM_A16W16_config

    bf16 = str(torch.bfloat16)
    config = get_GEMM_A16W16_config(rows, _EXPERTS, _DIM, False, bf16, bf16)
    return config["libtype"] == "flydsl" and int(config.get("splitK") or 1) > 1


def router_logits(gate, hidden_states: torch.Tensor):
    """The router logits of an armed forward whose tuned GEMM would add atomically, or None."""
    from sglang.srt.runtime_context import get_exec

    rows = hidden_states.shape[0]
    if (
        not _active.get()
        or rows <= max(gate.rocm_router_max_tokens, gate.tiny_router_gemm_max_tokens)
        or not hidden_states.dtype == gate.weight.dtype == torch.bfloat16
        or get_exec().deterministic.enable_deterministic_inference
        or not _atomic_bf16_router(rows)
    ):
        return None
    _announce("router: BF16 linear", "in place of split-K")
    return F.linear(hidden_states, gate.weight)


@triton.jit
def _ordered7(slots, out, BLOCK: tl.constexpr):
    # H=5120. One row stays in one program's token throughout all seven adds.
    tile = tl.program_id(0)
    row = tile // (5120 // BLOCK)
    col = tile % (5120 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(7):
        term = tl.load(slots + (row * 7 + k) * 5120 + col)
        acc = (acc + term.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(out + row * 5120 + col, acc)


@lru_cache(maxsize=32)
def _announce(what: str, detail: str) -> None:
    from sglang.srt.runtime_context import get_parallel

    logger.info(
        "DSV41 prefill %s, TP rank %d, %s", what, get_parallel().tp_rank, detail
    )


def _down(mid, w1, w2, sorted_ids, expert_ids, valid, out, topk, *, op, cfg, **kwargs):
    """aiter's stage-2 call ``op`` with the reduction taken out and done in order."""
    from aiter.fused_moe import _get_padding_for_flydsl
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage2

    if (
        mid.ndim != 3
        or mid.shape[:2] != (out.shape[0], _TOPK)
        or topk != _TOPK
        or out.shape[1] != _DIM
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or kwargs.get("sorted_weights") is None
        or kwargs.get("expert_mask") is not None
        or kwargs.get("bias2") is not None
    ):
        return op(mid, w1, w2, sorted_ids, expert_ids, valid, out, topk, **kwargs)
    args = {**op.keywords, **kwargs}
    sort_block_m = cfg.get("sort_block_m", 0) or cfg["tile_m"]
    if args.get("block_m") is not None and int(args["block_m"]) != sort_block_m:
        raise RuntimeError("DSV41 prefill sum: dispatcher sort block mismatch")
    inter_pad, model_pad = _get_padding_for_flydsl(
        args.get("inter_dim_pad", 0), args.get("model_dim_pad", 0), None
    )
    slots = flydsl_moe_stage2(
        inter_states=mid,
        w2=w2,
        sorted_token_ids=sorted_ids,
        sorted_expert_ids=expert_ids,
        num_valid_ids=valid,
        topk=topk,
        tile_m=cfg["tile_m"],
        tile_n=cfg["tile_n"],
        tile_k=cfg["tile_k"],
        a_dtype=cfg["a_dtype"],
        b_dtype=cfg["b_dtype"],
        out_dtype=cfg["out_dtype"],
        mode=cfg.get("mode", "atomic"),
        return_per_slot=True,
        w2_scale=args.get("w2_scale"),
        a2_scale=args.get("a2_scale"),
        sorted_weights=args["sorted_weights"],
        sort_block_m=cfg.get("sort_block_m", 0),
        waves_per_eu=cfg.get("waves_per_eu"),
        use_async_copy=cfg.get("use_async_copy", False),
        cu_num_mul=cfg.get("cu_num_mul", 1),
        b_nt=cfg.get("b_nt", 0),
        persist=cfg.get("persist"),
        inter_dim_pad=inter_pad,
        model_dim_pad=model_pad,
        xcd_swizzle=cfg.get("xcd_swizzle", 0),
    )
    assert slots.shape == (out.shape[0], _TOPK, _DIM) and slots.is_contiguous()
    assert slots.dtype == out.dtype
    _ordered7[(out.shape[0] * 5,)](slots, out, BLOCK=1024, num_warps=4)
    _announce("sum: BF16 slot 0..6", args["kernelName"])
    return out


def _ordered_metadata(meta):
    from aiter.fused_moe import _flydsl_stage2_wrapper
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    op = meta.stage2
    if (
        meta.run_1stage
        or meta.output_aux
        or meta.full_impl is not None
        or getattr(op, "func", None) is not _flydsl_stage2_wrapper
    ):
        return meta
    cfg = get_flydsl_kernel_params(op.keywords.get("kernelName", ""))
    if (
        not cfg
        or cfg.get("mode", "atomic") != "atomic"
        or (cfg["a_dtype"], cfg["b_dtype"], cfg["out_dtype"]) != ("fp8", "fp4", "bf16")
    ):
        return meta
    return replace(meta, stage2=partial(_down, op=op, cfg=cfg))


# Calls that are not the plain one: aiter's own entry takes them.
_OTHER_CALLS = ("expert_mask", "num_local_tokens", "stage2_scatter", "deterministic")
_FHMOE_KEYS = ("shared_w1", "shared_expert_id", "no_combine", "splitk", "clamp_shared")


def run(fused_moe, **kwargs):
    """``fused_moe(**kwargs)``, with the ordered sum in an armed forward."""
    if (
        not _active.get()
        or kwargs["topk_ids"].shape[1] != _TOPK
        or tuple(kwargs["w2"].shape[:2]) != (_EXPERTS + 1, _DIM)
        or any(kwargs.get(k) is not None for k in _OTHER_CALLS)
        or kwargs.get("doweight_stage1")
        or kwargs.get("quant_dtype_a") != torch.float8_e4m3fn
        or any(k in kwargs for k in _FHMOE_KEYS)
    ):
        return fused_moe(**kwargs)
    # The conversions of aiter's public entry for an ordinary (non-FHMoE) call.
    from aiter.fused_moe import _fused_moe_impl

    for k in ("activation", "quant_type", "quant_type_a"):
        if kwargs.get(k) is not None:
            kwargs[k] = kwargs[k].value
    kwargs["block_size_M"] = kwargs.get("block_size_M") or -1
    return _fused_moe_impl(**kwargs, _metadata_transform=_ordered_metadata)


def install(model) -> None:
    """Before any forward of the target ``model`` (DeepseekV4ForCausalLM)."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    def armed(moe, forward, hidden_states, forward_batch=None, *args, **kwargs):
        with scope(moe, forward_batch):
            return forward(hidden_states, forward_batch, *args, **kwargs)

    def route(gate, forward, hidden_states, *args, **kwargs):
        logits = router_logits(gate, hidden_states)
        return forward(hidden_states, *args, **kwargs) if logits is None else logits

    for layer in model.model.layers:
        moe = layer.mlp
        if isinstance(moe, DeepseekV2MoE) and _serves(moe):
            moe.forward = partial(armed, moe, moe.forward)
            moe.gate.forward = partial(route, moe.gate, moe.gate.forward)
    # SGLang's MoE runner takes the function from this module at each call
    from importlib import import_module

    home = import_module("aiter.fused_moe")

    orig = home.fused_moe

    @wraps(orig)
    def summed(*args, **kwargs):
        return orig(*args, **kwargs) if args else run(orig, **kwargs)

    home.fused_moe = summed
