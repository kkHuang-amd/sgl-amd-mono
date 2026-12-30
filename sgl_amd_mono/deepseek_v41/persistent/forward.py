# SPDX-License-Identifier: Apache-2.0
"""The target's forward on the persistent kernels: which launch runs which layer of a routed step.

A step takes and returns what ``DeepseekV4ForCausalLM.forward`` does. A verify step of 6, 12, 24 or 48 rows runs its
layers through ``native`` (``_launch``); an index layer whose context is short enough to be scored whole runs K1 and K2 of
``gfx950/layer.py``. Those keep the contract of ``deepseek_v41/gfx950``: K1 writes the step's SWA KV records and K2's key
table, K2 reads them, and a launch boundary is the device-wide release between the two. From 12 rows a step is token
parallel (``gfx950/token_par.py``): a rank's residual and mix rows past its own are stale, so after the last layer one
all-gather brings every row of the residual, the last pre and the DSpark captures from its owner.

The kernels read SGLang's weights in place except the copies logged at startup. Pad rows write KV slot 0, the reserved
dummy slot, as the normal path does."""

from __future__ import annotations

import logging
import struct
from typing import Any, NamedTuple

import msgspec
import torch

from sgl_amd_mono.deepseek_v41.config import HF_CONFIG
from sgl_amd_mono.deepseek_v41.persistent import fused
from sgl_amd_mono.deepseek_v41.spec import (
    _SHARED,
    FULL_EMBEDDING,
    MAX_ROWS,
    _boundary_out,
    _codes,
    _covered_layers,
    _index_query,
    _iq_readable,
    _keep,
    _longest_context,
    embed,
    shuffled_layout,
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "tokens_per_request",
    ),
    "kernels/ops/attention/dsv4/__init__.py": ("topk_transform_paged_aot",),
    "kernels/ops/attention/dsv4/topk.py": (
        "topk_transform_paged_aot(scores)",
        "topk_transform_paged_aot(seq_lens)",
        "topk_transform_paged_aot(page_tables)",
        "topk_transform_paged_aot(out_page_indices)",
        "topk_transform_paged_aot(page_size)",
        "topk_transform_paged_aot(out_raw_indices)",
    ),
    "kernels/ops/layernorm/mhc.py": (
        "hc_broadcast",
        "mhc_combine",
    ),
    "kernels/ops/layernorm/mhc_boundary_hip.py": ("tensors",),
    "srt/arg_groups/fields/*.py": (
        "speculative_num_draft_tokens",
        "speculative_algorithm",
        "disaggregation_mode",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "forward_low_ratio_sources(layer)",
        "forward_low_ratio_sources(x)",
        "forward_low_ratio_sources(q_lora)",
        "forward_low_ratio_sources(positions)",
        "forward_low_ratio_sources(forward_batch)",
        "forward_low_ratio_sources(run_indexer)",
        "read_ragged_verify_mode",
        "RaggedVerifyMode",
        "is_dspark_draft",
        "speculative_num_draft_tokens",
        "tail_source_kv_layer_id",
        "core_metadata",
        "low_ratio_req_indices",
        "raw_out_loc",
        "c2_out_loc",
    ),
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        "forward_low_ratio_sources",
        "forward_metadata",
        "core_attn_metadata",
        "get_swa_out_cache_loc",
        "swa_page_indices",
        "swa_topk_lengths",
        "sparse_page_indices",
        "sparse_topk_lengths",
        "low_ratio_indexer_metadata",
        "sparse_raw_indices",
        "drop_folded_sparse_indices",
    ),
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_are_identity(backend)",
        "low_ratio_decode_rows_are_identity(forward_batch)",
        "low_ratio_decode_rows_are_identity(ratio)",
        "low_ratio_decode_rows_fit_candidate_span",
        "low_ratio_decode_rows_fit_candidate_span(backend)",
        "low_ratio_decode_rows_fit_candidate_span(forward_batch)",
    ),
    "srt/layers/attention/dsv4/metadata.py": (
        "page_table",
        "compressed_seq_lens",
        "compressed_page_size",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": (
        "is_candidate_source",
        "uses_candidates",
        "wq_b",
        "weights_proj",
        "head_weight_scale",
        "use_fused_gate",
        "use_fused_compress",
        "wkv_gate",
        "owns_k",
        "wk",
        "k_norm",
    ),
    "srt/layers/quantization/fp8.py": (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        '"w2_weight_scale_inv"',
    ),
    "srt/layers/quantization/fp8_hip.py": ("mxfp8_aiter_preshuffled",),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "get_attn_tp_context",
        "maybe_input_scattered",
    ),
    "srt/layers/logits_processor.py": ("forward(hidden_states_before_norm)",),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "get_swa_raw_buffer",
        "get_swa_key_page_size",
        "get_extra_key_buffer",
        "get_extra_key_page_size",
        "get_index_k_fp4_payload_buffer",
        "get_index_k_fp4_scale_buffer",
        "low_ratio_index_k_is_split",
        "get_index_k_page_size",
        "get_attention_compress_states",
        "ring_size",
        "uniform_fp8",
        "get_extra_key_layout",
        "low_ratio_index_k_page8",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/layers/engram.py": (
        "layer_hash_index",
        "image_token_id",
        "forward(cp_all_tokens)",
        "Engram.forward(input_ids)",
        "engram_gate",
        "engram_gate(input_ids)",
        "engram_gate(image_token_id)",
        "embed",
        "wkv",
        "q_weight",
        "k_weight",
        "eps",
        "clamp_value",
        "_shared",
        "_table_ptrs",
        "row_start",
        "rows",
        "tp_size",
        "dim",
    ),
    "kernels/ops/embeddings/engram_gather.py": ("engram_gather",),
    "kernels/ops/quantization/fp4_fake_quant.py": ("FP8_BLOCK_SIZE",),
    "srt/models/deepseek_v2.py": (
        "experts",
        "gate",
        "e_score_correction_bias",
        "forward_normal",
    ),
    "srt/models/deepseek_v4.py": (
        "prepare_language_model_inputs",
        "logits_processor",
        "lm_head",
        "capture_aux_hidden_states",
        "model",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "embed_tokens",
        "hc_mult",
        "norm",
        "start_layer",
        "end_layer",
        "engram_hasher",
        '"freqs_cis_c4"',
        '"freqs_cis_c128"',
        "layers",
        "config",
        "dspark_layers_to_capture",
        "self_attn",
        "mlp",
        "engram",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
        "hc_post",
        "compressor",
        "indexer",
        "fuse_wqa_wkv",
        "wqkv_a",
        "wq_b",
        "wo_a",
        "wo_b",
        "q_norm",
        "kv_norm",
        "freqs_cis",
        "attn_sink",
        "compress_ratio",
    ),
    "kernels/ops/gemm/mxfp8_aiter_gfx95.py": (
        "aiter_mxfp8_blockscaled_linear",
        "aiter_mxfp8_blockscaled_linear(weight_preshuffled)",
        "aiter_mxfp8_blockscaled_linear(input_scale)",
        "aiter_preshuffle_supported",
    ),
    "srt/layers/quantization/fp8_hip.py": (
        '"weight_scale_mx_e8m0"',
        "mxfp8_aiter_preshuffled",
    ),
    "srt/layers/quantization/fp8.py": ("block_fp8_mxfp8_ready",),
    "srt/distributed/parallel_state.py": (
        "get_tp_group",
        "all_gather(dim)",
        "inplace_all_reduce",
        "outplace_all_reduce",
        "outplace_all_reduce(outplace_all_reduce_method)",
        "ca_comm",
        "unique_name",
    ),
    "srt/runtime_context.py": (
        "get_disagg",
        "get_memory",
        "get_schedule",
        "get_parallel",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
        "get_spec",
    ),
    "kernels/ops/attention/dsv4/kv_layout.py": ("KVLayout",),
    "srt/speculative/ragged_verify.py": ("COMPACT",),
    "srt/mem_cache/deepseek_v4_compress_state.py": (
        "kv_score_buffer",
        "kv_score",
    ),
    "srt/model_executor/forward_batch_info.py": ("encoder_swa_replay",),
}


logger = logging.getLogger(__name__)


# (freqs_cis, table) pairs per process, so the target and the draft share equal tables
ROPE_TABLES: list = []


class _Layer(msgspec.Struct):
    """One covered layer: its module and weights, and its caches (bound at the
    layer's first launch)."""

    i: int
    module: Any
    ffn: Any  # FFNWeights
    k1: Any = None  # K1Weights
    k2: Any = None  # K2Weights
    ratio: int = 0  # the compress ratio: which sparse key table K1 reads (0: none)
    # an index source: SGLang's compressor and indexer run between K1 and K2
    index: bool = False
    swa: Any = None  # the SWA cache, uint8 [pages, page bytes]
    swa_block: int = 0
    comp: Any = None  # the compressed cache, the same layout
    comp_block: int = 0
    plane: Any = None  # an indexer's FP4 index plane: (payload, scales)
    # a KV source's ratio-2 compressor, for K1's (``_comp_args``): its tensors, or None
    cw: Any = None


def _weights(copies: dict, tables: list, layer, i: int) -> _Layer:
    """Layer i's tensors as the launches read them."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.deepseek_v41.gfx950.weights import (
        mxfp8_exact,
        rope_table,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.plan import (
        Dims,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import (
        FFNWeights,
        K1Weights,
        K2Weights,
    )

    p, a, moe = get_parallel(), layer.self_attn, layer.mlp
    d, e, u8, e4m3 = Dims(p.tp_size), moe.experts, torch.uint8, torch.float8_e4m3fn
    n = moe.gate.weight.shape[0]  # the routed experts, before a fused shared one

    def gate_up(kind):
        parts = [copies.pop(("shared expert fp8", i, q, kind)) for q in _SHARED[:2]]
        return _keep(copies, torch.cat(parts), "shared expert fp8", i, "gate_up", kind)

    def down(kind):
        return copies["shared expert fp8", i, "down_proj", kind]

    ffn = FFNWeights(
        hc_ffn_fn=layer.hc_ffn_fn,
        hc_ffn_scale=layer.hc_ffn_scale,
        hc_ffn_base=layer.hc_ffn_base,
        ffn_norm=layer.post_attention_layernorm.weight,
        gate_w=moe.gate.weight,
        bias=_keep(
            copies, moe.gate.e_score_correction_bias.float(), "f32 router bias", i
        ),
        w13=e.w13_weight[:n],
        w13_s=e.w13_weight_scale_inv.view(u8)[: n * e.w13_weight.shape[1]],
        w2=e.w2_weight[:n],
        w2_s=e.w2_weight_scale_inv.view(u8)[: n * e.w2_weight.shape[1]],
        sgu=gate_up("weight").view(e4m3),
        sgu_s=gate_up("scale"),
        sw2=down("weight").view(e4m3),
        sw2_s=down("scale"),
    )
    ffn.check(p.tp_size, n)
    L = _Layer(i, layer, ffn)
    if a.fuse_wqa_wkv:
        wqkv, wqkv_s = a.wqkv_a.weight, _codes(copies, i, "wqkv_a", a.wqkv_a)
    else:  # the DSpark draft's wq_a and wkv as K1's one weight (a copy)
        u8 = [lin.weight.view(torch.uint8) for lin in (a.wq_a, a.wkv)]
        wqkv = _keep(copies, torch.cat(u8).view(a.wq_a.weight.dtype), "wqkv fp8", i)
        wqkv_s = _keep(
            copies,
            torch.cat(
                [
                    _codes({}, i, n_, lin)
                    for n_, lin in (("wq_a", a.wq_a), ("wkv", a.wkv))
                ]
            ),
            "e8m0 scale codes",
            i,
            "wqkv",
        )
    cos_sin = rope_table(a.freqs_cis, tables)
    L.k1 = K1Weights(
        hc_fn=layer.hc_attn_fn,
        hc_scale=layer.hc_attn_scale,
        hc_base=layer.hc_attn_base,
        norm=layer.input_layernorm.weight,
        wqkv=wqkv,
        wqkv_s=wqkv_s,
        q_norm=a.q_norm.weight,
        kv_norm=a.kv_norm.weight,
        wqb=a.wq_b.weight,
        wqb_s=_codes(copies, i, "wq_b", a.wq_b),
        cos_sin=cos_sin,
    )
    ix = getattr(a, "indexer", None)
    if ix is not None and _iq_readable(a):
        L.k1.iq_w = ix.wq_b.weight
        L.k1.iq_ws = _codes(copies, i, "index wq_b", ix.wq_b)
        L.k1.iw_w = ix.weights_proj.weight
        L.k1.iw_scale = float(ix.head_weight_scale)
    L.k1.check(d)
    if a.wo_a.weight.dtype == e4m3:
        woa, woa_s = a.wo_a.weight, _codes(copies, i, "wo_a", a.wo_a)
    else:  # SGLang dequantized the checkpoint's FP8 wo_a to bf16 at load
        woa, woa_s = mxfp8_exact(
            a.wo_a.weight.reshape(d.groups * 1024, d.group_k), f"layer {i} wo_a"
        )
        _keep(copies, woa, "wo_a mxfp8", i, "weight")
        _keep(copies, woa_s, "wo_a mxfp8", i, "scale")
    sink = a.attn_sink.detach()[p.tp_rank * d.heads : (p.tp_rank + 1) * d.heads]
    L.k2 = K2Weights(
        woa=woa,
        woa_s=woa_s,
        wob=a.wo_b.weight,
        wob_s=_codes(copies, i, "wo_b", a.wo_b),
        sink=_keep(copies, sink.float().contiguous(), "f32 attention sinks", i),
        cos_sin=cos_sin,
    )
    L.k2.check(d)
    L.ratio = a.compress_ratio
    # the DSpark draft's window-only attention has neither
    L.index = (
        getattr(a, "compressor", None) is not None
        or getattr(a, "indexer", None) is not None
    )
    L.cw = _comp_weights(a, i)
    return L


def _comp_weights(a, i: int) -> dict | None:
    """A ratio-2 KV source's compressor tensors as K1 reads them (in place), or None
    where K1 cannot run it (SGLang's then runs between K1 and K2)."""
    comp, ix = getattr(a, "compressor", None), getattr(a, "indexer", None)
    if not (
        comp is not None
        and a.compress_ratio == 2
        and getattr(comp, "use_fused_gate", False)
        and getattr(comp, "use_fused_compress", False)
    ):
        return None
    bf = torch.bfloat16
    # the real / imag interleaved view SGLang's c2 reads (a view: freqs_cis is contiguous)
    freqs = torch.view_as_real(a.freqs_cis).flatten(-2)
    out = dict(
        w=comp.wkv_gate.weight, nw=comp.norm.weight, eps=float(comp.norm.eps),
        freqs=freqs,
    )  # fmt: skip
    want = {"w": ((1024, 5120), bf), "nw": ((512,), bf), "freqs": (None, torch.float32)}
    if ix is not None and ix.owns_k:
        out |= dict(wk=ix.wk.weight, kn=ix.k_norm.weight, keps=float(ix.k_norm.eps))
        want |= {"wk": ((128, 512), bf), "kn": ((128,), bf)}
    for name, (shape, dtype) in want.items():
        t = out[name]
        if not (
            t.dtype == dtype
            and t.is_contiguous()
            and (shape is None or tuple(t.shape) == shape)
            and (shape is not None or t.shape[-1] == 64)
        ):
            logger.warning(
                "monokernel: layer %d keeps SGLang's compressor: %s %s %s",
                i, name, tuple(t.shape), t.dtype,
            )  # fmt: skip
            return None
    return out


# the widest step (rows) a TP size splits Engram's wkv
# at; past it the slices' GEMMs plus the all-gather cost more than the whole GEMM (MI355X)
ENGRAM_SPLIT_ROWS = {2: 12, 4: 24}
# ... and the widest (rows, all Engram layers) it takes in one GEMM, a TP size
ENGRAM_ONE_GEMM_ROWS = {4: 12}
# the widest step (rows, not token
# parallel) whose Engram projections run in earlier layers' K2 (``stages.engram``), a TP
# size; TP2 projects 78 MB a rank there, longer than the CTAs' idle window
ENGRAM_HOST_ROWS = {4: 6}


class _Hosted(NamedTuple):
    """An Engram layer's kv a host layer's K2 pushed to EKV slot ``slot``."""

    slot: int


def _launch(
    runner,
    L,
    plan,
    positions,
    forward_batch,
    pending_post,
    prev_pre,
    capture=None,
    tok_par=False,
):
    """K1, then K2, of layer ``L``: the previous layer's pending post (x, residual,
    post, comb) and pre in; K2's (x, residual, post, comb, pre) out, this layer's
    post pending. With no post owed (x None) the residual arrives settled: the
    first layer's broadcast embedding (no pre: copy 0), an Engram layer's
    residual, or a draft stage's input."""
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import SLOT_DTYPES

    x, residual, post, comb = pending_post
    if L.swa is None:  # the layer's caches, at its first launch
        pool = get_token_to_kv_pool()
        L.swa, L.swa_block = pool.get_swa_raw_buffer(L.i), pool.get_swa_key_page_size()
        if L.ratio:
            # SGLang types the compressed cache as e4m3; K2 addresses its records' bytes
            L.comp = pool.get_extra_key_buffer(L.i).view(torch.uint8)
            L.comp_block = pool.get_extra_key_page_size(L.i)
    backend, M = get_attn_backend(), residual.shape[0]
    if "k1" not in plan.state:
        # the forward's first K1 converts them where needed; a graph records the copies
        slot = backend.get_swa_out_cache_loc(forward_batch)[:M]
        if not (slot.dtype in SLOT_DTYPES and slot.is_contiguous()):
            slot = slot.long().contiguous()
        plan.state["k1"] = (positions[:M].long().contiguous(), slot)
    pos, slot = plan.state["k1"]
    md = backend.forward_metadata.core_attn_metadata
    if L.ratio:  # the top-k of the layer's index source (its own, after K1)
        topk = (md.sparse_page_indices(L.ratio), md.sparse_topk_lengths(L.ratio))
    else:
        topk = (runner.no_topk, runner.no_topk_lens)
    keys = (md.swa_page_indices, md.swa_topk_lengths, *topk)
    if x is None:
        residual = residual.contiguous()  # the broadcast embedding may be a view
        if prev_pre is None:
            prev_pre = runner.first_pre[:M]
    if M == 6 and not tok_par and L.i in (0, 1):
        from .native.initial import dispatch as first

        return first(runner, L, plan, keys, slot, pos, pending_post, prev_pre)
    if M in (5, 10, 20, 40) and L.i in (0, 1, 2):
        from .native.draft_unit import dispatch as draft_stage

        return draft_stage(runner, L, keys, slot, pos, pending_post, prev_pre)
    if (M == 6 and not tok_par) or (M in (12, 24, 48) and tok_par):
        from .native.publish import INDICES, SPAN, dispatch, select_mode, split

        if M == 6:
            if L.i == 3:
                select_mode(runner, backend, forward_batch)
            if L.i in INDICES and (ri := split(runner)) is not None:
                return ri.run(runner, L, backend, keys, slot, pos)
        if M > 6 and L.i in (0, 1, 2, 8, 14, 20):
            from .native.publish import wide_first

            if (
                wx := wide_first(runner, plan, L, backend, forward_batch, M, tok_par)
            ) is not None:
                return wx.lead(
                    runner, L, plan, backend, keys, slot, pos, pending_post, prev_pre
                )
        if M > 6 and L.i in (24, 28, 32, 36):
            from .native.publish import wide_select

            if (
                wx := wide_select(runner, plan, L, backend, forward_batch, M)
            ) is not None:
                return wx.run(runner, L, plan, backend, keys, slot, pos)
        if L.i in SPAN:
            return dispatch(
                runner, L, plan, pos, slot, keys, pending_post, prev_pre, capture
            )
    comp = _comp_args(runner, L, plan, backend, forward_batch, M, tok_par)
    if M == 6 and not tok_par and L.i in (2, 8, 14) and not backend.is_dspark_draft:
        from .native.c2_live import dispatch as full

        return full(
            runner, L, plan, backend, keys, slot, pos, pending_post, prev_pre, comp
        )
    runner.k1(
        L.k1, x, residual, post, comb, prev_pre, pos, slot, L.swa, L.swa_block,
        keys, index=L.index, tok_par=tok_par,
        aux=None if capture is None else capture(L, M), comp=comp,
    )  # fmt: skip
    isel = exchange_raw = address = None
    host = plan.state.get("engram_host", {}).get(L.i)
    if L.index:
        isel = _select(
            runner=runner, L=L, plan=plan, backend=backend, positions=positions,
            pos=pos, forward_batch=forward_batch, M=M, comp_done=comp is not None,
            exchange_page=keys[2] if tok_par and host is None and L.comp is not None else None,
            direct_page=keys[2] if host is None and L.comp is not None and M in (6,12,24) else None,
        )  # fmt: skip
        from .gfx950.addr_flow import Ticket

        if isinstance(isel, Ticket):
            address, isel = isel, None
            if M == 24:
                exchange_raw = address.raw
        elif isinstance(isel, torch.Tensor):
            exchange_raw, isel = isel, None
    # K2 reads K1's outputs from the runner's buffers
    return runner.k2(
        L.k2, L.ffn, M, pos, L.swa, L.swa_block, L.comp, L.comp_block,
        slot=slot, keys=keys, index=L.index, tok_par=tok_par,
        host=host, isel=isel, exchange_raw=exchange_raw, address=address,
    )  # fmt: skip


def _f32_bits(v: float) -> int:
    return struct.unpack("<i", struct.pack("<f", v))[0]


def _comp_args(runner, L, plan, backend, forward_batch, M, tok_par):
    """K1's compressor of a ratio-2 KV source (``attention.compressor``): (rows a
    request, owns_k, ``layer.COMP_ARGS*``), or None where SGLang's runs after K1 --
    as ``_low_ratio_compress`` dispatches, its fused kernels on a decode or a static
    verify step only."""
    if L.cw is None or not runner.comp_on:
        return None
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    mode, per_req = forward_batch.forward_mode, plan.key.tokens_per_request
    if mode.is_decode():
        ok = per_req == 1
    else:
        ok = (
            mode.is_target_verify()
            and not backend.is_dspark_draft
            and read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT
            and backend.speculative_num_draft_tokens == per_req > 1
            and M == forward_batch.batch_size * per_req
        )
    meta = backend.forward_metadata
    req = getattr(meta, "low_ratio_req_indices", None)
    if not (
        ok
        and L.i != backend.tail_source_kv_layer_id
        and not forward_batch.encoder_swa_replay
        and req is not None
        and req.shape[0] >= M
        and req.dtype == torch.int64
        and runner.comp_ok(M, per_req, tok_par, L.k1.iq_w is not None)
    ):
        return None
    key = ("comp", L.i)
    if key not in plan.state:
        plan.state[key] = _comp_bind(L, meta, req, get_token_to_kv_pool())
    bound = plan.state[key]
    if bound is None:
        return None
    return (per_req, "wk" in L.cw, bound)


def _comp_bind(L, meta, req, pool):
    """``_comp_args``' pointers of one step: SGLang's ring, V4 pool, split index plane
    and the step's rows; None where the caches are not the layouts K1 writes."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import slot_words

    core, cw = meta.core_metadata, L.cw
    raw, iloc = core.raw_out_loc, core.c2_out_loc
    state = pool.get_attention_compress_states(L.i)
    ring = state.kv_score_buffer.kv_score
    reasons = []
    if pool.uniform_fp8 or pool.get_extra_key_layout(L.i) != KVLayout.V4:
        reasons.append("the compressed cache is not V4")
    if not (
        ring.dtype == torch.float32 and ring.is_contiguous() and ring.shape[-1] == 1024
    ):
        reasons.append(f"a ring of {tuple(ring.shape)} {ring.dtype}")
    if (
        iloc is None
        or iloc.dtype != torch.int64
        or raw is None
        or not raw.is_contiguous()
    ):
        reasons.append("no int64 c2_out_loc / raw_out_loc")
    wk = cw.get("wk")
    if wk is not None and not (
        pool.low_ratio_index_k_is_split(L.i)
        and not pool.low_ratio_index_k_page8(L.i)
        and pool.get_index_k_page_size(L.ratio) == 64
    ):
        reasons.append("the index keys are not in the 64-row split FP4 plane")
    if reasons:
        logger.warning(
            "monokernel: layer %d keeps SGLang's compressor: %s",
            L.i,
            "; ".join(reasons),
        )
        return None
    pay = scale = None
    if wk is not None:
        pay = pool.get_index_k_fp4_payload_buffer(L.i).view(torch.uint8)
        scale = pool.get_index_k_fp4_scale_buffer(L.i)
    ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    return (
        cw["w"].data_ptr(), cw["nw"].data_ptr(), cw["freqs"].data_ptr(), req.data_ptr(),
        raw.data_ptr(), iloc.data_ptr(), ring.data_ptr(), L.comp.data_ptr(),
        L.comp.stride(0), ptr(wk), ptr(cw.get("kn")), ptr(pay), ptr(scale),
        slot_words(raw), int(state.ring_size), L.comp_block, _f32_bits(cw["eps"]),
        _f32_bits(cw.get("keps", 0.0)),
    )  # fmt: skip


def _select(
    *,
    runner,
    L,
    plan,
    backend,
    positions,
    pos,
    forward_batch,
    M,
    comp_done=False,
    exchange_page=None,
    direct_page=None,
) -> tuple | torch.Tensor | None:
    """An index source between K1 and K2; K2's in-layer selection arguments where K2 selects
    (a FULL step, ``DSV41MonoRunner.isel_bound``), the raw tensor for a split exchange
    performed by the immediately following K2, else None.

    A KV source's compressor runs on K1's normed input, as SGLang's low-ratio path
    runs it before the attention (the other index sources read its keys) -- in K1
    itself where ``comp_done`` (``_comp_args``). The top-512
    then lands in SGLang's sparse indices of the ratio as SGLang's decode indexer
    (``low_ratio_index_topk_hip_decode``) decides, asking SGLang's own functions (a
    captured variant's answer under a graph): every row in order where SGLang scores
    nothing, else SGLang's top-k of K2i's logits (``K2iRunner.select``) -- every layer
    of a FULL step, or on a two-level step the candidate source (``producer``) and the
    layers after it, inside its blocks (``reindex``)."""
    try:
        from sglang.kernels.ops.attention.dsv4 import topk_transform_paged_aot
    except ImportError:  # SGLang before sgl-project/sglang#58151
        from sglang.kernels.ops.attention.dsv4 import (
            topk_transform_paged as topk_transform_paged_aot,
        )
    from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
        low_ratio_decode_rows_are_identity,
        low_ratio_decode_rows_fit_candidate_span,
    )

    attn, r = L.module.self_attn, L.ratio
    if attn.compressor is not None and not comp_done:
        backend.forward_low_ratio_sources(
            layer=attn,
            x=runner.normed[:M],
            q_lora=None,
            positions=positions,
            forward_batch=forward_batch,
            run_indexer=False,
        )
    ix = attn.indexer
    if ix is None:
        return
    fm = backend.forward_metadata
    core, meta = fm.core_attn_metadata, fm.low_ratio_indexer_metadata(r)
    page_idx, raw_idx = core.sparse_page_indices(r), core.sparse_raw_indices(r)
    # as SGLang's indexer: it rewrites this ratio's indices in place
    core.drop_folded_sparse_indices(r)
    if low_ratio_decode_rows_are_identity(
        backend=backend, forward_batch=forward_batch, ratio=r
    ):
        # every row sees at most index_topk rows: its top-k is every row, in order
        topk_transform_paged_aot(
            scores=torch.empty(
                (page_idx.shape[0], 1), dtype=torch.float32, device=page_idx.device
            ),
            seq_lens=meta.compressed_seq_lens,
            page_tables=meta.page_table,
            out_page_indices=page_idx,
            page_size=meta.compressed_page_size,
            out_raw_indices=raw_idx,
        )
        return
    two_level = (
        ix.is_candidate_source or ix.uses_candidates
    ) and not low_ratio_decode_rows_fit_candidate_span(
        backend=backend, forward_batch=forward_batch
    )
    kind = "full" if not two_level else "reindex" if ix.uses_candidates else "producer"
    if L.plane is None:  # the layer's index plane, at its first launch (eager)
        L.plane = _index_plane(L=L, M=M, meta=meta, raw_idx=raw_idx)
    # the step's int32 bounds of this ratio, shared by all its index sources
    bounds = plan.state.get(("k2i bounds", r))
    if bounds is None:
        bounds = meta.compressed_seq_lens
        if bounds.dtype != torch.int32 or not bounds.is_contiguous():
            bounds = bounds.to(torch.int32).contiguous()
        plan.state["k2i bounds", r] = bounds
    per_req = plan.key.tokens_per_request
    if L.k1.iq_w is not None and runner.iq_fused(M, plan.state["tok_par"]):
        query = (runner.iq[:M], runner.iqs[:M], runner.iw[:M])  # K1 computed it
    else:
        query = _index_query(
            attn=attn, x=runner.normed[:M], q_lora=runner.qr[:M], positions=pos
        )
    if kind == "full" and runner.isel_bound():
        # K2 scores and selects every row itself (``indexer.select_stage``): the walk plan only
        if ("k2i plan", r) not in plan.state:
            runner.k2i.walk_plan(ratio=r, bounds=bounds, rows=M, per_req=per_req)
            plan.state["k2i plan", r] = True
        return runner.k2i.isel_args(
            rows=M, per_req=per_req, ratio=r, query=query, plane=L.plane,
            page_table=meta.page_table, bounds=bounds, raw_out=raw_idx,
        )  # fmt: skip
    rows = dict(
        kind=kind, plan=plan, ratio=r, per_req=per_req, query=query, plane=L.plane,
        page_table=meta.page_table, bounds=bounds,
    )  # fmt: skip
    # split by request: this rank's rows only, the others' from the exchange
    ranges = runner.index_ranges(M, per_req)
    lo, hi = (0, M) if ranges is None else ranges[runner.rank]
    address = None
    if (
        kind == "reindex"
        and direct_page is page_idx
        and runner.addr_flow is not None
        and (M != 24 or exchange_page is page_idx)
    ):
        address = runner.addr_flow.ticket(
            runner,
            plan,
            L,
            meta,
            query,
            bounds,
            raw_idx,
            page_idx,
            direct_page,
            M,
            per_req,
            ranges,
            lo,
            hi,
        )
    _select_rows(
        runner.k2i, "", lo, hi, raw=raw_idx, page=page_idx, address=address, **rows
    )
    if address is not None:
        return address
    if kind == "producer" and L.i == 20 and r == 1 and runner.addr_flow is not None:
        plan.state["addr producer"] = plan.state["k2i candidates"]
    if ranges is not None and runner.index_exchange is not None:
        # Only a completed external split can hand off to K2. The same core
        # metadata owns both tensors for the whole graph. Never defer an identity,
        # FULL, checked or hosted selection, or mutate the step's candidate state.
        if (
            kind in ("producer", "reindex")
            and exchange_page is page_idx
            and runner.can_exchange_kt(raw_idx, page_idx, ranges, per_req, M)
        ):
            return raw_idx
        runner.index_exchange(raw_idx, page_idx, ranges)


def _select_rows(
    k2i, tag, lo, hi, *, kind, plan, ratio, per_req, query, plane, page_table, bounds,
    raw, page, address=None,
) -> None:  # fmt: skip
    """``_select``'s top-512 of rows [lo, hi) into ``raw`` / ``page`` with ``k2i``; the
    step's walk plan and candidates under ``tag`` in ``plan.state``."""
    r = ratio
    metadata = None
    if kind != "reindex" and (tag + "k2i plan", r) not in plan.state:
        # the step's walk plan of this ratio: its FULL and producer layers share it
        local = bounds[lo:hi]
        if (
            kind == "producer"
            and r == 1
            and per_req == 6
            and hi - lo in (6, 12)
            and k2i.bound_max <= 1 << 21
            and k2i.plans[r].shape == (256, 4)
            and local.is_contiguous()
        ):
            from .gfx950.indexer.producer import metadata as producer_metadata

            metadata = producer_metadata(local, k2i.plans[r])
        else:
            k2i.walk_plan(ratio=r, bounds=local, rows=hi - lo, per_req=per_req)
        plan.state[tag + "k2i plan", r] = True
    published = k2i.select(
        producer_metadata=metadata,
        address=address,
        kind=kind,
        rows=hi - lo,
        per_req=per_req,
        ratio=r,
        query=tuple(q[lo:hi] for q in query),
        plane=plane,
        page_table=page_table[lo:hi],
        bounds=bounds[lo:hi],
        raw_out=raw[lo:hi],
        page_out=page[lo:hi],
        # the candidate source's blocks of this step, for the layers after it
        candidates=plan.state[tag + "k2i candidates"] if kind == "reindex" else None,
        # the step's REINDEX layers share one table (same blocks, page table, bounds)
        reindex_table_built=kind == "reindex"
        and (tag + "k2i reindex", r) in plan.state,
    )
    if kind == "reindex":
        plan.state[tag + "k2i reindex", r] = True
    if kind == "producer":
        plan.state[tag + "k2i candidates"] = published


def _index_plane(*, L, M: int, meta, raw_idx) -> tuple:
    """The layer's FP4 index plane, after the checks K2i needs of SGLang's index
    cache (it exists only after the forward's KV sizing, so not at attach)."""
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.indexer.runner import (
        PLANE_ROWS,
        check_plane,
    )

    pool = get_token_to_kv_pool()
    reasons = []
    if not pool.low_ratio_index_k_is_split(L.i):
        reasons.append("the index keys are not in the split FP4 plane")
    if pool.get_index_k_page_size(L.ratio) != PLANE_ROWS:
        reasons.append(f"index pages of {pool.get_index_k_page_size(L.ratio)} rows")
    if meta.compressed_page_size != PLANE_ROWS or meta.page_table.shape[0] != M:
        reasons.append(
            f"an index page table of {tuple(meta.page_table.shape)} at "
            f"{meta.compressed_page_size} rows a page, for {M} rows"
        )
    if raw_idx is None:
        reasons.append("no sparse_raw_indices for the step")
    if reasons:
        raise RuntimeError(
            f"monokernel: layer {L.i}: K2i needs SGLang's FP4 index plane of "
            f"{PLANE_ROWS}-row pages: " + "; ".join(reasons)
        )
    payload = pool.get_index_k_fp4_payload_buffer(L.i)
    scale = pool.get_index_k_fp4_scale_buffer(L.i)
    check_plane(payload=payload, scale=scale)
    return payload.view(torch.uint8), scale


def _one_stream() -> bool:
    """Whether the scheduler's GPU work and the result's copy run on the forward's stream:
    a server of one TP group whose DSpark rounds overlap."""
    from sglang.srt.runtime_context import (
        get_disagg,
        get_memory,
        get_parallel,
        get_schedule,
        get_spec,
    )

    p = get_parallel()
    return bool(
        (p.pp_size, p.attn_dp_size) == (1, 1)
        and get_disagg().disaggregation_mode == "null"
        and (get_spec().speculative_algorithm or "").upper() == "DSPARK"
        and get_schedule().launches_before_result
        and not get_memory().enable_unified_memory
    )


class _Built:
    """One rank's monokernels: the runner, each layer's weights, and the forward."""

    def __init__(self, lm, runner, layers: dict):
        self.lm, self.model, self.runner, self._layers = lm, lm.model, runner, layers
        self._normal_moe = lm.model.layers[min(layers)].mlp
        self._engram_peer = None  # engram_rows.PeerTables, set by _build
        # DSpark's captures, [MAX_ROWS, layers * hidden]: K1 writes each layer's block
        self._packed: torch.Tensor | None = None
        # what SGLang asks a build for: its DSpark round, and whether another
        # stream's kernel may take a CU beside a launch whose workgroups wait on each other
        self.dspark_runtime = "sgl_amd_mono.deepseek_v41.persistent.native.round:Round"
        self.needs_one_stream = _one_stream()

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **__
    ):
        """``DeepseekV4ForCausalLM.forward`` for a routed step: SGLang's input
        preparation and logits processor around the backbone."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        lm = self.lm
        input_ids, input_embeds = lm.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            out = self._backbone(
                plan, input_ids, positions, forward_batch, input_embeds
            )
        aux = None
        if lm.capture_aux_hidden_states:
            out, aux = out
        hidden, pre_hc_head = out
        if not torch.cuda.is_current_stream_capturing():
            # no recorded commit launch follows: this step's KV failure flags go by themselves
            from .native import dh, fl_live

            fl_live.late()
            dh.idle()
        return lm.logits_processor(
            input_ids,
            hidden,
            lm.lm_head,
            forward_batch,
            aux,
            hidden_states_before_norm=None if aux is not None else pre_hc_head,
        )

    def _backbone(self, plan, input_ids, positions, forward_batch, input_embeds):
        """``DeepseekV4Model.forward``: the embedding, each layer as K1 and K2,
        SGLang's Engram writes, then the head's combine and norm."""
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast, mhc_combine

        m = self.model
        self._warm_normal_moe()
        full = m.embed_tokens.__dict__.get(FULL_EMBEDDING)
        first = None
        if input_embeds is None and full is not None:
            first = fused.embed_hc(full, input_ids, m.hc_mult)
        if first is None:
            x = (
                input_embeds
                if input_embeds is not None
                else embed(m.embed_tokens, input_ids)
            )
            first = hc_broadcast(x, m.hc_mult)
        # the compressor caches each step's rotary tables on the batch
        for attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, attr):
                delattr(forward_batch, attr)
        hash_ids = hashed = None
        engram_rows = {}
        if m.engram_hasher is not None:
            if self._engram_peer is not None:
                from sgl_amd_mono.deepseek_v41.persistent.engram_rows import hash_plan

                # the rows launch hashes the step itself (SGLang's hasher's bits)
                hashed = hash_plan(m.engram_hasher, input_ids, forward_batch)
            if hashed is None:
                hash_ids = m.engram_hasher(input_ids, forward_batch)
            hosts = self._engram_hosts(first.shape[0])
            engram_rows = self._engram_rows(hash_ids, hashed, quant=hosts is not None)
            plan.state["engram_host"] = self._engram_host_args(hosts)
            from .native import tb_live

            tb_live.ahead(self, plan, positions, forward_batch, first.shape[0])
        from .native import eq_live

        engram_kv = eq_live.projection(self, engram_rows, plan.state.get("engram_host"))
        aux = None if m.dspark_layers_to_capture is None else []
        plan.state["dspark_aux"] = aux
        pending, pre = (None, first, None, None), None
        plan.state["tok_par"] = self.runner.tok_par(first.shape[0])
        tok_par = plan.state["tok_par"]
        for i in range(m.start_layer, m.end_layer):
            engram = m.layers[i].engram
            if engram is not None:
                # image rows bypass Engram on every step, as in SGLang (its gate keeps
                # them): a graph cannot branch on mm inputs
                pending = (None, self._engram(i, engram, pending, hash_ids, engram_rows,
                                              input_ids, forward_batch,
                                              engram_kv.get(engram.layer_hash_index)),
                           None, None)  # fmt: skip
            nxt = m.layers[i + 1] if i + 1 < m.end_layer else None
            # an Engram layer reads the settled residual: a post owed into it only where
            # its gate's launch takes the post; the last layer's owed to the head's combine
            if nxt is None:
                defer = not (tok_par and aux is None)
            else:
                defer = True
            hidden, pre, post = self._layer(
                self._layers[i], plan, positions, forward_batch, pending, pre, defer
            )
            pending = post if defer else (None, hidden, None, None)
        last = m.layers[m.end_layer - 1]
        if pending[0] is None:
            residual = pending[1]
            if tok_par and aux is None:
                # the head's combine reads every row's residual and pre
                residual, pre = self._gather_rows([residual, pre])
            # mhc_combine widens x on load: no f32 copy first
            combined = mhc_combine(residual.flatten(1), pre, m.hc_mult, residual.dtype)
        else:
            residual, combined = fused.post_combine(last, pending, pre, m.hc_mult)
        pre_hc_head = residual.flatten(1)
        hidden = m.norm(combined)
        if aux is None:
            return hidden, pre_hc_head
        packed = self._packed[: hidden.shape[0]]
        if tok_par:
            # the drafter needs only the head's output and captures, gathered as ROCm/ATOM does
            hidden, packed = self._gather_rows([hidden, packed])
            pre_hc_head = None
        # every captured layer wrote its block: the logits processor reads them packed
        assert len(aux) == len(m.dspark_layers_to_capture)
        return (hidden, pre_hc_head), packed

    def _engram(
        self, i, engram, pending, hash_ids, engram_rows, input_ids, forward_batch,
        kv=None,
    ):  # fmt: skip
        """Layer i's Engram write on the residual ``pending`` (x, residual, post, comb)
        settles to: the previous layer's owed post (x not None) in the gate's launch.
        ``kv``: its wkv projection where ``_engram_kv`` made it."""
        from sglang.srt.layers.engram import engram_gate

        m = self.model
        if isinstance(kv, _Hosted):
            return self._engram_hosted(i, engram, pending, input_ids, kv.slot)
        from .native import eq_live

        if isinstance(kv, eq_live.Pulled):
            return eq_live.gate(engram, pending, kv, input_ids)
        rows = engram_rows.get(engram.layer_hash_index)
        if rows is None:
            before = pending[1]
            if pending[0] is not None:
                before = m.layers[i - 1].hc_post(*pending)
            return engram(
                before,
                hash_ids[:, engram.layer_hash_index],
                forward_batch,
                input_ids=input_ids,
            )
        # Engram.forward on the staged rows
        if kv is None:
            kv, _ = engram.wkv(rows.flatten(-2))
        if pending[0] is not None:
            return fused.post_gate(engram, m.layers[i - 1], pending, kv, input_ids)
        return engram_gate(
            pending[1],
            kv.reshape(kv.shape[0], -1),
            engram.q_weight,
            engram.k_weight,
            engram.eps,
            engram.clamp_value,
            input_ids if engram.image_token_id is not None else None,
            engram.image_token_id,
        )

    def _engram_hosted(self, i, engram, pending, input_ids, slot):
        """Layer i's Engram gate on the kv layer ``_engram_hosts`` named pushed to EKV slot
        ``slot`` (``fused.post_gate_polled``); where that gate does not serve, the GEMM on
        the step's MXFP8 rows and the plain fused gate."""
        from sgl_amd_mono.common.guard import ERR_DEADLINE

        r, m = self.runner, self.model
        T = pending[1].shape[0]
        if T == 6 and i in (1, 14):
            # only this rank's columns of the owed post exist: no other gate serves
            from .native.initial import gate

            return gate(r, i, engram, pending, input_ids, slot)
        ekv, tag = r.ekv(slot, T), r.ekv_tag(slot)
        out = None
        if pending[0] is not None:
            out = fused.post_gate_polled(
                engram, m.layers[i - 1], pending, ekv, tag,
                r.epoch[ERR_DEADLINE : ERR_DEADLINE + 1], input_ids,
            )  # fmt: skip
        if out is not None:
            return out
        if not getattr(self, "_engram_polled_refused", False):
            self._engram_polled_refused = True
            logger.warning(
                "DSV4.1 Engram hosted: the polled gate refused layer %d (no fused gate "
                "verdict or an unfit input); its kv by the GEMM on the MXFP8 rows",
                i,
            )
        L, T_, _, quant, keys = self._engram_stack
        j = keys.index(engram.layer_hash_index)
        w, sc, shuffled = self._engram_host_weights()[engram.layer_hash_index]
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )

        kv = aiter_mxfp8_blockscaled_linear(
            quant[0][j * T_ : (j + 1) * T_], w, sc,
            input_scale=quant[1][j * T_ : (j + 1) * T_], weight_preshuffled=shuffled,
        )  # fmt: skip
        if pending[0] is not None:
            return fused.post_gate(engram, m.layers[i - 1], pending, kv, input_ids)
        from sglang.srt.layers.engram import engram_gate

        return engram_gate(
            pending[1], kv, engram.q_weight, engram.k_weight, engram.eps,
            engram.clamp_value,
            input_ids if engram.image_token_id is not None else None,
            engram.image_token_id,
        )  # fmt: skip

    def _engram_hosts(self, rows: int) -> dict | None:
        """{host layer: (Engram layer, slot)} of an
        s-row step whose Engram projections run in earlier layers' K2 (ROCm/ATOM's map:
        the first layer hosts the first Engram layer's, an Engram layer the next one's),
        None where the step keeps ``_engram_kv``. The same on every rank."""
        from sgl_amd_mono.deepseek_v41.glue import verdict
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.engram import EKV_SLOTS

        r, m = self.runner, self.model
        if (
            self._engram_peer is None
            or rows > ENGRAM_HOST_ROWS.get(r.tp, 0)
            or r.tok_par(rows)
            or not r.host_fits(rows, False)
            or not verdict("post_gate")
            or self._engram_host_weights() is None
        ):
            return None
        eng = [i for i in range(m.start_layer, m.end_layer) if m.layers[i].engram]
        if not eng or len(eng) > EKV_SLOTS or eng[0] <= m.start_layer:
            return None
        hosts = [m.start_layer] + eng[:-1]
        if any(h not in self._layers for h in hosts):
            return None
        return {h: (e, k) for k, (h, e) in enumerate(zip(hosts, eng))}

    def _engram_host_args(self, hosts: dict | None) -> dict:
        """``runner.k2``'s ``host`` by host layer (``_engram_hosts``), on the MXFP8 rows
        ``_engram_rows`` staged; empty where the step hosts nothing or the rows launch
        made no MXFP8 rows."""
        stack = getattr(self, "_engram_stack", None)
        if hosts is None or stack is None or stack[3] is None:
            return {}
        L, T, _, quant, keys = stack
        weights, m = self._engram_host_weights(), self.model
        out = {}
        for h, (e, slot) in hosts.items():
            k = m.layers[e].engram.layer_hash_index
            j = keys.index(k)
            w, sc, shuffled = weights[k]
            out[h] = dict(
                w=w, ws=sc, shuffled=shuffled, slot=slot, hash=k,
                x=quant[0][j * T : (j + 1) * T], xs=quant[1][j * T : (j + 1) * T],
            )  # fmt: skip
        if not getattr(self, "_engram_host_logged", False):
            self._engram_host_logged = True
            logger.info(
                "DSV4.1 Engram hosted: %s at %d rows",
                ", ".join(f"layer {e}'s wkv in layer {h}'s K2" for h, (e, _) in hosts.items()),
                T,
            )  # fmt: skip
        return out

    def _engram_host_weights(self) -> dict | None:
        """Each Engram layer's whole wkv weight and E8M0 scales as K2 reads them (by hash
        layer, with the preshuffle flag), or None where a layer's is not on the aiter
        MXFP8 route or the layers' layouts differ."""
        if getattr(self, "_engram_host_w", None) is not None:
            return self._engram_host_w
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.engram import ENGRAM_K

        m, out = self.model, {}
        hc, h = m.hc_mult, m.layers[m.start_layer].input_layernorm.weight.shape[0]
        for i in range(m.start_layer, m.end_layer):
            e = m.layers[i].engram
            if e is None:
                continue
            lin = e.wkv
            w, sc = lin.weight, getattr(lin, "weight_scale_mx_e8m0", None)
            shuffled = bool(getattr(lin, "mxfp8_aiter_preshuffled", False))
            N = (hc + 1) * h
            if (
                sc is None
                or not getattr(lin, "block_fp8_mxfp8_ready", False)
                or w.dtype != torch.float8_e4m3fn
                or tuple(w.shape) != (N, ENGRAM_K)
                or not w.is_contiguous()
                or sc.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or tuple(sc.shape) != (N // 32, ENGRAM_K // 32)
                or not sc.is_contiguous()
                or not e.q_weight.is_contiguous()
                or not e.k_weight.is_contiguous()
            ):
                out = None
                break
            out[e.layer_hash_index] = (w, sc, shuffled)
        if out and len({v[2] for v in out.values()}) != 1:
            out = None
        # a refusal is not kept: the weights may not be on the MXFP8 route yet at build
        self._engram_host_w = out or None
        return self._engram_host_w

    def _engram_kv(self, engram_rows: dict, hosted: dict | None = None) -> dict:
        """Every Engram layer's wkv projection of
        the step's staged rows, each rank its 1 / TP of the output columns, one
        all-gather for all layers: ``wkv`` is a ReplicatedLinear, so otherwise every
        rank reads the whole fp8 weight. Up to ``ENGRAM_ONE_GEMM_ROWS`` rows (both layers)
        one GEMM takes every layer's rows against every layer's slice (the blocks across
        layers go unused: the weight bytes are the cost); past it a GEMM a layer. The
        same GEMM on column slices: bitwise. Empty (SGLang's wkv in ``_engram``) past
        ``ENGRAM_SPLIT_ROWS`` rows, where the slices stop paying for the gather. The rows
        arrive as bf16 or already as MXFP8 (``_engram_rows``' quant: the same bits).
        ``hosted`` (``_engram_host_args``): every layer's kv comes from a host layer's K2
        (``_Hosted``), no GEMM."""
        if not engram_rows:
            return {}
        if hosted:
            return {a["hash"]: _Hosted(a["slot"]) for a in hosted.values()}
        r = self.runner
        L, T, rows, quant, keys = getattr(
            self, "_engram_stack", (0, 0, None, None, None)
        )
        slices = self._split_slices(T)
        if keys is None or slices is None:
            return {}
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )
        from sglang.srt.distributed import get_tp_group

        def gemm(lo, hi, w, sc, shuffled):
            if quant is None:
                return aiter_mxfp8_blockscaled_linear(
                    rows[lo:hi], w, sc, weight_preshuffled=shuffled
                )
            return aiter_mxfp8_blockscaled_linear(
                quant[0][lo:hi], w, sc, input_scale=quant[1][lo:hi],
                weight_preshuffled=shuffled,
            )  # fmt: skip

        n = slices[keys[0]][0].shape[0]
        if L * T <= ENGRAM_ONE_GEMM_ROWS.get(r.tp, 0) and "all" in slices:
            # [L T, L n]: layer j's rows times layer j's slice on the diagonal
            parts = gemm(0, L * T, *slices["all"])
            every = get_tp_group().all_gather(parts, dim=0).view(r.tp, L, T, L, n)
            kv = torch.diagonal(every, dim1=1, dim2=3).permute(3, 1, 0, 2)
        else:
            parts = None
            if r._tune_target and L == 2 and r.tok_par(T):
                if T == 48:
                    from .native.w4_wkv import try_project
                else:
                    from .wkv_pair import try_project

                parts = try_project(r.tp, keys, T, quant, slices)
            if parts is None:
                parts = torch.cat(
                    [gemm(j * T, (j + 1) * T, *slices[k]) for j, k in enumerate(keys)],
                    1,
                )  # [T, L n]
            every = get_tp_group().all_gather(parts, dim=0)  # [tp T, L n], rank-major
            kv = every.view(r.tp, T, L, n).permute(2, 1, 0, 3)
        # [L, T, tp, n] views of the all-gather: the fused gate reads them in place
        return {k: kv[j] for j, k in enumerate(keys)}

    def _split_slices(self, rows: int) -> dict | None:
        """``_engram_slices`` where ``_engram_kv`` splits wkv at ``rows`` rows a layer,
        else None (SGLang's wkv)."""

        r = self.runner
        if r.tp < 2:
            return None
        if rows > ENGRAM_SPLIT_ROWS.get(r.tp, 0) and not (
            rows == 48 and r.tp == 4 and r._tune_target and r.tok_par(rows)
        ):
            return None
        return self._engram_slices()

    def _engram_slices(self) -> dict | None:
        """This rank's rows of each Engram layer's wkv weight and scales, by hash layer
        (views, made once), or None where a layer's wkv is not on the aiter MXFP8 route."""
        if hasattr(self, "_engram_slice_views"):
            return self._engram_slice_views
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_preshuffle_supported,
        )

        r, m = self.runner, self.model
        out = {}
        for i in range(m.start_layer, m.end_layer):
            e = m.layers[i].engram
            if e is None:
                continue
            lin = e.wkv
            w, s = lin.weight, getattr(lin, "weight_scale_mx_e8m0", None)
            shuffled = bool(getattr(lin, "mxfp8_aiter_preshuffled", False))
            N, K = w.shape
            n = N // r.tp
            if (
                s is None
                or not getattr(lin, "block_fp8_mxfp8_ready", False)
                or w.dtype != torch.float8_e4m3fn
                or N % (32 * r.tp)
                or tuple(s.shape) != (N // 32, K // 32)
                or (shuffled and not aiter_preshuffle_supported(n, K))
            ):
                out = None
                break
            lo = r.rank * n
            out[e.layer_hash_index] = (
                w[lo : lo + n],
                s[lo // 32 : (lo + n) // 32],
                shuffled,
            )
        if out and ENGRAM_ONE_GEMM_ROWS.get(r.tp, 0):
            if torch.cuda.is_current_stream_capturing():
                return None  # its copies are made on an eager step, never in a graph
            # every layer's slice in one weight, in ``_engram_stack``'s layer order
            parts = [out[k] for k in sorted(out)]
            out["all"] = (
                torch.cat([p[0] for p in parts]).contiguous(),
                torch.cat([p[1] for p in parts]).contiguous(),
                parts[0][2],
            )
        self._engram_slice_views = out
        return out

    def _engram_rows(self, hash_ids, hashed=None, quant=False) -> dict:
        """Every Engram layer's rows of the step by hash layer, staged ahead of the
        layers as ROCm/ATOM does.

        Each rank reads every row from its owner's shard (``_engram_peer``), or gathers
        its shards' rows (zeros for the rest) and one all-reduce reassembles them all,
        in place of SGLang's all-reduce per Engram layer. Empty
        where SGLang's lookup stays (one rank, a shared host table). ``hashed``
        (``engram_rows.hash_plan``, with peer tables only): the launch hashes the step
        itself, ``hash_ids`` None. ``quant``: MXFP8 rows wanted (hosted projections), not
        only where ``_engram_kv`` splits wkv."""
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
        from sglang.srt.distributed.parallel_state import (
            inplace_all_reduce,
            outplace_all_reduce,
        )
        from sglang.srt.runtime_context import get_parallel

        m = self.model
        engrams = [
            m.layers[i].engram
            for i in range(m.start_layer, m.end_layer)
            if m.layers[i].engram is not None
        ]
        embeds = [e.embed for e in engrams]
        src = hashed.ids if hashed is not None else hash_ids
        if not embeds or src.shape[0] == 0:
            return {}
        peer = self._engram_peer
        if peer is None and any(e.tp_size == 1 or e._shared for e in embeds):
            return {}
        dim = embeds[0].dim
        heads = hashed.cols if hashed is not None else hash_ids.shape[-1]
        L, T, dev = len(engrams), src.shape[0], src.device
        from sgl_amd_mono.deepseek_v41.persistent.engram_rows import (
            MAX_LAYERS,
            commit_history,
            engram_rows,
            peer_rows,
            quant_fits,
        )

        keys = [e.layer_hash_index for e in engrams]
        ok = hashed is not None or hash_ids.dim() == 3
        assert hashed is None or (peer is not None and peer.hash_index == keys)
        if peer is not None and ok and peer.hash_index == keys:
            # each row read from its owner's shard: every rank has them all, no all-reduce.
            # where _engram_kv splits
            # wkv, the launch quantizes its input too; bf16 rows only where SGLang's wkv
            # or the split check reads them
            want = quant
            quant = None
            if quant_fits(heads, dim) and (want or self._split_slices(T) is not None):
                quant = (
                    torch.empty(L * T, heads * dim, dtype=torch.float8_e4m3fn, device=dev),
                    torch.empty(L * T, heads * dim // 32, dtype=torch.uint8, device=dev),
                )  # fmt: skip
            out = None
            if quant is None:
                out = torch.empty(L, T, heads, dim, dtype=torch.bfloat16, device=dev)
            from .native import tb_live

            tb_live.rows(
                peer_rows, self, hash_ids, peer, out, FP8_BLOCK_SIZE, quant, hashed
            )
            if hashed is not None:
                commit_history(
                    hashed
                )  # a decode step's, once the rows read the history
            flat = None if out is None else out.view(L * T, -1)
            self._engram_stack = (L, T, flat, quant, keys)
            # where only the quantized rows exist, _engram reads none: _engram_kv makes kv
            staged = out if out is not None else quant[0].view(L, T, heads, dim)
            return {k: staged[j] for j, k in enumerate(keys)}
        if any(e.tp_size == 1 or e._shared for e in embeds):
            return {}
        out = torch.empty(L, T, heads, dim, dtype=torch.bfloat16, device=dev)

        # every layer's rows in one launch, ids read in place
        if (
            len(engrams) <= MAX_LAYERS
            and all(e.rows > 0 for e in embeds)
            and hash_ids.dim() == 3
        ):
            engram_rows(
                hash_ids, [(e.layer_hash_index, b) for e, b in zip(engrams, embeds)], out,
                FP8_BLOCK_SIZE,
            )  # fmt: skip
            engrams_gathered = True
        else:
            engrams_gathered = False
            # every layer's ids contiguous in one copy: each layer's rows are a view
            by_layer = hash_ids.transpose(0, 1).contiguous()
        for k, (engram, embed) in enumerate(zip(engrams, embeds)):
            if engrams_gathered:
                break
            rows = out[k].view(-1, dim)
            if embed.rows == 0:
                rows.zero_()
                continue
            ids = by_layer[engram.layer_hash_index].view(-1)
            engram_gather(
                *embed._table_ptrs(),
                ids,
                rows,
                dim,
                FP8_BLOCK_SIZE,
                row_lo=embed.row_start,
                row_hi=embed.row_start + embed.rows,
            )
        group = get_parallel().tp_group
        ca = getattr(group, "ca_comm", None)
        if ca is not None and not ca.disabled and ca.should_custom_ar(out):
            # one shard owns each row, the others add zeros: the bf16 sum is the owner's
            # bits (a -0 comes out +0, the same to the wkv GEMM), on the custom all-reduce
            out = outplace_all_reduce(
                out, group_name=group.unique_name, outplace_all_reduce_method="ca"
            )
        else:
            # integer addition keeps every bf16 bit, on NCCL
            inplace_all_reduce(out.view(torch.int32), group_name=group.unique_name)
        # every layer's rows in one [layers, T, cols, dim] buffer (``_engram_kv``)
        self._engram_stack = (L, T, out.view(L * T, -1), None, keys)
        return {e.layer_hash_index: out[k] for k, e in enumerate(engrams)}

    def _layer(
        self, L, plan, positions, forward_batch, pending_post, prev_pre, defer_post
    ):
        """One layer: the previous layer's pending post (x, residual, post, comb)
        and pre in; the fused boundary's outputs out."""
        self._warm_normal_moe()
        out = _launch(
            self.runner, L, plan, positions, forward_batch, pending_post, prev_pre,
            capture=lambda L, M: self._capture(plan, L, M),
            tok_par=plan.state["tok_par"],
        )  # fmt: skip
        return _boundary_out(L.module, defer_post, *out)

    def _gather_rows(self, tensors: list) -> list:
        """A token-parallel step's ``tensors``, every row from its owner (each rank
        computed its own rows alone): their bytes as bf16 rows, one all-gather."""
        from sglang.srt.distributed import get_tp_group

        r = self.runner
        n = tensors[0].shape[0] // r.tp
        rows = slice(r.rank * n, (r.rank + 1) * n)
        mine = [t[rows].contiguous().view(n, -1).view(torch.bfloat16) for t in tensors]
        every = get_tp_group().all_gather(torch.cat(mine, 1), dim=0)
        out, at = [], 0
        for t, m in zip(tensors, mine):
            out.append(every[:, at : at + m.shape[1]].contiguous().view(t.dtype))
            at += m.shape[1]
        return [o.view(t.shape) for o, t in zip(out, tensors)]

    def _capture(self, plan, L, M):
        """Where K1 writes layer ``L``'s DSpark capture (its input streams' mean): its column
        block of the packed captures the logits processor reads as they are; None for a
        layer DSpark does not read."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import no_capture

        targets = self.model.dspark_layers_to_capture
        if targets is None or L.i not in targets:
            return None
        order = sorted(targets)
        if self._packed is None:
            no_capture("DSpark's capture buffer")
            self._packed = self.runner.res_mid.new_empty(
                MAX_ROWS, len(order) * self.runner.res_mid.shape[-1]
            )
        h = self.runner.res_mid.shape[-1]
        j = order.index(L.i)
        aux = self._packed[:M, j * h : (j + 1) * h]
        plan.state["dspark_aux"].append(aux)
        return aux

    def _warm_normal_moe(self) -> None:
        """At the first eager forward, run the normal MoE at 1 to MAX_ROWS rows: the
        decode graphs run the monokernels instead, so no later extend step compiles
        its kernels (per rank, no collective)."""
        moe = self._normal_moe
        if moe is None or torch.cuda.is_current_stream_capturing():
            return
        self._normal_moe = None
        x = torch.randn(
            MAX_ROWS,
            HF_CONFIG["hidden_size"],
            dtype=torch.bfloat16,
            device=self.runner.device,
        )
        for m in range(1, MAX_ROWS + 1):
            moe.forward_normal(x[:m], return_moe_output=True)


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import (
        DSV41MonoRunner,
    )
    from sgl_amd_mono.deepseek_v41.persistent.glue import setup as glue

    glue.install()
    first = len(ROPE_TABLES)
    layers = {
        i: _weights(ctx.copies, ROPE_TABLES, model.model.layers[i], i)
        for i in _covered_layers(hf_config)
    }
    for n, (_, t) in enumerate(ROPE_TABLES[first:], first):
        ctx.copies["rope table", n] = t
    # the peer handshake is collective: every rank gets here (attach agreed first)
    p = get_parallel()
    device = model.model.layers[0].input_layernorm.weight.device
    native = bool(shuffled_layout(L.module.self_attn for L in layers.values()))
    pack = not native
    if pack:
        # Only the target runner reads these copies. The model's linear weights,
        # the draft, the 32x32 E8M0 scales and wo_a retain their original layouts.
        from aiter.ops.shuffle import shuffle_weight

        for i, layer in layers.items():
            for w, name in (
                (layer.k1, "wqkv"),
                (layer.k1, "wqb"),
                (layer.k1, "iq_w"),
                (layer.k2, "wob"),
            ):
                x = getattr(w, name)
                if x is not None:
                    y = shuffle_weight(x, (16, 16))
                    assert (
                        y.shape == x.shape and y.dtype == x.dtype and y.is_contiguous()
                    )
                    setattr(w, name, _keep(ctx.copies, y, "target 16x16", i, name))
    runner = DSV41MonoRunner(
        p.tp_size,
        p.tp_rank,
        p.tp_group.cpu_group,
        device,
        shuffled=native or pack,
        shared_packed=True,
    )
    for i, layer in layers.items():
        layer.ffn.pack_shared()
        # Replace the two retained copies, not the parameters used by prefill.
        ctx.copies["shared expert fp8", i, "gate_up", "weight"] = layer.ffn.sgu.view(
            torch.uint8
        )
        ctx.copies["shared expert fp8", i, "down_proj", "weight"] = layer.ffn.sw2.view(
            torch.uint8
        )
    runner.persistent = True
    from .native.publish import install

    install(layers, runner)
    from .native.initial import install as install_first

    install_first(layers, runner)
    from .native.c2_live import install as install_c2

    install_c2(layers, runner)
    from .native.ordered_prefill import install as install_prefill

    install_prefill(model)
    from .native.prefill_moe import install as install_prefill_moe

    install_prefill_moe(model)
    runner.prepare_mix(layers)
    runner.set_deadline(ctx.deadline_s)
    k2i = any(L.module.self_attn.indexer is not None for L in layers.values())
    if k2i:
        # the indexer's buffers, sized here: before SGLang sizes the KV cache
        runner.enable_k2i(_longest_context(hf_config))
    # K1 with and without an owed post (none on the first layer and after an Engram write)
    k1 = {
        (fold, L.index, L.k1.iq_w is not None)
        for L in layers.values()
        for fold in (True, False)
    }
    if runner.comp_on:
        # a KV source's compressor in K1: decode steps, and DSpark's static verify blocks
        from sglang.srt.runtime_context import get_spec

        per_reqs = {1, get_spec().speculative_num_draft_tokens or 1}
        k1 |= {
            (fold, True, L.k1.iq_w is not None, n, "wk" in L.cw)
            for L in layers.values()
            if L.cw is not None
            for fold in (True, False)
            for n in per_reqs
        }
    k2 = {(L.ratio > 0, L.index) for L in layers.values()}
    # ranks share FlyDSL's disk cache (a lock per kernel), so each starts at its own slice
    widths = list(ctx.widths)
    if p.tp_size == 4 and k2i and 24 in widths and (True, True) in k2:
        runner.prepare_exchange_kt(p.tp_group.cpu_group)
    start = len(widths) * p.tp_rank // p.tp_size
    for m in widths[start:] + widths[:start]:
        runner.precompile(
            m, k1=k1, k2=k2, k2i=k2i, tok_par=runner.tok_par(m),
        )  # fmt: skip
    built = _Built(model, runner, layers)
    built._engram_peer = _engram_peer(model.model, p, device)
    glue.prewarm(device)
    fused.prewarm(model)
    # the K2 builds hosting an Engram projection (``_engram_hosts``: after the gate's verdict)
    for m in widths[start:] + widths[:start]:
        hosts = built._engram_hosts(m)
        if hosts:
            shuffled = next(iter(built._engram_host_weights().values()))[2]
            k2h = {(layers[h].ratio > 0, layers[h].index, shuffled) for h in hosts}
            runner.precompile(m, k2=k2h)
    return built


def _engram_peer(m, p, device):
    """The Engram tables every row is
    read from in ``_engram_rows``: SGLang's per_node host tables as mapped here, or
    every rank's device shards mapped on each rank (collective); None keeps the gather
    + all-reduce."""
    from sgl_amd_mono.deepseek_v41.persistent import engram_rows

    engrams = [
        m.layers[i].engram
        for i in range(m.start_layer, m.end_layer)
        if m.layers[i].engram is not None
    ]
    if p.tp_size < 2 or not engrams:
        return None
    # the same tables on every rank: either branch is taken by all of them
    if all(e.embed._shared for e in engrams):
        peer, how = engram_rows.shared(engrams, device), "the per_node host tables"
    else:
        peer = engram_rows.connect(
            engrams, p.tp_group.cpu_group, p.tp_rank, p.tp_size, device
        )
        how = "every rank's device shards"
    logger.info(
        "DSV4.1 Engram rows: %s",
        "%d layers in one launch from %s" % (len(engrams), how)
        if peer is not None
        else "gather + all-reduce (the tables cannot be read from every rank)",
    )
    return peer
