# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
import torch


def pack(t):
    n, k = t.shape
    if not t.is_contiguous() or t.element_size() != 1 or n % 16 or k % 16:
        raise ValueError((t.shape, t.dtype))
    return (
        t.view(torch.uint8)
        .view(n // 16, 16, k // 16, 16)
        .transpose(1, 2)
        .contiguous()
        .view(n, k)
        .view(t.dtype)
    )


def native_layout(layer, shuffled):
    """Keep already packed SGLang bytes. Only wo_a is always row-major."""
    f, b, m = layer.k1, layer.k2, layer.ffn
    out = {
        "attn_norm.weight": f.norm,
        "attn.q_norm.weight": f.q_norm,
        "attn.kv_norm.weight": f.kv_norm,
        "attn.attn_sink": b.sink,
        "hc_attn_fn": f.hc_fn,
        "hc_attn_scale": f.hc_scale,
        "hc_attn_base": f.hc_base,
        "hc_ffn_fn": m.hc_ffn_fn,
        "hc_ffn_scale": m.hc_ffn_scale,
        "hc_ffn_base": m.hc_ffn_base,
        "ffn_norm.weight": m.ffn_norm,
        "ffn.gate.weight": m.gate_w,
        "ffn.gate.e_score_correction_bias": m.bias,
        "ffn.experts.w13_weight": m.w13,
        "ffn.experts.w2_weight": m.w2,
        "ffn.experts.w13_weight_scale": m.w13_s,
        "ffn.experts.w2_weight_scale": m.w2_s,
    }
    for prefix, obj, field, packed in (
        ("attn.wqkv_a", f, "wqkv", shuffled),
        ("attn.wq_b", f, "wqb", shuffled),
        ("attn.wo_a", b, "woa", False),
        ("attn.wo_b", b, "wob", shuffled),
        ("ffn.shared_experts.gate_up_proj", m, "sgu", m.shared_packed),
        ("ffn.shared_experts.w2", m, "sw2", m.shared_packed),
    ):
        w = getattr(obj, field)
        out[prefix + ".weight"] = w if packed else pack(w)
        out[prefix + ".weight_scale"] = getattr(obj, field + "_s")
    return out
