# SPDX-License-Identifier: Apache-2.0
"""The draft graph's sampling parameters (SGLang's ``resolve_draft_params_by_slot``: each
row's clamped temperature, greedy flag and step temperature from the sampling table) in
one launch instead of seven, bitwise SGLang's."""

from __future__ import annotations

import importlib

import torch
import triton
import triton.language as tl

from sgl_amd_mono.deepseek_v41.glue import agreed, route

SAMPLER = "sglang.srt.speculative.dspark_components.dspark_draft_sampler"
DRAFT = "sglang.srt.speculative.dspark_components.dspark_draft"

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/speculative/dspark_components/dspark_draft.py": (
        "resolve_draft_params_by_slot(table)",
        "resolve_draft_params_by_slot(slots)",
        "resolve_draft_params_by_slot(force_greedy)",
        "resolve_draft_params_by_slot(out)",
        "resolve_greedy_rows_by_slot",
        "DraftParams",
    ),
    "srt/speculative/dspark_components/dspark_draft_sampler.py": (
        "resolve_draft_params_by_slot",
    ),
    "srt/sampling/sampling_params_pool.py": (
        "TEMPERATURE",
        "TOP_K",
        "values",
        "temperatures",
        "top_ks",
    ),
}


@triton.jit
def _params_kernel(
    V, stride_v, T_ROW, K_ROW, S, n, F, TEMPS, GREEDY, STEP, BLOCK: tl.constexpr
):
    i = tl.arange(0, BLOCK)
    m = i < n
    s = tl.load(S + i, mask=m, other=0).to(tl.int64)
    t = tl.load(V + T_ROW * stride_v + s, mask=m, other=0).to(tl.float32, bitcast=True)
    k = tl.load(V + K_ROW * stride_v + s, mask=m, other=0)
    f = tl.load(F) != 0
    t = tl.where(t < 1e-5, 1e-5, t)
    t = tl.where(f, 1.0, t)
    g = (k <= 1) | f
    tl.store(TEMPS + i, t, mask=m)
    tl.store(GREEDY + i, g, mask=m)
    tl.store(STEP + i, tl.where(g, 0.0, t), mask=m)


def _launch(table, slots, force_greedy, out) -> None:
    n = slots.shape[0]
    temperatures, greedy_mask, step_temperatures = (buf[:n] for buf in out)
    v = table.values
    _params_kernel[(1,)](
        v, v.stride(0), table.TEMPERATURE, table.TOP_K, slots, n, force_greedy,
        temperatures, greedy_mask, step_temperatures, BLOCK=max(16, triton.next_power_of_2(n)),
    )  # fmt: skip


def _why_not(orig, table, slots, force_greedy, out) -> str | None:
    v = table.values
    if v.dtype != torch.int32 or v.dim() != 2 or v.stride(1) != 1:
        return f"sampling table {v.dtype} {tuple(v.stride())}, not int32 rows"
    if force_greedy.dtype != torch.bool or force_greedy.numel() != 1:
        return "force_greedy not one bool"
    n = slots.shape[0]
    if (
        slots.dim() != 1
        or slots.stride(0) != 1
        or any(b.dim() != 1 or b.stride(0) != 1 or b.shape[0] < n for b in out)
    ):
        return "slots / outputs not unit-stride vectors"
    for force in (False, True):
        f = torch.full((1,), force, dtype=torch.bool, device=slots.device)
        want = [torch.empty_like(b) for b in out]
        got = [torch.empty_like(b) for b in out]
        orig(table, slots, force_greedy=f, out=type(out)(*want))
        _launch(table, slots, f, type(out)(*got))
        for w, g in zip(want, got):
            if not torch.equal(w[:n].view(torch.uint8), g[:n].view(torch.uint8)):
                return f"differs from SGLang (force_greedy {force})"
    return None


def _resolve(orig, table, slots, *, force_greedy, out):
    ok = agreed("draft_params", lambda: _why_not(orig, table, slots, force_greedy, out))
    if not ok:
        return orig(table, slots, force_greedy=force_greedy, out=out)
    _launch(table, slots, force_greedy, out)


def install() -> None:
    if torch.version.hip is None:
        return
    importlib.import_module(DRAFT)
    route(importlib.import_module(SAMPLER), "resolve_draft_params_by_slot", _resolve)
