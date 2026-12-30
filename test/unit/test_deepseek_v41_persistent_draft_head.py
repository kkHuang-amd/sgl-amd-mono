# SPDX-License-Identifier: Apache-2.0
"""``native/dh.py``'s start-up comparison on the CPU, against SGLang's own table, functions and
classes. A stand-in of the sampling table had two of its methods, SGLang main
began to read a third field, and the server went on without the draft head at every width."""

import ast
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

BS = 2


class Reached(Exception):
    """The comparison has come past the draft's parameters."""


@pytest.fixture
def dh(monkeypatch):
    # AITER asks the GPU for its architecture and FP8 type; without one, name what these kernels are for
    from aiter import dtypes
    from aiter.ops.triton.utils._triton import arch_info

    if arch_info._CACHED_ARCH is None:
        monkeypatch.setattr(arch_info, "_CACHED_ARCH", "gfx950")
    if not dtypes.fp8.is_floating_point:
        monkeypatch.setattr(dtypes, "fp8", torch.float8_e4m3fn)
    # SGLang's sampling table reads the server's configuration; published as SGLang's own tests do it
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    from sgl_amd_mono.deepseek_v41.persistent.native import dh

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="test")
    yield dh
    reset_context()


def compared(dh, monkeypatch):
    """``Head.judge`` up to its first sampled step -> the (temperature, greedy, step temperature) it asks SGLang for."""
    from sglang.kernels.ops.speculative.dspark import markov_sample
    from sglang.srt.speculative.dspark_components import dspark_draft

    made, orig = [], dspark_draft.resolve_draft_params_by_slot

    def resolve(table, slots, *, force_greedy, out):
        orig(table, slots, force_greedy=force_greedy, out=out)
        made.append(out)

    def execute(**kw):
        raise Reached

    monkeypatch.setattr(dspark_draft, "resolve_draft_params_by_slot", resolve)
    monkeypatch.setattr(markov_sample.MarkovSampleStep, "execute", execute)
    monkeypatch.setitem(
        sys.modules,
        "sgl_amd_mono.deepseek_v41.persistent.draft_sampler",
        NS(_mxfp8_head=None),
    )
    rows = BS * dh.GAMMA
    s = NS(
        model=NS(markov_head=NS(vocab_shard=NS(start=0, width=dh.PART))),
        _noise=NS(key=1),
    )
    t, k = (
        torch.tensor([9.0, 0.5, 9.0, 1.5, 9.0]),
        torch.tensor([7, 1 << 30, 7, 1, 7], dtype=torch.int32),
    )
    out = dict(
        ids=torch.zeros(rows, dtype=torch.int64),
        logits=torch.zeros(BS, dh.GAMMA, dh.PART),
    )
    with pytest.raises(Reached):
        object.__new__(dh.Head).judge(
            s, rows, torch.zeros(rows, 8), torch.zeros(rows, dtype=torch.int64), torch.tensor([1, 3]), t, k,
            torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.int64), out, NS(gather_stacked=None),
        )  # fmt: skip
    (want,) = made
    return [x.tolist() for x in want]


WANT = [
    [0.5, 1.5],
    [False, True],
    [0.5, 0.0],
]  # slot 1: any top_k; slot 3: top_k 1, so greedy


def test_the_comparison_reads_sglangs_table(dh, monkeypatch):
    assert compared(dh, monkeypatch) == WANT


def test_the_comparison_through_sglangs_kernel(dh, monkeypatch):
    """The way a table on a GPU takes: ``values`` whole, by row number, to SGLang's Triton kernel."""
    from sglang.srt.sampling import sampling_params_pool as pool
    from sglang.srt.speculative.dspark_components import dspark_draft

    if not hasattr(dspark_draft, "resolve_draft_params_by_slot_triton"):
        pytest.fail("this SGLang has no such kernel: the test belongs to SGLang main")

    class OnGpu(torch.Tensor):
        is_cuda = True

    init, kernel, calls = (
        pool.SamplingParamsTable.__init__,
        dspark_draft.resolve_draft_params_by_slot_triton,
        [],
    )

    def placed(self, *a, **kw):
        init(self, *a, **kw)
        self.values = self.values.as_subclass(OnGpu)

    def by_hand(*a, **kw):
        got = inspect.signature(kernel).bind(*a, **kw).arguments
        calls.append(1)
        values, slots = got["table_values"].as_subclass(torch.Tensor), got["slots"]
        assert (
            values.dtype == torch.int32
            and values.ndim == 2
            and values.stride(1) == 1
            and slots.is_contiguous()
        )
        t = values[got["temp_row"]].view(torch.float32)[slots].clamp(min=1e-5)
        greedy = values[got["topk_row"]][slots] <= 1
        got["temperatures"].copy_(t), got["greedy_mask"].copy_(greedy)
        got["step_temperatures"].copy_(torch.where(greedy, 0.0, t))

    monkeypatch.setattr(pool.SamplingParamsTable, "__init__", placed)
    monkeypatch.setattr(dspark_draft, "resolve_draft_params_by_slot_triton", by_hand)
    assert compared(dh, monkeypatch) == WANT
    assert calls == [1]


def test_every_call_of_the_comparison_fits(dh):
    """What ``judge`` calls behind that point, bound to SGLang's signatures by reading."""
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
    from sglang.srt.models.dspark import VocabShard, project_through_lm_head
    from sglang.srt.speculative.dspark_components import dspark_draft as dd

    functions = {
        "MarkovSampleStep.execute": MarkovSampleStep.triton,
        "draft_markov_block": dd.draft_markov_block,
        "resolve_draft_params_by_slot": dd.resolve_draft_params_by_slot,
        "project_through_lm_head": project_through_lm_head,
    }
    structs = {"DraftNoise": dd.DraftNoise, "VocabShard": VocabShard}
    judge = next(
        n
        for n in ast.walk(ast.parse(Path(dh.__file__).read_text()))
        if getattr(n, "name", None) == "judge"
    )
    found = set()
    for call in (n for n in ast.walk(judge) if isinstance(n, ast.Call)):
        name, given = ast.unparse(call.func), {k.arg: None for k in call.keywords}
        if name in functions:
            inspect.signature(functions[name]).bind(*call.args, **given)
        elif name in structs:
            assert set(given) == set(structs[name].__struct_fields__), name
        else:
            continue
        found.add(name)
    assert found == {*functions, *structs}
