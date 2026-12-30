# SPDX-License-Identifier: Apache-2.0
"""Every build key of the persistent path has its builder, and one build passes the gate, compiled for gfx950 on the CPU."""

import importlib

import pytest

pytest.importorskip("aiter")
pytest.importorskip("flydsl")

HOME = "sgl_amd_mono.deepseek_v41.persistent.gfx950"
KEYS = {
    "layer": "LayerBuild",
    "layer_post": "LayerPostBuild",
    "attn_pre": "AttnPreBuild",
    "compress": "CompressBuild",
    "col_gather": "ColGatherBuild",
    "engram": "EngramBuild",
    "draft_ctx": "DraftCtxBuild",
}


@pytest.mark.parametrize("module", KEYS)
def test_a_key_has_its_builder(module):
    kernels = importlib.import_module(f"{HOME}.mono.runtime.kernels")
    key = getattr(
        importlib.import_module(f"{HOME}.decode.kernels.{module}"), KEYS[module]
    )
    assert key in kernels._BINDINGS


def test_a_build_passes_the_gate(monkeypatch, tmp_path):
    from sgl_amd_mono.common.cache import flydsl_cache

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("ARCH", "gfx950")
    cg = importlib.import_module(f"{HOME}.decode.kernels.col_gather")
    code_objects = importlib.import_module(f"{HOME}.mono.runtime.code_objects")
    kernels = importlib.import_module(f"{HOME}.mono.runtime.kernels")
    key = cg.ColGatherBuild(rows=6, state=cg.State.RAW, tp=4)
    with flydsl_cache(tmp_path):
        assert code_objects.gate_refusal(key) is None
    (found,) = code_objects.launcher_resources(kernels.launcher(key))
    assert found["scratch"] == 0
