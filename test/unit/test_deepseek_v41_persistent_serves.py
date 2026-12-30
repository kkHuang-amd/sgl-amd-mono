# SPDX-License-Identifier: Apache-2.0
"""Which servers the persistent kernels take: one of DSpark at TP4 on gfx950, and no other."""

from types import SimpleNamespace as NS

import pytest

from sgl_amd_mono.deepseek_v41.persistent.serves import serves


@pytest.fixture
def server(monkeypatch):
    from sglang.srt import runtime_context
    from sglang.srt.kernel_plugins.amd import binding

    spec = NS(speculative_algorithm="DSPARK", speculative_num_draft_tokens=6)
    disagg = NS(disaggregation_mode="null")
    monkeypatch.setattr(runtime_context, "get_spec", lambda: spec)
    monkeypatch.setattr(runtime_context, "get_disagg", lambda: disagg)
    monkeypatch.setattr(binding, "built_monokernel", lambda model: None, raising=False)
    return NS(spec=spec, disagg=disagg, binding=binding, monkeypatch=monkeypatch)


def test_the_one_it_is_made_for(server):
    assert serves("gfx950", 4)
    assert not serves("gfx1250", 4)
    assert not serves("gfx950", 2)


@pytest.mark.parametrize(
    "change", ["no draft", "another block", "PD", "an older SGLang"]
)
def test_any_other_keeps_the_kernels_it_has(server, change):
    if change == "no draft":
        server.spec.speculative_algorithm = None
    elif change == "another block":
        server.spec.speculative_num_draft_tokens = 8
    elif change == "PD":
        server.disagg.disaggregation_mode = "decode"
    else:
        server.monkeypatch.delattr(server.binding, "built_monokernel")
    assert not serves("gfx950", 4)
