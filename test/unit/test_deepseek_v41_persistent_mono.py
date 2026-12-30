# SPDX-License-Identifier: Apache-2.0
"""The persistent kernels' host runtime on the CPU: a scoped cache folder, and one build held to the gate."""

import os

import pytest

from sgl_amd_mono.common.cache import flydsl_cache


@pytest.mark.parametrize("before", [None, "/somewhere"])
def test_the_cache_folder_ends_with_its_block(monkeypatch, tmp_path, before):
    name = "FLYDSL_RUNTIME_CACHE_DIR"
    if before is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, before)
    with pytest.raises(ValueError), flydsl_cache(tmp_path):
        assert os.environ[name] == str(tmp_path)
        raise ValueError
    assert os.environ.get(name) == before


def test_a_refusal_on_one_rank_is_every_ranks():
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import consensus

    def bad():
        raise ValueError("no such layout")

    with pytest.raises(consensus.MonoUnsupported, match="no such layout"):
        consensus.bind_agreed(bad, None)
    consensus.bind_agreed(lambda: None, None)
