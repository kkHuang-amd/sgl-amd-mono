# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Isolated DSpark paired runner, before SGLang K1 on the same stream."""

import hashlib

import torch

from . import place

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


_pairs = {}


def install(stages, runner):
    global _draft
    from flydsl.utils import env
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.common.cache import flydsl_cache
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import build_plan
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.constants import FP4_MFMA
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import (
        normalize_hf_config,
    )

    from .owner import OrdinaryOwner
    from .unit import Planes

    cfg = normalize_hf_config(place.config())
    deploy = build_plan.Deploy(
        tp=4,
        kv_fp8=True,
        index_fp4=True,
        index_layout=FP4_MFMA,
        max_model_len=cfg.max_position_embeddings,
        aux_ids=tuple(cfg.dspark_target_layer_ids),
        num_speculative_tokens=5,
    )
    plan = build_plan.of_draft_config(cfg, deploy)
    cfg.n_routed_experts = cfg.dspark_n_routed_experts
    cfg.num_experts_per_tok = cfg.dspark_num_experts_per_tok
    assert not _pairs and len(stages) == 3
    dev = stages[0].k1.norm.device
    for s in (5, 10, 20, 40):
        planes = Planes.compact(dev, s)
        directory = place.builds() / f"draft-cache{s}-{runner.rank}"
        directory.mkdir()
        with flydsl_cache(directory):
            assert (
                str(env.runtime.cache_dir) == str(directory)
                and not env.runtime.run_only
            )
            if s == 5:
                owner = OrdinaryOwner(
                    cfg,
                    plan,
                    get_parallel(),
                    runner,
                    stages,
                    dict.fromkeys(range(3), planes),
                    s,
                )
            else:
                owner.prepare_verify(s, dict.fromkeys(range(3), planes))
                owner.select(s)
            _pairs[s] = DraftPair(owner, runner, planes)
            owner.select(5)
    from .dh import install as head

    head(_pairs)
    from .tl2 import install_draft

    install_draft(_pairs)


class DraftPair:
    def __init__(self, owner, runner, planes):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
            code_objects,
        )

        self.r = owner
        self.runner = runner
        self.planes = planes
        self.width = 5
        self.rank = owner.rank
        self.rows = owner.rows
        self.flags = torch.ones(
            3, owner.rows * 192, device=owner.scratch.device, dtype=torch.bool
        )
        self.seen = set()
        self.positions = torch.full(
            (owner.rows,), -1, dtype=torch.int64, device=owner.scratch.device
        )
        self.planes_bad = (self.flags,)
        self.captured = False
        self.next = 0
        builds = {}
        for key in owner.unit.held:
            fn = owner.unit.held[key]
            (binary,) = code_objects.launcher_code_objects(fn)
            (info,) = code_objects.launcher_resources(fn)
            assert info["scratch"] == 0
            builds[info["name"]] = hashlib.sha256(binary).hexdigest()
        assert len(builds) == 5
        place.note(f"draft{owner.rows}-builds", builds)

    def status(self):
        return ~torch.stack([t.any() for t in self.planes_bad]).any().cpu()

    def issue(self, L, keys, slot, pos, pending, pre):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )

        from .window import prepare

        i, n, r = L.i, self.rows, self.r
        if i != self.next or i not in (0, 1, 2):
            raise RuntimeError("wrong draft layer order")
        if i == 0:
            if pending[0] is not None or pre is None:
                raise RuntimeError("missing draft embedding boundary")
            r.select(n)
            r.begin()
            self.state = SinglePassHCState(
                pending[1].reshape(1, n, 4, 5120).contiguous(),
                pre.view(1, n, 4).contiguous(),
            )
        self.next = (i + 1) % 3
        if hasattr(self, "tl2_windows"):
            from .tl2 import draft

            draft(self, L, keys, slot, pos)
        else:
            prepare(
                L,
                keys,
                slot,
                pos,
                self.planes,
                self.flags[i],
                r.bindings[i].cos.shape[0],
                kvrow=r.unit.kvrow,
                reduce=False,
                seen=self.positions if i == 0 else None,
            )
        self.state = out = r.ordinary(i, self.state)
        if i == 2:
            from .dh import land

            landed = land(self, out)
            if torch.cuda.is_current_stream_capturing():
                self.captured = True
                self.stream = torch.cuda.current_stream().cuda_stream
            return landed
        return (
            out.pending.view(n, 5120),
            out.residual.view(n, 4, 5120),
            out.post_mix.view(n, 4, 1),
            out.combination.view(n, 4, 4),
            out.pre_mix.view(n, 4),
        )


def dispatch(runner, L, keys, slot, pos, pending, pre):
    pair = _pairs.get(pos.numel())
    if pair is None or pair.runner is not runner:
        raise RuntimeError("draft handoff not verified")
    return pair.issue(L, keys, slot, pos, pending, pre)
