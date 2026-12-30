# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Paired window hosts. Keep SGLang's real embedding and Engram history owner."""

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from . import place

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


_hosts = None


def install(layers, runner):
    global _hosts
    import hashlib

    from flydsl.utils import env
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.common.cache import flydsl_cache
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import build_plan
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.constants import FP4_MFMA
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import (
        normalize_hf_config,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import code_objects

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
    assert _hosts is None
    cache = place.builds() / f"initial-cache-{runner.rank}"
    cache.mkdir()
    with flydsl_cache(cache):
        assert str(env.runtime.cache_dir) == str(cache) and not env.runtime.run_only
        _hosts = WindowHosts(
            layers,
            runner,
            cfg,
            build_plan.of_target_config(cfg, deploy),
            get_parallel(),
        )
    from .tl2 import install_first

    install_first(_hosts)
    evidence = {}
    for key in _hosts.owner.unit.held:
        launch = _hosts.owner.unit.held[key]
        (binary,) = code_objects.launcher_code_objects(launch)
        (entry,) = code_objects.launcher_resources(launch)
        assert entry["scratch"] == 0
        evidence[entry["name"]] = hashlib.sha256(binary).hexdigest()
    assert len(evidence) == 3
    place.note("hosts-builds", evidence)


class WindowHosts:
    def __init__(self, layers, runner, config, plan, parallel):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.layer import (
            engram_host_build,
        )

        from .engram import HostedRows
        from .owner import OrdinaryOwner
        from .unit import Planes

        dev = layers[0].k1.norm.device
        self.planes = Planes.compact(dev)
        self.owner = OrdinaryOwner(
            config, plan, parallel, runner, layers, {0: self.planes, 1: self.planes}
        )
        self.owner.hosted_rows = HostedRows(dev, layers, self.owner)
        for item in self.owner.bindings.values():
            if engram_host_build(item.key) is None:
                raise ValueError("missing native Engram host")
        self.flags = torch.ones(2, 6 * 128, device=dev, dtype=torch.bool)
        self.runner = runner
        self.rank = self.owner.rank
        self.width = 6
        self.seen = set()
        self.positions = torch.full((6,), -1, dtype=torch.int64, device=dev)
        self.lead = torch.empty(6, 5120, device=dev, dtype=torch.bfloat16)
        self.mixed = torch.ones(6 * 5, device=dev, dtype=torch.bool)
        self.planes_bad = (self.flags, self.mixed)
        self.gates = {}
        for i in (1, 14):
            e = layers[i].module.engram
            q, k = e.q_weight, e.k_weight
            if (
                q.shape != (4, 5120)
                or k.shape != q.shape
                or q.device != dev
                or k.device != dev
                or float(e.eps) != float(self.owner.plan.engram_eps)
                or float(e.clamp_value) != 1e-6
            ):
                raise ValueError(
                    ("Engram gate constants", i, float(e.eps), float(e.clamp_value))
                )
            self.gates[i] = (
                e,
                (q.float() * k.float()).contiguous(),
                torch.empty((6, 4, 5120), device=dev, dtype=torch.bfloat16),
            )
        self.captured = False
        self.next = 0

    def status(self):
        return ~torch.stack([t.any() for t in self.planes_bad]).any().cpu()

    def stage(self, L, plan, keys, slot, pos, pending, pre):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )

        from .window import lead, prepare

        r = self.owner
        i = L.i
        if pending[0] is not None or i != self.next or i not in (0, 1):
            raise RuntimeError("initial handoff order")
        if i == 0:
            r.begin()
        self.next = (i + 1) % 2
        r.hosted_rows.stage(plan, i)
        state = pending[1].reshape(1, 6, 4, 5120)
        if hasattr(self, "tl2_windows"):
            from .tl2 import initial

            initial(self, L, keys, slot, pos, state)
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
            if i == 0:
                lead(state.contiguous(), self.lead, self.mixed)
        if i == 0:
            state = self.lead.view(1, 6, 5120)
        if torch.cuda.is_current_stream_capturing():
            self.captured = True
            self.stream = torch.cuda.current_stream().cuda_stream
        out = r.ordinary(i, SinglePassHCState(state, pre.contiguous().view(1, 6, 4)))
        # Both readers, the Engram gate and layer 2, take this rank's own columns.
        return (
            out.pending.view(6, 5120),
            out.residual.view(6, 4, 5120),
            out.post_mix.view(6, 4, 1),
            out.combination.view(6, 4, 4),
            out.pre_mix.view(6, 4),
        )

    def gate(self, i, engram, pending, ids, slot):
        """The owed post of layer i-1 and layer i's Engram write, this rank's columns."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            engram as eg,
        )

        r = self.owner
        module, weight, out = self.gates[i]
        parts = r.hosted_rows.payload((1, 14).index(i), slot)
        from .b1 import projected

        projected(r.hosted_rows, (1, 14).index(i), r.rank, parts)
        if engram is not module or self.next != 0 and i == 14:
            raise RuntimeError("Engram gate order")
        x, res, post, comb = pending
        for t, shape, dtype in (
            (x, (6, 5120), torch.bfloat16),
            (res, (6, 4, 5120), torch.bfloat16),
            (post, (6, 4), torch.float32),
            (comb, (6, 4, 4), torch.float32),
        ):
            if (
                t is None
                or t.shape != shape
                or t.dtype != dtype
                or t.device != out.device
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError("Engram gate state")
        if (
            ids.shape != (6,)
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != out.device
            or not ids.is_contiguous()
        ):
            raise ValueError("Engram gate token ids")
        image = module.image_token_id
        peers = r.peers.kernel_args()
        args = dict(
            res=res.data_ptr(),
            sub=x.data_ptr(),
            post=post.data_ptr(),
            comb=comb.data_ptr(),
            emb=ids.data_ptr(),
            w=-1 if image is None else int(image),
            ws=ids.element_size() // 4,
            gate_w=weight.data_ptr(),
            out=out.data_ptr(),
            parts=parts.data_ptr(),
            sym=peers["sym"],
            peers=peers["peers"],
            rank=peers["rank"],
            layer=i,
        )
        _run_compiled(
            r.unit.held[r.unit.gate_key],
            *eg.ABI.pack(args),
            torch.cuda.current_stream(),
        )
        return out


def dispatch(runner, L, plan, keys, slot, pos, pending, pre):
    if _hosts is None or _hosts.runner is not runner or pos.numel() != 6:
        raise RuntimeError("invalid initial dispatch")
    return _hosts.stage(L, plan, keys, slot, pos, pending, pre)


def gate(runner, i, engram, pending, ids, slot):
    if _hosts is None or _hosts.runner is not runner or i not in (1, 14):
        raise RuntimeError("invalid Engram gate")
    return _hosts.gate(i, engram, pending, ids, slot)
