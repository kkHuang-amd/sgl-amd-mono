# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Bind SGLang's already quantized Engram rows to the original hosted projection.

Only the private window-only hosts have this ABI. A compressing build owns
the c_* channels and cannot use the host projection at the same time.
"""


class HostedRows:
    """Use SGLang's once-per-step shared lookup; never replay its history update."""

    def __init__(self, device, layers, owner):
        import torch

        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import engram

        from .loader import pack

        self.device = device
        peer = owner.peers.bytes
        if (
            owner.plan.draft
            or owner.rows != 6
            or peer.nbytes != owner.ekv_base + (2 << 20)
        ):
            raise ValueError("no reserved EKV regions")
        self.parts = {
            i: peer.narrow(0, owner.ekv_base + (i << 20), 1 << 20) for i in (0, 1)
        }
        assert all(
            p.data_ptr() % 16 == 0 and p.nbytes >= engram.parts_bytes(6, 4)
            for p in self.parts.values()
        )
        self.live = {}
        self.staged = {}
        for source, target in ((0, 1), (1, 14)):
            mod = layers[target].module.engram.wkv
            w = mod.weight
            if (
                not mod.block_fp8_mxfp8_ready
                or w.device != device
                or w.dtype != torch.float8_e4m3fn
                or w.shape != (25600, 6144)
            ):
                raise ValueError("non-MX Engram host")
            self.staged[source] = (
                w,
                w if getattr(mod, "mxfp8_aiter_preshuffled", False) else pack(w),
            )

    def stage(self, plan, index):
        import torch

        data = dict(plan.state["engram_host"][index])
        source, packed = self.staged[index]
        if source.data_ptr() != data["w"].data_ptr():
            raise RuntimeError("Engram host assignment changed")
        data["w"] = packed
        for attr, shape, dtypes in (
            ("w", (25600, 6144), (torch.float8_e4m3fn,)),
            ("ws", (800, 192), (torch.uint8, torch.float8_e8m0fnu)),
            ("x", (6, 6144), (torch.float8_e4m3fn,)),
            ("xs", (6, 192), (torch.uint8, torch.float8_e8m0fnu)),
        ):
            t = data[attr]
            if (
                t.device != self.device
                or tuple(t.shape) != shape
                or t.dtype not in dtypes
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError(f"Engram {attr} not in native layout")
        self.live[index] = data

    def args(self, index, build):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.layer import (
            engram_host_build,
        )

        if (
            not build.engram_host
            or build.compress_ratio
            or build.pre.tokens != 6
            or build.pre.tp != 4
            or engram_host_build(build) is None
        ):
            raise RuntimeError("not a w6 window host")
        row = self.live[index]
        return dict(
            c_w=row["w"].data_ptr(),
            c_wk=row["ws"].data_ptr(),
            c_ape=row["x"].data_ptr(),
            c_iscales=row["xs"].data_ptr(),
            c_parts=self.parts[index].data_ptr(),
        )

    def payload(self, i, slot):
        if i not in self.live or self.live[i]["slot"] != slot:
            raise RuntimeError("Engram slot ownership changed")
        return self.parts[i][: 6 * 6 * 5 * 1280 * 4]
