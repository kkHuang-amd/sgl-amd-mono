# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Dispatch of TP4 w6 layers 20 and 24/28/32/36, one ATOM layer kernel each.

SGLang owns the pool, the index pages, the scheduler locations and the ring of
sparse indices. This module only binds them, checked, to the layer ABI.
"""

from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    hand_off,
    uncached_bytes,
)

from .c2_meta import checked_pages
from .dynamic import extent
from .mono_meta import GROUPS, ROWS, candidates, groups, issue, walk, workspace
from .unit import Planes

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_fit_candidate_span",
    ),
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
}


INDICES = (20, 24, 28, 32, 36)


def eligible(runner, backend, batch):
    from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
        low_ratio_decode_rows_are_identity,
        low_ratio_decode_rows_fit_candidate_span,
    )

    return (
        batch.forward_mode.is_target_verify()
        and runner.tp == 4
        and runner.addr_flow is not None
        and runner.iq_fused(6, False)
        and runner.isel_bound() == 1048704
        and not low_ratio_decode_rows_are_identity(backend, batch, 1)
        and not low_ratio_decode_rows_fit_candidate_span(backend, batch)
    )


def compressor(L, key, device):
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import runner as nr

    a = L.module.self_attn
    c, ix = a.compressor, a.indexer
    if (
        c is None
        or a.compress_ratio != 1
        or not c.use_fused_compress
        or c.use_fused_gate
        or ix is None
        or not ix.owns_k
        or not ix.is_candidate_source
    ):
        raise ValueError("not the ratio-one producer")
    if nr.f32_bits(float(c.norm.eps)) != nr.f32_bits(key.compress_eps) or nr.f32_bits(
        float(ix.k_norm.eps)
    ) != nr.f32_bits(key.compress_k_eps):
        raise ValueError("compressor epsilon drift")
    out = dict(w=c.wkv.weight, nw=c.norm.weight, wk=ix.wk.weight, kn=ix.k_norm.weight)
    for name, shape in (
        ("w", (512, 5120)),
        ("nw", (512,)),
        ("wk", (128, 512)),
        ("kn", (128,)),
    ):
        t = out[name]
        if t.shape != shape or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError((name, tuple(t.shape), t.dtype))
        extent(t, device, 16)
    freqs = torch.view_as_real(a.freqs_cis).flatten(-2)
    if (
        freqs.dtype != torch.float32
        or freqs.ndim != 2
        or freqs.shape[1] != 64
        or not freqs.is_contiguous()
    ):
        raise ValueError("RoPE table")
    extent(freqs, device, 8)
    return dict(out, freqs=freqs)


class Split:
    """Name and counters kept: ``publish`` checks them every step."""

    def __init__(self, parent):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import compress
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
            hip_ipc,
            sgl_hip,
        )

        self.parent = parent
        self.device = dev = parent.device
        self.info = workspace(dev)
        self.plane = Planes.compact(dev)
        self.own = hand_off((GROUPS, ROWS, 2), torch.int64, dev, True)
        self.shared = torch.zeros((GROUPS * 3, ROWS, 2), dtype=torch.int64, device=dev)
        self.parts = uncached_bytes(compress.parts_bytes(6), dev)
        for t in (self.own, self.parts):
            sgl_hip.validate(
                hip_ipc._DEFAULT_RUNTIME, t.data_ptr(), t.nbytes, parent.rank
            )
        self.weights = None
        self.next = 0
        self.waiting = None
        self.identity = None

    def layers(self, L):
        """Resolve all twenty layers' views of the owning pool."""
        staged = self.parent.owner._staged_layers
        found = [staged[i] for i in range(20, 40)]
        if found[0] is not L:
            raise ValueError("layer owner changed")
        if any(x.swa is None or x.comp is None for x in found):
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            pool = get_token_to_kv_pool()
            if pool.get_swa_raw_buffer(20).data_ptr() != L.swa.data_ptr():
                raise ValueError("SWA owner changed")
            for x in found:
                if x.swa is None:
                    x.swa, x.swa_block = (
                        pool.get_swa_raw_buffer(x.i),
                        pool.get_swa_key_page_size(),
                    )
                if x.comp is None:
                    x.comp = pool.get_extra_key_buffer(x.i).view(torch.uint8)
                    x.comp_block = pool.get_extra_key_page_size(x.i)
        return found

    @staticmethod
    def key_of(L, keys, slots, pos):
        return tuple(
            (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)
            for t in (L.comp, *keys, slots, pos)
        )

    def prepare(self, runner, L, backend, keys, slots, pos):
        host = self.parent
        r = host.owner
        fm = backend.forward_metadata
        index = fm.low_ratio_indexer_metadata(1)
        table = index.page_table
        width = table.shape[1] if table.ndim == 2 else 0
        if (
            table.shape != (6, width)
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or not 0 < width <= 32768
            or index.compressed_page_size != 64
        ):
            raise ValueError("ratio-one page table")
        extent(table, self.device, 4)
        layers = self.layers(L)
        core = fm.core_metadata
        limit = min(r.bindings[i].cos.shape[0] for i in range(20, 40))
        limit = min(limit, self.weights["freqs"].shape[0])
        from .tl2 import ONE, begin, end

        begin("ad")
        rows, _ = groups(
            layers,
            keys,
            slots,
            pos,
            core.raw_out_loc,
            core.c1_out_loc,
            index.compressed_seq_lens,
            self.own,
            self.shared,
            L.plane,
            r.unit.kvrow,
            self.info,
            limit,
            extent,
        )
        issue(
            layers,
            keys,
            slots,
            pos,
            core.raw_out_loc,
            core.c1_out_loc,
            index.compressed_seq_lens,
            width,
            self.own,
            self.shared,
            self.plane,
            r.unit.kvrow,
            self.info,
            rows,
            limit,
        )
        self.safe = self.info.pages.view(-1)[: 6 * width].view(6, width)
        status = self.info.page_bad[: 6 * ((width + 255) // 256)]
        checked_pages(table, self.info, self.safe, rows // 64, status)
        walk(self.info, self.safe, r.walk_plans[1], r.rank)
        end("ad", "one", ONE)
        self.identity = self.key_of(L, keys, slots, pos)
        self.limit = limit
        self.rows = rows
        host.bad_keys.extend((self.info.invalid, self.info.errors, status))
        host.bad_slots.append(self.info.flags)

    def consume(self, unit, L, keys, slots, pos):
        i = L.i
        if i in INDICES or i < 21 or self.parent.ri_seen[-1:] != [i // 4 * 4]:
            raise RuntimeError("selection of this group not published")
        if (
            self.key_of(L, keys, slots, pos) != self.identity
            or unit is not self.parent.owner.unit
            or self.parent.owner.bindings[i].cos.shape[0] < self.limit
        ):
            raise ValueError("selection inputs changed inside a step")
        unit.use_table = (i, self.shared[(i // 4 - 5) * 3 + i % 4 - 1], self.plane)

    def run(self, runner, L, backend, keys, slots, pos):
        from sgl_amd_mono.deepseek_v41.persistent.forward import _index_plane
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            layer as kl,
        )

        host = self.parent
        r = host.owner
        i, q, dev = L.i, self.next, self.device
        if (
            runner is not host.runner
            or r.rows != 6
            or not r.unit.ri
            or i != INDICES[q]
            or host.next != host.order[i - 1] + 1
            or not L.index
            or L.ratio != 1
            or L.cw is not None
        ):
            raise RuntimeError(("out of order selecting layer", i))
        core = backend.forward_metadata.core_attn_metadata
        raw = core.sparse_raw_indices(1)
        core.drop_folded_sparse_indices(1)
        ck = keys[2]
        for t in (raw, ck):
            extent(t, dev, 16)
            if t.shape != (6, 512) or t.dtype != torch.int32 or not t.is_contiguous():
                raise ValueError("winner storage")
        if abs(ck.data_ptr() - raw.data_ptr()) < 6 * 512 * 4:
            raise ValueError("aliased winner storage")
        if L.plane is None:
            L.plane = _index_plane(
                L=L,
                M=6,
                meta=backend.forward_metadata.low_ratio_indexer_metadata(1),
                raw_idx=raw,
            )
        item, md = r.bindings[i], r.metadata[i]
        producer = q == 0
        if producer:
            if self.weights is None:
                self.weights = compressor(L, item.key, dev)
            self.prepare(runner, L, backend, keys, slots, pos)
            self.source = L.plane
        elif self.key_of(L, keys, slots, pos) != self.identity or any(
            a.data_ptr() != b.data_ptr() or a.numel() != b.numel()
            for a, b in zip(L.plane, self.source, strict=True)
        ):
            raise ValueError("REINDEX does not share the producer's keys and rows")
        if item.key.compress_ratio != int(producer):
            raise ValueError("wrong layer build")
        if (
            host.state.pending.data_ptr() != r.ffn_out.data_ptr()
            or host.state.residual.data_ptr() != r.res_ffn.data_ptr()
        ):
            raise RuntimeError("lost native column ownership")
        p, d = self.plane, self.info
        rope = SimpleNamespace(cos_cache=item.cos, sin_cache=item.sin)
        front, res, gates = r._front_args(
            i, item.pre, item.weights, host.state, md.cache, md.step, rope
        )
        spec = r.model.topology[i]
        if spec.topk_owner != i or spec.kv_owner != 20:
            raise ValueError("selection topology")
        r.bounds[i] = d.bounds
        src = r.model.layers[i].attn
        block = SimpleNamespace(
            attn=SimpleNamespace(
                indexer=None, attn_sink=src.attn_sink, softmax_scale=src.softmax_scale
            )
        )
        args = r._attn_post_args(
            spec, block, item.weights, res, gates, md.step, md.cache, rope
        )
        args.update({"k1_" + name: v for name, v in front.items()})
        args.update(r._moe_args(item.weights))
        args.update(r._tail_args())
        args.update(dict.fromkeys(kl.COMPRESS_ARGS, 0))
        tab, width = self.own[q].data_ptr(), self.safe.shape[1]
        args.update(
            layer=i,
            queue_words=r._queue_words(i),
            tl=0,
            kvrow=r.unit.kvrow.data_ptr(),
            k1_ring=tab,
            k1_ring_scale=tab + 3840 * 16,
            k1_ring_rows=p.ring_rows.data_ptr(),
            k1_ring_off=0,
            k1_pos=p.positions.data_ptr(),
            pos=p.positions.data_ptr(),
            kmeta=p.meta.data_ptr(),
            ring_slots=128,
            ring_off=0,
            pool=tab,
            pool_scale=d.loc.data_ptr(),
            window=L.comp.data_ptr(),
            window_scale=d.errors[q].data_ptr(),
            main_off=self.rows,
            page_rows=L.comp.stride(0),
            rows_per_page=L.comp_block,
            table=self.safe.data_ptr(),
            sel=ck.data_ptr(),
            topk=512,
            iact=1,
            iq=r.iq.data_ptr(),
            iqs=r.iq_scale.data_ptr(),
            iw=r.iw.data_ptr(),
            plane=L.plane[0].data_ptr(),
            pscale=L.plane[1].data_ptr(),
            ibatch=d.owner.data_ptr(),
            sbound=p.bounds.data_ptr(),
            isel=raw.data_ptr(),
            irow=ck.data_ptr(),
            icand=r.icand.data_ptr(),
            icout=r.icand.data_ptr(),
            ixsel=self.shared[q * 3].data_ptr(),
        )
        if producer:
            w = self.weights
            args.update(
                iplan=r.walk_plans[1].data_ptr(),
                itab=self.safe.data_ptr(),
                itab_stride=width,
                itab_len=width,
                ishift=3,
                ibound=d.bounds.data_ptr(),
                ilift=0,
                iprod=1,
                c_w=w["w"].data_ptr(),
                c_parts=self.parts.data_ptr(),
                c_cplan=d.zero.data_ptr(),
                c_ncap=6,
                c_wplan=d.loc.data_ptr(),
                c_nwcap=6,
                c_slots=p.positions.data_ptr(),
                c_ring=1,
                c_norm_w=w["nw"].data_ptr(),
                c_cos=w["freqs"].data_ptr(),
                c_pages=L.comp.data_ptr(),
                c_page_stride=L.comp.stride(0),
                c_tables=d.iloc.data_ptr(),
                c_table_stride=2,
                c_per_page=L.comp_block,
                c_wk=w["wk"].data_ptr(),
                c_k_norm_w=w["kn"].data_ptr(),
                c_ivals=L.plane[0].data_ptr(),
                c_iscales=L.plane[1].data_ptr(),
            )
        else:
            args.update(
                iplan=d.zero.data_ptr(),
                itab=d.candidates.data_ptr(),
                itab_stride=2048,
                itab_len=2048,
                ishift=0,
                ibound=d.context.data_ptr(),
                ilift=1,
                iprod=0,
                bstride=width,
            )
        if args.keys() != set(kl.ABI.names):
            raise ValueError("layer ABI drift")
        _run_compiled(
            r.unit.held[item.key], *kl.ABI.pack(args), torch.cuda.current_stream()
        )
        if producer:
            candidates(d, self.safe, r.icand)
        a, b, c = r.gates_ffn
        host.state = SinglePassHCState(r.res_ffn, a, r.ffn_out, b, c)
        host.ri_seen.append(i)
        self.next = (q + 1) % len(INDICES)
        return (
            r.ffn_out.view(6, 5120),
            r.res_ffn.view(6, 4, 5120),
            b.view(6, 4, 1),
            c.view(6, 4, 4),
            a.view(6, 4),
        )
