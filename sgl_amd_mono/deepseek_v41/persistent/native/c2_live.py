# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    hand_off,
    uncached_bytes,
)

from . import place
from .c2_meta import checked_pages, materialize, walk, workspace
from .dynamic import extent

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
}


LAYERS = (2, 8, 14)
from .win_meta import GROUP, ROWS, windows

_active = None


def install(layers, runner):
    global _active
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
    assert (
        _active is None
        and runner.tp == 4
        and runner.iq_fused(6, False)
        and not runner.tok_par(6)
    )
    assert runner.comp_on
    dev = layers[2].k1.norm.device
    cache = place.builds() / f"c2-cache-{runner.rank}"
    cache.mkdir()
    with flydsl_cache(cache):
        assert str(env.runtime.cache_dir) == str(cache) and not env.runtime.run_only
        plane = replace(
            Planes.compact(dev), pool=hand_off((3969, 2), torch.int64, dev, True)
        )
        owner = OrdinaryOwner(
            cfg,
            build_plan.of_target_config(cfg, deploy),
            get_parallel(),
            runner,
            layers,
            dict.fromkeys(LAYERS, plane),
        )
    _active = Observer(owner, runner, plane)
    from .b1 import install as start

    start()


class Observer:
    def __init__(self, r, runner, p):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import compress
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
            code_objects,
            hip_ipc,
            sgl_hip,
        )

        self.r, self.ref, self.p = r, runner, p
        self.dev = dev = r.scratch.device
        self.rank = r.rank
        self.info = workspace(dev)
        self.plan = None
        self.parts = uncached_bytes(compress.parts_bytes(6), dev)
        for handoff in (r.unit.kvrow, p.pool, self.parts):
            sgl_hip.validate(
                hip_ipc._DEFAULT_RUNTIME, handoff.data_ptr(), handoff.nbytes, r.rank
            )
        assert (
            self.parts.nbytes >= 3 * 6 * 1024 * 4 and r.unit.kvrow.nbytes >= 12 * 1024
        )
        # One group a row: its selecting layer's window, then its five readers'.
        self.invalid = torch.empty(3, GROUP * 768, dtype=torch.bool, device=dev)
        self.own = hand_off((3, ROWS, 2), torch.int64, dev, True)
        self.shared = torch.zeros((15, ROWS, 2), dtype=torch.int64, device=dev)
        sgl_hip.validate(
            hip_ipc._DEFAULT_RUNTIME, self.own.data_ptr(), self.own.nbytes, r.rank
        )
        self.issued = None
        self.held = {}
        self.streams = []
        self.pos = torch.full((6, 6), -1, dtype=torch.int64, device=dev)
        self.capture = self.which = 0
        self.seen = set()
        self.buffers = {}
        builds = {}
        for key in r.unit.held:
            launch = r.unit.held[key]
            (binary,) = code_objects.launcher_code_objects(launch)
            (reg,) = code_objects.launcher_resources(launch)
            assert reg["scratch"] == 0
            builds[reg["name"]] = hashlib.sha256(binary).hexdigest()
        assert len(builds) == 3
        place.note("c2-builds", builds)

    def issue(self, L, plan, backend, keys, slots, pos, pending, pre, comp):
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        from sgl_amd_mono.deepseek_v41.persistent.forward import _index_plane
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import runner as nr
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            layer as kl,
        )

        i, r, p, d = L.i, self.r, self.p, self.info
        assert self.ref.isel_bound() and self.ref.k2i is not None
        assert i == LAYERS[self.which] and L.index and L.ratio == 2
        if comp is None or comp[:2] != (6, True):
            raise ValueError(
                ("not the original hosted ratio-two producer", i, comp is None)
            )
        if i == 2:
            self.plan = plan
            r.begin()
        if self.plan is not plan:
            raise RuntimeError("FULL producer crossed forward plans")
        item, md = r.bindings[i], r.metadata[i]
        cw = L.cw
        if nr.f32_bits(cw["eps"]) != nr.f32_bits(item.key.compress_eps) or nr.f32_bits(
            cw["keps"]
        ) != nr.f32_bits(item.key.compress_k_eps):
            raise ValueError("compressor normalization epsilon drift")
        for name, shape in (
            ("w", (1024, 5120)),
            ("wk", (128, 512)),
            ("kn", (128,)),
            ("nw", (512,)),
        ):
            t = cw[name]
            assert t.shape == shape and t.dtype == torch.bfloat16 and t.is_contiguous()
            extent(t, self.dev, 16)
        freqs = cw["freqs"]
        assert (
            freqs.dtype == torch.float32
            and freqs.ndim == 2
            and freqs.shape[1] == 64
            and freqs.is_contiguous()
        )
        extent(freqs, self.dev, 8)
        limit = min(item.cos.shape[0], freqs.shape[0])
        meta = backend.forward_metadata
        index = meta.low_ratio_indexer_metadata(2)
        self.raw = meta.core_attn_metadata.sparse_raw_indices(2)
        meta.core_attn_metadata.drop_folded_sparse_indices(2)
        if L.plane is None:
            L.plane = _index_plane(L=L, M=6, meta=index, raw_idx=self.raw)
        table = index.page_table
        self.core = get_token_to_kv_pool().get_attention_compress_states(i)

        # The original c2 request state, positions, page table and
        # scheduler locations must be identical for all three producers.
        def identity(t):
            return (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)

        ring = self.core.kv_score_buffer.kv_score
        signature = (
            self.core.ring_size,
            ring.shape,
            ring.dtype,
            ring.stride(),
            L.comp_block,
            L.comp.shape,
            L.comp.stride(),
            L.plane[0].shape,
            L.plane[1].shape,
            limit,
            *(
                identity(t)
                for t in (
                    pos,
                    slots,
                    *keys,
                    meta.low_ratio_req_indices,
                    meta.core_metadata.raw_out_loc,
                    meta.core_metadata.c2_out_loc,
                    table,
                    index.compressed_seq_lens,
                )
            ),
        )
        if i == 2:
            self.signature = signature
            from .tl2 import begin

            begin("ad")
            materialize(
                self.core,
                meta,
                L,
                keys,
                slots,
                pos,
                d,
                self.dev,
                limit,
                seen=self.pos[self.capture]
                if torch.cuda.is_current_stream_capturing()
                else None,
            )
            width = table.shape[1]
            if width not in self.buffers:
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("unprepared FULL table shape")
                self.buffers[width] = (
                    torch.empty_like(table, memory_format=torch.contiguous_format),
                    torch.empty(
                        (6, (width + 255) // 256), dtype=torch.bool, device=self.dev
                    ),
                )
            safe, status = self.buffers[width]
            checked_pages(table, d, safe, L.plane[0].numel() // 4096, status)
            walk(d, safe, r.walk_plans[2], r.rank)
        else:
            if self.signature != signature:
                raise ValueError("FULL compressor source geometry or owner changed")
            safe, status = self.buffers[table.shape[1]]
        for buf in (ring, L.comp, *L.plane):
            extent(buf, self.dev, 8)
        if not all(t.is_contiguous() and t.element_size() == 1 for t in L.plane):
            raise ValueError("invalid FULL plane")
        sw, sl, ck, cl = keys
        self.keys = keys
        self.slots = slots
        for t, minimum in ((sw, 6 * 128), (sl, 6), (ck, 6 * 512), (self.raw, 6 * 512)):
            extent(t, self.dev, 4)
            assert t.dtype == torch.int32 and t.numel() >= minimum and t.is_contiguous()
        extent(L.swa, self.dev, 8)
        assert L.swa.dtype == torch.uint8 and L.swa.stride(1) == 1 and L.swa_block > 0
        assert L.swa.stride(0) >= L.swa.shape[1] >= L.swa_block * 584
        if i == 2:
            from .publish import handoff

            windows(
                self.layers(L),
                keys,
                slots,
                pos,
                d.bounds,
                r.unit.kvrow,
                handoff(self.ref),
                self.own,
                self.shared,
                p,
                self.invalid.view(-1),
                limit,
                extent,
            )
            from .tl2 import end, two

            end("ad", "two", two)
            self.limit = limit
        pool = self.own[self.which]
        self.issued = (self.which, self.key_of(L, keys, slots, pos))
        x, res, post, comb = pending
        shape = (1, 6, 4, 5120)
        assert item.pre.fold == (i != 14) and (x is not None) == item.pre.fold
        for a, n, dt in ((res, 6 * 4 * 5120, torch.bfloat16), (pre, 24, torch.float32)):
            assert a.numel() == n and a.dtype == dt
            extent(a, self.dev, 16)
        if item.pre.fold:
            for a, n, dt in (
                (x, 6 * 5120, torch.bfloat16),
                (post, 24, torch.float32),
                (comb, 96, torch.float32),
            ):
                assert a.numel() == n and a.dtype == dt
                extent(a, self.dev, 16)
            state = SinglePassHCState(
                res.reshape(shape).contiguous(),
                pre.reshape(1, 6, 4).contiguous(),
                x.reshape(1, 6, 5120).contiguous(),
                post.reshape(1, 6, 4).contiguous(),
                comb.reshape(1, 6, 4, 4).contiguous(),
            )
        else:
            state = SinglePassHCState(
                res.reshape(shape).contiguous(), pre.reshape(1, 6, 4).contiguous()
            )
        rope = SimpleNamespace(cos_cache=item.cos, sin_cache=item.sin)
        first, self.res, self.gates = r._front_args(
            i, item.pre, item.weights, state, md.cache, md.step, rope
        )
        spec = r.model.topology[i]
        r.bounds[i] = d.bounds
        src = r.model.layers[i].attn
        block = SimpleNamespace(
            attn=SimpleNamespace(
                indexer=None, attn_sink=src.attn_sink, softmax_scale=src.softmax_scale
            )
        )
        assert spec.topk_owner == i and spec.kv_owner == i
        args = r._attn_post_args(
            spec, block, item.weights, self.res, self.gates, md.step, md.cache, rope
        )
        args.update({"k1_" + key: t for key, t in first.items()})
        args.update(r._moe_args(item.weights))
        args.update(r._tail_args())
        args.update(dict.fromkeys(kl.COMPRESS_ARGS, 0))
        if (
            self.raw.shape != (6, 512)
            or ck.shape != (6, 512)
            or abs(ck.data_ptr() - self.raw.data_ptr()) < 6 * 512 * 4
        ):
            raise ValueError("invalid FULL winner storage")
        args.update(
            layer=i,
            queue_words=r._queue_words(i),
            tl=0,
            kvrow=r.unit.kvrow.data_ptr(),
            k1_ring=pool.data_ptr(),
            k1_ring_scale=pool.data_ptr() + 3840 * 16,
            k1_ring_rows=p.ring_rows.data_ptr(),
            k1_ring_off=0,
            k1_pos=p.positions.data_ptr(),
            pos=p.positions.data_ptr(),
            kmeta=p.meta.data_ptr(),
            ring_slots=128,
            ring_off=0,
            pool=pool.data_ptr(),
            pool_scale=d.loc.data_ptr(),
            window=L.comp.data_ptr(),
            window_scale=d.errors[self.which].data_ptr(),
            main_off=L.plane[0].numel() // 64,
            page_rows=L.comp.stride(0),
            rows_per_page=L.comp_block,
            table=safe.data_ptr(),
            sel=ck.data_ptr(),
            topk=512,
            iact=1,
            iq=r.iq.data_ptr(),
            iqs=r.iq_scale.data_ptr(),
            iw=r.iw.data_ptr(),
            plane=L.plane[0].data_ptr(),
            pscale=L.plane[1].data_ptr(),
            iplan=r.walk_plans[2].data_ptr(),
            itab=safe.data_ptr(),
            itab_stride=safe.stride(0),
            itab_len=safe.shape[1],
            ibatch=d.owner.data_ptr(),
            ishift=3,
            ibound=d.bounds.data_ptr(),
            sbound=p.bounds.data_ptr(),
            isel=self.raw.data_ptr(),
            icand=r.icand.data_ptr(),
            ilift=0,
            iprod=0,
            icout=r.icand.data_ptr(),
            irow=ck.data_ptr(),
            ixsel=self.shared[self.which * 5].data_ptr(),
            c_w=cw["w"].data_ptr(),
            c_parts=self.parts.data_ptr(),
            c_cplan=d.req.data_ptr(),
            c_ncap=6,
            c_wplan=d.loc.data_ptr(),
            c_nwcap=6,
            c_slots=p.positions.data_ptr(),
            c_kv_state=ring.data_ptr(),
            c_ring=self.core.ring_size,
            c_norm_w=cw["nw"].data_ptr(),
            c_cos=freqs.data_ptr(),
            c_pages=L.comp.data_ptr(),
            c_page_stride=L.comp.stride(0),
            c_tables=d.iloc.data_ptr(),
            c_table_stride=2,
            c_per_page=L.comp_block,
            c_wk=cw["wk"].data_ptr(),
            c_k_norm_w=cw["kn"].data_ptr(),
            c_ivals=L.plane[0].data_ptr(),
            c_iscales=L.plane[1].data_ptr(),
        )
        assert args.keys() == set(kl.ABI.names)
        _run_compiled(
            r.unit.held[item.key], *kl.ABI.pack(args), torch.cuda.current_stream()
        )
        a, b, c = r.gates_ffn

        if torch.cuda.is_current_stream_capturing():
            self.held[self.capture, self.which] = (
                d.errors[self.which],
                d.flags,
                self.invalid[self.which],
                status,
            )
        self.which = (self.which + 1) % 3
        if not self.which:
            self.plan = None
            if torch.cuda.is_current_stream_capturing():
                self.streams.append(torch.cuda.current_stream().cuda_stream)
                self.capture += 1
        return (
            r.ffn_out.view(6, 5120),
            r.res_ffn.view(6, 4, 5120),
            b.view(6, 4, 1),
            c.view(6, 4, 4),
            a.view(6, 4),
        )

    def ahead(self, L, backend, keys, slots, pos, pool):
        """Layer 2's address and check launches as ``issue`` will make them (``b1.py``
        records these, and there compares the two)."""
        from .publish import handoff
        from .tl2 import begin, end, two

        r, p, d = self.r, self.p, self.info
        meta = backend.forward_metadata
        table = meta.low_ratio_indexer_metadata(2).page_table
        limit = min(r.bindings[2].cos.shape[0], L.cw["freqs"].shape[0])
        safe, status = self.buffers[table.shape[1]]
        begin("ad")
        materialize(
            pool.get_attention_compress_states(2),
            meta,
            L,
            keys,
            slots,
            pos,
            d,
            self.dev,
            limit,
            seen=self.pos[self.capture]
            if torch.cuda.is_current_stream_capturing()
            else None,
        )
        checked_pages(table, d, safe, L.plane[0].numel() // 4096, status)
        walk(d, safe, r.walk_plans[2], r.rank)
        windows(
            self.layers(L),
            keys,
            slots,
            pos,
            d.bounds,
            r.unit.kvrow,
            handoff(self.ref),
            self.own,
            self.shared,
            p,
            self.invalid.view(-1),
            limit,
            extent,
        )
        end("ad", "two", two)

    def layers(self, L):
        """Layers 2..19 with their views of the owning pool."""
        found = [self.r._staged_layers[i] for i in range(2, 20)]
        if found[0] is not L:
            raise ValueError("layer owner changed")
        if any(x.swa is None or x.comp is None for x in found):
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            pool = get_token_to_kv_pool()
            if pool.get_swa_raw_buffer(2).data_ptr() != L.swa.data_ptr():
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

    def consume(self, unit, L, keys, slots, pos, limit):
        """The table layer ``L`` reads: written by `_windows` and its selecting layer."""
        q, follow = divmod(L.i - 2, GROUP)
        if (
            not follow
            or self.issued != (q, self.key_of(L, keys, slots, pos))
            or limit < self.limit
        ):
            raise RuntimeError(("no published table", L.i))
        unit.use_table = (L.i, self.shared[q * 5 + follow - 1], self.p)


def dispatch(runner, L, plan, backend, keys, slots, pos, pending, pre, comp):
    if _active is None or runner is not _active.ref:
        raise RuntimeError("wrong FULL owner")
    return _active.issue(L, plan, backend, keys, slots, pos, pending, pre, comp)


def consume(runner, unit, L, keys, slots, pos, limit):
    if _active is None or runner is not _active.ref:
        raise RuntimeError("wrong FULL owner")
    _active.consume(unit, L, keys, slots, pos, limit)
