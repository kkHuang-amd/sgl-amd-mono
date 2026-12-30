# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Dispatch of layers 24/28/32/36 of a wide (12/24/48 rows) step, one ATOM launch each.

SGLang owns the pool, the index pages and the candidate blocks (layer 20 is still
its own). This module only binds them, checked, to the layer ABI. A step whose
rows SGLang would not score within candidates keeps SGLang's kernels: decided
once, at layer 24.
"""

from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .dynamic import extent
from .unit import Planes
from .wix_meta import FIRST, GROUP, LAYERS, WIDTHS, check, issue, places, workspace

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_fit_candidate_span",
    ),
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
}


WIX = (24, 28, 32, 36)


def eligible(runner, plan, L, backend, batch, rows):
    from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
        low_ratio_decode_rows_are_identity,
        low_ratio_decode_rows_fit_candidate_span,
    )

    cand = plan.state.get("k2i candidates")
    return (
        rows in WIDTHS
        and plan.state["tok_par"]
        and plan.key.tokens_per_request == 6
        and batch.batch_size * 6 == rows
        and batch.forward_mode.is_target_verify()
        and not backend.is_dspark_draft
        and runner.tp == 4
        and runner.addr_flow is not None
        and runner.iq_fused(rows, True)
        and runner.isel_bound() == 1048704
        and L.k1.iq_w is not None
        and L.ratio == 1
        and L.cw is None
        and cand is not None
        and plan.state.get("addr producer") is cand
        and not low_ratio_decode_rows_are_identity(
            backend=backend, forward_batch=batch, ratio=1
        )
        and not low_ratio_decode_rows_fit_candidate_span(
            backend=backend, forward_batch=batch
        )
    )


class Wide:
    def __init__(self, parent):
        self.parent = parent
        self.device = dev = parent.device
        r = parent.owner
        self.widths = tuple(n for n in parent.widths if n > 6)
        self.info = {n: workspace(dev, n) for n in self.widths}
        self.planes = {n: Planes.compact(dev, n) for n in self.widths}
        # The winners' words: ATOM's own rows of the peer buffer, at one offset
        # on every rank. The full ones: ``r.irow`` is cut to the bound width's rows
        # and ``owner.ordinary`` rebinds its entries.
        base, end = (
            r.peers.plain.data_ptr(),
            r.peers.plain.data_ptr() + r.peers.plain.nbytes,
        )
        self.irow = {}
        for i in WIX:
            t = r._full["irow"][i]
            if (
                t.ndim != 2
                or t.shape[0] < max(self.widths, default=0)
                or t.shape[1] != 512
                or t.dtype != torch.int32
                or not t.is_contiguous()
                or t.data_ptr() % 16
                or not base <= t.data_ptr() < t.data_ptr() + t.nbytes <= end
            ):
                raise ValueError(("winner rows outside the peer buffer", i))
            self.irow[i] = t
        self.on = False
        self.next = 0
        self.identity = None

    def reset(self):
        if self.on and self.next != len(WIX):
            raise RuntimeError("incomplete wide selection")
        self.on = False
        self.next = 0
        self.identity = None

    def layers(self, L):
        """Layers 24..39 with their views of the owning pool."""
        staged = self.parent.owner._staged_layers
        found = [staged[i] for i in range(FIRST, FIRST + LAYERS)]
        if found[0] is not L:
            raise ValueError("layer owner changed")
        if any(x.swa is None or x.comp is None for x in found):
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            pool = get_token_to_kv_pool()
            if pool.get_swa_raw_buffer(FIRST).data_ptr() != L.swa.data_ptr():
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

    def prepare(self, runner, L, plan, backend, keys, slots, pos):
        host = self.parent
        r = host.owner
        n = r.rows
        index = backend.forward_metadata.low_ratio_indexer_metadata(1)
        table = index.page_table
        if index.compressed_page_size != 64:
            raise ValueError("ratio-one page size")
        # SGLang splits candidates by request, ATOM selections by row; both give
        # this rank its quarter, or SGLang scored every row on every rank.
        own = n // 4
        first = r.rank * own
        ranges = runner.index_ranges(n, 6)
        lo, hi = (0, n) if ranges is None else ranges[runner.rank]
        cand = plan.state["k2i candidates"].ids
        if (
            runner.rank != r.rank
            or cand.ndim != 2
            or cand.shape[0] != hi - lo
            or not lo <= first < first + own <= hi
        ):
            raise ValueError(("candidate rows", lo, hi, first, tuple(cand.shape)))
        cand = cand[first - lo : first - lo + own]
        layers = self.layers(L)
        info, x = self.info[n], self.planes[n]
        limit = min(r.bindings[i].cos.shape[0] for i in range(FIRST, FIRST + LAYERS))
        bounds = index.compressed_seq_lens
        winners = [self.irow[i][:n] for i in WIX]
        usable = check(
            layers,
            keys,
            slots,
            pos,
            bounds,
            table,
            cand,
            L.plane,
            r.unit.kvrow,
            winners,
            x,
            info,
            limit,
            extent,
        )
        issue(
            layers,
            keys,
            slots,
            pos,
            bounds,
            table,
            cand,
            r.unit.kvrow,
            x,
            info,
            first,
            usable,
            limit,
        )
        self.identity = self.key_of(L, keys, slots, pos)
        self.limit = limit
        self.usable = usable
        self.table = table
        host.bad_keys.extend((info.invalid, info.errors, info.page_bad))
        host.bad_slots.append(info.flags)

    def consume(self, unit, L, keys, slots, pos):
        """The table layer ``L`` reads: written by `_wide_windows` and its selecting layer."""
        i, r = L.i, self.parent.owner
        q, follow = divmod(i - FIRST, GROUP)
        if not self.on or not follow or self.next != q + 1:
            raise RuntimeError(("selection of this group not published", i))
        if (
            self.key_of(L, keys, slots, pos) != self.identity
            or unit is not r.unit
            or r.bindings[i].cos.shape[0] < self.limit
        ):
            raise ValueError("selection inputs changed inside a step")
        unit.use_table = (i, self.info[r.rows].tables[i - FIRST], self.planes[r.rows])

    def run(self, runner, L, plan, backend, keys, slots, pos):
        from sgl_amd_mono.deepseek_v41.persistent.forward import _index_plane
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            layer as kl,
        )

        host = self.parent
        r = host.owner
        i, n = L.i, r.rows
        if not self.on:
            if i != WIX[0] or self.next:
                raise RuntimeError(("out of order wide selecting layer", i))
            self.on = True
        q = self.next
        if (
            runner is not host.runner
            or n not in self.widths
            or pos.numel() != n
            or r.unit.ri
            or q >= len(WIX)
            or i != WIX[q]
            or host.next != host.order[i - 1] + 1
            or not L.index
            or L.ratio != 1
            or L.cw is not None
        ):
            raise RuntimeError(("out of order wide selecting layer", i))
        backend.forward_metadata.core_attn_metadata.drop_folded_sparse_indices(1)
        if L.plane is None:
            meta = backend.forward_metadata.low_ratio_indexer_metadata(1)
            L.plane = _index_plane(
                L=L,
                M=n,
                meta=meta,
                raw_idx=backend.forward_metadata.core_attn_metadata.sparse_raw_indices(
                    1
                ),
            )
        if q == 0:
            self.prepare(runner, L, plan, backend, keys, slots, pos)
            self.source = L.plane
        elif self.key_of(L, keys, slots, pos) != self.identity or any(
            a.data_ptr() != b.data_ptr() or a.numel() != b.numel()
            for a, b in zip(L.plane, self.source, strict=True)
        ):
            raise ValueError("REINDEX does not share the producer's keys and rows")
        item, md = r.bindings[i], r.metadata[i]
        if item.key.compress_ratio or not item.key.pre.tok_par or item.pre.tokens != n:
            raise ValueError("wrong layer build")
        if (
            host.state.pending.data_ptr() != r.ffn_out.data_ptr()
            or host.state.residual.data_ptr() != r.res_ffn.data_ptr()
        ):
            raise RuntimeError("lost native column ownership")
        spec = r.model.topology[i]
        if spec.topk_owner != i or spec.kv_owner != 20:
            raise ValueError("selection topology")
        info, x = self.info[n], self.planes[n]
        rope = SimpleNamespace(cos_cache=item.cos, sin_cache=item.sin)
        front, res, gates = r._front_args(
            i, item.pre, item.weights, host.state, md.cache, md.step, rope
        )
        r.bounds[i] = x.bounds
        r.irow[i] = self.irow[i]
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
        tab = info.tables[q * GROUP].data_ptr()
        winners = self.irow[i].data_ptr()
        args.update(
            layer=i,
            queue_words=r._queue_words(i),
            tl=0,
            kvrow=r.unit.kvrow.data_ptr(),
            k1_ring=tab,
            k1_ring_scale=tab + 640 * n * 16,
            k1_ring_rows=x.ring_rows.data_ptr(),
            k1_ring_off=x.ring_off,
            k1_pos=x.positions.data_ptr(),
            pos=x.positions.data_ptr(),
            kmeta=x.meta.data_ptr(),
            ring_slots=x.ring_slots,
            ring_off=x.ring_off,
            pool=tab,
            pool_scale=0,
            # the winners' records and their status plane
            window=L.comp.data_ptr(),
            window_scale=info.errors[q].data_ptr(),
            main_off=self.usable,
            page_rows=L.comp.stride(0),
            rows_per_page=L.comp_block,
            # a winner's page: own row's entry of the step's page table
            table=self.table.data_ptr(),
            bstride=self.table.stride(0),
            sel=winners,
            irow=winners,
            topk=512,
            isel=info.raw.data_ptr(),
            sbound=x.bounds.data_ptr(),
            iact=1,
            iq=r.iq.data_ptr(),
            iqs=r.iq_scale.data_ptr(),
            iw=r.iw.data_ptr(),
            plane=L.plane[0].data_ptr(),
            pscale=L.plane[1].data_ptr(),
            ibatch=info.zero.data_ptr(),
            iplan=info.zero.data_ptr(),
            itab=info.blocks.data_ptr(),
            itab_stride=2048,
            itab_len=2048,
            ishift=0,
            ibound=info.context.data_ptr(),
            ilift=1,
            iprod=0,
            icand=info.ids.data_ptr(),
            icout=info.ids.data_ptr(),
            # the three tables behind this layer's own (``sgl_publish``)
            ixsel=info.tables[q * GROUP + 1].data_ptr(),
        )
        if args.keys() != set(kl.ABI.names):
            raise ValueError("layer ABI drift")
        if (
            info.tables[q * GROUP + 2].data_ptr()
            - info.tables[q * GROUP + 1].data_ptr()
            != places(n) * 16
        ):
            raise ValueError("table stride")
        _run_compiled(
            r.unit.held[item.key], *kl.ABI.pack(args), torch.cuda.current_stream()
        )
        a, b, c = r.gates_ffn
        host.state = SinglePassHCState(r.res_ffn, a, r.ffn_out, b, c)
        host.ri_seen.append(i)
        self.next = q + 1
        # As ``publish`` returns a wide layer: only the next native fold may
        # read the owner columns at this point.
        return (
            r.ffn_out.view(n, 5120),
            r.res_ffn.view(n, 4, 5120),
            b.view(n, 4, 1),
            c.view(n, 4, 4),
            a.view(n, 4),
        )


def select(host, runner, plan, L, backend, batch, rows):
    """The dispatcher where this step's layer ``L`` runs here, else None."""
    if host.runner is not runner:
        raise RuntimeError("wrong wide owner")
    x = host.wix
    if x is None or rows not in x.widths:
        return None
    if L.i == WIX[0]:
        return x if eligible(runner, plan, L, backend, batch, rows) else None
    return x if x.on else None
