# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Dispatch of layers 0/1 and 2/8/14/20 of a wide (12/24/48 rows) step on ATOM's kernels.

``Index`` is the step's one dispatcher of
selecting layers: it keeps ``wix.Wide`` for layers 24/28/32/36 and puts the
layers before them in front. What runs here is decided once, at layer 0; the
first layer that does also begins the step (``publish.NativeTarget.start``), so
one owner's mailboxes have one epoch for all of layers 0..39.
"""

from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import attn_pre as k1
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import layer_post as k2
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    uncached_bytes,
)

from .dynamic import extent
from .unit import Planes
from .w4_meta import issue
from .wix import WIX, Wide
from .wix_meta import _wide_blocks
from .wx2_meta import (
    SELECTING,
    check,
    kind,
    places,
    ring_rows,
    safe_table,
    usable,
    walk,
    workspace,
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
    "srt/layers/attention/dsv4/low_ratio_backend_hip.py": (
        "low_ratio_decode_rows_are_identity",
        "low_ratio_decode_rows_fit_candidate_span",
    ),
}


FULL = (2, 8, 14)
SOURCE = 20
FRONT_WIDTHS = (24, 48)


def layers(rows):
    """The layers a width binds beside the ordinary and REINDEX ones."""
    return ((0, 1) if rows in FRONT_WIDTHS else ()) + (*FULL, SOURCE)


def names(*tensors):
    return tuple((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in tensors)


class Index(Wide):
    def __init__(self, parent):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import compress
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
            hip_ipc,
            sgl_hip,
        )

        super().__init__(parent)
        r, dev = parent.owner, self.device
        self.full, self.sets = {}, {}
        for n in self.widths:
            x = self.full[n] = workspace(dev, n, True)
            first = self.planes[n]
            self.sets[n] = [
                Planes(
                    first.pool,
                    first.ring_off,
                    first.ring_slots,
                    x.ring_rows,
                    first.selection,
                    x.bounds[s],
                    x.meta[s],
                    x.positions,
                )
                for s in range(3)
            ]
            for p in self.sets[n]:
                p.check(dev, n)
            # layers 24..39 keep their module: its tables, status planes and
            # rows are this one's, whoever writes them
            w = self.info[n]
            w.tables, w.errors, w.context = x.tables[24:], x.errors[4:], x.context
            self.planes[n] = self.sets[n][2]
        lo, hi = (
            r.peers.plain.data_ptr(),
            r.peers.plain.data_ptr() + r.peers.plain.nbytes,
        )
        self.words = {i: r._full["irow"][i] for i in (*FULL, SOURCE)}
        self.blocks = r._full["icand"]
        for t, columns in (
            *((t, 512) for t in self.words.values()),
            (self.blocks, 2048),
        ):
            if (
                t.ndim != 2
                or t.shape[0] < max(self.widths, default=0)
                or t.shape[1] != columns
                or t.dtype != torch.int32
                or not t.is_contiguous()
                or t.data_ptr() % 16
                or not lo <= t.data_ptr() < t.data_ptr() + t.nbytes <= hi
            ):
                raise ValueError("selection outputs outside the peer buffer")
        self.parts = uncached_bytes(compress.parts_bytes(max(self.widths)), dev)
        sgl_hip.validate(
            hip_ipc._DEFAULT_RUNTIME,
            self.parts.data_ptr(),
            self.parts.nbytes,
            parent.rank,
        )
        self.heads = ()  # this step's layers here, in order
        self.done = []
        self.open = 0
        self.plan = None
        self.weights = None

    # ---- the step ----

    def begun(self, rows):
        """At layer 3: whether this step's first native layer came before it."""
        got = self.open == rows and bool(self.heads)
        self.open = 0
        if not got:
            self.heads, self.done = (), []
        return got

    def serves(self, i):
        """Whether a table published here is what ordinary layer ``i`` reads."""
        return (
            self.on
            if i > 24
            else SOURCE in self.heads
            if i > SOURCE
            else 2 in self.heads and i > 2
        )

    def order(self):
        return (SOURCE, *WIX) if SOURCE in self.heads else WIX

    def taken(self):
        return tuple(self.done)

    def produced(self, plan):
        """Whether ATOM's layer 20 left this step's candidate blocks."""
        return SOURCE in self.done and plan is self.plan

    def bound_layers(self, first, count):
        """Layers first .. first + count - 1 with their views of the owning pool."""
        found = [
            self.parent.owner._staged_layers[i] for i in range(first, first + count)
        ]
        if any(x.swa is None or x.ratio and x.comp is None for x in found):
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

            pool = get_token_to_kv_pool()
            for x in found:
                if x.swa is None:
                    x.swa, x.swa_block = (
                        pool.get_swa_raw_buffer(x.i),
                        pool.get_swa_key_page_size(),
                    )
                if x.ratio and x.comp is None:
                    x.comp = pool.get_extra_key_buffer(x.i).view(torch.uint8)
                    x.comp_block = pool.get_extra_key_page_size(x.i)
        return found

    def decide(self, runner, plan, backend, batch, rows, tok_par):
        """The layers of this step that run here. SGLang's own host-side answers,
        the same on every rank and, under a graph, the captured variant's."""
        if not (
            tok_par
            and plan.state["tok_par"]
            and plan.key.tokens_per_request == 6
            and batch.batch_size * 6 == rows
            and batch.forward_mode.is_target_verify()
            and not backend.is_dspark_draft
            and runner.tp == 4
            and not plan.state.get("engram_host")
        ):
            return ()
        got = (0, 1) if 0 in layers(rows) else ()
        if not (runner.isel_bound() == 1048704 and runner.iq_fused(rows, True)):
            return got
        from sgl_amd_mono.deepseek_v41.persistent.forward import _comp_args

        staged = self.parent.owner._staged_layers
        self.bound_layers(2, 18)
        for i in FULL:
            # SGLang's test that a compressor may run on its ring, pool and plane
            comp = _comp_args(runner, staged[i], plan, backend, batch, rows, tok_par)
            if comp is None or comp[:2] != (6, True):
                return got
        got += FULL
        from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
            low_ratio_decode_rows_are_identity,
            low_ratio_decode_rows_fit_candidate_span,
        )

        L = staged[SOURCE]
        if (
            runner.addr_flow is not None
            and L.k1.iq_w is not None
            and L.ratio == 1
            and L.cw is None
            and not low_ratio_decode_rows_are_identity(
                backend=backend, forward_batch=batch, ratio=1
            )
            and not low_ratio_decode_rows_fit_candidate_span(
                backend=backend, forward_batch=batch
            )
        ):
            got += (SOURCE,)
        return got

    def first(self, runner, plan, L, backend, batch, rows, tok_par):
        """This dispatcher where layer ``L`` of the step runs here, else None."""
        if rows not in self.widths:
            return None
        if L.i == 0:
            self.open = 0
            self.done = []
            self.plan = plan
            self.heads = self.decide(runner, plan, backend, batch, rows, tok_par)
        elif self.plan is not plan:
            raise RuntimeError(("a step without its layer 0", L.i))
        return self if L.i in self.heads else None

    # ---- the metadata of all of them, before the first ----

    def prepare_step(self, plan, backend, keys, slots, pos):
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        from sgl_amd_mono.deepseek_v41.persistent.forward import _index_plane

        host = self.parent
        r = host.owner
        n = r.rows
        info = self.full[n]
        own = n // 4
        first = self.heads[0]
        last = 39 if SOURCE in self.heads else 19 if 2 in self.heads else 1
        found = self.bound_layers(first, last + 1 - first)
        fm = backend.forward_metadata
        md, core = fm.core_attn_metadata, fm.core_metadata
        sw, sl = keys[:2]
        limit = min(r.bindings[i].cos.shape[0] for i in range(first, last + 1))
        sides, records, winners, nreq, heads = (
            {},
            {},
            [],
            0,
            [i for i in (*FULL, SOURCE) if i in self.heads],
        )
        self.capacity, self.tables, self.names = {}, {}, {}
        self.sources = {}
        for ratio in (2, 1):
            group = [i for i in heads if kind(i) == (0, 2, 1)[ratio]]
            if not group:
                continue
            index = fm.low_ratio_indexer_metadata(ratio)
            if index.compressed_page_size != 64:
                raise ValueError("index page size")
            page = md.sparse_page_indices(ratio)
            raw_idx = md.sparse_raw_indices(ratio)
            md.drop_folded_sparse_indices(ratio)
            caps = md.sparse_topk_lengths(ratio)
            sides[ratio] = SimpleNamespace(
                raw=core.raw_out_loc,
                iloc=core.c2_out_loc if ratio == 2 else core.c1_out_loc,
                bounds=index.compressed_seq_lens,
                caps=caps,
                table=index.page_table,
                req=fm.low_ratio_req_indices,
            )
            self.tables[ratio] = index.page_table
            self.names[ratio] = names(sw, sl, page, caps, slots, pos)
            for i in group:
                L = found[i - first]
                if L.plane is None:
                    L.plane = _index_plane(L=L, M=n, meta=index, raw_idx=raw_idx)
                self.capacity[i] = usable(L.comp, L.comp_block, L.plane, extent)
                w = self.compressor(L, r.bindings[i].key[1])
                limit = min(limit, w["freqs"].shape[0])
                self.sources[i] = (L, w)
                winners.append(self.words[i][:n])
            records[ratio] = min(self.capacity[i] for i in group)
        if 2 in sides:
            pool = get_token_to_kv_pool()
            self.rings = {i: pool.get_attention_compress_states(i) for i in FULL}
            nreq = min(ring_rows(s, self.device, extent) for s in self.rings.values())
        self.names[0] = names(sw, sl, slots, pos)
        check(
            found,
            first,
            sw,
            sl,
            slots,
            pos,
            sides,
            r.unit.kvrow,
            winners,
            info,
            limit,
            extent,
        )
        status = issue(
            found,
            first,
            sw,
            sl,
            slots,
            pos,
            sides,
            r.unit.kvrow,
            info,
            limit,
            r.rank * own,
            nreq,
            records,
        )
        self.limit = limit
        host.bad_keys.append(info.invalid[first : last + 1])
        host.bad_slots.append(info.flags)
        if sides:
            host.bad_keys.extend((status, info.errors[: len(heads)]))
            self.safe = {
                q: safe_table(info, q, t.shape[1]) for q, t in self.tables.items()
            }
            walk(info, self.safe[2], {q: r.walk_plans[q] for q in sides}, r.rank * own)

    def compressor(self, L, key):
        """Layer ``L``'s compressor tensors, checked against its build."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import runner as nr

        if L.i == SOURCE:
            from .ri_live import compressor

            if self.weights is None:
                self.weights = compressor(
                    L,
                    SimpleNamespace(compress_eps=key.eps, compress_k_eps=key.k_eps),
                    self.device,
                )
            return self.weights
        w = L.cw
        if nr.f32_bits(w["eps"]) != nr.f32_bits(key.eps) or nr.f32_bits(
            w["keps"]
        ) != nr.f32_bits(key.k_eps):
            raise ValueError("compressor epsilon drift")
        for name, shape in (
            ("w", (1024, 5120)),
            ("wk", (128, 512)),
            ("kn", (128,)),
            ("nw", (512,)),
        ):
            t = w[name]
            if t.shape != shape or t.dtype != torch.bfloat16 or not t.is_contiguous():
                raise ValueError((name, tuple(t.shape), t.dtype))
            extent(t, self.device, 16)
        t = w["freqs"]
        if (
            t.dtype != torch.float32
            or t.ndim != 2
            or t.shape[1] != 64
            or not t.is_contiguous()
        ):
            raise ValueError("RoPE table")
        extent(t, self.device, 8)
        return w

    # ---- the layers ----

    def state(self, fold, pending, pre, n):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )

        x, res, post, comb = pending
        if (x is not None) != fold or res is None or pre is None:
            raise ValueError(
                "folded state required" if fold else "settled state required"
            )
        res, pre = (
            res.reshape(1, n, 4, 5120).contiguous(),
            pre.reshape(1, n, 4).contiguous(),
        )
        if not fold:
            return SinglePassHCState(res, pre)
        return SinglePassHCState(
            res,
            pre,
            x.reshape(1, n, 5120).contiguous(),
            post.reshape(1, n, 4).contiguous(),
            comb.reshape(1, n, 4, 4).contiguous(),
        )

    def lead(self, runner, L, plan, backend, keys, slots, pos, pending, pre):
        host = self.parent
        r = host.owner
        i, n = L.i, pos.numel()
        if (
            runner is not host.runner
            or plan is not self.plan
            or n not in self.widths
            or len(self.done) >= len(self.heads)
            or i != self.heads[len(self.done)]
        ):
            raise RuntimeError(("out of order wide layer", i, self.heads, self.done))
        if not self.done:
            # The one begin of this step: layer 3 finds it done (``begun``).
            host.start(n)
            self.open = n
            from . import tb_live

            if not tb_live.ready(self, plan, keys, slots, pos):
                tb_live.tables(self, plan, backend, keys, slots, pos)
        if (
            r.rows != n
            or i > 3
            and (self.open or host.next != host.order[i - 1] + 1)
            or i < 3
            and self.open != n
        ):
            raise RuntimeError(("wide layer outside its step", i))
        ratio = (0, 2, 1)[kind(i)]
        if (
            names(*(keys[:2] if not ratio else keys), slots, pos) != self.names[ratio]
            or ratio
            and (not L.index or L.ratio != ratio)
        ):
            raise ValueError("step inputs changed inside a step")
        info = self.full[n]
        item = r.bindings[i]
        state = self.state(item.pre.fold, pending, pre, n)
        if ratio:
            out = self.split(L, i, n, ratio, item, state, info)
        else:
            r.unit.use_table = (i, info.tables[i], self.sets[n][0])
            out = r.ordinary(i, state)
        host.state = out
        self.done.append(i)
        if i == SOURCE:
            host.ri_seen.append(i)
        # Own rows only, as every wide layer: the next reader is a native fold, an
        # SGLang layer or its Engram gate, all of which read a row on its owner.
        return (
            out.pending.view(n, 5120),
            out.residual.view(n, 4, 5120),
            out.post_mix.view(n, 4, 1),
            out.combination.view(n, 4, 4),
            out.pre_mix.view(n, 4),
        )

    def split(self, L, i, n, ratio, item, state, info):
        """Front, compressor, back of compressing layer ``i``."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
            SinglePassHCState,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            compress as cp,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
            POST_TAG0,
        )

        r = self.parent.owner
        md = r.metadata[i]
        stream = torch.cuda.current_stream
        front, comp, back = item.key
        source, w = self.sources[i]
        spec = r.model.topology[i]
        if source is not L or spec.topk_owner != i or spec.kv_owner != i:
            raise ValueError("selection topology")
        s = self.sets[n][kind(i)]
        visible = info.visible[kind(i)]
        rope = SimpleNamespace(cos_cache=item.cos, sin_cache=item.sin)
        tab = info.tables[i].data_ptr()
        words = self.words[i].data_ptr()
        at = dict(pos=s.positions.data_ptr())
        # 1. K1: q, the index query, the window rows (into the pool and ``kvrow``),
        # every rank's normed rows
        args, res, gates = r._front_args(
            i, item.pre, item.weights, state, md.cache, md.step, rope
        )
        args.update(r._tail_args())
        args.update(
            at,
            ring=r.unit.kvrow.data_ptr(),
            ring_scale=tab + 640 * n * 16,
            ring_rows=s.ring_rows.data_ptr(),
            ring_off=0,
            ibound=visible.data_ptr(),
            layer=i,
            tl=0,
        )
        self.launch(r.unit.held[front], k1.ABI, args)
        # 2. the compressor: every row's record, ring entry and index key, on every rank
        loc, iloc = (info.loc2, info.iloc2) if ratio == 2 else (info.loc1, info.iloc1)
        ring = self.rings[i] if ratio == 2 else None
        args = dict.fromkeys(cp.ABI.names, 0)
        args.update(
            x=r.normed.data_ptr(),
            w=w["w"].data_ptr(),
            parts=self.parts.data_ptr(),
            cplan=info.req.data_ptr(),
            ncap=n,
            wplan=loc.data_ptr(),
            nwcap=n,
            slots=s.positions.data_ptr(),
            kv_state=ring.kv_score_buffer.kv_score.data_ptr()
            if ring is not None
            else 0,
            ring=ring.ring_size if ring is not None else 1,
            norm_w=w["nw"].data_ptr(),
            cos=w["freqs"].data_ptr(),
            pages=L.comp.data_ptr(),
            page_stride=L.comp.stride(0),
            tables=iloc.data_ptr(),
            table_stride=2,
            per_page=L.comp_block,
            wk=w["wk"].data_ptr(),
            k_norm_w=w["kn"].data_ptr(),
            ivals=L.plane[0].data_ptr(),
            iscales=L.plane[1].data_ptr(),
            scratch=r.compressor.scratch.data_ptr(),
            layer=i,
        )
        self.launch(r.unit.held[comp], cp.ABI, args)
        # 3. K2: score, select, publish, attention, MoE
        r.bounds[i] = s.bounds
        r.irow[i] = self.words[i]
        src = r.model.layers[i].attn
        block = SimpleNamespace(
            attn=SimpleNamespace(
                indexer=None, attn_sink=src.attn_sink, softmax_scale=src.softmax_scale
            )
        )
        args = r._attn_post_args(
            spec, block, item.weights, res, gates, md.step, md.cache, rope
        )
        args.update(r._moe_args(item.weights))
        args.update(r._tail_args())
        safe = self.safe[ratio]
        args.update(
            at,
            layer=POST_TAG0 + i,
            queue_words=r._queue_words(i),
            tl=0,
            kmeta=s.meta.data_ptr(),
            ring_slots=s.ring_slots,
            ring_off=s.ring_off,
            pool=tab,
            pool_scale=0,
            window=L.comp.data_ptr(),
            window_scale=info.errors[SELECTING.index(i)].data_ptr(),
            main_off=self.capacity[i],
            page_rows=L.comp.stride(0),
            rows_per_page=L.comp_block,
            table=safe.data_ptr(),
            sel=words,
            irow=words,
            topk=512,
            isel=info.raw.data_ptr(),
            sbound=s.bounds.data_ptr(),
            iact=1,
            iq=r.iq.data_ptr(),
            iqs=r.iq_scale.data_ptr(),
            iw=r.iw.data_ptr(),
            plane=L.plane[0].data_ptr(),
            pscale=L.plane[1].data_ptr(),
            ibatch=info.owner.data_ptr(),
            iplan=r.walk_plans[ratio].data_ptr(),
            itab=safe.data_ptr(),
            itab_stride=safe.shape[1],
            itab_len=safe.shape[1],
            ishift=3,
            ibound=visible.data_ptr(),
            ilift=0,
            iprod=int(i == SOURCE),
            icand=self.blocks.data_ptr(),
            icout=self.blocks.data_ptr(),
            # the tables of the layers behind (``sgl_publish``): five, three behind 20
            ixsel=info.tables[i + 1].data_ptr(),
        )
        if (
            info.tables[i + 2].data_ptr() - info.tables[i + 1].data_ptr()
            != places(n) * 16
        ):
            raise ValueError("table stride")
        self.launch(r.unit.held[back], k2.ABI, args)
        a, b, c = r.gates_ffn
        return SinglePassHCState(r.res_ffn, a, r.ffn_out, b, c)

    @staticmethod
    def launch(fn, abi, args):
        if args.keys() != set(abi.names):
            raise ValueError(("ABI drift", sorted(set(args) ^ set(abi.names))))
        _run_compiled(fn, *abi.pack(args), torch.cuda.current_stream())

    # ---- the readers ----

    def consume(self, unit, L, keys, slots, pos):
        """The table ordinary layer ``L`` reads: the window launch's and its selecting layer's."""
        i, r = L.i, self.parent.owner
        if i > 24:
            return super().consume(unit, L, keys, slots, pos)
        head = SOURCE if i > SOURCE else (i - 2) // 6 * 6 + 2
        ratio = (0, 2, 1)[kind(i)]
        if i == head or not self.done or self.done[-1] != head:
            raise RuntimeError(("selection of this group not published", i))
        source, _ = self.sources[head]
        if (
            names(*keys, slots, pos) != self.names[ratio]
            or names(L.comp) != names(source.comp)
            or L.comp_block != source.comp_block
            or unit is not r.unit
            or r.bindings[i].cos.shape[0] < self.limit
        ):
            raise ValueError("selection inputs changed inside a step")
        n = r.rows
        unit.use_table = (i, self.full[n].tables[i], self.sets[n][kind(i)])

    def prepare(self, runner, L, plan, backend, keys, slots, pos):
        """Layers 24..36's candidates: ATOM's own where layer 20 ran here."""
        if not self.produced(plan):
            return super().prepare(runner, L, plan, backend, keys, slots, pos)
        host = self.parent
        r = host.owner
        n = r.rows
        own = n // 4
        info, x, full = self.info[n], self.planes[n], self.full[n]
        source, _ = self.sources[SOURCE]
        if (
            names(*keys, slots, pos) != self.names[1]
            or names(L.comp) != names(source.comp)
            or names(*L.plane) != names(*source.plane)
        ):
            raise ValueError("REINDEX does not share the producer's keys and rows")
        table = self.tables[1]
        cand = self.blocks[r.rank * own : (r.rank + 1) * own]
        usable_ = self.capacity[SOURCE]
        _wide_blocks[(own,)](
            cand,
            table,
            x.meta,
            info.ids,
            info.blocks,
            info.page_bad,
            r.rank * own,
            cand.stride(0),
            table.stride(0),
            usable_ // 64,
            num_warps=4,
        )
        self.identity = self.key_of(L, keys, slots, pos)
        self.usable = usable_
        self.table = table
        host.bad_keys.extend((full.errors[4:], info.page_bad))
