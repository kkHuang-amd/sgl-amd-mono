# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""One ordinary layer in one launch, bound to SGLang's weights and pool (TP4).

Use inside the native runner's step, after its original collective preparation,
metadata staging and mailbox begin. No independent counters or launches.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import runner as nr
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
    SinglePassHCState,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import attn_post as k2a
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import attn_pre as k1
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import col_gather as cg
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import layer as kl
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import layer_post as k2
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.dims import (
    Dims,
    kvrow_bytes,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import AttentionMode
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.weights import (
    LayerWeights,
    expected,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.code_objects import (
    COMPILED_CODE,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_kernels import (
    StepKernels,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import hand_off

from .loader import native_layout


def paged_rowgroup(key):
    """ATOM's rowgroup units on SGLang's records: where ATOM's own plan takes
    them, in the target's token-parallel REUSE and REINDEX layers only."""
    q = key.post
    return bool(
        q.attn_mla_rowgroup
        and q.tokens in (12, 24, 48)
        and q.tok_par
        and key.pre.tok_par
        and q.attn_sel
        and not q.block_rows
        and not key.pre.normed_out
        and bool(q.index_bound_max) == bool(key.pre.feeds_index)
        and not key.engram_host
        and not key.compress_ratio
    )


def draft_rowgroup(key):
    """ATOM's rowgroup units in the DSpark draft: window keys only, every head
    group a row, where ATOM's own plan takes them (from 10 rows)."""
    p, q = key.pre, key.post
    return bool(
        q.attn_mla_rowgroup
        and q.tokens in (10, 20, 40)
        and q.block_rows == 5
        and not q.attn_sel
        and p.shard
        and q.shard
        and not p.tok_par
        and not q.tok_par
        and not p.normed_out
        and not p.feeds_index
        and not q.index_bound_max
        and not key.engram_host
        and not key.compress_ratio
    )


def order_first(q):
    """``AttnPostBuild.rg`` of a target layer of two requests on SGLang's records."""
    if q.tokens != 12 or not q.tok_par or not q.attn_sel or q.block_rows:
        return 0
    return 15 if q.index_bound_max else 2


def before_selection(q):
    """``AttnPostBuild.rs`` (and at 6 rows ``AttnPreBuild.rs``, bit 16) of a target layer that selects."""
    if (
        not q.index_bound_max
        or not q.attn_sel
        or q.block_rows
        or q.tok_par != (q.tokens > 6)
    ):
        return 0
    return {6: 12}.get(q.tokens, 0)


def wide_keys(plan, index, rows, layer_build):
    """The builds of a compressing layer (front, compressor, back) or of layer
    0 or 1 (one layer kernel) in a step of several requests, on SGLang's pool."""
    shape = plan.layers[index]
    pre, post = plan.layer_keys(rows)[index], plan.stage_post_keys(rows)[index]
    if (
        rows not in (12, 24, 48)
        or not pre.tok_par
        or not post.tok_par
        or pre.shard
        or post.shard
        or pre.aux
        or post.experts_mega
        or not post.attn_sel
        or post.block_rows
        or post.collapse_out
        or post.attn_mla_rowgroup
    ):
        raise ValueError(("unexpected wide geometry", index, rows))
    paged = lambda k: replace(k, kv_fp8=False)
    if index in (0, 1):
        if (
            shape.mode.value != "window"
            or shape.ratio
            or pre.fold
            or pre.embed_in != (index == 0)
            or pre.feeds_index
            or pre.normed_out
            or bool(shape.engram) != (index == 1)
            or shape.compresses
            or shape.indexes
        ):
            raise ValueError("initial window topology")
        # SGLang's embedding launch leaves the four settled streams.
        pre = replace(pre, embed_in=False)
        if not plan.fuses(rows, shape, pre):
            raise ValueError("not a single-layer dispatch")
        key = layer_build(rows, pre, ratio=0, post=post)
        if (
            key.engram_host
            or key.compress_ratio
            or key.post.index_bound_max
            or key.post.attn_mla_rowgroup != (rows != 12)
        ):
            raise ValueError("unexpected window build")
        return replace(key, pre=paged(key.pre), post=paged(key.post))
    ratio = 1 if index == 20 else 2
    if (
        index not in (2, 8, 14, 20)
        or shape.mode.value != "full"
        or not shape.indexes
        or not shape.compresses
        or bool(shape.engram) != (index == 14)
        or pre.fold != (index != 14)
        or not pre.normed_out
        or pre.embed_in
        or not pre.feeds_index
        or not pre.index_fp4
        or not post.index_bound_max
        or not post.index_fp4
        or not post.index_mfma
        or plan.fuses(rows, shape, pre)
    ):
        raise ValueError(("unexpected wide producer", index))
    comp = plan.compress_key(rows, ratio)
    if comp is None or (comp.rows, comp.ratio, comp.timeline) != (rows, ratio, False):
        raise ValueError("no compressor build")
    return (
        replace(paged(pre), cq=2),
        replace(paged(comp), cq=1),
        replace(
            paged(post),
            rs=before_selection(post),
            attn_mla_rowgroup=rows in (24, 48),
            rg=order_first(post),
            sq=fetched(post, rows in (24, 48), True),
        ),
    )


def keys_first(key):
    """``LayerBuild.kf`` of an ordinary target layer of several requests."""
    p, q = key.pre, key.post
    if not (p.tok_par == q.tok_par == (p.tokens > 6) and p.fold and q.attn_sel) or (
        p.feeds_index
        or p.normed_out
        or q.block_rows
        or q.index_bound_max
        or key.compress_ratio
        or key.engram_host
    ):
        return 0
    if p.tokens == 6:
        return 8  # the score rule of one request
    return {12: 8, 24: 3, 48: 1}.get(p.tokens, 0)


def one_request(key):
    """``LayerBuild.cr`` of a target layer that selects, in a step of one request."""
    if (
        key.pre.tokens != 6
        or not key.pre.feeds_index
        or key.pre.tok_par
        or key.engram_host
    ):
        return 0
    return 4 & {0: 2, 1: 15, 2: 7}[key.compress_ratio]


def fetched(post, units, back):
    """``AttnPostBuild.sq`` of a target layer's units; ``back``: a compressing layer's back launch."""
    if (
        not units
        or post.tokens not in (24, 48)
        or not (post.tok_par and post.attn_sel and post.index_bound_max)
        or post.block_rows
    ):
        return 0
    return 5 & (7 if back else 3)


def compatible_key(key):
    return replace(
        key,
        pre=replace(key.pre, kv_fp8=False, rs=before_selection(key.post) & 16),
        post=replace(
            key.post,
            kv_fp8=False,
            attn_mla_rowgroup=paged_rowgroup(key) or draft_rowgroup(key),
            rs=before_selection(key.post) & 15,
            sq=0
            if key.engram_host or key.compress_ratio or not key.pre.fold
            else fetched(key.post, paged_rowgroup(key), False),
            rg=0
            if key.engram_host or key.compress_ratio or not key.pre.fold
            else order_first(key.post),
            attn_sel=False if key.engram_host else key.post.attn_sel,
        ),
        kf=keys_first(key),
        cr=one_request(key),
    )


@dataclass(frozen=True)
class Binding:
    index: int
    pre: object
    post: object
    key: object
    weights: LayerWeights
    cos: torch.Tensor
    sin: torch.Tensor


def bind(plan, config, index, layer, shuffled, device, tables, rows=6, prior=None):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("cannot bind in capture")
    widths = (5, 10, 20, 40) if plan.draft else (6, 12, 24, 48)
    if (
        rows not in widths
        or (plan.tp, plan.dp, plan.debug, plan.timeline, plan.check)
        != (4, 1, False, False, False)
        or (
            not plan.draft
            and (plan.tok_par(rows), plan.shard(rows)) != (rows > 6, rows == 6)
        )
        or (plan.draft and plan.tok_par(rows))
    ):
        raise ValueError("unexpected TP4 verify plan")
    if not 0 <= index < len(plan.layers) or layer.i != index:
        raise ValueError(index)
    shape = plan.layers[index]
    pre = plan.layer_keys(rows)[index]
    post = plan.stage_post_keys(rows)[index]
    if not plan.draft and rows > 6 and index in (0, 1, 2, 8, 14, 20):
        if (
            prior is None
            or prior.index != index
            or prior.cos.device != device
            or prior.weights.mode != shape.mode
        ):
            raise ValueError("not the same loaded layer")
        key = wide_keys(plan, index, rows, plan.layer_build)
        return Binding(
            index,
            key.pre if index < 2 else key[0],
            key.post if index < 2 else key[2],
            key,
            prior.weights,
            prior.cos,
            prior.sin,
        )
    initial = (
        not plan.draft
        and rows == 6
        and index in (0, 1)
        and Path(__file__).with_name("engram.py").is_file()
    )
    ri = not plan.draft and rows == 6 and index in (20, 24, 28, 32, 36)
    full = not plan.draft and rows == 6 and index in (2, 8, 14)
    wide = not plan.draft and rows in (12, 24, 48) and index in (24, 28, 32, 36)
    if wide:
        if (
            shape.layer_id != index
            or shape.mode != AttentionMode.REINDEX
            or not shape.indexes
            or shape.engram
            or shape.compresses
            or shape.compress_ratio
            or pre.normed_out
            or not pre.fold
            or not pre.feeds_index
            or not pre.index_fp4
            or not pre.tok_par
            or pre.shard
            or post.shard
            or not post.attn_sel
            or post.experts_mega
            or prior is None
            or not plan.fuses(rows, shape, pre)
        ):
            raise ValueError("unexpected wide REINDEX geometry")
    if full:
        if (
            shape.layer_id != index
            or shape.mode != AttentionMode.FULL
            or not shape.indexes
            or shape.engram != (index == 14)
            or not shape.compresses
            or shape.compress_ratio != 2
            or pre.fold != (index != 14)
            or not pre.normed_out
            or not pre.feeds_index
            or not pre.index_fp4
            or pre.tok_par
            or not pre.shard
            or not post.shard
            or post.experts_mega
            or prior is not None
            or not plan.fuses(6, shape, pre)
        ):
            raise ValueError("unexpected FULL producer")
    elif ri:
        producer = index == 20
        expected_mode = AttentionMode.FULL if producer else AttentionMode.REINDEX
        if (
            shape.layer_id != index
            or shape.mode != expected_mode
            or not shape.indexes
            or shape.engram
            or bool(shape.compresses) != producer
            or shape.compress_ratio != int(producer)
            or bool(pre.normed_out) != producer
            or not pre.fold
            or not pre.feeds_index
            or not pre.index_fp4
            or pre.tok_par
            or not pre.shard
            or not post.shard
            or not post.attn_sel
            or post.experts_mega
            or prior is not None
        ):
            raise ValueError("unexpected RI4 geometry")
    elif initial:
        if (
            shape.layer_id != index
            or shape.mode != AttentionMode.WINDOW
            or pre.fold
            or pre.embed_in != (index == 0)
            or bool(shape.engram) != (index == 1)
        ):
            raise ValueError("initial window topology")
    elif plan.draft:
        if (
            shape.mode != AttentionMode.WINDOW
            or shape.layer_id != config.num_hidden_layers + index
            or pre.fold != (index != 0)
            or pre.embed_in
            or post.block_rows != 5
            or post.attn_sel
        ):
            raise ValueError("wrong draft handoff")
    elif not wide and (
        shape.layer_id != index or shape.mode != AttentionMode.REUSE or not pre.fold
    ):
        raise ValueError("wrong ordinary handoff")
    if not (ri or full or wide) and (
        (shape.engram and not initial)
        or shape.compresses
        or shape.indexes
        or shape.compress_ratio
        or pre.feeds_index
        or post.experts_mega
        or not plan.fuses(rows, shape, pre)
    ):
        raise ValueError("not ordinary")
    key = plan.layer_build(
        rows, pre, ratio=2 if full else int(producer) if ri else 0, post=post
    )
    if not (ri or full) and (
        bool(key.engram_host) != initial or plan.run_build(key) is not None
    ):
        raise ValueError("not a single-layer dispatch")
    if prior is not None:
        if (
            prior.index != index
            or prior.cos.device != device
            or prior.weights.mode != shape.mode
        ):
            raise ValueError("not the same loaded layer")
        return Binding(
            index, pre, post, compatible_key(key), prior.weights, prior.cos, prior.sin
        )
    layer.ffn.check(4, config.n_routed_experts)
    params = native_layout(layer, shuffled)
    if ri or full:
        from .loader import pack

        f = layer.k1
        if f.iq_w is None or f.iq_ws is None or f.iw_w is None:
            raise ValueError(("unbound index projection", index))
        # gfx950/runner.py's k1 passes the IEEE f32 bit pattern, not Python's f64.
        if nr.f32_bits(f.iw_scale) != nr.f32_bits(1 / 64):
            raise ValueError(("index scaling mismatch", index, nr.f32_bits(f.iw_scale)))
        params["attn.indexer.wq_b.weight"] = f.iq_w if shuffled else pack(f.iq_w)
        params["attn.indexer.wq_b.weight_scale"] = f.iq_ws
        params["attn.indexer.weights_proj.weight"] = f.iw_w
    schema = expected(config, shape.mode, Dims(4))
    extra = {"ffn.experts.w13_weight_scale", "ffn.experts.w2_weight_scale"}
    if params.keys() != schema.keys() | extra:
        raise ValueError("weight schema")
    for name, t in params.items():
        if t.device != device or not t.is_contiguous():
            raise ValueError(name)
        if name in extra:
            if t.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise TypeError(name)
            params[name] = t.view(torch.float8_e8m0fnu)
        else:
            size, dtype = schema[name]
            if dtype == torch.float8_e8m0fnu and t.dtype == torch.uint8:
                t = params[name] = t.view(dtype)
            if t.shape != size or t.dtype != dtype:
                raise ValueError((name, t.shape, t.dtype))
    raw = layer.k1.cos_sin
    if (
        raw.dtype != torch.float32
        or raw.ndim != 2
        or raw.shape[1] != 64
        or raw.device != device
        or not raw.is_contiguous()
        or raw.data_ptr() != layer.k2.cos_sin.data_ptr()
    ):
        raise ValueError("original SGLang FP32 RoPE required")
    if raw.data_ptr() not in tables:
        tables[raw.data_ptr()] = (
            raw,
            raw[:, :32].contiguous(),
            raw[:, 32:].contiguous(),
        )
    owner, cos, sin = tables[raw.data_ptr()]
    if owner.shape != raw.shape:
        raise ValueError("table alias")
    return Binding(
        index,
        pre,
        post,
        compatible_key(key),
        LayerWeights(shape.layer_id, shape.mode, params),
        cos,
        sin,
    )


@dataclass(frozen=True)
class Planes:
    """Bound by the cache owner before capture. No per-layer allocation.

    Pool holds ordered address pairs, write destinations and a safe zero record. Selection
    rows must be in SGLang order, with producer bounds. No forced routing.
    """

    pool: torch.Tensor
    ring_off: int
    ring_slots: int
    ring_rows: torch.Tensor
    selection: torch.Tensor
    bounds: torch.Tensor
    meta: torch.Tensor
    positions: torch.Tensor

    @classmethod
    def compact(cls, device, rows=6):
        if rows not in (5, 6, 10, 12, 20, 24, 40, 48):
            raise ValueError("unsupported row count")
        offset = 640 * rows + 1
        return cls(
            torch.zeros((offset + 128, 2), dtype=torch.int64, device=device),
            offset,
            128,
            torch.arange(rows, dtype=torch.int32, device=device),
            torch.zeros((rows, 640), dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros((rows, 4), dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int64, device=device),
        )

    @classmethod
    def full_window(cls, device):
        """Own a fresh w6 staging area, without borrowing any recorded KV."""
        meta = torch.zeros((6, 4), device=device, dtype=torch.int32)
        meta[:, 1] = 128
        return cls(
            pool=torch.zeros((3072 + 256, 512), device=device, dtype=torch.bfloat16),
            ring_off=3072,
            ring_slots=256,
            ring_rows=torch.arange(127, 133, dtype=torch.int32, device=device),
            selection=torch.arange(3072, dtype=torch.int32, device=device).reshape(
                6, 512
            ),
            bounds=torch.full((6,), 512, dtype=torch.int32, device=device),
            meta=meta,
            positions=torch.arange(127, 133, dtype=torch.int64, device=device),
        )

    def check(self, device, rows=6):
        columns = 640 if self.ring_off == 640 * rows + 1 else 512
        if rows not in (5, 6, 10, 12, 20, 24, 40, 48) or (
            columns == 512 and (rows != 6 or self.ring_off != 3072)
        ):
            raise ValueError("unexpected selection geometry")
        if not (
            0 < self.ring_off < self.pool.shape[0] < 2**31
            and 128 <= self.ring_slots <= self.pool.shape[0] - self.ring_off
        ):
            raise ValueError("ring extent")
        for t, shape, dtype in (
            (self.pool, (640 * rows + 129, 2), torch.int64),
            (self.ring_rows, (rows,), torch.int32),
            (self.selection, (rows, columns), torch.int32),
            (self.bounds, (rows,), torch.int32),
            (self.meta, (rows, 4), torch.int32),
            (self.positions, (rows,), torch.int64),
        ):
            if (
                t.device != device
                or t.shape != shape
                or t.dtype != dtype
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError((t.shape, t.dtype, t.device))


class OrdinaryUnit:
    """Original native handoff in and out; require a prepared runner."""

    def __init__(self, runner, bindings, planes):
        if (
            not isinstance(runner, nr.V41MonoDecodeRunner)
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("native setup required")
        self.runner = runner
        self.bindings = dict(bindings)
        self.planes = dict(planes)
        if not bindings or self.bindings.keys() != self.planes.keys():
            raise ValueError("missing planes")
        dev = runner.scratch.device
        self.rows = rows = next(iter(bindings.values())).pre.tokens
        marker = "window.py" if runner.plan.draft else "wix.py"
        if rows != 6 and not Path(__file__).with_name(marker).is_file():
            raise ValueError("wide kernel ABI not installed")
        for index, item in self.bindings.items():
            if (
                item.pre.tokens != rows
                or (self.planes[index].ring_off == 640 * rows + 1)
                != Path(__file__).with_name("dynamic.py").is_file()
            ):
                raise ValueError("attention build and plane format differ")
            ri = isinstance(item.key, tuple) and not hasattr(item.key, "engram_host")
            size = (
                max(k1.scratch_bytes(rows), k2.scratch_bytes(item.post))
                if ri
                else kl.scratch_bytes(item.key)
            )
            if (
                index != item.index
                or size > runner.scratch.nbytes
                or runner.model.topology[index].layer_id != item.weights.layer_id
                or (
                    runner.model.layers[index].engram is not None
                    and (ri or not item.key.engram_host)
                    and not (
                        rows > 6 and index in (1, 14) and not item.pre.fold
                    )  # SGLang's gate settled it
                    and not (
                        index == 14
                        and item.key.compress_ratio == 2
                        and not item.pre.fold
                    )
                )
            ):
                raise ValueError(index)
            self.planes[index].check(dev, rows)
        # Like ATOM's k1_out: other XCDs read fresh rows in this same
        # launch. An ordinary cached allocation can retain the prior step.
        self.kvrow = hand_off((kvrow_bytes(rows, False),), torch.uint8, dev, True)
        if self.kvrow.nbytes < rows * 1024 or self.kvrow.data_ptr() % 16:
            raise ValueError("bad uncached KVROW allocation")
        self.tables = torch.zeros(
            (5, 640 * rows + 129, 2), device=dev, dtype=torch.int64
        )
        self.use_table = None
        self.raw = None
        keys = tuple(dict.fromkeys(item.key for item in self.bindings.values()))
        if rows > 6 and not runner.plan.draft:
            # a compressing layer's three launches, each a build of its own
            keys = tuple(
                dict.fromkeys(
                    k
                    for key in keys
                    for k in (key if isinstance(key, tuple) else (key,))
                )
            )
        self.ri = False
        if rows == 6 and 24 in bindings and 3 in bindings:
            assert all(i in bindings for i in (24, 28, 32, 36))
            source = bindings[20].key
            pair = bindings[24].key
            assert (
                source.compress_ratio == 1
                and pair.compress_ratio == 0
                and source in keys
                and pair in keys
            )
            assert all(bindings[i].key == pair for i in (24, 28, 32, 36))
        if rows == 6 and any(item.pre.aux for item in self.bindings.values()):
            keys += (runner.plan.col_gathers(rows)[cg.State.NONE],)
            self.raw = cg.ColGatherBuild(rows=6, state=cg.State.RAW, tp=4)
            keys += (self.raw,)
        if rows == 6 and 0 in bindings:
            from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
                engram as eg,
            )

            assert self.raw is None and tuple(bindings) == (0, 1)
            self.gate_key = runner.plan.engram_gate_key(6)
            if self.gate_key != eg.EngramBuild(
                rows=6, tp=4, eps=runner.plan.engram_eps, split=True, mode=2
            ):
                raise ValueError("no Engram gate for one request")
            keys += (self.gate_key,)
        if tuple(bindings) in ((20,), (24, 28, 32, 36)):
            if (
                rows != 6
                or len(keys) != 1
                or self.raw is not None
                or not all(isinstance(v.key, tuple) for v in bindings.values())
            ):
                raise ValueError("invalid split set")
            self.raw = cg.ColGatherBuild(rows=6, state=cg.State.RAW, tp=4)
            keys = (*keys[0], self.raw)
        if tuple(bindings) == (2, 8, 14):
            assert self.raw is None and rows == 6 and len(keys) == 2
            self.raw = cg.ColGatherBuild(rows=6, state=cg.State.RAW, tp=4)
            keys += (self.raw,)
        if runner.draft_ctx is not None:
            # the draft's context rows, right after layer 39 (``ctx.py``)
            key = runner.plan.draft_ctx_key(rows)
            if key is None or (key.rows, key.tp, key.ep, key.moe_tp) != (rows, 4, 1, 1):
                raise ValueError("no draft context launch")
            self.ctx_key = replace(key, taps_from_peers=False)
            keys += (self.ctx_key,)
            # the last layer's combine, the final norm and the taps in one launch (``tl2.py``)
            from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.sgl_target_tail import (
                TargetTailBuild,
            )

            self.tail = TargetTailBuild(
                rows=rows, eps=float(runner.model.config.rms_norm_eps)
            )
            keys += (self.tail,)
        self.head = None
        if runner.plan.draft:
            if not (
                runner.plan.shard(rows)
                and runner.plan.collapse_out(rows)
                and bindings[2].key.post.collapse_out
                and not bindings[1].key.post.collapse_out
            ):
                raise ValueError("last draft stage not publishing CG")
            self.head = cg.ColGatherBuild(rows=rows, state=cg.State.HEAD, tp=4)
            keys += (self.head,)
            # the landing, norm, head and sampled tokens in one launch (``dh.py``)
            from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
                sgl_draft_head,
            )

            self.draw = sgl_draft_head.of(runner.plan.draft_head_key(rows), rows)
            keys += (self.draw,)
            # What the head's combine gets with a state collapsed already: the
            # collapsed row as the owed output, weight 1 into stream 0, and
            # stream 0 alone in the sum. Read only, made before any capture.
            first = torch.zeros((rows, 4), device=dev, dtype=torch.float32)
            first[:, 0] = 1
            self.landed = (
                torch.zeros((rows, 4, 5120), device=dev, dtype=torch.bfloat16),
                first,
                torch.zeros((rows, 4, 4), device=dev, dtype=torch.float32),
            )
        self.kernels = StepKernels(
            lambda _: keys,
            runner._group().cpu_group,
            f"ordinary w{rows}",
            COMPILED_CODE,
        )
        if not self.kernels.prepare(rows):
            raise RuntimeError("original collective build gate refused")
        self.held = self.kernels[rows]
        if self.raw is not None:
            from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
                code_objects,
            )

            (info,) = code_objects.launcher_resources(self.held[self.raw])
            if info["scratch"]:
                raise RuntimeError("the HC column landing needs scratch")

    def land_head(self, state):
        if not self.runner.plan.draft or self.head is None:
            raise ValueError("not a draft")
        r = self.runner
        for tensor, owner, shape in (
            (state.residual, r.res_ffn, (1, self.rows, 4, 5120)),
            (state.pending, r.ffn_out, (1, self.rows, 5120)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.data_ptr() != owner.data_ptr()
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
                or tensor.device != r.scratch.device
            ):
                raise ValueError("draft output geometry")
        args = dict.fromkeys(cg.ABI.names, 0)
        args.update(r.peers.kernel_args())
        # every rank's columns come from the pushes, so the owed output's
        # buffer, whose own columns the reduce has consumed, takes the row
        args.update(out=state.pending.data_ptr())
        _run_compiled(
            self.held[self.head], *cg.ABI.pack(args), torch.cuda.current_stream()
        )
        zero, first, mix = self.landed
        return state.pending[0], zero, first.view(self.rows, 4, 1), mix, first

    def land_columns(self, index, out):
        if (
            index not in (0, 1, 7, 13, 19, 20, 23, 24, 27, 28, 31, 32, 35, 36, 39)
            or self.rows != 6
            or self.raw is None
        ):
            raise ValueError("not a pending HC boundary")
        r = self.runner
        p = out.pending
        x = out.residual
        for tensor, shape in ((p, (1, 6, 5120)), (x, (1, 6, 4, 5120))):
            if (
                tensor.shape != shape
                or tensor.device != r.scratch.device
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError("pending plane extent")
        if p.data_ptr() != r.ffn_out.data_ptr() or x.data_ptr() != r.res_ffn.data_ptr():
            raise ValueError("wrong column owner")
        args = dict.fromkeys(cg.ABI.names, 0)
        peers = r.peers.kernel_args()
        args.update(
            res=x.data_ptr(),
            sub=p.data_ptr(),
            call=index + 1,
            sym=peers["sym"],
            peers=peers["peers"],
            rank=peers["rank"],
        )
        _run_compiled(
            self.held[self.raw], *cg.ABI.pack(args), torch.cuda.current_stream()
        )
        return (
            p.view(6, 5120),
            x.view(6, 4, 5120),
            out.post_mix.view(6, 4, 1),
            out.combination.view(6, 4, 4),
            out.pre_mix.view(6, 4),
        )

    def __call__(self, index, state, metadata):
        r = self.runner
        rows = self.rows
        if r.res_ffn.shape[:2] != (1, rows) or metadata.cache.packed:
            raise ValueError("unprepared step")
        # The native ABI accepts raw pointers. Validate the folded state
        # before exposing them; these are host metadata checks at capture.
        shape_in = (
            (1, rows, 5120) if self.bindings[index].pre.embed_in else (1, rows, 4, 5120)
        )
        for name, shape, dtype in (
            ("residual", shape_in, torch.bfloat16),
            ("pending", (1, rows, 5120), torch.bfloat16),
            ("pre_mix", (1, rows, 4), torch.float32),
            ("post_mix", (1, rows, 4), torch.float32),
            ("combination", (1, rows, 4, 4), torch.float32),
        ):
            t = getattr(state, name)
            if not self.bindings[index].pre.fold and name in (
                "pending",
                "post_mix",
                "combination",
            ):
                if t is not None:
                    raise ValueError("unexpected pending state")
                continue
            if (
                t is None
                or t.shape != shape
                or t.dtype != dtype
                or t.device != r.scratch.device
                or not t.is_contiguous()
                or t.data_ptr() % 16
            ):
                raise ValueError(f"folded w6 state: {name}")
        item = self.bindings[index]
        x = self.planes[index]
        spec = r.model.topology[index]
        block = r.model.layers[index]
        source, args = r._layer_args(
            spec,
            block,
            item.weights,
            item.pre,
            item.post,
            0,
            state,
            metadata.cache,
            metadata.step,
            r.model.global_rope,
        )
        if compatible_key(source) != item.key:
            raise RuntimeError("dispatch drift")
        pool = x.pool
        if self.use_table is not None:
            expected, pool, *own = self.use_table
            if own:
                (x,) = own
            self.use_table = None
            if expected != index:
                raise ValueError("KT consumer mismatch")
        elif len(self.bindings) > 1 and index > 3:
            raise ValueError("missing prepared KT")
        args.update(
            k1_ring=pool.data_ptr(),
            k1_ring_scale=pool.data_ptr() + 640 * rows * 16,
            k1_ring_rows=x.ring_rows.data_ptr(),
            k1_ring_off=x.ring_off,
            pool=pool.data_ptr(),
            pool_scale=0,
            window=0,
            window_scale=0,
            ring_off=x.ring_off,
            ring_slots=x.ring_slots,
            kvrow=self.kvrow.data_ptr(),
            sbound=x.bounds.data_ptr(),
            sel=x.selection.data_ptr(),
            topk=x.selection.shape[1],
            kmeta=x.meta.data_ptr(),
            main_off=0,
            sink=item.weights["attn.attn_sink"].data_ptr(),
        )
        for name, t in (("pos", x.positions), ("cos", item.cos), ("sin", item.sin)):
            args[name] = args["k1_" + name] = t.data_ptr()
        k2a.check_kv_planes(args, True, False)
        _run_compiled(
            self.held[item.key], *kl.ABI.pack(args), torch.cuda.current_stream()
        )
        r._candidate_table(spec, metadata.step, metadata.cache)
        pre, post, comb = r.gates_ffn
        return SinglePassHCState(r.res_ffn, pre, r.ffn_out, post, comb)
