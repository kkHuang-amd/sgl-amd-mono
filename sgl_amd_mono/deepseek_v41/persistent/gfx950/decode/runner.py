# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/runner.py
"""One TP rank's V4.1 mono decode: the bound weights, the step's buffers, and the
forward that runs them.

The forward is the model's own layer loop with each layer in two mono
kernels: K1 (``kernels.attn_pre``) from the attention seam to the rotated query
and the window row; K2 (``kernels.layer_post``) K2a (``kernels.attn_post``: a
selecting layer's indexer, the sparse decode attention, the output projections,
their all-reduce (in-kernel, over this runner's peer buffer), the FFN seam and
ffn_norm) and K2b (``kernels.moe``: the MoE and its all-reduce) in one launch.
``MONO_MONO_CHECK`` launches K2a and K2b apart, to compare each. Between K1
and K2 of a compressing layer its compressor runs as one launch
(``compress_launch``; the original module where that launch is not built for
the layer or the step); before an Engram layer the original Engram runs.
``draft_runner`` runs the DSpark draft's layers on the same kernels.
"""

import struct
from dataclasses import replace

import torch
from aiter.dist.parallel_state import (
    get_dp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import index_plan as ip
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.candidate_table import (
    candidate_block_table,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.constants import LOG2E
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
    initial_pre_mix,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import attn_post as k2a
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import attn_pre as k1
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import col_gather as cg
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import layer as kl
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import moe as k2b
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.dims import kvrow_bytes
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.index_query import (
    QS_BYTES,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    EPOCH_AT,
    MOE_TAG0,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.step_meta import KMETA
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import BLOCKS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.layout import NUMA_PAGE
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.code_objects import (
    COMPILED_CODE,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.consensus import (
    MonoUnsupported,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.mailboxes import (
    StepMailboxes,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.numa import scratch_word
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_begin import (
    ZERO_ALIGN,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_kernels import (
    StepKernels,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    hand_off,
    uncached_bytes,
)

# the step's row buffers, allocated for the widest step (``_allocate``,
# ``_place_index_outputs``) and narrowed to a step's rows (``_use_rows``): each
# with its row dim
_ROW_BUFFERS = (
    ("res_embed", 1), ("embedded", 0), ("pre_init", 1), ("res_attn", 1), ("res_ffn", 1),
    ("gates_attn", 1), ("gates_ffn", 1),
    ("ffn_normed", 1), ("ffn_out", 1), ("q", 1), ("normed", 1), ("qr", 1),
    ("qr_scale", 1), ("ring_rel", 0), ("key_meta", 0), ("ilog", 0), ("ibmax", 0),
    ("isel", 0), ("irow", 0), ("icand", 0), ("no_bound", 0), ("iq", 0),
    ("iq_scale", 0), ("iw", 0),
)  # fmt: skip
# the MoE's input: every rank's rows under DP attention (``LayerPostBuild.ep``)
_MOE_ROW_BUFFERS = ("ffn_normed",)


def _rows(x, dim, s):
    """``x`` (a tensor, or a tuple / dict of them) narrowed to s rows."""
    if isinstance(x, tuple):
        return tuple(_rows(v, dim, s) for v in x)
    if isinstance(x, dict):
        return {k: _rows(v, dim, s) for k, v in x.items()}
    return x.narrow(dim, 0, s)


def f32_bits(x: float) -> int:
    """``x`` rounded to fp32, as the int32 of its bits (a kernel's Int32 arg)."""
    return struct.unpack("<i", struct.pack("<f", x))[0]


class V41MonoDecodeRunner:
    """Binds every rank's weights and buffers, or none: a rank that cannot is a
    refusal every rank agrees on (``group_agree``) before anything collective.

    A step is up to the runner's ``plan`` (``build_plan.StepPlan``)
    ``max_rows`` rows, whatever requests they belong to (a row's window comes
    from its own batch id, ``write_step_meta``); the buffers hold the widest
    and every width runs the builds its plan names (``StepPlan.kernels``),
    each launched by its key. The plan and where RoPE positions come from are
    the target's here; ``draft_runner.DraftMonoRunner`` sets its own."""

    # the compressing layers' compressor in one launch (``compress_launch``);
    # None: the original compressor
    compressor = None
    # the final norm and LM head in one launch (``head_launch``); None: the
    # original ``compute_logits``
    lm_head = None
    # a sharded step's Engram gate in one launch (``engram_launch``); None:
    # the column gather and the original
    engram = None
    # the Engram layers a host layer's launch projected this step
    # (``_engram_host_args``; a forward's own set)
    _engram_hosted = frozenset()
    # the draft's context KV write after the step in one launch
    # (``draft_ctx_launch``); None: the draft's ``write_context_kv``
    draft_ctx = None
    # the launches a rank binds or leaves to the original path on its own
    # (None: not served): served on every rank of the group or on none, their
    # builds the plan's where served (``_with_optional_keys``)
    optional_launches = ("lm_head", "engram", "draft_ctx")
    # the embedding read from every rank's vocab shard (``_bind_embedding``);
    # None: the module's own
    embed_peer = None
    # the ModelRunner's forward output buffer [tokens, hidden]: the step's
    # collapsed hidden state is gathered into it (``hidden_out``), so the
    # runner's copy of the forward's output into it is a no-op; None: a
    # buffer of the runner's own
    outputs = None

    @property
    def index_fp4(self) -> bool:
        """The index plane is FP4: K1 quantizes the indexer query for, and K2a
        scores with, ``index_score_fp4``."""
        return self.plan.index_fp4

    @property
    def index_layout(self) -> str:
        return self.plan.index_layout

    def _bind_after_handshake(self, plain: dict, group) -> None:
        """This rank's step on the peer buffer: the index outputs placed in
        it, the row buffers, the step's mailboxes and the step kernels."""
        self._place_index_outputs(plain)
        # every build reads the peer table's ranks, the same at every width
        self.peers.check_ranks(
            self.plan.post_key(self.plan.max_rows).peer_ranks, "V4.1 mono"
        )
        # the draft's first K1 reads the peer gather's rows where it is bound
        # (``embed_in``); no scratch layout depends on it
        self.plan = replace(self.plan, embed_peer=self.embed_peer is not None)
        self._full = {name: getattr(self, name) for name, _ in _ROW_BUFFERS}
        self.mailboxes = StepMailboxes(
            self.peers,
            self.scratch,
            *self._launch_scratch(),
            debug=self.debug,
        )
        self.kernels = StepKernels(self.plan.kernels, group, "V4.1 mono", COMPILED_CODE)

    def _place_index_outputs(self, plain: dict) -> None:
        """Each selecting layer's pool rows (the attention's keys), the
        candidate blocks and the split rows' answers, in the peer buffer's
        never-zeroed part at one offset on every rank (``plain_layout``): a
        token-parallel step's indexer writes a row's into every rank's
        (``index_score._st_out``), a split row's answer goes to every rank's
        merge (``index_score._put_place``)."""
        words = self.peers.plain.view(torch.int32)

        def region(name, *shape):
            off, n = plain[name]
            return words[off // 4 : (off + n) // 4].view(*shape)

        rows = self.plan.max_rows
        irow = region("irow", len(self.selecting), rows, ip.TOPK)
        # every layer sharing a selection shares its KV owner
        # (``index_score._selected_rows``)
        self.irow = dict(zip(self.selecting, irow))
        self.icand = region("icand", rows, ip.TOPK_BLOCKS)
        self.ixsel = region("ixsel", rows, self.tp, ip.TOPK, 2)

    @staticmethod
    def _group():
        """The ranks one mono step spans: the TP group, or under DP attention
        (``config_refusal`` let DP > 1 through only there, at TP 1) the DP
        group, which the MoE is expert parallel over."""
        tp = get_tensor_model_parallel_world_size()
        dp = get_dp_group()
        return dp if tp == 1 and dp.world_size > 1 else get_tp_group()

    @property
    def kv_fp8(self) -> bool:
        """The pool's rows are MXFP8 (``V41PoolGeometry.kv_dtype`` fp8): the
        attention dequantizes them, K1 writes its window row so."""
        return self.plan.kv_fp8

    def _candidate_table(self, spec, step, cache) -> None:
        """After a candidate-producing layer (its K2a's indexer wrote
        ``icand``): the REINDEX layers' block table over its candidates."""
        if not spec.produces_candidates:
            return
        self.candidate_table = candidate_block_table(
            self.icand,
            step.block_tables,
            step.batch_ids,
            cache.geometry.index_blocks_per_page(spec.ratio),
            step.visible[spec.ratio],
            rows_per_block=ip.BLOCK_ROWS,
        )

    def _launch_scratch(self) -> list:
        """The bound launches' own flag buffers, cleared with the step's
        others (``_step_clear``): the compressor's and the draft context
        write's."""
        launches = (self.compressor, self.draft_ctx)
        return [launch.scratch for launch in launches if launch is not None]

    def _use_rows(self, s: int) -> None:
        """This step is s rows: every row buffer narrowed."""
        if not 0 < s <= self.plan.max_rows:
            raise ValueError(f"{s} rows is not a step of this runner")
        for name, dim in _ROW_BUFFERS:
            rows = s * self.dp if name in _MOE_ROW_BUFFERS else s
            setattr(self, name, _rows(self._full[name], dim, rows))

    def _allocate(self, config) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        s, hc, h = self.plan.max_rows, config.hc_mult, config.hidden_size
        bf = torch.bfloat16
        # explicit dtypes: the runner is built inside a warmup forward, whose
        # default dtype is the model's (bf16)
        f32 = torch.float32

        def plain(*shape, dtype):
            return torch.empty(*shape, device=dev, dtype=dtype)

        # K1's hand-offs to K2 (``StepPlan.k1_state_in_launch``) and the FFN
        # seam's state (``StepPlan.ffn_state_in_launch``): each uncached where
        # the launch that writes it reads it (``uncached.hand_off``)
        k1_in = self.plan.k1_state_in_launch
        ffn_in = self.plan.ffn_state_in_launch

        def k1_out(*shape, dtype):
            return hand_off(shape, dtype, dev, k1_in)

        def ffn(*shape, dtype):
            return hand_off(shape, dtype, dev, ffn_in)

        def gates(alloc):
            return (
                alloc(1, s, hc, dtype=f32),  # pre
                alloc(1, s, hc, dtype=f32),  # post
                alloc(1, s, hc, hc, dtype=f32),  # comb
            )

        # each seam's residual and gates: the attention seam reads the FFN seam's
        # and the FFN seam the attention seam's, so one of each suffices
        self.res_attn = k1_out(1, s, hc, h, dtype=bf)
        self.res_ffn = ffn(1, s, hc, h, dtype=bf)
        # layer 0's residual, its streams written from the embedding by its
        # seam (``AttnPreBuild.embed_in``)
        self.res_embed = k1_out(1, s, hc, h, dtype=bf)
        # the step's embedding rows (``PeerEmbedding``: one gather from every
        # rank's vocab shard), layer 0's input
        self.embedded = plain(s, h, dtype=bf)
        self.gates_attn, self.gates_ffn = gates(k1_out), gates(ffn)
        # (run kernel) the run's own hand-off of a layer's FFN seam residual
        # and gates to the next layer's attention seam, read on other XCDs in
        # the launch: uncached (the run's last layer writes the cached
        # ``res_ffn`` / ``gates_ffn``)
        runs = any(
            self.plan.run_build(b) is not None
            for w in range(1, s + 1)
            for b in self.plan.fused_builds(w, False).values()
        )
        self.res_pair = hand_off((1, s, hc, h), bf, dev, True) if runs else None
        self.gates_pair = (
            gates(lambda *shape, dtype: hand_off(shape, dtype, dev, True))
            if runs
            else None
        )
        # the layer kernel's window rows of this step (``kernels.layer``), laid
        # out as the pool's planes
        self.kvrow = (
            k1_out(kvrow_bytes(s, self.kv_fp8), dtype=torch.uint8) if k1_in else None
        )
        # the embedding's pre gates, constant: the first layer reads them
        self.pre_init = initial_pre_mix((1, s), hc, dev)
        self.ffn_normed = torch.empty(1, s * self.dp, h, device=dev, dtype=bf)
        # the FFN output, reduced: the next layer's owed post
        self.ffn_out = torch.empty(1, s, h, device=dev, dtype=bf)
        # the step's collapsed hidden state (``_gather_cols``, ``_gather_rows``)
        out = self.outputs
        self.hidden_out = (
            out[:s]
            if out is not None and out.dtype == bf and out.shape[1:] == (h,)
            else torch.empty(s, h, device=dev, dtype=bf)
        )
        self.q = torch.empty(1, s, self.dims.heads, k1.HEAD_DIM, device=dev, dtype=bf)
        self.normed = torch.empty(1, s, h, device=dev, dtype=bf)
        self.qr = torch.empty(1, s, k1.Q_RANK, device=dev, dtype=torch.float8_e4m3fn)
        self.qr_scale = torch.empty(
            1, s, k1.Q_RANK // 32, device=dev, dtype=torch.float8_e8m0fnu
        )
        self.ring_rel = torch.empty(s, device=dev, dtype=torch.int32)
        # each token's window metadata (``attention._keys``)
        self.key_meta = torch.empty(s, KMETA, device=dev, dtype=torch.int32)
        # the indexer: its logits and block maxima, each selecting layer's
        # selection, a zero bound for a layer without keys from a selection,
        # and each selection's bound this step (its pool rows and the candidate
        # blocks live in the peer buffer: ``_place_index_outputs``)
        width = self.plan.index_bound_max
        self.ilog = torch.empty(s, width, device=dev, dtype=f32)
        self.ibmax = torch.empty(s, ip.blocks(width), device=dev, dtype=f32)
        self.isel = {
            layer: torch.empty(s, ip.TOPK, device=dev, dtype=torch.int32)
            for layer in self.selecting
        }
        self.no_bound = torch.zeros(s, device=dev, dtype=torch.int32)
        # the FP4 score stage's FULL-layer tasks a ratio, then each row's share
        # (``index_plan.fill_shares``), each step's written by ``write_step_meta``
        self.walk_plans = (
            {
                ratio: torch.zeros(BLOCKS + s, 4, device=dev, dtype=torch.int32)
                for ratio in sorted(
                    {
                        spec.ratio
                        for spec, block in zip(self.model.topology, self.model.layers)
                        if block.attn.indexer is not None
                        and spec.candidate_source is None
                    }
                )
            }
            if self.index_fp4
            else {}
        )
        self.bounds = {}
        self.candidate_table = None
        # the indexer's query, its scales and the scaled head weights: e4m3 and
        # a scale a head, or E2M1 and E8M0s in the FP4 scorer's packed order
        # (its padding never written: zero, as ``pack_q_scales`` pads)
        # K1's hand-off to K2a's scorer
        heads, dim = config.index_n_heads, config.index_head_dim
        if self.index_fp4:
            self.iq = k1_out(s, heads, dim // 2, dtype=torch.uint8)
            # the FP4 scales' padding is never written: zero
            self.iq_scale = k1_out(s, QS_BYTES, dtype=torch.uint8).zero_()
        else:
            self.iq = k1_out(s, heads, dim, dtype=torch.float8_e4m3fn)
            self.iq_scale = k1_out(s, heads, dtype=f32)
        self.iw = k1_out(s, heads, dtype=f32)
        # a debug build's wait records past every kernel's regions, cleared
        # with them every step, then the dual area
        self.plan = self.plan.with_scratch_placed()
        self.numa_word = 0
        self._allocate_scratch(dev)
        # each width's step clear (``_step_clear``), once the peer buffer exists
        self._clears = {}
        # (run kernel) each width's runs (``_runs``) and the runs' argument
        # tables by content (``_run_table``)
        self._run_spans, self._run_tabs = {}, {}

    def _step_clear(self, s: int):
        """``StepMailboxes.begin_step``'s (extents, epoch) for an s-row step.
        The mailboxes' tags carry the step's epoch (``peer_layout.step_epoch``),
        so the extents are zeroed only where the epoch wraps: every buffer
        whole, since a pair any width left would pass for that width's at the
        epoch's next turn. Every step, the words no tag guards
        (``StepPlan.every_step_clear``)."""
        got = self._clears.get(s)
        if got is not None:
            return got
        align = lambda n: -(-n // ZERO_ALIGN) * ZERO_ALIGN
        # the queue words right before the scratch (its dual area included):
        # one allocation (``_allocate_scratch``)
        assert (
            self.queue_words.data_ptr() + self.queue_words.nbytes
            == self.scratch.data_ptr()
        )
        whole = [
            (
                self.queue_words.data_ptr(),
                align(self.queue_words.nbytes + self.scratch.nbytes),
            )
        ]
        whole += [(buf.data_ptr(), align(buf.nbytes)) for buf in self._launch_scratch()]
        at = {
            "queue": self.queue_words.data_ptr(),
            "diag": self.scratch.data_ptr() + self.plan.diag_off,
        }
        if self.compressor is not None:
            # (check mode runs the original compressor: its plan asks none)
            at["compress"] = self.compressor.scratch.data_ptr()
        every = [
            (at[name], align(nbytes))
            for name, nbytes in self.plan.every_step_clear(s).items()
        ]
        extents = (self.peers.bytes.nbytes, whole)
        got = self._clears[s] = (extents, (EPOCH_AT, every))
        return got

    def _allocate_scratch(self, dev) -> None:
        """The step scratch as the plan places it
        (``StepPlan.with_scratch_placed``): its regions, then the dual area
        every width's two-copy regions share from a page boundary, which one
        calibration of it (``numa.scratch_word``) holds for every width. The
        word is each rank's own (its pages' homes), a kernel argument
        (``_tail_args``), not a build's constant: every rank and every start
        runs the same binaries. Right before the regions, the
        launches' queue words (``k2b.QUEUES``): outside every build's layout,
        which the step's layer builds lay out apart."""
        qbytes = k2b.QUEUE_BYTES
        start, area = self.plan.numa_start, self.plan.numa_area
        if start < 0:
            raw = uncached_bytes(qbytes + self.plan.scratch_bytes, dev)
            self.queue_words, self.scratch = raw[:qbytes], raw[qbytes:]
            return
        # a page more: the regions from the first page boundary past the
        # queue words
        raw = uncached_bytes(qbytes + start + area + NUMA_PAGE, dev)
        shift = qbytes + -(raw.data_ptr() + qbytes) % NUMA_PAGE
        self.queue_words = raw[shift - qbytes : shift]
        self.scratch = raw[shift : shift + start + area]
        self.numa_word = scratch_word(self.scratch[start:], area, "V4.1 mono")

    def _land_taps(self, launchers, rows) -> None:
        """A sharded step's DSpark taps, every column, from TAPG (where the
        tap layers' seams put them) into the drafter's buffers: one
        ``col_gather`` launch of the step's build (``State.NONE``)."""
        p = torch.Tensor.data_ptr
        taps = self.aux.buffers
        args = {name: p(taps[k]) for k, name in enumerate(cg.TAPS[: len(taps)])}
        self._run_gather(launchers, rows, cg.State.NONE, args)

    def _run_gather(self, launchers, rows, mode, args) -> None:
        """The ``mode`` gather of the step's build on ``args`` (the rest of
        ``cg.ABI`` zero, the peer buffer's own)."""
        peers = self.peers.kernel_args()
        args = {name: args.get(name, 0) for name in cg.ABI.names} | {
            "sym": peers["sym"], "peers": peers["peers"], "rank": peers["rank"],
        }  # fmt: skip
        launcher = launchers[self.plan.col_gathers(rows)[mode]]
        _run_compiled(launcher, *cg.ABI.pack(args), torch.cuda.current_stream())

    def _layer_args(
        self, spec, block, weights, key, k2_key, ratio, state, cache, step, rope,
    ):  # fmt: skip
        """``_layer``'s launch -> (its build, its arguments by name)."""
        layer_id = spec.layer_id
        build = self.plan.layer_build(key.tokens, key, ratio=ratio, post=k2_key)
        cargs = {name: 0 for name in kl.COMPRESS_ARGS}
        if ratio:
            raise MonoUnsupported(
                f"layer {layer_id}: its compressor is a launch of its own"
            )
        if build.engram_host:
            cargs.update(self._engram_host_args(layer_id, build))
        own, residual, gates = self._front_args(
            layer_id, key, weights, state, cache, step, rope
        )
        args = {f"k1_{name}": value for name, value in own.items()}
        args.update(
            self._attn_post_args(
                spec, block, weights, residual, gates, step, cache, rope
            )
        )
        args.update(self._moe_args(weights))
        args.update(self._tail_args())
        args["kvrow"] = self.kvrow.data_ptr()
        args.update(cargs)
        args["layer"] = layer_id
        args["queue_words"] = self._queue_words(layer_id)
        args["tl"] = self._timeline_ptr("layer", layer_id)
        return build, args

    def _front_args(self, layer_id, key, weights, state, cache, step, rope):
        """K1's own arguments (its ABI up to the shared tail) -> (them, the
        residual it writes, its gates)."""
        if (state.pending is not None) != key.fold:
            raise MonoUnsupported(f"layer {layer_id}: owed post is not as built")
        if key.embed_in:
            res_out = self.res_embed
        else:
            res_out = self.res_attn if key.fold else state.residual
        pre, post, comb = self.gates_attn
        aux = self.aux.buffers[self.aux.layer_ids.index(layer_id)] if key.aux else None
        p = torch.Tensor.data_ptr
        fold = key.fold
        args = {
            "res_in": p(state.residual), "pend": p(state.pending) if fold else 0,
            "post_in": p(state.post_mix) if fold else 0,
            "comb_in": p(state.combination) if fold else 0, "pre_in": p(state.pre_mix),
            "hc_fn": p(weights["hc_attn_fn"]), "hc_scale": p(weights["hc_attn_scale"]),
            "hc_base": p(weights["hc_attn_base"]),
            "attn_w": p(weights["attn_norm.weight"]),
            "wqkv": p(weights["attn.wqkv_a.weight"]),
            "wqkv_s": p(weights["attn.wqkv_a.weight_scale"]),
            "qn_w": p(weights["attn.q_norm.weight"]),
            "kvn_w": p(weights["attn.kv_norm.weight"]),
            "wqb": p(weights["attn.wq_b.weight"]),
            "wqb_s": p(weights["attn.wq_b.weight_scale"]),
            "cos": p(rope.cos_cache), "sin": p(rope.sin_cache),
            "pos": p(self._rope_positions(cache, step)),
            "ring": p(cache.ring_view(layer_id)[0]) if cache.kv_fp8 else p(cache.pool),
            "ring_scale": p(cache.ring_view(layer_id)[1]) if cache.kv_fp8 else 0,
            "ring_rows": p(self.ring_rel),
            "ring_off": cache.geometry.window(layer_id, cache.num_pages).ring_start,
            "res_out": p(res_out), "post_out": p(post), "comb_out": p(comb),
            "pre_out": p(pre), "q_out": p(self.q), "normed": p(self.normed),
            "qr_out": p(self.qr), "qrs_out": p(self.qr_scale),
            "aux": 0 if aux is None else p(aux),
        }  # fmt: skip
        args.update(self._index_projection_args(key, weights))
        return args, res_out, (pre, post, comb)

    def _index_projection_args(self, key, weights) -> dict:
        """K1's indexer projections: FULL / REINDEX builds only."""
        names = ("iq_w", "iq_ws", "iw_w", "iq_out", "iqs_out", "iw_out")
        if not key.feeds_index:
            return dict.fromkeys(names, 0)
        p = torch.Tensor.data_ptr
        return {
            "iq_w": p(weights["attn.indexer.wq_b.weight"]),
            "iq_ws": p(weights["attn.indexer.wq_b.weight_scale"]),
            "iw_w": p(weights["attn.indexer.weights_proj.weight"]),
            "iq_out": p(self.iq), "iqs_out": p(self.iq_scale),
            "iw_out": p(self.iw),
        }  # fmt: skip

    def _tail_args(self) -> dict:
        """The layer launches' shared tail: the step scratch, its dual area's
        calibration word (``numa_word``: this rank's, measured at run time,
        so no build depends on it), the peer buffer."""
        p = torch.Tensor.data_ptr
        return {
            "scratch": p(self.scratch),
            "numa_word": self.numa_word,
        } | self.peers.kernel_args()

    def _queue_words(self, layer_id: int) -> int:
        """Layer ``layer_id``'s K2b queue words (``k2b.queue_offset``)."""
        return self.queue_words.data_ptr() + k2b.queue_offset(MOE_TAG0 + layer_id)

    def _attn_post_args(self, spec, block, weights, residual, gates, step, cache, rope):
        """K2a's own arguments."""
        layer_id = spec.layer_id
        p = torch.Tensor.data_ptr
        pre, post, comb = gates
        pre_out, post_out, comb_out = self.gates_ffn
        attn = block.attn
        geometry = cache.geometry
        meta = self.key_meta
        index = self._selection_args(spec, attn, cache, step)
        owner = spec.topk_owner if spec.ratio else None
        args = index | {
            "q": p(self.q),
            "pool": p(cache.main_view(spec.kv_owner)[0]) if cache.kv_fp8 else p(cache.pool),
            "pool_scale": p(cache.main_view(spec.kv_owner)[1]) if cache.kv_fp8 else 0,
            "window": p(cache.ring_view(layer_id)[0]) if cache.kv_fp8 else 0,
            "window_scale": p(cache.ring_view(layer_id)[1]) if cache.kv_fp8 else 0,
            # a layer without a selection reads a dummy row it never uses
            "sel": p(meta if owner is None else self.irow[owner]),
            "topk": 1 if owner is None else ip.TOPK,
            "sbound": p(self.no_bound if owner is None else self.bounds[owner]),
            # a window layer's keys are all ring rows: it reads no block table
            "kmeta": p(meta),
            "table": p(step.block_tables) if spec.ratio else p(meta),
            "rows_per_page": geometry.rows_per_page(spec.ratio or 1),
            "page_rows": geometry.rows_per_page(spec.ratio or 1) if cache.kv_fp8 else geometry.page_bytes // geometry.row_bytes,
            "main_off": geometry.main_offset(spec.kv_owner) if spec.ratio else 0,
            "ring_off": cache.main_view(spec.kv_owner)[0].shape[0] if cache.kv_fp8 else geometry.window(layer_id, cache.num_pages).ring_start,
            "ring_slots": geometry.window(layer_id, cache.num_pages).ring_slots,
            "sink": p(attn.attn_sink),
            "qk_scale": f32_bits(attn.softmax_scale * LOG2E),
            "pos": p(self._rope_positions(cache, step)),
            "cos": p(rope.cos_cache), "sin": p(rope.sin_cache),
            "woa": p(weights["attn.wo_a.weight"]),
            "woa_s": p(weights["attn.wo_a.weight_scale"]),
            "wob": p(weights["attn.wo_b.weight"]),
            "wob_s": p(weights["attn.wo_b.weight_scale"]),
            "res_in": p(residual), "post_in": p(post), "comb_in": p(comb),
            "pre_in": p(pre), "hc_fn": p(weights["hc_ffn_fn"]),
            "hc_scale": p(weights["hc_ffn_scale"]), "hc_base": p(weights["hc_ffn_base"]),
            "ffn_w": p(weights["ffn_norm.weight"]), "res_out": p(self.res_ffn),
            "post_out": p(post_out), "comb_out": p(comb_out), "pre_out": p(pre_out),
            "normed": p(self.ffn_normed),
        }  # fmt: skip
        k2a.check_kv_planes(args, owner is not None, cache.kv_fp8)
        return args

    def _moe_args(self, weights) -> dict:
        """K2b's own arguments but its input."""
        p = torch.Tensor.data_ptr
        return {
            "gate_w": p(weights["ffn.gate.weight"]),
            "bias": p(weights["ffn.gate.e_score_correction_bias"]),
            "w13": p(weights["ffn.experts.w13_weight"]),
            "w13_s": p(weights["ffn.experts.w13_weight_scale"]),
            "w2": p(weights["ffn.experts.w2_weight"]),
            "w2_s": p(weights["ffn.experts.w2_weight_scale"]),
            "sgu": p(weights["ffn.shared_experts.gate_up_proj.weight"]),
            "sgu_s": p(weights["ffn.shared_experts.gate_up_proj.weight_scale"]),
            "sw2": p(weights["ffn.shared_experts.w2.weight"]),
            "sw2_s": p(weights["ffn.shared_experts.w2.weight_scale"]),
            "out": p(self.ffn_out),
        }  # fmt: skip

    def _rope_positions(self, cache, step) -> torch.Tensor:
        """Each row's position for RoPE (int64 [S])."""
        return cache.rope_positions(step)

    def _timeline_ptr(self, kernel, layer_id) -> int:
        timeline = self.timelines.get(kernel)
        return timeline.ptr(layer_id) if timeline is not None else 0

    def _selection_bound(self, spec, step) -> torch.Tensor:
        """A selecting layer's column bound a row (K2a's ``ibound``, which K1's
        indexer stages read too): its candidates' on a REINDEX layer, else the
        step's visible rows at its ratio."""
        if spec.candidate_source is not None:
            return self.candidate_table[1]
        return step.visible[spec.ratio]

    def _selection_args(self, spec, attn, cache, step) -> dict:
        """K2a's indexer arguments: a selecting layer's scorer inputs, its bound
        (the one ``index_plan`` derives every cell from, recorded for the layers
        that reuse its selection) and outputs; dummies elsewhere."""
        p = torch.Tensor.data_ptr
        dummy = p(self.no_bound)
        args = {
            "iact": 0, "iq": dummy, "iw": dummy, "plane": dummy, "iqs": dummy,
            "pscale": dummy, "iplan": dummy, "itab": dummy,
            "itab_stride": 0, "itab_len": 1, "ibatch": dummy, "ishift": 0,
            "ibound": dummy, "ilog": p(self.ilog),
            "lstride": self.ilog.shape[1], "isel": dummy, "icand": dummy, "ilift": 0,
            "iprod": 0, "ibmax": p(self.ibmax), "bstride": self.ibmax.shape[1],
            "icout": dummy, "irow": dummy, "ixsel": dummy,
        }  # fmt: skip
        if attn.indexer is None:
            return args
        reindex = spec.candidate_source is not None
        shift = 0
        bound = self._selection_bound(spec, step)
        if reindex:
            table = self.candidate_table[0]
        elif self.index_fp4:
            # the request's PAGE table, an entry 2 ** shift pages of the plane
            # (a power of two: ``_index_page_refusal``)
            per_page = cache.geometry.index_blocks_per_page(spec.ratio)
            assert per_page & (per_page - 1) == 0, per_page
            shift = per_page.bit_length() - 1
            table = step.block_tables
        else:
            table = cache.unit_tiles(step, spec.ratio)
        batch_ids = step.batch_ids
        assert batch_ids.dtype == torch.int32 and batch_ids.stride(0) == 1
        self.bounds[spec.layer_id] = bound
        units = cache.index_units[spec.kv_owner]
        if self.index_fp4 and units.layout != self.index_layout:
            raise ValueError("V4.1 Mono index build and cache layouts differ")
        if self.index_fp4:
            args.update({
                "iqs": p(self.iq_scale), "pscale": p(units.scales),
                "iplan": dummy if reindex else p(self.walk_plans[spec.ratio]),
            })  # fmt: skip
        args.update({
            "iact": 1, "iq": p(self.iq), "iw": p(self.iw),
            "plane": p(units.values), "itab": p(table),
            "itab_stride": table.stride(0), "itab_len": table.shape[1],
            "ibatch": p(batch_ids), "ishift": shift,
            "ibound": p(bound), "isel": p(self.isel[spec.layer_id]),
            "icand": p(self.icand), "ilift": int(reindex),
            "iprod": int(spec.produces_candidates), "icout": p(self.icand),
            "irow": p(self.irow[spec.layer_id]), "ixsel": p(self.ixsel),
        })  # fmt: skip
        return args
