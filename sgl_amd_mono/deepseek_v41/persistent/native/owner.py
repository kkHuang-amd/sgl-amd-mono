# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""SGLang owns TP and weights. ATOM owns the collective native step."""

from types import SimpleNamespace

import torch

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import runner as nr
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.constants import LOG2E
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import col_gather as cg
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import compress
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.dims import Dims
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    peer_bytes,
    plain_layout,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import (
    build_attention_topology,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.weights import (
    refuse_unsorted_experts,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.aux_taps import AuxTaps
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.consensus import (
    bind_agreed,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.lifecycle import (
    owned_peer_buffer,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    uncached_bytes,
)

from .unit import OrdinaryUnit, bind


class FlatPool:
    kv_fp8 = False
    packed = False
    row_bytes = 1024
    num_pages = 1

    def __init__(self, planes):
        self.geometry = self
        self.pool = planes.pool
        self.page_bytes = self.pool.nbytes
        self._window = SimpleNamespace(
            ring_start=planes.ring_off, ring_slots=planes.ring_slots
        )
        self.positions = planes.positions

    def rows_per_page(self, ratio):
        return self.pool.shape[0]

    def main_offset(self, owner):
        return 0

    def window(self, index, num_pages):
        return self._window

    def rope_positions(self, step):
        return self.positions


class OrdinaryOwner(nr.V41MonoDecodeRunner):
    """No engine, sampler or model copy. Allocate only native execution state.

    The parent builds an ATOM model from engine modules and config. Here the
    model has already been built by SGLang. Bind tensors collectively instead,
    retaining native allocation, peer geometry, epoch and build/launch gates.
    """

    def __init__(self, config, plan, parallel, runner, layers, planes, rows=6):
        self.parallel = parallel
        self._staged_layers = layers
        self._packed = runner.shuffled
        self._more = {}
        self.rows = rows
        group = self._group().cpu_group
        device = runner.device
        self.plan = plan
        self.rank = parallel.tp_rank
        self.tp, self.dp, self.ep, self.moe_tp = plan.tp, plan.dp, plan.ep, plan.moe_tp
        self.dims, self.moe_dims = Dims(self.tp, self.ep), plan.moe_dims
        self.outputs = self.draft_ctx = self.embed_peer = None
        self.debug, self.check = plan.debug, plan.check
        self.timelines = {}
        self.bindings = {}
        self.metadata = {}
        self.tables = {}

        def attach():
            if (
                self.tp != 4
                or self.rank != runner.rank
                or self.tp != runner.tp
                or torch.distributed.get_world_size(group) != 4
                or torch.distributed.get_rank(group) != self.rank
                or self.plan.tag_space_refusal()
            ):
                raise ValueError("TP geometry")
            if nr.f32_bits(512**-0.5 * LOG2E) != runner.qk_scale:
                raise ValueError("QK scale mismatch")
            refuse_unsorted_experts(config.n_routed_experts)
            specs = build_attention_topology(config)
            specs = (
                specs[config.num_hidden_layers :]
                if self.plan.draft
                else specs[: config.num_hidden_layers]
            )
            if len(specs) != len(plan.layers):
                raise ValueError("incomplete topology")
            self.selecting = [
                s.layer_id
                for s, shape in zip(specs, plan.layers, strict=True)
                if shape.indexes
            ]
            blocks = []
            for i, spec in enumerate(specs):
                layer = layers[i]
                blocks.append(
                    SimpleNamespace(
                        attn=SimpleNamespace(
                            indexer=getattr(layer.module.self_attn, "indexer", None),
                            attn_sink=layer.k2.sink,
                            softmax_scale=512**-0.5,
                        ),
                        engram=None if self.plan.draft else layer.module.engram,
                    )
                )
            self.model = SimpleNamespace(topology=specs, layers=blocks, config=config)
            self._allocate(config)
            self.compressor = (
                None
                if self.plan.draft
                else SimpleNamespace(
                    scratch=uncached_bytes(
                        compress.scratch_bytes(self.plan.max_rows), device
                    )
                )
            )
            if 3 in planes and 24 in planes:
                from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
                    draft_ctx,
                )

                self.draft_ctx = SimpleNamespace(
                    scratch=uncached_bytes(
                        draft_ctx.scratch_bytes(self.plan.max_rows, self.tp), device
                    )
                )
            taps = tuple(i for i in self.plan.aux_layer_ids if i in planes)
            if taps and (
                taps != tuple(config.dspark_target_layer_ids)
                or (rows == 6 and cg.State.NONE not in self.plan.col_gathers(6))
            ):
                raise ValueError("incomplete DSpark tap set")
            self.aux = AuxTaps(
                taps,
                tuple(
                    torch.empty(
                        (rows, config.hidden_size), dtype=torch.bfloat16, device=device
                    )
                    for _ in taps
                ),
            )
            for index, x in planes.items():
                x.check(device, rows)
                item = bind(
                    self.plan,
                    config,
                    index,
                    layers[index],
                    runner.shuffled,
                    device,
                    self.tables,
                    rows,
                )
                if item.pre.aux != (index in taps):
                    raise ValueError("DSpark tap plan mismatch")
                self.bindings[index] = item
                self.metadata[index] = SimpleNamespace(
                    cache=FlatPool(x),
                    step=SimpleNamespace(
                        block_tables=x.selection, positions=x.positions
                    ),
                )

        bind_agreed(attach, group)
        plain = plain_layout(self.plan.max_rows, len(self.selecting), self.tp)
        self.ekv_base = peer_bytes(self.plan.peer_key(self.plan.max_rows))
        extra = (2 << 20) if not plan.draft and 0 in planes else 0
        self.peers, self._finalizer = owned_peer_buffer(
            self,
            self.ekv_base + extra,
            group,
            self.rank,
            self.moe_dims.ranks,
            self.scratch.device,
            plain_bytes=sum(n for _, n in plain.values()),
        )

        def verify_peers():
            from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
                hip_ipc,
                sgl_hip,
            )

            peer = self.peers
            if (
                peer.bytes.nbytes != self.ekv_base + extra
                or peer.bytes.data_ptr() != peer.local
            ):
                raise RuntimeError("wrong tagged peer extent")
            if peer.local % 16 or self.ekv_base % 16 or peer.addresses.numel() != 4:
                raise RuntimeError("peer alignment or geometry")
            sgl_hip.validate(
                hip_ipc._DEFAULT_RUNTIME, peer.local, peer.bytes.nbytes, device.index
            )
            self._bind_after_handshake(plain, group)

        bind_agreed(verify_peers, group)
        self._use_rows(rows)
        self.unit = OrdinaryUnit(self, self.bindings, planes)
        self._step_clear(rows)
        self._variants = {rows: (self.bindings, self.metadata, self.aux, self.unit)}

    def prepare_verify(self, rows, planes):
        """Bind another native verify graph to the same model, peer and epoch."""
        first = 5 if self.plan.draft else 6
        widths = (10, 20, 40) if self.plan.draft else (12, 24, 48)
        if rows in self._variants or self.rows != first or rows not in widths:
            raise ValueError("invalid width bind")
        bindings, metadata = {}, {}
        source = self._variants[first][0]
        if not self.plan.draft and 24 in source:
            assert (
                all(i in source for i in (24, 28, 32, 36))
                and len(source) == 35
                and 20 in source
            )
            source = {i: v for i, v in source.items() if i != 20 or 20 in planes}
            for i in planes:
                if i in (0, 1, 2, 8, 14):
                    # Not one of this owner's one-request layers: its weights alone.
                    if i not in self._more:
                        self._more[i] = bind(
                            self.plan,
                            self.model.config,
                            i,
                            self._staged_layers[i],
                            self._packed,
                            self.scratch.device,
                            self.tables,
                        )
                    source[i] = self._more[i]

        def attach():
            if planes.keys() != source.keys():
                raise ValueError("width coverage changed")
            for i, x in planes.items():
                x.check(self.scratch.device, rows)
                bindings[i] = bind(
                    self.plan,
                    self.model.config,
                    i,
                    self._staged_layers[i],
                    False,
                    self.scratch.device,
                    self.tables,
                    rows,
                    prior=source[i],
                )
                metadata[i] = SimpleNamespace(
                    cache=FlatPool(x),
                    step=SimpleNamespace(
                        block_tables=x.selection, positions=x.positions
                    ),
                )

        bind_agreed(attach, self._group().cpu_group)
        ids = self.aux.layer_ids
        aux = AuxTaps(
            ids,
            tuple(
                torch.empty(
                    (rows, self.model.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.scratch.device,
                )
                for _ in ids
            ),
        )
        unit = OrdinaryUnit(self, bindings, planes)
        self._step_clear(rows)
        self._variants[rows] = (bindings, metadata, aux, unit)

    def select(self, rows):
        if rows != self.rows:
            self.bindings, self.metadata, self.aux, self.unit = self._variants[rows]
            self._use_rows(rows)
            self.rows = rows

    def _group(self):
        return self.parallel.tp_group

    def _engram_host_args(self, index, build):
        if not hasattr(self, "hosted_rows"):
            raise RuntimeError("Engram projection has no SGLang row binding")
        return self.hosted_rows.args(index, build)

    def begin(self):
        self.mailboxes.begin_step(*self._step_clear(self.rows))

    def ordinary(self, index, state):
        item = self.bindings[index]
        x = self.unit.planes[index]
        owner = self.model.topology[index].topk_owner
        self.irow[owner] = x.selection
        self.bounds[owner] = x.bounds
        self.model.global_rope = SimpleNamespace(cos_cache=item.cos, sin_cache=item.sin)
        return self.unit(index, state, self.metadata[index])
