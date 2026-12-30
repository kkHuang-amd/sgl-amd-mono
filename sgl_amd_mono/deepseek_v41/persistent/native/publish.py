# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Private w6 dispatch. Only REUSE spans run here; other steps remain native SGLang."""

import hashlib

import torch
from flydsl.utils import env

from sgl_amd_mono.common.cache import flydsl_cache
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import build_plan
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.constants import FP4_MFMA
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.hc_state import (
    SinglePassHCState,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.topology import (
    normalize_hf_config,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
    code_objects,
    hip_ipc,
    sgl_hip,
)

from . import place
from .dynamic import prepare_group, signature
from .owner import OrdinaryOwner
from .ri_live import INDICES, Split, eligible
from .unit import Planes
from .wix import WIX
from .wx2 import Index
from .wx2 import layers as more

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


SPAN = tuple(
    i
    for a, b in (
        (3, 7),
        (9, 13),
        (15, 19),
        (21, 23),
        (25, 27),
        (29, 31),
        (33, 35),
        (37, 39),
    )
    for i in range(a, b + 1)
)


class NativeTarget:
    def __init__(self, layers, runner, parallel, folder):
        config = normalize_hf_config(place.config())
        deploy = build_plan.Deploy(
            tp=4,
            kv_fp8=True,
            index_fp4=True,
            index_layout=FP4_MFMA,
            max_model_len=config.max_position_embeddings,
            aux_ids=tuple(config.dspark_target_layer_ids),
            num_speculative_tokens=5,
        )
        plan = build_plan.of_target_config(config, deploy)
        device = layers[3].k1.norm.device
        self.device = device
        self.runner = runner
        self.rank = parallel.tp_rank
        self.seen = set()
        assert sgl_hip.current(hip_ipc._DEFAULT_RUNTIME, device) == device.index
        self.widths = (6, 12, 24, 48)
        self.planes = {6: Planes.compact(device)}
        x = self.planes[6]
        cache = folder / f"dispatch-cache-{self.rank}"
        cache.mkdir()
        with flydsl_cache(cache):
            if str(env.runtime.cache_dir) != str(cache) or env.runtime.run_only:
                raise RuntimeError("non-private build cache")
            self.owner = OrdinaryOwner(
                config, plan, parallel, runner, layers, dict.fromkeys(SPAN + INDICES, x)
            )
            for rows in self.widths[1:]:
                if not runner.tok_par(rows):
                    raise RuntimeError("SGLang not token parallel at this width")
                self.planes[rows] = Planes.compact(device, rows)
                self.owner.prepare_verify(
                    rows, dict.fromkeys(SPAN + WIX + more(rows), self.planes[rows])
                )
        self.order = {i: j for j, i in enumerate(SPAN)}
        self.malformed = torch.empty(
            (len(SPAN), 640 * max(self.widths)), device=device, dtype=torch.bool
        )
        self.commit_error = torch.empty(
            (len(SPAN), max(self.widths)), device=device, dtype=torch.bool
        )
        self.frames = []
        self.ri = Split(self)
        self.wix = Index(self) if len(self.widths) > 1 else None
        self.ri_mode = False
        self.reuse_enabled = True
        from .ctx import Context

        self.ctx = Context(self)
        self.codes = {}
        for rows in self.widths:
            unit = self.owner._variants[rows][3]
            for build in unit.held:
                fn = unit.held[build]
                (elf,) = code_objects.launcher_code_objects(fn)
                (stats,) = code_objects.launcher_resources(fn)
                if stats["scratch"]:
                    raise RuntimeError("scratch refusal")
                self.codes[stats["name"]] = hashlib.sha256(elf).hexdigest()
        if len(self.codes) != sum(
            len(v[3].held) for v in self.owner._variants.values()
        ):
            raise RuntimeError("missing native launch build")
        place.note("dispatch", self.codes)

    def start(self, rows):
        r = self.owner
        r.select(rows)
        r.unit.ri = rows == 6 and self.ri_mode
        self.ri_seen = []
        if self.wix is not None:
            self.wix.reset()
        if self.ri.next or self.ri.waiting is not None:
            raise RuntimeError("incomplete RI split")
        self.next = 0
        self.ctx.token = None
        self.taps = []
        self.bad_keys = []
        self.bad_slots = []
        self.reused = []
        self.signature = None
        r.begin()

    def run(self, L, plan, pos, slot, keys, pending, prev_pre, capture):
        i = L.i
        seq = self.order[i]
        r = self.owner
        rows = pos.numel()
        if L.index or L.cw is not None or i in plan.state.get("engram_host", {}):
            raise ValueError("unhandled side effect")
        if i == 3:
            # one owner, one epoch a step: a wide step whose first native layer
            # comes before this one has begun it (``wx2.Index.first``)
            if self.wix is None or not self.wix.begun(rows):
                self.start(rows)
        if self.next != seq:
            raise ValueError("incomplete native span")
        self.next += 1
        if i - 1 not in self.order:
            x, res, post, comb = pending
            if x is None or prev_pre is None:
                raise ValueError("folded state required")
            self.state = SinglePassHCState(
                res.reshape(1, rows, 4, 5120),
                prev_pre.reshape(1, rows, 4),
                x.reshape(1, rows, 5120),
                post.reshape(1, rows, 4),
                comb.reshape(1, rows, 4, 4),
            )
        if i in r.aux.layer_ids:
            aux = capture(L, rows)
            if aux is None or aux.shape != (rows, 5120) or aux.dtype != torch.bfloat16:
                raise ValueError("wrong DSpark destination")
            self.taps.append(aux)
        buf = self.planes[rows]
        if rows == 6 and i < INDICES[0]:
            # `_windows` and this group's selecting layer already published the table.
            from .c2_live import consume

            consume(self.runner, r.unit, L, keys, slot, pos, r.bindings[i].cos.shape[0])
            self.signature = None
        elif r.unit.ri and i > INDICES[0]:
            # The selecting layer of this group already published the table.
            self.ri.consume(r.unit, L, keys, slot, pos)
        elif self.wix is not None and self.wix.serves(i):
            # A wide step: its window launch and this group's selecting layer wrote it.
            self.wix.consume(r.unit, L, keys, slot, pos)
            self.signature = None
        else:
            workspace = dict(
                pool=buf.pool,
                sel=buf.selection,
                sbound=buf.bounds,
                kmeta=buf.meta,
                ring_rows=buf.ring_rows,
                pos=buf.positions,
                invalid=self.malformed[seq, : 640 * rows],
            )
            sig = signature(L, keys, slot, pos, workspace, r.model.topology[i])
            reuse = self.reuse_enabled and i - 1 in self.order and sig == self.signature
            self.signature = sig
            following = r.unit.ri and i - 1 in INDICES
            if following and self.ri_seen[-1] != i - 1:
                raise RuntimeError("ordered KT not published")
            if reuse:
                self.reused.append(i)
            reuse = reuse or following
            if not reuse:
                self.bad_keys.append(workspace["invalid"])
                self.bad_slots.append(self.commit_error[seq, :rows])
            prepare_group(
                r.unit,
                L,
                keys,
                slot,
                pos,
                workspace,
                r.bindings[i].cos.shape[0],
                reuse=reuse,
                errors=self.commit_error[seq, :rows],
            )
        out = r.ordinary(i, self.state)
        self.state = out
        record = None
        if i == 39:
            wide = self.wix is not None and self.wix.on
            if tuple(self.ri_seen) != (
                INDICES if r.unit.ri else self.wix.order() if wide else ()
            ):
                raise RuntimeError("missing ordered selection")
            # the record of a step whose end is one launch, which this then owes (``tl2.py``)
            from .tl2 import tail_of

            tail = tail_of(self)
            if tail is not None:
                record = tail.owes(rows, pos, self.taps)
            if rows == 6 and record is None:
                r._land_taps(r.unit.held, rows)
            own = (
                slice(None)
                if rows == 6
                else slice(self.rank * (rows // 4), (self.rank + 1) * (rows // 4))
            )
            for dest, t in zip(self.taps, r.aux.buffers, strict=True):
                if record is None:
                    dest[own].copy_(t[own])
            self.ctx.issue(rows)
            from .fl_live import collect

            collect(self, rows)
            if torch.cuda.is_current_stream_capturing():
                bad = (
                    (*self.bad_keys, *self.bad_slots)
                    if rows == 6 or self.reused or wide or self.wix.serves(3)
                    else (self.malformed[:, : 640 * rows], *self.bad_slots)
                )
                self.frames.append(
                    (
                        pos.clone() if record is None else record,
                        bad,
                        torch.cuda.current_stream().cuda_stream,
                        tuple(self.reused),
                        tuple(self.ri_seen),
                        self.wix.taken() if self.wix is not None else (),
                    )
                )
        if (
            rows == 6
            and i not in (7, 13)
            and i + 1 not in self.order
            and not (r.unit.ri and i + 1 in INDICES)
            and record is None
        ):
            return r.unit.land_columns(i, out)
        # Only the next native fold may read the owner columns at this point.
        return (
            out.pending.view(rows, 5120),
            out.residual.view(rows, 4, 5120),
            out.post_mix.view(rows, 4, 1),
            out.combination.view(rows, 4, 4),
            out.pre_mix.view(rows, 4),
        )


_active = None


def install(layers, runner):
    from sglang.srt.runtime_context import get_parallel

    global _active
    if _active is not None:
        raise RuntimeError("native target must be bound exactly once")
    _active = NativeTarget(layers, runner, get_parallel(), place.builds())
    from .tl2 import install_target

    install_target()
    from .fl_live import install as read_flags

    read_flags(_active)
    from .kv_end import install as end_requests

    end_requests()
    from .wp_live import install as fill_up

    fill_up()


def dispatch(runner, L, plan, pos, slot, keys, pending, pre, capture):
    if _active is None or _active.runner is not runner:
        raise RuntimeError("wrong native runner")
    return _active.run(L, plan, pos, slot, keys, pending, pre, capture)


def handoff(runner):
    """Where this owner's one-request layers leave their own new window rows."""
    if _active is None or _active.runner is not runner:
        raise RuntimeError("wrong publish owner")
    return _active.owner._variants[6][3].kvrow


def select_mode(runner, backend, batch):
    if _active is None or _active.runner is not runner:
        raise RuntimeError("unexpected RI4 owner")
    _active.ri_mode = eligible(runner, backend, batch)


def wide_first(runner, plan, L, backend, batch, rows, tok_par):
    if _active is None or _active.runner is not runner:
        raise RuntimeError("unbound wide selector")
    x = _active.wix
    return (
        None if x is None else x.first(runner, plan, L, backend, batch, rows, tok_par)
    )


def wide_select(runner, plan, L, backend, batch, rows):
    if _active is None or _active.runner is not runner:
        raise RuntimeError("unbound wide selector")
    if _active.wix is not None and _active.wix.produced(plan):
        return _active.wix  # behind ATOM's layer 20
    from .wix import select

    return select(_active, runner, plan, L, backend, batch, rows)


def split(runner):
    if _active is None or _active.runner is not runner:
        raise RuntimeError("unbound RI4 selector")
    return _active.ri if _active.ri_mode else None
