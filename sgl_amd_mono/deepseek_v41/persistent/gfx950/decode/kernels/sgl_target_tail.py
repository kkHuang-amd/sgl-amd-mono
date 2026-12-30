# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/sgl_target_tail.py
"""The target's end in one launch: the last layer's owed post and the collapse, the
model's final norm, and the DSpark taps where the draft context reads them.

Bit for bit SGLang's: ``fused._post_combine_kernel``'s sums (ATOM's ``mhc_cols`` are
the same operations in the same order) and aiter's ``add_rmsnorm_quant_kernel<bf16,
bf16, 256, 24>`` as compiled for gfx950: a thread takes columns 8 lane + 1536 wave
+ 0 .. 7, + 512, + 1024, adds their squares one after the other, the lanes as a
balanced tree, the four waves as (0 + 1) + (2 + 3).

Two forms, by the step's width:

- 6 rows (column sharded): CTA t < rows collapses this rank's own columns of row t
  and puts them to every rank's CG (plane 0), lands the whole row from there and
  norms it into ``out`` [rows, K]. The other CTAs land the taps, which the tap layers'
  seams put into every rank's TAPG, into ``packed`` [rows, 3 K].
- 12 / 24 / 48 rows (token parallel): CTA t < rows / 4 does this rank's own row t,
  whose columns are all here, into ``out`` [rows / 4, 4 K], columns 0 .. K; the other
  CTAs copy its own rows of the three taps behind it. The caller gathers ``out``.

``pos`` (the step's positions, int64) is copied to ``frame``, by the first tap CTA.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.col_gather import (
    cg_pair,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.dims import HC, HIDDEN
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.mhc_cols import (
    collapsed,
    seam_mixes,
    settled8,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.peer_layout import (
    CTX_TAG,
    GATHER_TAG,
    TAP_TAG,
    PeerKey,
    WriterGroup,
    peer_layout,
    step_epoch,
    tapg_pair,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.sources import SOURCES
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    bf2_f32,
    bf16_words,
    butterfly,
    kernel_symbol,
    launcher,
    rms_rstd,
    rsrc,
    traced,
    words4,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ranks import group_view
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.sync import Mailbox, preg
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.arith import pick
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.build_key import key_tuple
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import THREADS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.layout import STATIC_TAG_BITS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.trace import enter_stage
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.abi import KernelAbi
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)
TAPS = 3
QUADS = HIDDEN // 8  # 8-column quads a row
NORM_WAVES = 4  # the norm's 256 threads
GROUPS = 3  # a norm thread's 8-column groups, 512 columns apart
# this gather's own static tag: today's landing of the same columns (GATHER_TAG + 41) runs in the
# same epoch where the two are compared, and its pairs must not pass for these
TAIL_TAG = 245
assert CTX_TAG < GATHER_TAG + 41 < TAIL_TAG < TAP_TAG < 1 << STATIC_TAG_BITS

ABI = KernelAbi(
    (
        "res", "sub", "post", "comb", "pre", "norm_w", "tap0", "tap1", "tap2", "pos",
        "frame", "out", "packed", "sym", "peers", "rank",
    )
)  # fmt: skip


@dataclass(frozen=True)
class TargetTailBuild:
    rows: int
    eps: float
    tp: int = 4

    def __post_init__(self):
        assert self.rows in (6, 12, 24, 48) and self.tp == 4
        assert HC == 4 and HIDDEN == 5120 and self.eps > 0

    @property
    def peer(self) -> PeerKey:
        return PeerKey.of(self.rows, self.tp)

    @property
    def sharded(self) -> bool:
        return self.rows == 6

    @property
    def own(self) -> int:
        """The rows whose norm this launch makes."""
        return self.rows if self.sharded else self.rows // self.tp

    @property
    def tap_tasks(self) -> int:
        """A quad of a tap's row."""
        return self.own * TAPS * QUADS

    @property
    def tap_ctas(self) -> int:
        return -(-self.tap_tasks // THREADS)

    @property
    def ctas(self) -> int:
        return self.own + self.tap_ctas


def norm_cols(lane, wave):
    """A norm thread's first columns (8 each) and whether each group is in the row."""
    cols = [lane * 8 + wave * 1536 + 512 * i for i in range(GROUPS)]
    lives = [(col < HIDDEN) & (wave < NORM_WAVES) for col in cols]
    return [fx.min(col, fx.Int32(HIDDEN - 8)) for col in cols], lives


@traced
def push_own(c, t, q):
    """Row t's own quad q collapsed, to every rank's CG."""
    p = c["key"]
    if q < QUADS // p.tp:
        a = c["args"]
        col = c["rank"] * (HIDDEN // p.tp) + 8 * q
        mix = seam_mixes(a["post"], a["comb"], a["pre"], t)
        w = bf16_words(
            collapsed(settled8(a["res"], a["sub"], HIDDEN, t, col, mix), mix)
        )
        at = cg_pair(t, 0, col)
        for dst in c["cg_fan"]:
            c["mb"].put_words(dst, at, [w[0], w[1]])
            c["mb"].put_words(dst, at + 2, [w[2], w[3]])


def landed(c, t, cols):
    """Row t's columns from their owners' pushes, one batched poll: [group][8] f32."""
    specs = []
    for col in cols:
        at = cg_pair(t, 0, col)
        specs += [(c["cg"], at, 2), (c["cg"], at + 2, 2)]
    got = c["mb"].poll(specs)
    out = []
    for k in range(len(cols)):
        lo, hi = got[2 * k], got[2 * k + 1]
        words = [lo[0], lo[1], hi[0], hi[1]]
        out.append([bf2_f32(words[e // 2])[e % 2] for e in range(8)])
    return out


def made(c, row, cols):
    """Row ``row``'s columns, every one of them in this rank's state."""
    a = c["args"]
    mix = seam_mixes(a["post"], a["comb"], a["pre"], row)
    return [
        collapsed(settled8(a["res"], a["sub"], HIDDEN, row, col, mix), mix)
        for col in cols
    ]


def squares(hs, lives):
    """A thread's 24 squares, added one after the other (a product, then a sum)."""
    zero = fx.Float32(0.0)
    s = None
    for k in range(GROUPS):
        for e in range(8):
            v = lives[k].select(hs[k][e] * hs[k][e], zero)
            s = v if s is None else s + v
    return s


@traced
def norm_row(c, t):
    """CTA t < own: its row collapsed, normed, stored."""
    enter_stage("tt.row")
    p, a = c["key"], c["args"]
    lane, wave = c["lane"], c["wave"]
    cols, lives = norm_cols(lane, wave)
    if const_expr(p.sharded):
        push_own(c, t, c["tid"])
        hs = landed(c, t, cols)
    else:
        hs = made(c, c["rank"] * p.own + t, cols)
    s = butterfly(squares(hs, lives), (1, 2, 4, 8, 16, 32))
    if lane == 0:
        fx.ptr_store(s, c["red"] + wave)
    gpu.barrier()
    w = [fx.Float32(fx.ptr_load(c["red"] + e)) for e in range(NORM_WAVES)]
    rstd = rms_rstd((w[0] + w[1]) + (w[2] + w[3]), HIDDEN, p.eps)
    pitch = HIDDEN if const_expr(p.sharded) else (1 + TAPS) * HIDDEN
    for k in range_constexpr(GROUPS):
        put_row(c, lives[k], t * pitch + cols[k], cols[k], hs[k], rstd)


@traced
def put_row(c, live, at, col, hs, rstd):
    if live:
        nw = words4(c["args"]["norm_w"], col // 2)
        ys = [(hs[e] * rstd) * bf2_f32(nw[e // 2])[e % 2] for e in range(8)]
        bo.buffer_store(bf16_words(ys), rsrc(c["args"]["out"]), at // 2)


@traced
def tap_task(c, g):
    """Task g: a quad of a tap's row, from TAPG or from this rank's own rows."""
    p, a = c["key"], c["args"]
    if g < p.tap_tasks:
        q, rest = g % QUADS, g // QUADS
        k, t = rest % TAPS, rest // TAPS
        col = 8 * q
        if const_expr(p.sharded):
            at = tapg_pair(k, p.rows, t, col)
            lo, hi = c["tap_mb"].poll([(c["tapg"], at, 2), (c["tapg"], at + 2, 2)])
            word = fx.Vector.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int32)
            to = ((t * TAPS + k) * HIDDEN + col) // 2
            bo.buffer_store(word, rsrc(a["packed"]), to)
        else:
            row = c["rank"] * p.own + t
            src = pick([a[f"tap{i}"] for i in range(TAPS)], k)
            word = words4(src, (row * HIDDEN + col) // 2)
            to = ((t * (1 + TAPS) + 1 + k) * HIDDEN + col) // 2
            bo.buffer_store(word, rsrc(a["out"]), to)


@traced
def positions(c):
    """Thread i < rows: position i (two words) to the step's record."""
    p, a, tid = c["key"], c["args"], c["tid"]
    if tid < p.rows:
        v = fx.Vector(bo.buffer_load(rsrc(a["pos"]), tid * 2, vec_width=2, dtype=T.i32))
        bo.buffer_store(v, rsrc(a["frame"]), tid * 2)


@traced
def taps(c):
    enter_stage("tt.taps")
    cta = c["t"] - c["key"].own
    if cta == 0:
        positions(c)
    tap_task(c, cta * THREADS + c["tid"])


@traced
def work(c):
    if c["t"] < c["key"].own:
        norm_row(c, c["t"])
    if c["t"] >= c["key"].own:
        taps(c)


@builds(TargetTailBuild, ABI)
def build_target_tail(key: TargetTailBuild):
    keyed = key_tuple(key, SOURCES)
    peer = peer_layout(key.peer)
    ranks = key.peer.ranks(WriterGroup.ATTN)

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, 8, 16]

    name = kernel_symbol("v41_sgl_target_tail", s=key.rows, tp=key.tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def sgl_target_tail(
        res: Int64, sub: Int64, post: Int64, comb: Int64, pre: Int64, norm_w: Int64,
        tap0: Int64, tap1: Int64, tap2: Int64, pos: Int64, frame: Int64, out: Int64,
        packed: Int64, sym: Int64, peers: Int64, rank: Int32,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        c = {
            "key": key, "tid": tid, "lane": tid % 64, "wave": tid // 64,
            "t": fx.block_idx.x, "rank": rank,
            "red": fx.SharedAllocator().allocate(Smem).peek().red.ptr,
            "args": {"res": res, "sub": sub, "post": post, "comb": comb, "pre": pre,
                     "norm_w": norm_w, "tap0": tap0, "tap1": tap1, "tap2": tap2,
                     "pos": pos, "frame": frame, "out": out, "packed": packed},
        }  # fmt: skip
        if const_expr(key.sharded):
            bases, own, _ = group_view(peers, sym, rank, ranks)
            epoch = step_epoch(sym)
            c["rank"] = own
            c["mb"] = Mailbox(TAIL_TAG - 1, epoch=epoch)
            c["tap_mb"] = Mailbox(TAP_TAG - 1, epoch=epoch)
            c["cg"], c["tapg"] = preg(sym, peer, "cg"), preg(sym, peer, "tapg")
            c["cg_fan"] = [preg(base, peer, "cg") for base in bases]
        work(c)
        _ = keyed

    @launcher(name)
    def launch(
        res: Int64, sub: Int64, post: Int64, comb: Int64, pre: Int64, norm_w: Int64,
        tap0: Int64, tap1: Int64, tap2: Int64, pos: Int64, frame: Int64, out: Int64,
        packed: Int64, sym: Int64, peers: Int64, rank: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        sgl_target_tail(
            res, sub, post, comb, pre, norm_w, tap0, tap1, tap2, pos, frame, out,
            packed, sym, peers, rank,
        ).launch(grid=(key.ctas,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(sgl_target_tail, launch)
    return launch
