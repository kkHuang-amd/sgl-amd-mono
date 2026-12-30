# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 55f811b4c, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/engram.py (``project``) and kernels/layer.py
# (``engram_busy``, ``engram_host_build``, ``_engram_hosted``).
"""An Engram layer's ``wkv`` projection hosted in an earlier layer's K2.

On a hosted step K2 of the first layer projects the first Engram layer's rows, and K2 of
an Engram layer the next one's, on the CTAs that have no task before the MoE's ug
(``host_busy``: router, route, shared expert, FFN gates; the seam's slices and norms
host after their stage). The rank projects its own columns of each branch (HC keys, then
the value: ``(HC + 1) HIDDEN`` rows of ``wkv``), a CTA a row group of 16 over the whole K
(``ENGRAM_K``, f4's MXFP8 rows staged in LDS), and pushes the bf16 kv to every rank's
EKV region as tagged pairs: the residual is replicated, so every rank gates every
column. The Engram gate (``fused._post_gate_kernel`` ``POLLED``) polls them."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import row_sum, rsrc
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.sync import preg

from .gemv import ROWS, _fp8_step_load, _fp8_step_mfma, lds_row
from .seam import HC, HIDDEN, SLICES

ENGRAM_K = 6144  # the embedding's width (``engram_hidden_size``), wkv's K
STEPS = ENGRAM_K // 128  # scaled MFMA K steps: wave w takes w, w + WAVES, ..
PREFETCH = 3  # K steps' weights in flight a CTA past the one it multiplies
# fewer idle CTAs than this: no hosted projection (ROCm/ATOM's ENGRAM_HOST_MIN_CTAS)
MIN_CTAS = 64
# the EKV region (past the peer buffer's guard flags): a slot a hosted layer of the step,
# a row's kv as bf16 pairs next to the launch tag
EKV_ROWS = 6
EKV_SLOTS = 2
EKV_PAIRS = (HC + 1) * HIDDEN // 2
EKV_SLOT_BYTES = EKV_ROWS * EKV_PAIRS * 8
EKV_BYTES = EKV_SLOTS * EKV_SLOT_BYTES
X_ROW = lds_row(ENGRAM_K // 4)
XS_ROW = lds_row(ENGRAM_K // 32)


def host_busy(s: int, own_n: int, rs) -> list:
    """The K2 CTAs with a task before ug (the router's, the route's, the shared units',
    the FFN gates'), as sorted [lo, hi) intervals of the rotation from ``rot0``
    (``host_plan``)."""
    busy = set()
    for b0, n in (
        (rs.router0, rs.router_tasks),
        (rs.route0, s),
        (rs.shared0, rs.shared_units),
        (SLICES, own_n),
    ):
        busy.update((b0 + k) % BLOCKS for k in range(n))
    r0 = rot0(s, rs)
    rot = {(b - r0) % BLOCKS for b in busy}
    out, lo = [], None
    for b in range(BLOCKS + 1):
        if b < BLOCKS and b in rot:
            lo = b if lo is None else lo
        elif lo is not None:
            out.append((lo, b))
            lo = None
    return out


def rot0(s: int, rs) -> int:
    """The dense order's first CTA: past the route's, free right after the attention
    back (the slices' CTAs come last)."""
    return (rs.route0 + s) % BLOCKS


def groups(tp: int) -> int:
    """Row groups of a rank's own columns: HC keys' and the value's."""
    return (HC + 1) * (HIDDEN // tp // ROWS)


def host_plan(s: int, tp: int, rs) -> tuple[int, int] | None:
    """(CTAs projecting, row groups a CTA) of an s-row K2, None where fewer than
    ``MIN_CTAS`` are idle."""
    idle = BLOCKS - sum(hi - lo for lo, hi in host_busy(s, s, rs))
    if idle < MIN_CTAS:
        return None
    per = -(-groups(tp) // idle)
    return -(-groups(tp) // per), per


def host_smem(s: int):
    """The projection's LDS: the waves' partials, the x rows and their E8M0 codes."""

    @fx.struct
    class EngramLds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        xl: fx.Array[fx.Int32, s * X_ROW, 16]
        xsl: fx.Array[fx.Int32, s * XS_ROW, 16]

    return EngramLds


@flyc.jit
def stage_x(c, x, xs):
    """f4's MXFP8 rows into LDS: the words a quad a thread, the codes a byte a word."""
    s, tid = c["S"], c["tid"]
    quads = ENGRAM_K // 16
    for i in range_constexpr(-(-s * quads // THREADS)):
        u = tid + THREADS * i
        live = u < s * quads
        u = fx.min(u, fx.Int32(s * quads - 1))
        t, k = u // quads, u % quads
        v = fx.Vector(
            bo.buffer_load(
                rsrc(x), t * (ENGRAM_K // 4) + 4 * k, vec_width=4, dtype=T.i32
            )
        )
        if live:
            fx.ptr_store(v, c["xl"] + (t * X_ROW + 4 * k))
    words = ENGRAM_K // 128
    assert s * words <= THREADS
    if tid < s * words:
        t, k = tid // words, tid % words
        w = fx.Int32(bo.buffer_load(rsrc(xs), t * words + k, vec_width=1, dtype=T.i32))
        for b in range_constexpr(4):
            fx.ptr_store((w >> (8 * b)) & 0xFF, c["xsl"] + (t * XS_ROW + 4 * k + b))


@flyc.jit
def project(c, q, h):
    """CTA ``q`` of the dense order: row groups q, q + ctas, .. of the rank's own
    columns, each over the whole K; the bf16 kv to every rank's EKV slot."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    tp, ctas, per = h["tp"], h["ctas"], h["per"]
    own = HIDDEN // tp
    rgs, n_groups = own // ROWS, groups(tp)
    r_w, r_ws = rsrc(h["w"]), rsrc(h["ws"])
    items = [(i, k) for i in range(per) for k in range(STEPS // WAVES)]

    def load(n):
        i, k = items[n]
        g = fx.min(q + i * ctas, fx.Int32(n_groups - 1))
        rg = g // rgs * (HIDDEN // ROWS) + h["rank"] * rgs + g % rgs
        return _fp8_step_load(
            c, r_w, r_ws, ENGRAM_K, rg, wave + WAVES * k, row_major=not h["shuffled"]
        )

    # the first steps' weights stream while the rows are staged
    ops = [load(n) for n in range(min(PREFETCH, len(items)))]
    stage_x(c, h["x"], h["xs"])
    gpu.barrier()
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for n in range_constexpr(len(items)):
        if n + PREFETCH < len(items):
            ops.append(load(n + PREFETCH))
        i, k = items[n]
        acc = _fp8_step_mfma(
            c, ENGRAM_K, c["xl"], c["xsl"], wave + WAVES * k, ops[n], acc
        )
        if k == STEPS // WAVES - 1:
            fx.ptr_store(acc, c["red"] + (wave * 64 + lane) * 4)
            gpu.barrier()
            g = q + i * ctas
            if (g < n_groups) & (tid < 4 * s):
                t, quad = tid // 4, tid % 4
                col = g // rgs * HIDDEN + h["rank"] * own + g % rgs * ROWS + 4 * quad
                vs = [row_sum(c["red"], 4 * quad + e, t) for e in range(4)]
                at = 2 * (t * EKV_PAIRS + col // 2)
                for base in h["ekv"]:
                    h["put_bf"](base, at, vs)
            gpu.barrier()
            acc = fx.Vector.filled(4, 0.0, fx.Float32)


@flyc.jit
def run_host(key_s: int, rs, h, lds):
    """This CTA's share of the hosted projection (``host_plan``'s dense order), where
    ``h["w"]`` is set."""
    bid, tid = fx.block_idx.x, fx.thread_idx.x
    r = (bid + (BLOCKS - rot0(key_s, rs))) % BLOCKS
    on = h["w"] != fx.Int64(0)
    q = fx.Int32(r)
    for lo, hi in host_busy(key_s, key_s, rs):
        on = on & ((r < lo) | (r >= hi))
        q = q - (r >= hi).select(fx.Int32(hi - lo), fx.Int32(0))
    on = on & (q < h["ctas"])
    if on:
        c = {
            "S": key_s, "tid": tid, "lane": tid % 64, "wave": tid // 64,
            "red": lds.red.ptr, "xl": lds.xl.ptr, "xsl": lds.xsl.ptr,
        }  # fmt: skip
        project(c, q, h)


def ekv_bases(raw_bases, off: int, slot) -> list:
    """Every rank's EKV slot ``slot`` (a traced Int32) as mailbox regions."""
    return [
        preg(b + fx.Int64(slot) * fx.Int64(EKV_SLOT_BYTES), off, "ekv")
        for b in raw_bases
    ]
