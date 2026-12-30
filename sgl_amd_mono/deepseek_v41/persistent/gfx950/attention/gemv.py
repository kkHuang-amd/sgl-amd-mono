# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K1's and K2's MXFP8 GEMVs of an e4m3 weight on the gfx950 scaled MFMA."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_NT, rsrc, uniform
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.sync import (
    _spin,
    dual_at,
    is_dual,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.stages.gemv import lds_row, plus

from .device import (
    CM_DEV,
    POLL_MAX,
    THREADS,
    WAVES,
    mfma_scaled,
    tile_map,
)

RED = WAVES * 64 * 4  # one task's accumulators in ``red`` (f32)


def _steps(c, nsteps, split, tiled):
    """This wave's steps of the window: [(local step, live)]."""
    wave = c["wave"]
    if const_expr(split is None):
        per = (nsteps + WAVES - 1) // WAVES
        ragged = nsteps % WAVES != 0
        return [
            (wave + WAVES * i, (wave + WAVES * i < nsteps) if ragged else None)
            for i in range(per)
        ]
    assert split <= WAVES and nsteps % split == 0
    per = nsteps // split
    part = wave % split if tiled else fx.min(wave, split - 1)
    return [(part * per + i, None) for i in range(per)]


def w_offset(row, k, col, shuffled):
    """Byte offset of the 16 B at (row, col) of an e4m3 [N, k] weight (col % 16 == 0):
    row-major, or aiter's (16, 16) preshuffle, [N / 16, k / 32, 2, 16 rows, 16 B]."""
    if const_expr(shuffled):
        q = col // 16
        return (row // 16) * (16 * k) + (q // 2) * 512 + (q % 2) * 256 + (row % 16) * 16
    return row * k + col


def _step_load(c, r_w, r_ws, k, row0, st, pred=None, shuffled=False):
    """Load step ``st``'s weight operand of rows row0 .. +16 and its E8M0 byte (masked when not ``pred``)."""
    lane = c["lane"]
    j = lane // 16
    row = row0 + lane % 16
    col = 128 * st + 16 * j
    lo_at, hi_at = w_offset(row, k, col, shuffled), w_offset(row, k, col + 64, shuffled)
    # weights are read once a launch: nontemporal, so they do not evict KV or scratch
    lo = fx.Vector(
        bo.buffer_load(r_w, lo_at // 4, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
    )
    hi = fx.Vector(
        bo.buffer_load(r_w, hi_at // 4, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
    )
    kg = k // 32
    wsi = (row0 // 32) * kg + st * 4 + j
    word = fx.Int32(bo.buffer_load(r_ws, wsi // 4, vec_width=1, dtype=T.i32))
    return lo, hi, (word >> (wsi % 4 * 8)) & 0xFF


def gemv_loads(
    c,
    w,
    ws,
    k,
    row0,
    split=None,
    tiled=False,
    kbeg=0,
    nsteps=None,
    pred=None,
    shuffled=False,
):
    """Issue this wave's weight loads for steps kbeg .. kbeg + nsteps (``shuffled``:
    the weight is in aiter's (16, 16) preshuffle)."""
    nsteps = k // 128 if nsteps is None else nsteps
    if const_expr(pred is None):
        r_w, r_ws = rsrc(w), rsrc(ws)
    else:
        # a masked-off CTA reads through a zero-size buffer: zeros, no traffic
        nb = pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
        r_w, r_ws = rsrc(w, nb), rsrc(ws, nb)
    if const_expr(tiled):
        row0 = row0 + 16 * (c["wave"] // split)
    return [
        _step_load(
            c,
            r_w,
            r_ws,
            k,
            row0,
            kbeg + (st if live is None else fx.min(st, nsteps - 1)),
            pred,
            shuffled,
        )
        for st, live in _steps(c, nsteps, split, tiled)
    ]


def _step_mfma(c, nsteps, xl, xsl, st, ops, acc, live, rows, halves=False):
    lane = c["lane"]
    lo, hi, sa = ops
    x_row, s_row = lds_row(nsteps * 32), lds_row(nsteps * 4)
    j = lane // 16
    col = fx.min(lane % 16, rows - 1)
    if const_expr(live is not None):
        st = fx.min(st, nsteps - 1)
    av = fx.Vector.from_elements(
        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
    )
    xlo = fx.ptr_load(
        xl + (col * x_row + st * 32 + j * 4),
        result_type=fx.Vector.make_type(4, fx.Int32),
    )
    xhi = fx.ptr_load(
        xl + (col * x_row + st * 32 + 16 + j * 4),
        result_type=fx.Vector.make_type(4, fx.Int32),
    )
    xv = fx.Vector.from_elements(
        [xlo[d] for d in range(4)] + [xhi[d] for d in range(4)], fx.Int32
    )
    sb = fx.ptr_load(xsl + (col * s_row + st * 4 + j))
    if const_expr(live is not None):
        # a step past the end adds zero at unit scale
        av = live.select(av, fx.Vector.filled(8, 0, fx.Int32))
        sa = live.select(sa, fx.Int32(127))
        sb = live.select(sb, fx.Int32(127))
    if const_expr(halves):
        # K 0..63, then 64..127, the other half zeroed: bit for bit two 32x32x64 MFMAs
        z = fx.Int32(0)
        x0 = fx.Vector.from_elements(
            [xv[d] if d < 4 else z for d in range(8)], fx.Int32
        )
        x1 = fx.Vector.from_elements(
            [z if d < 4 else xv[d] for d in range(8)], fx.Int32
        )
        return mfma_scaled(av, x1, mfma_scaled(av, x0, acc, sa, sb), sa, sb)
    return mfma_scaled(av, xv, acc, sa, sb)


def gemv_mfmas(c, k, xl, xsl, red, ops, split=None, tiled=False, rows=16, nsteps=None):
    """Multiply ``gemv_loads``' operands with ``rows`` tokens' MXFP8 rows in LDS into ``red``."""
    lane, wave = c["lane"], c["wave"]
    nsteps = k // 128 if nsteps is None else nsteps
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i, (st, live) in enumerate(_steps(c, nsteps, split, tiled)):
        acc = _step_mfma(c, nsteps, xl, xsl, st, ops[i], acc, live, rows)
    if const_expr(split is not None and not tiled):
        acc = (wave < split).select(acc, fx.Vector.filled(4, 0.0, fx.Float32))
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)


# SGLang's mxfp8_gemv chains per wave and sums in wave order; a chain here plays one wave


def chain_slots(c, nsteps, waves, first=0, count=None):
    """This wave's chains of the ``count`` from ``first`` (first + w, first + w + WAVES, ...):
    [(chain, [(step, live)])]; a wave past them is dead, its slot past the ``waves`` chains'."""
    per = (nsteps + waves - 1) // waves
    count = waves if count is None else count
    out = []
    for i in range((count + WAVES - 1) // WAVES):
        k = c["wave"] + WAVES * i
        ch = first + k
        mine = k < count
        steps = [(ch * per + j, mine & (ch * per + j < nsteps)) for j in range(per)]
        out.append((mine.select(ch, waves + k - count), steps))
    return out


def chain_loads(c, w, ws, k, row0, slots, pred, shuffled=False, uniform_chain=False):
    """Issue the weight loads of every step of ``slots`` (a dead step reads a zero-size buffer)."""
    out = []
    for _, steps in slots:
        ops = []
        for st, live in steps:
            if const_expr(uniform_chain):
                # Both terms are constant within a wave, not necessarily across the CTA.
                enabled = uniform((live & pred).select(fx.Int32(1), fx.Int32(0)))
                nb = (enabled != 0).select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
            else:
                nb = (live & pred).select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
            ops.append(
                _step_load(
                    c,
                    rsrc(w, nb),
                    rsrc(ws, nb),
                    k,
                    row0,
                    fx.min(st, k // 128 - 1),
                    shuffled=shuffled,
                )
            )
        out.append(ops)
    return out


def chain_mfmas(c, xl, xsl, ops, rows, nsteps, slots, halves=False):
    """Run the chains against ``rows`` tokens' MXFP8 rows, each from zero in step order."""
    out = []
    for (_, steps), sops in zip(slots, ops):
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for (st, live), op in zip(steps, sops):
            loc = fx.min(st, nsteps - 1)
            new = _step_mfma(c, nsteps, xl, xsl, loc, op, acc, None, rows, halves)
            acc = live.select(new, acc)
        out.append(acc)
    return out


def chain_store(c, red, accs, slots):
    """Each chain's accumulator -> ``red[chain][lane]`` (an empty chain's is +0)."""
    for (ch, _), acc in zip(slots, accs):
        fx.ptr_store(acc, red + (ch * 64 + c["lane"]) * 4)


def chain_sum(red, r, t, order, tot=None):
    """Row r, token t: the chains' partials summed one by one in ``order`` (onto ``tot``)."""
    at = lambda w: red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4)  # noqa: E731
    for w in order:
        v = fx.ptr_load(at(w))
        tot = v if tot is None else tot + v
    return tot


def span_items(width, n):
    """A [n, width] span of 16 B items: rows a round of THREADS threads, rounds."""
    wq = width // 4
    rpr = THREADS // wq
    assert rpr >= 1, width
    return wq, rpr, (n + rpr - 1) // rpr


def rows_loads(
    c,
    words_base,
    codes_base,
    stride_w,
    off_w,
    words,
    stride_g,
    off_g,
    groups,
    t0,
    n,
    pred=None,
):
    """Issue loads of the published MXFP8 rows of tokens t0 .. t0 + n (masked when not ``pred``)."""
    tid = c["tid"]
    nb = None if pred is None else pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
    out = []
    for base, stride, off, width in (
        (words_base, stride_w, off_w, words),
        (codes_base, stride_g, off_g, groups),
    ):
        wq, rpr, rounds = span_items(width, n)
        row0, col = tile_map(tid, wq)
        a0 = col * 4 + off + t0 * stride
        r = rsrc(base, nb)
        regs = []
        for i in range(rounds):
            row = row0 + rpr * i
            if (i + 1) * rpr > n or rpr * wq < THREADS:
                row = fx.min(row, n - 1)
            regs.append(
                fx.Vector(
                    bo.buffer_load(r, row * stride + a0, vec_width=4, dtype=T.i32)
                )
            )
        out.append(regs)
    return out


@flyc.jit
def _store_span(c, regs, width, dst, n, lrow=None):
    tid = c["tid"]
    wq, rpr, _ = span_items(width, n)
    row0, col = tile_map(tid, wq)
    lrow = lds_row(width) if lrow is None else lrow
    base = dst + (row0 * lrow + col * 4)
    for i in range_constexpr(len(regs)):
        if const_expr((i + 1) * rpr <= n and rpr * wq == THREADS):
            fx.ptr_store(regs[i], base + i * rpr * lrow)
        else:
            # rows past n hold row n - 1 (``rows_loads`` clamps), stored over it, and a
            # thread past a round's rows holds the next round's row: no branch, which let
            # the compiler sink the round's load behind the weights' loads issued after it
            row = fx.min(row0 + rpr * i, n - 1)
            fx.ptr_store(regs[i], dst + (row * lrow + col * 4))


def rows_store(c, regs, words, groups, xl, xsl, n, row_w=None, row_g=None):
    """Store ``rows_loads``' registers into LDS rows 0 .. n."""
    _store_span(c, regs[0], words, xl, n, row_w)
    _store_span(c, regs[1], groups, xsl, n, row_g)
    gpu.barrier()


# ---- tagged rows: a (value, tag) pair a word (``Mailbox.put_words``), polled into LDS


def _quad_rsrc(base):
    return rsrc(base.base if is_dual(base) else base)


def _quad_at(base, at):
    """A quad load's (i32 offset, soffset bytes); a dual region's in the copy this CTA
    reads, the soffset folded in (16-byte quads never cross a run)."""
    if const_expr(is_dual(base)):
        return (fx.Int32(dual_at(base, at[0] + at[1] // 4)), 0)
    return at


def pairs_loads(c, base, stride, off, words, t0, n, lrow=None):
    """Issue the loads of tokens t0 .. t0 + n's ``words`` value words at ``off`` of
    tagged rows ``stride`` value words apart, 16 B (two pairs) a load, ``span_items``'
    rounds: [(LDS word, (i32 offset, soffset bytes), vector)]. A full round's offsets
    are the first round's plus constants (one address VGPR a span, kept for the re-polls)."""
    wq, rpr, rounds = span_items(2 * words, n)
    assert words % 2 == 0 and stride % 2 == 0, words
    lrow = lds_row(words) if lrow is None else lrow
    row0, col = tile_map(c["tid"], wq)
    assert not is_dual(base) or not isinstance(off, int) or off % 2 == 0, off
    a0 = (plus(t0, row0) * stride + off) * 2 + col * 4
    l0 = row0 * lrow + col * 2
    r = _quad_rsrc(base)
    out = []
    for i in range(rounds):
        if (i + 1) * rpr > n or rpr * wq < THREADS:
            # past the last row: row n - 1 again, stored over itself
            row = fx.min(row0 + rpr * i, n - 1)
            at = ((plus(t0, row) * stride + off) * 2 + col * 4, 0)
            lw = row * lrow + col * 2
        else:
            at = (a0, rpr * i * stride * 8)
            lw = l0 + rpr * i * lrow
        at = _quad_at(base, at)
        v = bo.buffer_load(
            r,
            at[0],
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
            soffset_bytes=at[1],
        )
        out.append((lw, at, fx.Vector(v)))
    return out


def pairs_poll(c, base, items):
    """``pairs_loads``' ``items`` re-polled until every tag is current, POLL_MAX pairs
    a spin: [(LDS word, [value, value])]."""
    tag = c["mb"].tag
    r = _quad_rsrc(base)
    per = POLL_MAX // 2
    out = []
    for b0 in range_constexpr(0, len(items), per):
        batch = items[b0 : b0 + per]

        def load_all(batch=batch):
            words = []
            for _, (at, so), _ in batch:
                v = fx.Vector(
                    bo.buffer_load(
                        r,
                        at,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                        soffset_bytes=so,
                    )
                )
                words += [v[e] for e in range(4)]
            return fx.Vector.from_elements(words, fx.Int32)

        def pending(v, nw=4 * len(batch)):
            bad = v[1] != tag
            for e in range_constexpr(3, nw, 2):
                bad = bad | (v[e] != tag)
            return bad

        first = fx.Vector.from_elements(
            [v[e] for _, _, v in batch for e in range(4)], fx.Int32
        )
        v = _spin(load_all, pending, first=first)
        out += [(lw, [v[4 * j], v[4 * j + 2]]) for j, (lw, _, _) in enumerate(batch)]
    return out


def pairs_store(got, dst, sync=True):
    """Store ``pairs_poll``'s values into LDS at ``dst`` (then a barrier, ``sync``)."""
    for lw, (w0, w1) in got:
        fx.ptr_store(fx.Vector.from_elements([w0, w1], fx.Int32), dst + lw)
    if const_expr(sync):
        gpu.barrier()


# ---- tagged rows spread flat: a span's quads over every thread (a row's may outnumber THREADS)


def pairs_flat_loads(c, base, stride, off, words, t0, n):
    """Issue the loads of tokens t0 .. t0 + n's ``words`` value words from value word ``off``
    of tagged rows ``stride`` value words apart, 16 B (two pairs) a load, the n x words / 2
    quads spread flat over the CTA: [(quad, (i32 offset, soffset bytes), vector)]. A quad past
    the row (off + words > stride) reads the row's last; a thread past them, the span's last.
    Whole rows (off 0, words = stride) are contiguous: a full round's offset is the first's
    plus a constant."""
    assert words % 2 == 0 and stride % 2 == 0, (words, stride)
    tid, qr = c["tid"], words // 2
    nq = n * qr
    whole = isinstance(off, int) and off == 0 and words == stride
    assert not is_dual(base) or not isinstance(off, int) or off % 2 == 0, off
    r = _quad_rsrc(base)
    out = []
    for i in range(-(-nq // THREADS)):
        full = (i + 1) * THREADS <= nq
        e = tid + THREADS * i if full else fx.min(tid + THREADS * i, nq - 1)
        if whole and full:
            at = (t0 * stride * 2 + tid * 4, THREADS * 16 * i)
        else:
            col = fx.min(off + 2 * (e % qr), stride - 2)
            at = ((plus(t0, e // qr) * stride + col) * 2, 0)
        at = _quad_at(base, at)
        v = bo.buffer_load(
            r,
            at[0],
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
            soffset_bytes=at[1],
        )
        out.append((e, at, fx.Vector(v)))
    return out


def pairs_poll_flat(c, spans):
    """Re-poll every span's ``pairs_flat_loads`` items ([(base, items)]) until every tag is
    current, in one spin: the tags' XOR with the launch's ORed in VGPRs and compared once
    (``pairs_poll``'s POLL_MAX batches wait in series, a round trip each) -> per span,
    [(quad, [value, value])]."""
    tag = c["mb"].tag
    flat = [(_quad_rsrc(b), it) for b, items in spans for it in items]

    def load_all():
        words = []
        for r, (_, (at, so), _) in flat:
            v = fx.Vector(
                bo.buffer_load(
                    r,
                    at,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                    soffset_bytes=so,
                )
            )
            words += [v[e] for e in range(4)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        acc = v[1] ^ tag
        for e in range_constexpr(3, 4 * len(flat), 2):
            acc = acc | (v[e] ^ tag)
        return acc != 0

    first = fx.Vector.from_elements(
        [it[2][e] for _, it in flat for e in range(4)], fx.Int32
    )
    v = _spin(load_all, pending, first=first)
    out, j = [], 0
    for _, items in spans:
        out.append(
            [
                (it[0], [v[4 * (j + k)], v[4 * (j + k) + 2]])
                for k, it in enumerate(items)
            ]
        )
        j += len(items)
    return out


def pairs_flat_store(got, dst, stride, off, words, lrow):
    """Store a span's ``pairs_poll_flat`` values into LDS rows ``lrow`` words apart, each at
    its column of the row (``pairs_flat_loads``' clamps: a clamped quad over itself)."""
    qr = words // 2
    for e, (w0, w1) in got:
        col = fx.min(off + 2 * (e % qr), stride - 2)
        fx.ptr_store(
            fx.Vector.from_elements([w0, w1], fx.Int32), dst + ((e // qr) * lrow + col)
        )
