# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors:
# atom/models/deepseek_v41/mono/kernels/sparse_mla_rowgroup.py
"""DeepSeek-V4.1 decode sparse attention unit over ATOM's MXFP8 KV planes
(head dim 512 = 448 + 64 RoPE dims, one KV head), emitted as a stage of a
persistent kernel (``mla_rowgroup_stage``): a unit a query row's group of
``GROUP_HEADS`` heads, its keys (a row's selected keys then its window's,
``UnitSource.keys``; a masked key ``KEY_DEAD``, scored -inf) streamed through
an LDS ring of 64-key tiles.

A row's keys are two fixed halves (``SPLITS``), each with its own softmax
state on the exact running max, combined in split order with the attention
sink (``combine``). A workgroup runs one half or both (``plan_parallel``); the
arithmetic is the same either way. The numerics are the original chain's
(``quantize_fp8`` q -> ``sparse_attn_v41_paged_2src`` ->
``inverse_rope_group_quant``); only the sums' order differs.

A row's output reads its own keys only and no atomic touches a value:
deterministic and batch invariant (a row's bits do not depend on the step's
width).
"""

from dataclasses import dataclass

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels.sparse_mla_rowgroup_ops import (
    NEG_INF,
    addf,
    as_f32,
    barrier,
    bits,
    cat8,
    combine,
    dma,
    exp2,
    maxf,
    mfma16s,
    pick,
    swz,
    xlane4,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.mx import (
    clamp_fp8,
    quantize_fp8_code,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.ops import (
    bf16_round,
    bf_hi,
    bf_lo,
    close_dma_group,
    div_rn,
    fp8_pack4,
    global_load,
    mfma_bf16,
    mxfp8_to_bf16x8,
    traced,
    xshfl,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.device.pointers import (
    await_pair,
    g_ptr,
    ld64i,
    ld128,
    ld_inv_i32,
    ld_pair,
    lds_ld_f32,
    lds_ld_i32,
    lds_ptr,
    lds_st_f32,
    lds_st_i32,
    raw,
    row_bcast64,
    st64,
    st128,
    sub_sat_u16x2,
    tr8,
    waitcnt_vm,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.plan.execution import BLOCKS, XCDS

GROUP_HEADS = 16  # heads a workgroup
D = 512  # head dim = a key row's E4M3 bytes
GROUPS = D // 32  # E8M0 codes a row
ROPE = 64  # trailing dims the inverse RoPE turns
BN = 64  # keys a tile
KEYS_MAX = 640  # keys a row (top-512 + window 128)
MAX_TILES = KEYS_MAX // BN
SPLITS = 2  # fixed key halves of a row, combined in split order (batch invariant)
SPLIT_KEYS = KEYS_MAX // SPLITS
SPLIT_TILES = SPLIT_KEYS // BN
PART_ML = (
    GROUP_HEADS * D * 4
)  # a half's partial: acc [16][512] f32, then m [16], l [16]
ITEM_B = PART_ML + 2 * GROUP_HEADS * 4
CM_XCD = 1  # sc0: past the CU's L1 to the XCD's L2, where a unit's two halves meet
NS = 4  # ring slots
TILE_B = BN * D  # a ring slot: a tile's rows' data (their codes: ``codes``)
# a K step's 16-byte pieces: ``swz`` permutes a row's pieces within one step's,
# and a lane's two pieces of a step (lane // 16, 4 + lane // 16) lie in it, so
# piece (step pieces) st + p ^ swz is step st's past piece p ^ swz (qk_tile)
STEP_PIECES = 128 // 16
assert all(swz(r) < STEP_PIECES for r in range(BN)), "swz past a step's pieces"
assert 4 + (64 // 16 - 1) < STEP_PIECES and D % (16 * STEP_PIECES) == 0
NQW = 4  # QK waves: key quarters of a tile
KQ = BN // NQW  # a QK wave's keys of a tile
assert NQW == 4  # a QK wave a lane group (the max exchange)
FIN = NQW + 1  # a split's final words a head: each QK wave's l, then m
NDW = 4  # DMA waves: 16 rows of every tile each
# a unit's waves (the persistent kernel's threads): every wave a PV wave, the
# first NQW also QK waves, the others DMA waves
PAIRED_WAVES = NQW + NDW
DW_ROWS = BN // NDW  # a DMA wave's rows of a tile
assert DW_ROWS == 16  # a 16-lane row's lanes (the row addresses' broadcast)
ROPE_GROUP0 = (D - ROPE) // 32  # the first group the inverse RoPE turns
DMA_ROWS = 2  # rows a 1 KB DMA instruction
DMA_DATA = DW_ROWS // DMA_ROWS  # data DMAs a DMA wave a tile
PROW = BN // 2 + 4  # P row words: a head's keys as bf16 pairs (bank spread)
DROW = BN // 2 + 4  # scale-difference row words: a group's keys as u16 pairs
P_BIAS = 2.0**127  # P is stored as bf16(p) x 2^127 (exponent field biased by 127)
# a key's word (``UnitSource.keys``): its row, of the pool's planes, the ring's
# (bit 31) or the step's own rows (bit 30: a persistent kernel's ``kvrow``)
KEY_ROW = 0x3FFFFFFF
KEY_STEP = 0x40000000
KEY_RING = -(2**31)
# a masked key's word, or a key's past the lists: ring row 0, the one plane
# every layer has (a window-only layer has no pool: its pool argument is 0)
KEY_DEAD = KEY_RING
QROW = D + 16  # q staging row bytes
LOG2E = 1.4426950408889634


def group_count(heads: int) -> int:
    """Head groups (workgroups) a row: ``heads`` / GROUP_HEADS, one below GROUP_HEADS heads (its
    heads past ``heads`` dead: computed, never written)."""
    if heads % 8 or (heads > GROUP_HEADS and heads % GROUP_HEADS):
        raise ValueError(f"heads {heads}: 8, or a multiple of {GROUP_HEADS}")
    return max(heads // GROUP_HEADS, 1)


@dataclass(frozen=True)
class Schedule:
    """A unit's waves and their roles: the first NQW score (a 16-key quarter
    of a tile each), the last NDW gather, and wave w accumulates the PV of the
    32-dim groups ``pv[w]`` = (first, count), every group by one wave, a
    wave's groups in one half of them (the key halves' meeting splits the
    groups by half)."""

    waves: int
    pv: tuple

    def __post_init__(self):
        if len(self.pv) != self.waves or NQW + NDW > self.waves:
            raise ValueError(f"schedule {self}: a (first, count) a wave")
        owned = sorted(g for g0, n in self.pv for g in range(g0, g0 + n))
        if owned != list(range(GROUPS)):
            raise ValueError(f"schedule {self}: every group by one wave")
        half = GROUPS // SPLITS
        if any(n and g0 // half != (g0 + n - 1) // half for g0, n in self.pv):
            raise ValueError(f"schedule {self}: a wave's groups in one half")

    def role(self, w: int) -> str:
        if w < NQW:
            return "qk"
        return "dma" if w >= self.waves - NDW else "pv"

    def classes(self) -> list:
        """The waves by (role, PV group count): one code path each."""
        out: dict = {}
        for w in range(self.waves):
            out.setdefault((self.role(w), self.pv[w][1]), []).append(w)
        return [(role, n, ws) for (role, n), ws in out.items()]


# every wave two groups
PAIRED = Schedule(PAIRED_WAVES, tuple((2 * w, 2) for w in range(PAIRED_WAVES)))


def lds_fields(paged=False) -> dict:
    """A unit's LDS (name -> array type, in order): a persistent kernel's
    union member."""
    keys = SPLIT_KEYS if paged else KEYS_MAX
    held = {"rope": fx.Array[fx.Uint8, HELD_TILES * HELD_B, 16]} if paged else {}
    return {
        "kv": fx.Array[fx.Uint8, NS * TILE_B, 16],
        # every key's E8M0 codes
        "codes": fx.Array[fx.Uint8, keys * GROUPS, 16],
        "p": fx.Array[fx.Int32, 2 * GROUP_HEADS * PROW, 16],
        "dif": fx.Array[fx.Int32, 2 * GROUPS * DROW, 16],
        # each key's data row address
        "rowa": fx.Array[fx.Int64, keys],
        # a tile's live keys, 16 bits a DMA wave
        "mask": fx.Array[fx.Int64, MAX_TILES],
        "alpha": fx.Array[fx.Float32, 2 * GROUP_HEADS],
        "xch": fx.Array[fx.Int64, NQW * GROUP_HEADS],
        # [split]: l (kg 0 ..), m
        "fin": fx.Array[fx.Float32, SPLITS * FIN * GROUP_HEADS],
    } | held


@dataclass(frozen=True)
class UnitSource:
    """A unit's inputs and outputs (``unit_emitter``'s ``src``): IR values,
    and the objects that emit its key, q and output accesses and its halves'
    meeting."""

    rows: object  # the step's rows (i32)
    items_x: object  # items an XCD (i32)
    par: object  # a workgroup a key half (i1)
    cs_stride: object  # cos / sin row stride (elements, i32)
    keys: object  # ``row(rowc)``: a row's keys (``mla_rowgroup_stage.StepKeys``)
    # (pool, ring, step) data planes then the same scale planes: addresses
    # (``KEY_RING`` / ``KEY_STEP`` pick a key's)
    planes: tuple
    q: object  # ``words(row, head, dim0)`` (``PlainQ``)
    sink: object  # [heads] f32
    pos: object  # [T] positions
    pos_bytes: object  # a position's bytes (i32)
    cos: object
    sin: object
    out: object  # ``word`` / ``code`` (``PlainOut``)
    scale: object  # softmax scale x log2(e) (f32)
    part: object  # the halves' partials, ``ITEM_B`` an item
    # ``meet(item, other)``: the halves' meeting (``mla_rowgroup_stage.MailboxPair``)
    pair: object
    # ``(item, live, tx)`` after the unit's outputs (a persistent kernel's
    # hand-off), else nothing
    on_done: object = None
    # SGLang's records: a key's word is its (data, scales) addresses
    paged: bool = False
    # ... and they are fetched before the step's own rows are written
    early: bool = False
    # ``AttnPostBuild.sq``
    sq: int = 0

    def done(self, item, live, tx):
        if self.on_done is not None:
            self.on_done(item, live, tx)


@dataclass(frozen=True)
class PlainQ:
    """q [rows, heads, 512] bf16 (rotated) in a buffer: past it reads zeros.
    Its loads go out first (``late`` False: a source whose q is awaited
    stages the keys first)."""

    q: object
    rows: object
    heads: int
    late = False

    def words(self, row, head, dim0):
        """Head ``head`` of row ``row``, dims dim0 .. dim0 + 15: two 4-word
        vectors of bf16 pairs."""
        qr = buffer_ops.create_buffer_resource_from_addr(
            self.q, num_records_bytes=fx.Int64(self.rows) * (self.heads * D * 2)
        )
        at = ((row * self.heads + head) * D + dim0) // 2
        return [
            Vec(buffer_ops.buffer_load(qr, at + 4 * j, vec_width=4, dtype=fx.Int32))
            for j in range_constexpr(2)
        ]


@dataclass(frozen=True)
class PlainOut:
    """The outputs in buffers: E4M3 [rows, heads x 512] and E8M0 [rows, heads x
    16]; ``cm`` the stores' cache policy (0, or past the XCD's L2 for a reader
    in the same launch)."""

    out: object
    osc: object
    rows: object
    heads: int
    cm: int = 0

    def word(self, w, at):
        """Output word ``at`` (4 E4M3)."""
        r = buffer_ops.create_buffer_resource_from_addr(
            self.out, num_records_bytes=fx.Int64(self.rows) * (self.heads * D)
        )
        if const_expr(self.cm):
            buffer_ops.buffer_store(w, r, at, cache_modifier=self.cm)
        else:
            buffer_ops.buffer_store(w, r, at)

    def code(self, code, at):
        """Output code ``at`` (an E8M0 byte)."""
        r = buffer_ops.create_buffer_resource_from_addr(
            self.osc, num_records_bytes=fx.Int64(self.rows) * (self.heads * GROUPS)
        )
        if const_expr(self.cm):
            buffer_ops.buffer_store(code.to(fx.Int8), r, at, cache_modifier=self.cm)
        else:
            buffer_ops.buffer_store(code.to(fx.Int8), r, at)


# ---- SGLang's paged records (``UnitSource.paged``) ----
# a record: 448 E4M3, then 64 bf16 RoPE columns; 7 E8M0 codes of 64 columns
# each at an address of their own. A workgroup runs one key half (SPLIT_TILES
# tiles), so the codes and row addresses take half of ATOM's LDS; the RoPE
# pieces of the tiles whose ring slot is still in use wait in ``rope``.
ROPE_PIECES = ROPE // 16  # a row's 16-byte pieces the DMA leaves out: its last
ROPE_PIECE0 = (D - ROPE) // 16
HELD_TILES = SPLIT_TILES - (NS - 1)  # tiles past the ones staged at the start
HELD_B = BN * ROPE
TABLE_KEYS = KEYS_MAX  # a row's entries of the address table


def rope_at(row, p):
    """Tile row ``row``'s RoPE piece ``p``: its byte in the tile's ring slot."""
    return row * D + ((p + ROPE_PIECE0) ^ swz(row)) * 16


def held_at(row, p):
    """The same piece's byte in a held tile's part of ``rope``."""
    return (p * BN + row) * 16


def paged_load(data, scales):
    """A key's codes (2 words) and RoPE columns (8 x 4 words): in flight."""
    return [Vec(global_load(scales, 2))] + [
        Vec(global_load(data + fx.Int64(D - ROPE + 16 * i), 4)) for i in range(8)
    ]


def paged_quant(loaded):
    """``paged_load``'s words -> the RoPE columns' four E4M3 pieces and the
    key's 16 codes as 4 words (ATOM's stored form: ``_ring_row_fp8``)."""
    kept, quads = loaded[0], loaded[1:]
    pieces, last = [], []
    for gd in range(ROPE // 32):
        vals = []
        for q in quads[4 * gd : 4 * gd + 4]:
            for e in range(4):
                w = fx.Int32(q[e])
                vals += [bf_lo(w), bf_hi(w)]
        amax = fx.Float32(0.0)
        for v in vals:
            amax = maxf(amax, abs(v))
        code, inv = quantize_fp8_code(amax)
        words = [
            fp8_pack4(*[clamp_fp8(vals[4 * k + i] * inv) for i in range(4)])
            for k in range(8)
        ]
        pieces += [
            Vec.from_elements(words[4 * h : 4 * h + 4], fx.Int32) for h in (0, 1)
        ]
        last.append(fx.Int32(code))
    # stored code i is groups 2 i and 2 i + 1 (columns 64 i ..)
    code_of = [(fx.Int32(kept[i // 4]) >> (8 * (i % 4))) & 0xFF for i in range(7)]
    groups = [code_of[g // 2] for g in range(ROPE_GROUP0)] + last
    codes = [
        groups[4 * st]
        | (groups[4 * st + 1] << 8)
        | (groups[4 * st + 2] << 16)
        | (groups[4 * st + 3] << 24)
        for st in range(GROUPS // 4)
    ]
    return pieces, Vec.from_elements(codes, fx.Int32)


def paged_store(lds_kv, lds_codes, lds_rope, tile_, row, loaded):
    """Key ``row`` of tile ``tile_``: its codes, and its RoPE pieces into the
    tile's ring slot (tiles 0 .. NS - 2) or, for a later tile, into ``rope``."""
    pieces, codes = paged_quant(loaded)
    st128(lds_codes + (tile_ * BN + row) * GROUPS, codes)
    ring = tile_ < NS - 1
    for p in range(ROPE_PIECES):
        slot = lds_kv + tile_ * TILE_B + rope_at(row, p)
        held = lds_rope + (tile_ - (NS - 1)) * HELD_B + held_at(row, p)
        st128(ring.select(slot, held), pieces[p])


def paged_held(lds_kv, lds_rope, c, slot, row, p):
    """Held tile c's RoPE piece ``p`` of row ``row`` into its ring slot."""
    v = ld128(lds_rope + (c - (NS - 1)) * HELD_B + held_at(row, p))
    st128(lds_kv + slot * TILE_B + rope_at(row, p), v)


def line_key(j, w, lane):
    """load ``j`` of scoring wave ``w``: (tile, row in it) of the key
    whose RoPE columns 8 p .. 8 p + 7 lane ``lane`` (p = lane % 8) reads. The four
    waves' ten loads are the half's 320 keys, each once."""
    return j // 2, 32 * (j % 2) + 8 * w + lane // 8


def line_at(tile_, row, p, ring, rope):
    """The LDS byte of those 8 columns' E4M3, where ``paged_store`` puts them."""
    piece = p // 2
    if tile_ < NS - 1:
        at = ring + tile_ * TILE_B + rope_at(row, piece)
    else:
        at = rope + (tile_ - (NS - 1)) * HELD_B + held_at(row, piece)
    return at + 8 * (p % 2)


def twice(a, b):
    """Codes a, a, b, b as a word: a stored code is two groups' (``paged_quant``)."""
    return a * 0x0101 | b * 0x01010000


@traced
def rope_lines(lds_kv, lds_codes, lds_rope, lds_rowa, lds_late, w, lane, nt, kept):
    """``paged_quant`` and ``paged_store`` of a key half, by scoring wave ``w`` < 4,
    past the barrier behind the row addresses. ``kept``: the 7 stored codes of tile
    ``w``'s keys, a lane a key; the last tile's are read here, 16 keys a wave, from
    the addresses in ``lds_late``. An absent tile's places take tile 0's columns:
    nobody reads them."""
    p = lane % 8
    late_row = 16 * w + lane // 4
    late_at = ld64i(lds_late + late_row * 8)
    spots, addrs = [], []
    for j in range_constexpr(2 * SPLIT_TILES):
        tile_, row = line_key(j, w, lane)
        spots.append((tile_, row))
        there = (nt > tile_).select(fx.Int32(tile_ * BN), fx.Int32(0)) + row
        addrs.append(
            ld64i(lds_rowa + there * 8) + fx.Int64(D - ROPE) + fx.Int64(16 * p)
        )
    late = [Vec.from_elements([fx.Int32(0)] * 2, fx.Int32)]
    if nt > SPLIT_TILES - 1:
        late = [Vec(global_load(late_at, 2))]
    quads = [Vec(global_load(a, 4)) for a in addrs]
    # every read asked for before the first is used
    close_dma_group()
    last = []
    for k in range_constexpr(2 * SPLIT_TILES):
        vals = []
        for e in range_constexpr(4):
            word = fx.Int32(quads[k][e])
            vals += [bf_lo(word), bf_hi(word)]
        amax = fx.Float32(0.0)
        for v in range_constexpr(8):
            amax = maxf(amax, abs(vals[v]))
        # a group of 32 columns is four lanes' in a row
        amax = maxf(amax, xshfl(amax, 1))
        amax = maxf(amax, xshfl(amax, 2))
        code, inv = quantize_fp8_code(amax)
        words = [
            fp8_pack4(*[clamp_fp8(vals[4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        spot = spots[k]
        st64(
            line_at(spot[0], spot[1], p, lds_kv, lds_rope),
            Vec.from_elements(words, fx.Int32),
        )
        last.append(fx.Int32(code))
    # a key's 16 codes: groups 0 .. 13 from the 7 stored ones, 14 and 15 from here
    if lane % 4 == 0:
        for g in range_constexpr(2 * SPLIT_TILES):
            entry = lds_codes + (spots[g][0] * BN + spots[g][1]) * GROUPS
            _llvm.store(
                raw(last[g].to(fx.Int8)), lds_ptr(entry + ROPE_GROUP0 + p // 4),
                alignment=1,
            )  # fmt: skip
    code_of = [(fx.Int32(kept[i // 4]) >> (8 * (i % 4))) & 0xFF for i in range(7)]
    own = lds_codes + (w * BN + lane) * GROUPS
    st64(
        own,
        Vec.from_elements(
            [twice(code_of[0], code_of[1]), twice(code_of[2], code_of[3])], fx.Int32
        ),
    )
    lds_st_i32(own + 8, twice(code_of[4], code_of[5]))
    _llvm.store(raw((code_of[6] * 0x0101).to(fx.Int16)), lds_ptr(own + 12), alignment=2)
    # the last tile: a lane a word of the key's four
    q = lane % 4
    both = (q < 2).select(fx.Int32(late[0][0]), fx.Int32(late[0][1]))
    both = (both >> (16 * (q % 2))) & 0xFFFF
    entry_w = lds_codes + ((SPLIT_TILES - 1) * BN + late_row) * GROUPS + 4 * q
    if q < 3:
        lds_st_i32(entry_w, twice(both & 0xFF, both >> 8))
    else:
        _llvm.store(
            raw(((both & 0xFF) * 0x0101).to(fx.Int16)), lds_ptr(entry_w), alignment=2
        )


@traced
def paged_dma(rows, dsts, row0, lane):
    """``dma_tile``'s copies (``rows``: each instruction's row address of this
    lane, ``dsts`` its LDS base) without the RoPE pieces, whose lanes sit out:
    LDS takes a lane's bytes at its lane id's place whatever lanes are active.
    A row's bit 2 decides which lanes those are, so each half of the
    instructions shares a mask; every instruction issues (56 lanes active)."""
    for bit in range_constexpr(2):
        mine = [jj for jj in range(DMA_DATA) if (DMA_ROWS * jj >> 2) & 1 == bit]
        piece = [(lane % 32) ^ swz(row0 + DMA_ROWS * jj + lane // 32) for jj in mine]
        srcs = [rows[jj] + fx.Int64(q * 16) for jj, q in zip(mine, piece)]
        if piece[0] < ROPE_PIECE0:
            for i in range_constexpr(len(mine)):
                dma(g_ptr(srcs[i]), lds_ptr(dsts[mine[i]]), 16)


def f32_tables(cos, sin, pos, stride, g4):
    """``load_rope`` on f32 tables: [cos, sin][gd = 2 group + db][pair]."""
    words = []
    for tab in (cos, sin):
        a = tab + (fx.Int64(pos) * fx.Int64(stride) + fx.Int64(2 * g4)) * 4
        for gd in range(4):
            v = Vec(global_load(a + fx.Int64(32 * gd), 2))
            words += [fx.Int32(v[0]), fx.Int32(v[1])]
    return words


def keep_half(at_half, acc, kept):
    """The first half's accumulators, taken at the tile that starts the second."""
    return pick(at_half, acc, kept)


def unit_emitter(heads: int):
    """``unit(smem, bx, tx, src)``: the IR of item ``bx``'s unit (a row's head
    group, or one key half of it), threads ``tx`` of ``PAIRED_WAVES`` waves
    (``PAIRED`` their roles), its LDS ``smem`` (``lds_fields``), its inputs and
    outputs ``src`` (``UnitSource``): a stage of a persistent kernel."""
    sched, waves = PAIRED, PAIRED_WAVES
    CS_WORDS = 8  # a lane's cos and sin words
    NH, NGROUPS, LIVE = heads, group_count(heads), min(heads, GROUP_HEADS)

    @traced
    def emit_unit(smem, bx, tx, src):
        i32_T, i32_items_x, i32_cs_st = src.rows, src.items_x, src.cs_stride
        # (pool, ring, step) planes of the keys' E4M3 rows and of their codes
        data_planes, scale_planes = src.planes[:3], src.planes[3:]
        arg_sink, arg_pos, i32_pos_b = src.sink, src.pos, src.pos_bytes
        arg_cos, arg_sin, f32_sm = src.cos, src.sin, src.scale
        arg_part = src.part
        # plain names: a method call on ``src`` inside a traced branch would
        # make the rewriter carry ``src`` through it
        out_word, out_code, meet = src.out.word, src.out.code, src.pair.meet
        q_words, q_late = src.q.words, src.q.late
        paged, early = src.paged, src.early
        lines, tables_first = bool(src.sq & 1), bool(src.sq & 2)
        fetched_once = bool(src.sq & 4)
        # what the epilogue reads, where it was read before the selection
        early_tab = {}
        lane = tx % 64
        w8 = fx.Int32(_rocdl.readfirstlane(T.i32, tx // 64))
        isq = w8 < NQW
        i16, g4 = lane % 16, lane // 16
        neg_inf = fx.Float32(NEG_INF)
        zero4 = Vec.filled(4, 0.0, fx.Float32)

        lds_kv = fx.Int32(fx.ptrtoint(smem.kv.ptr))
        lds_p = fx.Int32(fx.ptrtoint(smem.p.ptr))
        lds_dif = fx.Int32(fx.ptrtoint(smem.dif.ptr))
        lds_codes = fx.Int32(fx.ptrtoint(smem.codes.ptr))
        lds_rowa = fx.Int32(fx.ptrtoint(smem.rowa.ptr))
        lds_mask = fx.Int32(fx.ptrtoint(smem.mask.ptr))
        lds_alpha = fx.Int32(fx.ptrtoint(smem.alpha.ptr))
        lds_xch = fx.Int32(fx.ptrtoint(smem.xch.ptr))
        lds_fin = fx.Int32(fx.ptrtoint(smem.fin.ptr))
        lds_q = (
            lds_kv + (NS - 1) * TILE_B
        )  # q staging: slot 3, first DMA'd after tile 0
        lds_qc = lds_q + GROUP_HEADS * QROW
        lds_rope = fx.Int32(fx.ptrtoint(smem.rope.ptr)) if paged else None

        def uni(v):
            return fx.Int32(_rocdl.readfirstlane(T.i32, v))

        # ---- the item: a row's head group (unit), with i32_par one of its key
        # halves; a row's items on one XCD ----
        xcd = bx % XCDS
        jx = bx // XCDS
        item = xcd * i32_items_x + jx
        par = src.par
        unit = par.select(item // SPLITS, item)
        split = par.select(item % SPLITS, fx.Int32(0))
        row = unit // NGROUPS
        head_base = (unit % NGROUPS) * GROUP_HEADS
        live = (jx < i32_items_x) & (row < i32_T)
        rowc = live.select(row, fx.Int32(0))

        row_keys = src.keys.row(rowc)
        # plain names, as above
        new_row = row_keys.new_row if early else None
        await_rows = row_keys.await_rows if early else None
        n_pre, n_ext = row_keys.n_pre, row_keys.n_ext
        n_pre = (n_pre > 0).select(n_pre, fx.Int32(0))
        n_ext = (n_ext > 0).select(n_ext, fx.Int32(0))
        n_all = n_pre + n_ext
        n_all = (n_all > KEYS_MAX).select(fx.Int32(KEYS_MAX), n_all)
        n_all = live.select(n_all, fx.Int32(0))
        # this workgroup's keys: k0 .. k0 + n_win of the row's
        k0 = split * SPLIT_KEYS
        n_win = par.select(n_all - k0, n_all)
        n_win = (n_win > 0).select(n_win, fx.Int32(0))
        n_win = (par & (n_win > SPLIT_KEYS)).select(fx.Int32(SPLIT_KEYS), n_win)
        nt = (n_win + (BN - 1)) // BN

        # ---- the key words: row | bit 31 for the ring; a key past the lists
        # or masked (< 0) reads ring row 0 (``KEY_DEAD``) and is not live ----
        def key_word(kp):
            """Window key kp's word and liveness (the row's key k0 + kp:
            ``row_keys.word``; a key past its lists is not live)."""
            ka = k0 + kp
            return row_keys.word(ka, ka < n_pre, kp < n_win, n_pre)

        # ---- DMA waves: wave dw gathers rows DW_ROWS dw .. of every tile ----
        dw = w8 - (waves - NDW)
        hh = lane // 32
        row0 = DW_ROWS * dw

        def row_addr(wd, planes, nbytes):
            """Key word ``wd``'s row (``KEY_ROW`` bits) in its plane of
            ``planes`` (pool, ring, step: ``KEY_RING`` / ``KEY_STEP``)."""
            base = ((wd & KEY_STEP) != 0).select(
                fx.Int64(planes[2]),
                ((wd >> 31) != 0).select(fx.Int64(planes[1]), fx.Int64(planes[0])),
            )
            return base + fx.Int64(wd & KEY_ROW) * nbytes

        # this lane's 16-byte piece of each of its data rows (by the row in the tile)
        row_piece = [
            fx.Int64(((lane % 32) ^ swz(row0 + DMA_ROWS * jj + hh)) * 16)
            for jj in range_constexpr(DMA_DATA)
        ]

        # the lane's ``rowa`` row of a tile: lane i of a 16-lane row the wave's
        # row i, one further on in the second half (so lane 2 jj of a row
        # holds the half's row 2 jj + hh)
        rowa_lane = row0 + (lane % 16 + hh) % DW_ROWS

        def dma_tile(c, slot):
            """Tile c's data into ``slot``: this wave's rows, their addresses
            from ``rowa``, one read a tile then a row broadcast each (every
            LDS read before any DMA: a DMA writes LDS, so a later read would
            wait behind it)."""
            mine = ld_pair(lds_rowa + (c * BN + rowa_lane) * 8)
            rows = [
                row_bcast64(mine, DMA_ROWS * jj) for jj in range_constexpr(DMA_DATA)
            ]
            sb = lds_kv + slot * TILE_B
            if const_expr(paged):
                dsts = [
                    uni(sb + (row0 + DMA_ROWS * jj) * D)
                    for jj in range_constexpr(DMA_DATA)
                ]
                paged_dma(rows, dsts, row0, lane)
            else:
                for jj in range_constexpr(DMA_DATA):
                    a = rows[jj] + row_piece[jj]
                    dma(g_ptr(a), lds_ptr(uni(sb + (row0 + DMA_ROWS * jj) * D)), 16)

        def first_tiles():
            """Tiles 0 .. NS - 2 into their slots, a DMA group each (slot NS -
            1 is free for q's staging)."""
            for c0 in range_constexpr(NS - 1):
                dma_tile(fx.Int32(c0), fx.Int32(c0))
                close_dma_group()

        def wait_dma(later):
            """Until at most ``later`` tiles of this wave's DMAs are in flight."""
            waitcnt_vm(DMA_DATA * later)

        def load_rope():
            """cos / sin of this lane's dim pairs of groups 14, 15 (the last PV
            wave), pairs 16 gi' + 8 db + 2 g .. + 1: bf16 pairs as word
            2 gi' + db of each table."""
            if const_expr("rope" in early_tab):
                return early_tab["rope"]
            pos = uni(ld_inv_i32(arg_pos + fx.Int64(rowc) * fx.Int64(i32_pos_b)))
            if const_expr(paged):
                return f32_tables(arg_cos, arg_sin, pos, i32_cs_st, g4)
            el = 2
            words = []
            for tab_ in (arg_cos, arg_sin):
                a = tab_ + (fx.Int64(pos) * fx.Int64(i32_cs_st) + fx.Int64(2 * g4)) * el
                for gd in range_constexpr(4):
                    at = g_ptr(a + 8 * el * gd)
                    words.append(fx.Int32(_llvm.load(T.i32, at, alignment=4)))
            return words

        def cos_sin(rope_cs, second, db, rp):
            """(cos, sin) of pair rp of (rope group 0 / 1 by ``second``, db) as
            f32 from ``load_rope``'s words: bf16 pairs word 2 gr + db."""
            if const_expr(paged):
                at = 2 * db + rp
                return tuple(
                    as_f32(second.select(rope_cs[t + 4 + at], rope_cs[t + at]))
                    for t in (0, 8)
                )
            per_group = 2  # a group's words of a table

            def word(k):
                return second.select(rope_cs[k + per_group], rope_cs[k])

            cw, sw_ = word(db), word(4 + db)
            if const_expr(rp == 0):
                return bf_lo(cw), bf_lo(sw_)
            return bf_hi(cw), bf_hi(sw_)

        # ---------------- prologue ----------------
        # q of the 16 heads (threads below GROUP_HEADS D / 16; the others read past q:
        # zeros, unused) first, the key words second: neither waits for the
        # other. Wave w8 < MAX_TILES stages tile w8: key w8 BN + lane's word
        # (one load a lane), its row address (every tile's: tiles 0 .. NS - 2
        # are gathered whatever the keys; a key past the lists reads ring row
        # 0) and the tile's live mask; below nt then (past the q staging: the
        # compiler does not count the async LDS copies, so a later wait for a
        # load would wait for it too) the tile's codes.
        qh, hd = tx // (D // 16), tx % (D // 16)
        # tiles w8, w8 + waves, .. of a wave
        staged = [w8 + waves * j for j in range_constexpr(-(-MAX_TILES // waves))]

        def stage_q(raw_q):
            """The QK waves' max exchange zeroed; q of the 16 heads (``raw_q``)
            to MXFP8 (quantize_fp8) into LDS."""
            if isq & (tx < NQW * GROUP_HEADS):
                st64(
                    lds_xch + tx * 8,
                    Vec.from_elements([fx.Int32(0), fx.Int32(0)], fx.Int32),
                )
            if tx < GROUP_HEADS * D // 16:
                vals = []
                for j in range_constexpr(8):
                    w_ = fx.Int32(raw_q[j // 4][j % 4])
                    vals += [bf_lo(w_), bf_hi(w_)]
                amax = fx.Float32(0.0)
                for j in range_constexpr(16):
                    amax = maxf(amax, abs(vals[j]))
                code, inv = quantize_fp8_code(maxf(amax, xshfl(amax, 1)))
                dws = [
                    # no clamp: x / scale <= 448 for the group's own ceil scale
                    fp8_pack4(*[vals[4 * j + i] * inv for i in range(4)])
                    for j in range_constexpr(4)
                ]
                st128(lds_q + qh * QROW + 16 * hd, Vec.from_elements(dws, fx.Int32))
                if hd % 2 == 0:
                    lds_st_i32(lds_qc + (qh * GROUPS + hd // 2) * 4, code)

        def stage_keys(keys):
            """The staged tiles' row addresses and live masks, then their
            codes' DMA."""
            for tile_, (kw, kok) in zip(staged, keys):
                if tile_ < MAX_TILES:
                    _llvm.store(
                        raw(row_addr(kw, data_planes, D)),
                        lds_ptr(lds_rowa + (tile_ * BN + lane) * 8),
                        alignment=8,
                    )
                    bal = fx.Int64(_rocdl.ballot(T.i64, kok))
                    if lane == 0:
                        _llvm.store(
                            raw(bal), lds_ptr(lds_mask + tile_ * 8), alignment=8
                        )
            for tile_, (kw, _) in zip(staged, keys):
                if tile_ < nt:
                    ac = row_addr(kw, scale_planes, GROUPS)
                    dma(g_ptr(ac), lds_ptr(uni(lds_codes + tile_ * (BN * GROUPS))), 16)

        # head head_base + qh's dims 16 hd .. as two 4-word vectors of bf16
        # pairs; a dead head (a row below GROUP_HEADS heads) reads a live head's: the
        # row's own words, every one written (a tagged q past the row's heads
        # is never written, its poll would not return)
        q_head = head_base + qh % LIVE
        if const_expr(paged):
            # one key half's tiles, a staging wave each. Their codes and RoPE
            # columns are asked for before this wave's own DMAs, turned into
            # LDS before the wait for q
            if const_expr(row_keys.selects):
                if const_expr(tables_first):
                    # (as ``load_sink``, which is defined further down)
                    sink_at = g_ptr(arg_sink + fx.Int64(head_base + i16 % LIVE) * 4)
                    sink_word = fx.Float32(_llvm.load(T.f32, sink_at, alignment=4))
                    early_rope = load_rope()
                    early_tab["sink"] = sink_word * fx.Float32(LOG2E)
                    early_tab["rope"] = early_rope
                # q was written long before the selection: into its slot, which no
                # tile takes before tile 0 is scored, ahead of the wait
                stage_q(q_words(rowc, q_head, 16 * hd))
                row_keys.await_selected()
            (data, scales), kok = key_word(w8 * BN + lane)
            # (every wave's table read done here: left in flight, its registers
            # made the DMA waves wait for their RoPE loads before the DMAs)
            _rocdl.s_waitcnt(vmcnt=0)
            loaded = [Vec.from_elements([fx.Int32(0)] * 2, fx.Int32)] + [
                Vec.from_elements([fx.Int32(0)] * 4, fx.Int32) for _ in range(8)
            ]
            if w8 < SPLIT_TILES:
                _llvm.store(
                    raw(data), lds_ptr(lds_rowa + (w8 * BN + lane) * 8), alignment=8
                )
                bal = fx.Int64(_rocdl.ballot(T.i64, kok))
                if lane == 0:
                    _llvm.store(raw(bal), lds_ptr(lds_mask + w8 * 8), alignment=8)
            if const_expr(early):
                # A tile with a row this launch writes waits for the step's rows,
                # the others are fetched at once. Tiles 0 .. NS - 2 go out right
                # after barrier 0, so their wait is before it; a later tile's
                # DMA is past barrier 1, which its staging wave reaches only
                # after this wait
                held = fx.Int64(_rocdl.ballot(T.i64, kok & new_row(data))) != fx.Int64(
                    0
                )
                soon = w8 < NS - 1
                if held & soon:
                    await_rows()
                if (w8 < nt) & (soon | ~held):
                    loaded = paged_load(data, scales)
                barrier()  # 0: the staged tiles' row addresses
                if (dw >= 0) & (nt > 0):
                    first_tiles()
                if held & ~soon:
                    await_rows()
                    loaded = paged_load(data, scales)
            elif const_expr(lines):
                # the codes a lane a key, the last tile's by its addresses (P's
                # place: nothing is scored yet); the RoPE columns past barrier 0
                kept = [Vec.from_elements([fx.Int32(0)] * 2, fx.Int32)]
                if isq & (w8 < nt):
                    kept = [Vec(global_load(scales, 2))]
                if w8 == SPLIT_TILES - 1:
                    _llvm.store(raw(scales), lds_ptr(lds_p + lane * 8), alignment=8)
                barrier()  # 0: the staged tiles' row addresses
                if (dw >= 0) & (nt > 0):
                    first_tiles()
                if isq & (nt > 0):
                    rope_lines(
                        lds_kv, lds_codes, lds_rope, lds_rowa, lds_p, w8, lane, nt,
                        kept[0],
                    )  # fmt: skip
            else:
                if w8 < nt:
                    loaded = paged_load(data, scales)
                barrier()  # 0: the staged tiles' row addresses
                if (dw >= 0) & (nt > 0):
                    first_tiles()
            if const_expr(not lines):
                if w8 < nt:
                    paged_store(lds_kv, lds_codes, lds_rope, w8, lane, loaded)
            if const_expr(not row_keys.selects):
                stage_q(q_words(rowc, q_head, 16 * hd))
        elif const_expr(q_late):
            # q awaited (another stage of the launch writes it): the keys'
            # chain first, off its wait, then (their row addresses in LDS) the
            # DMA waves' first tiles into slots 0 .. NS - 2 -- q's staging is
            # slot NS - 1 -- in flight through q's wait
            stage_keys([key_word(tile_ * BN + lane) for tile_ in staged])
            barrier()  # 0: the staged tiles' row addresses
            if (dw >= 0) & (nt > 0):
                first_tiles()
            stage_q(q_words(rowc, q_head, 16 * hd))
        else:
            raw_q = q_words(rowc, q_head, 16 * hd)
            keys = [key_word(tile_ * BN + lane) for tile_ in staged]
            stage_q(raw_q)
            stage_keys(keys)
        barrier()  # 1: row addresses, masks, q staged

        # ---------------- QK waves ----------------
        kg = w8 % NQW
        c_sc = f32_sm

        def qk_frags():
            frags, codes = [], []
            for st in range_constexpr(D // 128):
                lo = ld128(lds_q + i16 * QROW + 128 * st + 16 * g4)
                hi = ld128(lds_q + i16 * QROW + 128 * st + 64 + 16 * g4)
                frags.append(cat8(lo, hi))
                codes.append(lds_ld_i32(lds_qc + (i16 * GROUPS + 4 * st + g4) * 4))
            return frags, codes

        def qk_tile(c, qf, qc, m_old, l_old):
            """Tile c's scores of the wave's 16 keys (a quarter of the tile),
            the exact running max (the other quarters' through LDS: a max,
            exact in any order, so p is the same whatever the split), bf16 p
            into P and the rescale. Returns the new (max, this lane's
            denominator part)."""
            buf = c % 2
            base = lds_kv + (c % NS) * TILE_B
            row = KQ * kg + i16
            kcodes = ld128(lds_codes + (c * BN + row) * GROUPS)
            m64 = ld64i(lds_mask + c * 8)
            # every step's K operand read before the MFMAs (each its own wait
            # under the CU's LDS traffic otherwise). A step is a constant past
            # the row's two swizzled pieces (``STEP_PIECES``): the read's
            # immediate, whatever the tile buffer's alignment
            steps = D // (16 * STEP_PIECES)
            lo = base + row * D + (g4 ^ swz(row)) * 16
            hi = base + row * D + ((4 + g4) ^ swz(row)) * 16
            kas = [
                cat8(
                    ld128(lo + 16 * STEP_PIECES * st), ld128(hi + 16 * STEP_PIECES * st)
                )
                for st in range_constexpr(steps)
            ]
            # the key's codes of groups 4 st + g4: the MFMA's K scales, and as
            # the u16 exponent differences (254 - code) << 7 [group][key] for
            # the PV waves (biased bf16 P minus it, saturated: bf16(p) x
            # 2^(code - 127))
            kscs = [
                (fx.Int32(kcodes[st]) >> (8 * g4)) & 0xFF
                for st in range_constexpr(steps)
            ]
            S = zero4
            for st in range_constexpr(steps):
                S = mfma16s(kas[st], qf[st], S, kscs[st], qc[st])
            dif_at = lds_dif + (buf * GROUPS + g4) * DROW * 4 + row * 2
            for st in range_constexpr(steps):
                d = ((fx.Int32(254) - kscs[st]) << 7).to(fx.Int16)
                _llvm.store(raw(d), lds_ptr(dif_at + 4 * st * DROW * 4), alignment=2)
            sv = []
            for r in range_constexpr(4):
                kidx = fx.Int64(KQ * kg + 4 * g4 + r)
                ok = ((m64 >> kidx) & fx.Int64(1)) != fx.Int64(0)
                sv.append(ok.select(fx.Float32(S[r]), neg_inf))
            lm = maxf(maxf(sv[0], sv[1]), maxf(sv[2], sv[3]))
            lm = xlane4(lm, maxf)
            # (tile tag, max) to the other QK waves, one 8-byte word a head
            if g4 == 0:
                st64(
                    lds_xch + (kg * GROUP_HEADS + i16) * 8,
                    Vec.from_elements([c + 1, bits(lm)], fx.Int32),
                )
            # lane group g4 reads QK wave g4's word (its own included: a max of
            # the same four values), one poll for every wave
            pw = await_pair(lds_xch + (g4 * GROUP_HEADS + i16) * 8, c + 1)
            mx = xlane4(as_f32(fx.Int32(pw[1])), maxf)
            m_new = maxf(m_old, mx * c_sc)
            m_use = (m_new > neg_inf).select(m_new, fx.Float32(0.0))
            alpha = (m_old > neg_inf).select(exp2(m_old - m_new), fx.Float32(0.0))
            ps_ = [exp2(fx.math.fma(x, c_sc, -m_use)) for x in sv]
            lsum = ps_[0]
            for i in range_constexpr(1, 4):
                lsum = lsum + ps_[i]
            l_new = fx.math.fma(l_old, alpha, lsum)
            # bf16(p) x 2^127, exact (a power of two on a bf16 value <= 1)
            st64(
                lds_p
                + ((buf * GROUP_HEADS + i16) * PROW + (KQ * kg + 4 * g4) // 2) * 4,
                Vec.from_elements(
                    [
                        bf16_round(ps_[r]) * fx.Float32(P_BIAS)
                        for r in range_constexpr(4)
                    ],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .bitcast(fx.Int32),
            )
            if (kg == 0) & (g4 == 0):
                lds_st_f32(lds_alpha + (buf * GROUP_HEADS + i16) * 4, alpha)
            return m_new, l_new

        # ---------------- PV: a wave's groups g0 .. g0 + n ----------------

        def pv_vt(c, g0, n):
            """The lane's V^T of tile c's groups g0 .. g0 + n (transposing
            reads, [kb][gi][db]): read a loop iteration ahead of its PV (the
            tile is in from the iteration that scores it until the one after
            its PV), off the LDS traffic past the barrier."""
            base = lds_kv + (c % NS) * TILE_B
            # the lane's V^T row of key block 0; block kb's is 32 kb past it,
            # with the same swizzle (swz reads row bits 0-2 and 4: 32 kb
            # changes neither), so a block's reads are block 0's + an offset
            vrow0 = 8 * g4 + i16 // 2
            return [
                tr8(
                    base
                    + vrow0 * D
                    + (((2 * (g0 + gi) + db) ^ swz(vrow0)) * 16)
                    + 8 * (lane % 2)
                    + 32 * kb * D
                )
                for kb in range_constexpr(2)
                for gi in range_constexpr(n)
                for db in range_constexpr(2)
            ]

        def pv_tile(c, acc, g0, n, vt):
            """acc x the tile's rescale + V^T P'^T of tile c's 64 keys (its
            V^T ``vt``: ``pv_vt``)."""
            buf = c % 2
            alpha = lds_ld_f32(lds_alpha + (buf * GROUP_HEADS + i16) * 4)
            out = [
                Vec.from_elements(
                    [acc[j][e] * alpha for e in range_constexpr(4)], fx.Float32
                )
                for j in range_constexpr(2 * n)
            ]
            one = fx.Float32(1.0)
            for kb in range_constexpr(2):
                # the key block's LDS reads issued together ahead of its math:
                # the lane's 8 keys' biased bf16 p, their exponent differences
                # of each group
                pw = ld128(
                    lds_p + ((buf * GROUP_HEADS + i16) * PROW + 16 * kb + 4 * g4) * 4
                )
                drow = lds_dif + ((buf * GROUPS + g0) * DROW + 16 * kb + 4 * g4) * 4
                dws = [ld128(drow + gi * DROW * 4) for gi in range_constexpr(n)]
                vs = [
                    [Vec(vt[(kb * n + gi) * 2 + db]) for db in range_constexpr(2)]
                    for gi in range_constexpr(n)
                ]
                for gi in range_constexpr(n):
                    # bf16(p) x 2^(code - 127): the biased exponent minus
                    # 254 - code, saturated at 0 (p = 0 or an underflow)
                    pp = Vec.from_elements(
                        [sub_sat_u16x2(pw[e], dws[gi][e]) for e in range_constexpr(4)],
                        fx.Int32,
                    ).bitcast(fx.BFloat16)
                    for db in range_constexpr(2):
                        v = vs[gi][db]
                        av = mxfp8_to_bf16x8(v[0], v[1], one)
                        out[2 * gi + db] = mfma_bf16(av, pp, out[2 * gi + db])
            return out

        def out_den(m_f, l_f, sink2):
            """The softmax denominator over the sink (``load_sink``) and its
            reciprocal (no live key: o = 0; acc is 0, the sink alone would
            divide by inf)."""
            den = (m_f > neg_inf).select(l_f + exp2(sink2 - m_f), fx.Float32(1.0))
            return den, fx.Float32(1.0) / den

        def pv_out(acc2, grp, den, rden, turns, rope_cs):
            """Group grp's o = acc / den rounded to bf16, its inverse RoPE
            (``turns``: grp may be a RoPE group, it is past ROPE_GROUP0; the
            tables ``rope_cs``), MXFP8 (8 values a lane over its 4 lanes g) ->
            the outputs. Lane (head i16, g): dims 32 grp + 16 db + 4 g + r."""
            hrow = rowc * NH + head_base + i16
            v = [
                [
                    bf16_round(div_rn(fx.Float32(acc2[db][r]), den, rden))
                    for r in range_constexpr(4)
                ]
                for db in range_constexpr(2)
            ]
            if const_expr(turns):
                rope = grp >= ROPE_GROUP0
                second = grp > ROPE_GROUP0  # the table's second group
                for db in range_constexpr(2):
                    rot = []
                    for rp in range_constexpr(2):
                        cf, sf = cos_sin(rope_cs, second, db, rp)
                        e_, o_ = v[db][2 * rp], v[db][2 * rp + 1]
                        # inverse_rope_group_quant's (even, odd) x (c, c) +
                        # (odd, even) x (s, -s): the second product fused
                        rot += [
                            rope.select(fx.math.fma(o_, sf, e_ * cf), e_),
                            rope.select(fx.math.fma(e_, -sf, o_ * cf), o_),
                        ]
                    v[db] = rot
            amax = fx.Float32(0.0)
            for db in range_constexpr(2):
                for r in range_constexpr(4):
                    amax = maxf(amax, abs(v[db][r]))
            code, inv = quantize_fp8_code(xlane4(amax, maxf))
            words = [
                # no clamp: x / scale <= 448 for the group's own ceil scale
                fp8_pack4(*[v[db][r] * inv for r in range(4)])
                for db in range_constexpr(2)
            ]
            if i16 < LIVE:  # (a dead head of a row below GROUP_HEADS heads: none)
                for db in range_constexpr(2):
                    out_word(words[db], (hrow * D + 32 * grp + 16 * db + 4 * g4) // 4)
                if g4 == 0:
                    out_code(code, hrow * GROUPS + grp)

        # The key loop. A row's keys are two fixed halves of SPLIT_TILES tiles,
        # each with its own softmax state from -inf (a workgroup running both
        # restarts it at tile SPLIT_TILES and keeps the first half's), combined
        # in split order: the same arithmetic whether one workgroup runs both
        # halves or each its own.
        have_two = nt > SPLIT_TILES

        def first_end(n):
            """The end of the first half's loop: min(nt, n)."""
            return (nt < n).select(nt, fx.Int32(n))

        def put_fin(m_f, l_f, m_s, l_s):
            """A QK wave's halves' (m, l) into ``fin``: one workgroup's both,
            else this split's own (an empty first half when one workgroup has
            a single half: the combine then returns the other state exactly)."""
            other = par & (split == 0)
            slot_m = [
                par.select((split == 0).select(m_f, neg_inf), m_s),
                other.select(neg_inf, m_f),
            ]
            slot_l = [
                par.select((split == 0).select(l_f, fx.Float32(0.0)), l_s),
                other.select(fx.Float32(0.0), l_f),
            ]
            for sp in range_constexpr(SPLITS):
                l_h = xlane4(slot_l[sp], addf)
                if g4 == 0:
                    lds_st_f32(
                        lds_fin + (sp * FIN * GROUP_HEADS + kg * GROUP_HEADS + i16) * 4,
                        l_h,
                    )
                    if kg == 0:
                        lds_st_f32(
                            lds_fin
                            + (sp * FIN * GROUP_HEADS + NQW * GROUP_HEADS + i16) * 4,
                            slot_m[sp],
                        )

        def load_sink():
            """The epilogue's sink, x log2(e)."""
            if const_expr("sink" in early_tab):
                return early_tab["sink"]
            at = g_ptr(arg_sink + fx.Int64(head_base + i16 % LIVE) * 4)
            return fx.Float32(_llvm.load(T.f32, at, alignment=4)) * fx.Float32(LOG2E)

        def sections_of(role, n):
            """A role's key loop sections (iterations 1 .. nt - 1, iteration it
            scoring tile it and accumulating tile it - 1) and the one after
            which PV keeps the first half's accumulators: a QK wave's three,
            tiles 1 .. SPLIT_TILES - 1, the peel (tile SPLIT_TILES: its state
            restarts from -inf) and the rest; else two halves, or one loop."""
            if role == "qk":
                peel = (fx.Int32(SPLIT_TILES), first_end(SPLIT_TILES + 1))
                return (
                    (fx.Int32(1), first_end(SPLIT_TILES)),
                    peel,
                    (fx.Int32(SPLIT_TILES + 1), nt),
                ), 1
            if n:
                mid = first_end(SPLIT_TILES + 1)
                return ((fx.Int32(1), mid), (mid, nt)), 0
            return ((fx.Int32(1), nt),), -1

        def fin_ml(sp):
            m_ = lds_ld_f32(
                lds_fin + (sp * FIN * GROUP_HEADS + NQW * GROUP_HEADS + i16) * 4
            )
            # the QK waves' parts in wave order (a fixed split of the keys)
            l_ = lds_ld_f32(lds_fin + (sp * FIN * GROUP_HEADS + i16) * 4)
            for q in range_constexpr(1, NQW):
                l_ = l_ + lds_ld_f32(
                    lds_fin + (sp * FIN * GROUP_HEADS + q * GROUP_HEADS + i16) * 4
                )
            return m_, l_

        pr = buffer_ops.create_buffer_resource_from_addr(
            arg_part, num_records_bytes=fx.Int64(i32_T) * (NGROUPS * SPLITS * ITEM_B)
        )

        def part_acc_at(it_, grp, db):
            """Word offset of this lane's 4 values of (grp, db) in item it_'s
            partial."""
            dim = 32 * grp + 16 * db + 4 * g4
            return (it_ * ITEM_B + (i16 * D + dim) * 4) // 4

        def part_ld(at, width):
            return buffer_ops.buffer_load(
                pr, at, vec_width=width, dtype=fx.Float32, cache_modifier=CM_XCD
            )

        def iterate(role, n, g0, sec, c, st_, frags):
            """Iteration c of section ``sec`` of a (role, n) wave's key loop
            over its carried state ``st_`` (a QK wave's m, l, the first half's
            m, l; then the PV accumulators and the V^T of the tile they take
            next): a QK wave scores tile c (q ``frags``: ``qk_frags``), a PV
            wave reads tile c's V^T after its PV of tile c - 1, a DMA wave
            gathers tile c + NS - 2 after both (its LDS reads would wait
            behind the DMAs), one barrier. Returns the new state."""
            out = []
            ns_ = 4 if role == "qk" else 0
            if const_expr(role == "qk"):
                m_, l_ = fx.Float32(st_[0]), fx.Float32(st_[1])
                mfi, lfi = fx.Float32(st_[2]), fx.Float32(st_[3])
                if const_expr(sec == 1):
                    mfi, lfi = m_, l_
                    m_, l_ = neg_inf, fx.Float32(0.0)
                mn, ln = qk_tile(c, *frags, m_, l_)
                out = [mn, ln, mfi, lfi]
            if const_expr(n > 0):
                acc = [Vec(st_[ns_ + i]) for i in range_constexpr(2 * n)]
                vt = [Vec(st_[ns_ + 2 * n + i]) for i in range_constexpr(4 * n)]
                out = out + pv_tile(c - 1, acc, g0, n, vt) + pv_vt(c, g0, n)
            if const_expr(role == "dma"):
                ahead = c + (NS - 2) < nt
                if const_expr(paged):  # noqa: SIM102
                    if ahead:
                        # the slot is this tile's from here on, as for its DMA
                        paged_held(
                            lds_kv, lds_rope, c + (NS - 2), (c + (NS - 2)) % NS,
                            row0 + i16, g4,
                        )  # fmt: skip
                if ahead:
                    dma_tile(c + (NS - 2), (c + (NS - 2)) % NS)
                if ahead:
                    wait_dma(NS - 3)
                else:
                    wait_dma(0)
            # only a QK wave stores LDS in the loop: the others' reads still
            # in flight (the next tile's V^T: its slot is DMA'd two
            # iterations on) may land past the barrier
            # (paged: a DMA wave stores the held RoPE pieces)
            barrier(drain_lds=role == "qk" or (paged and role == "dma"))
            return out

        def finish(n, g0, acc_f, acc_s, turns, tables):
            """The unit's outputs of a wave's PV groups: the key loop's last
            barrier (the halves' m, l in LDS), then, with each half its own
            workgroup (``par``), the meeting: the unit's halves split the
            groups, split s finalizing groups GROUPS / 2 s .. (a wave's groups
            in one: ``Schedule``) -- each puts the accumulators of the other's
            groups and (wave 0) its (m, l) in the XCD's L2, raises its flag,
            waits for the other's, takes it down and combines its own groups
            (both halves are resident: a launch's items fit one round of
            CUs); else both halves' states combined here. ``turns[gi]``: group
            gi may be a RoPE group; ``tables``: the sink and the RoPE words
            (``load_sink``, ``load_rope``)."""
            barrier()
            if par:
                own = (g0 // (GROUPS // SPLITS)) == split
                if live:
                    if ~own:
                        for gi in range_constexpr(n):
                            for db in range_constexpr(2):
                                buffer_ops.buffer_store(
                                    acc_f[2 * gi + db], pr,
                                    part_acc_at(item, g0 + gi, db), cache_modifier=CM_XCD,
                                )  # fmt: skip
                    if (w8 == 0) & (g4 == 0):
                        m_o, l_o = fin_ml(split)
                        ml = (item * ITEM_B + PART_ML) // 4
                        buffer_ops.buffer_store(
                            m_o, pr, ml + i16, cache_modifier=CM_XCD
                        )
                        buffer_ops.buffer_store(
                            l_o, pr, ml + GROUP_HEADS + i16, cache_modifier=CM_XCD
                        )
                waitcnt_vm(0)
                barrier()
                other = item + 1 - 2 * split
                if (tx == 0) & live:
                    meet(item, other)
                barrier()
                if const_expr(n > 0):
                    combine_halves(n, g0, acc_f, other, own, turns, tables)
            elif const_expr(n > 0):
                combine_both(n, g0, acc_f, acc_s, turns, tables)

        def combine_halves(n, g0, acc_f, other, own, turns, tables):
            """A live unit's groups of this half and the other half's partials,
            in split order, out, where the half finalizes them (``own``)."""
            if live & own:
                ml = (other * ITEM_B + PART_ML) // 4
                m_x = fx.Float32(part_ld(ml + i16, 1))
                l_x = fx.Float32(part_ld(ml + GROUP_HEADS + i16, 1))
                acc_x = [
                    Vec(part_ld(part_acc_at(other, g0 + gi, db), 4))
                    for gi in range_constexpr(n)
                    for db in range_constexpr(2)
                ]
                m_o, l_o = fin_ml(split)
                first = split == 0
                m_c, l_c, acc_c = combine(
                    (first.select(m_o, m_x), first.select(l_o, l_x),
                     pick(first, acc_f, acc_x)),
                    (first.select(m_x, m_o), first.select(l_x, l_o),
                     pick(first, acc_x, acc_f)),
                )  # fmt: skip
                den, rden = out_den(m_c, l_c, tables[0])
                for gi in range_constexpr(n):
                    pv_out(
                        acc_c[2 * gi : 2 * gi + 2], g0 + gi, den, rden, turns[gi],
                        tables[1],
                    )  # fmt: skip

        def combine_both(n, g0, acc_f, acc_s, turns, tables):
            """A live unit's groups of both halves' states, in split order, out."""
            if live:
                m0_, l0_ = fin_ml(0)
                m1_, l1_ = fin_ml(1)
                m_c, l_c, acc_c = combine((m0_, l0_, acc_s), (m1_, l1_, acc_f))
                den, rden = out_den(m_c, l_c, tables[0])
                for gi in range_constexpr(n):
                    pv_out(
                        acc_c[2 * gi : 2 * gi + 2], g0 + gi, den, rden, turns[gi],
                        tables[1],
                    )  # fmt: skip

        # A code path a (role, PV group count) class of waves: its key loop,
        # then its outputs (``finish``); every path the same barriers
        classes = sched.classes()
        for ci in range_constexpr(len(classes)):
            role, n, cls_waves = classes[ci]
            in_cls = w8 == cls_waves[0]
            g0 = fx.Int32(sched.pv[cls_waves[0]][0])
            for w_ in cls_waves[1:]:
                in_cls = in_cls | (w8 == w_)
                g0 = (w8 == w_).select(fx.Int32(sched.pv[w_][0]), g0)
            # which of its groups some wave of the class turns
            turns = [
                any(sched.pv[w_][0] + gi >= ROPE_GROUP0 for w_ in cls_waves)
                for gi in range(n)
            ]
            secs, keep_sec = sections_of(role, n)
            ns_ = 4 if role == "qk" else 0
            if in_cls:
                acc_f = [zero4 for _ in range_constexpr(2 * n)]
                acc_s = [zero4 for _ in range_constexpr(2 * n)]
                m_f, l_f = neg_inf, fx.Float32(0.0)
                m_s, l_s = neg_inf, fx.Float32(0.0)
                sink2 = fx.Float32(0.0)
                rope_cs = [
                    fx.Int32(0)
                    for _ in range_constexpr(2 * CS_WORDS if paged else CS_WORDS)
                ]
                frags = None
                if const_expr(role == "qk"):
                    frags = qk_frags()
                # the epilogue's sink and RoPE table (a half without keys
                # finalizes the other's groups too), in during the key loop: a
                # DMA wave's before its tile DMAs here (their wait then waits
                # for no DMA; an awaited q's tile DMAs were issued before q's
                # wait, so with one this wait drains them too), the others'
                # past barrier 2 -- a QK wave's under the tile count's
                # branches, a PV wave's after them (its loop then waits for
                # neither)
                if const_expr(n > 0 and role == "dma"):
                    sink2 = load_sink()
                    rope_cs = load_rope()
                if nt > 0:
                    if const_expr(role == "dma"):
                        # (an awaited q's source: issued before q's wait)
                        # (paged: the prologue has fetched them, whatever q is)
                        if const_expr(not q_late and not (paged and fetched_once)):
                            first_tiles()
                        wait_dma(NS - 2)
                    else:
                        waitcnt_vm(0)  # its tiles' codes
                    barrier()  # 2: tile 0 and every tile's codes landed
                    if const_expr(n > 0 and role == "qk"):
                        sink2 = load_sink()
                        rope_cs = load_rope()
                elif const_expr(n > 0 and role == "qk"):
                    sink2 = load_sink()
                    rope_cs = load_rope()
                if const_expr(n > 0 and role == "pv"):
                    sink2 = load_sink()
                    rope_cs = load_rope()
                if nt > 0:
                    carry = list(acc_f)
                    if const_expr(n > 0):
                        carry = carry + pv_vt(fx.Int32(0), g0, n)
                    if const_expr(role == "qk"):
                        m0, l0 = qk_tile(fx.Int32(0), *frags, neg_inf, fx.Float32(0.0))
                        carry = [m0, l0, neg_inf, fx.Float32(0.0)] + carry
                    if const_expr(role == "dma"):
                        wait_dma(NS - 3)
                    barrier()  # 3: P of tile 0, tile 1 landed
                    for sec in range_constexpr(len(secs)):
                        if const_expr(len(carry) > 0):
                            init = [fx.as_ir_value(x) for x in carry]
                            res = init
                            for it, st_ in range(
                                fx.Index(secs[sec][0]),
                                fx.Index(secs[sec][1]),
                                fx.Index(1),
                                init=init,
                            ):  # type: ignore[call-overload]
                                nxt = iterate(
                                    role, n, g0, sec, fx.Int32(it), st_, frags
                                )
                                res = yield [fx.as_ir_value(x) for x in nxt]
                            carry = [fx.Float32(res[i]) for i in range(ns_)] + [
                                Vec(res[ns_ + i]) for i in range_constexpr(6 * n)
                            ]
                        else:
                            for it in range(
                                fx.Index(secs[sec][0]),
                                fx.Index(secs[sec][1]),
                                fx.Index(1),
                            ):  # type: ignore[call-overload]
                                iterate(role, n, g0, sec, fx.Int32(it), [], frags)
                        if const_expr(n > 0 and sec == keep_sec):
                            acc_s = keep_half(have_two, carry[ns_ : ns_ + 2 * n], acc_s)
                    if const_expr(role == "dma"):
                        wait_dma(0)
                    if const_expr(n > 0):
                        acc_f = pv_tile(
                            nt - 1,
                            carry[ns_ : ns_ + 2 * n],
                            g0,
                            n,
                            carry[ns_ + 2 * n :],
                        )
                    if const_expr(role == "qk"):
                        m_f, l_f = carry[0], carry[1]
                        m_s = have_two.select(carry[2], neg_inf)
                        l_s = have_two.select(carry[3], fx.Float32(0.0))
                if const_expr(role == "qk"):
                    put_fin(m_f, l_f, m_s, l_s)
                finish(n, g0, acc_f, acc_s, turns, (sink2, rope_cs))
        src.done(item, live, tx)

    return emit_unit


MAX_PAR_ITEMS = BLOCKS  # parallel halves while every item has its own CU


def plan_parallel(rows: int, heads: int) -> bool:
    """A workgroup a key half while the step's halves fit one round of CUs
    (else each workgroup runs both halves of its unit: the same arithmetic)."""
    return rows * group_count(heads) * SPLITS <= MAX_PAR_ITEMS


def plan_items_x(rows: int, parallel: bool, heads: int) -> int:
    """Items an XCD, even: a unit's two halves on one XCD."""
    items = rows * group_count(heads) * (SPLITS if parallel else 1)
    return 2 * -(-items // (2 * XCDS))
