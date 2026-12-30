# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build K1 (attention seam and front), K2 (attention back, seam, MoE and TP
all-reduces) and the FFN launch (seam, MoE and TP all-reduce)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import (
    EPOCH_MARKS,
    epoch_begin,
    epoch_end,
    gstore,
    kernel_symbol,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    KernArgs,
    load_ptr64,
    peer_bases,
    rsrc,
    sload64,
    uniform,
    wait_vmem,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.dual import (
    NUMA_PAGE,
    NUMA_PAGES,
    dual_bytes,
    dual_layout,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.numa import local_copy, xcc_id
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.stamps import (
    TL_POINTS,
    stamp,
    timeline_row,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.sync import (
    Mailbox,
    dreg,
    preg,
    publish,
    sreg,
)

from .attention import compressor
from .attention import ew_back as mb_back
from .attention import front as mb_front
from .attention import index_query
from .attention.device import ld_i32
from .attention.plan import (
    WINDOW,
    Dims,
    back_scratch,
    front_scratch,
    slice_x8,
    wqkv_split,
    xo_tagged,
)
from .indexer import index_plan as ip
from .indexer import select_stage
from .stages import engram as eng_stage
from .stages import sr_seam as seam
from .stages import stp6 as moe
from .stages.dims import Dims as StageDims
from .stages.gemv import plus
from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape
from .token_par import (
    chunk_pairs,
    half_pair,
    own_view,
    peer_layout,
    peer_offsets,
)

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
MAX_TOKENS = 48
HIDDEN = seam.HIDDEN
SLICES = seam.SLICES
# K1 and the MoE share the MXFP8 x region (plain words in both); other names get one region each
SHARED_REGIONS = ("x8", "x8s")
COUNTER_WORDS = 2 * 256  # the MoE's ug queue and down counts, a word a slot
COUNTERS = ("ugq", "dq")
# K12's hand-off (``k12_handoff``): the XCDs, a CTA each CU (one CTA fills a CU), 128 B lines
K12_XCDS = 8
K12_PER_XCD = BLOCKS // K12_XCDS
K12_LINE = 128
assert K12_PER_XCD & (K12_PER_XCD - 1) == 0
# epoch buffer words: the epoch, one mark per CTA, then the MoE counters on their own lines
EPOCH_COUNTERS = -(-(EPOCH_MARKS + BLOCKS) // 64) * 64
# then the tag of the K2 that last hosted each EKV slot's projection, on a line of their own
EKV_TAG0 = EPOCH_COUNTERS + COUNTER_WORDS
# then the dual area's address and copy word (``numa_table``), an int64 each, on a line of
# their own
NUMA0 = EKV_TAG0 + 64
# The scratch regions kept in two copies, one on each I/O die (``common.numa``; ROCm/ATOM
# #3736 ``numa_plan``), in this order while the area has pages: the hand-offs a step polls
# on this GPU that the layer kernels only put and poll (a plain-word use of one fails at
# trace) and nothing else reads. Plain data behind a flag (X8, QX8, PART / PSTAT, CPART,
# IWP, NORMED) and IQ (the indexer's input) stay single.
DUAL_REGIONS = (
    "lin", "lssq", "pmix", "qkvp", "x8g", "x8gs", "qrdy", "krdy", "srdy", "xo8", "xo8s",
    "crdy", "x8b", "x8bs", "logit", "route", "x8rdy", "xrdy", "xrdy_moe", "mid", "mids",
    "smid", "smq", "smc", "dy", "sdo", "iqrdy", "cprdy", "iwr",
)  # fmt: skip


# Adapted from ROCm/ATOM 55f811b4c atom/mono/device/code_warm.py (MIT,
# Copyright (C) 2026 Advanced Micro Devices, Inc. and ATOM Project Contributors)
# and the per-kernel text bound in glm53/gfx950/kernel.py.
@flyc.jit
def warm_text(kib):
    """A wave per XCD touches a word per L2 line, capped at the end of this function."""
    tid = fx.thread_idx.x
    if (fx.block_idx.x >= BLOCKS - 8) & (uniform(tid // 64) == WAVES - 1):
        pair = llvm.inline_asm(
            llvm.StructType.get_literal([T.i64, T.i32]),
            [],
            "s_getpc_b64 $0\n.Lwarm_code${:uid}:\n"
            "s_mov_b32 $1, .Lfunc_end0-.Lwarm_code${:uid}",
            "=s,=s",
            has_side_effects=True,
        )
        pc = fx.Int64(llvm.extractvalue(T.i64, pair, [0]))
        left = fx.Int32(llvm.extractvalue(T.i32, pair, [1]))
        desc = rsrc(pc, fx.min(left, fx.Int32(kib * 1024)))
        acc = fx.Int32(0)
        for step in range_constexpr(kib // 8):
            acc = acc | fx.Int32(
                bo.buffer_load(
                    desc, (tid % 64 + 64 * step) * 32, vec_width=1, dtype=T.i32
                )
            )
        llvm.inline_asm(None, [acc.ir_value()], "; text $0", "v", has_side_effects=True)


class MonoBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    kt: bool = False  # K1 also writes K2's key table
    # K1 folds the owed post into the residual; off on the first layer and after an Engram write
    fold: bool = True
    # an index source: K1 hands normed and qr to SGLang's indexer, K2 builds the key table
    index: bool = False
    # K2's keys include top-k compressed rows (compress ratio 1 or 2), not only the window
    compressed: bool = True
    # SGLANG_AMD_MONO_FAULT_INJECT: the wait to stall at (0: none) after fault_after launches
    fault_site: int = 0
    fault_after: int = 0
    # the route and window: the target's, or the DSpark draft's (``DSV41MonoRunner``)
    experts: int = EXPERTS
    topk: int = TOPK
    ug_groups: int = 2
    swa_width: int = WINDOW
    # SGLANG_AMD_MONO_TIMELINE: each CTA marks its stages in a scratch timeline
    timeline: bool = False
    # token parallel (``token_par``): each rank's seam, norm and qkv on its own rows
    tok_par: bool = False
    # K1 also computes an index source's index query, where ``index_query.fused``
    iq: bool = False
    # wqkv, wq_b and wo_b in SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE's (16, 16) layout; wo_a row-major
    shuffled: bool = False
    # K1's CTAs delay_base .. + delay_n busy
    # for delay_us at slot 1 (q's wait, past the gates) or 2 (past wq_b, before the index quant)
    delay_slot: int = 0
    delay_us: int = 0
    delay_base: int = 0
    delay_n: int = 0
    # an index source's ratio-2 compressor in K1
    # (``attention.compressor``) on steps of ``comp`` rows a request (0: SGLang's, after K1)
    comp: int = 0
    comp_k: bool = False  # and its index keys, where the layer owns them
    # the index head weights a (tile, split) a CTA, summed
    # in the tail (``index_query.run_iw_split``), not a tile's every split on one CTA
    iw_split: bool = False
    # K2 also projects a later Engram layer's wkv on the
    # CTAs idle before ug and pushes its kv to every rank (``stages.engram``); its weight
    # in aiter's (16, 16) preshuffle where ``eng_shuffled``
    eng_host: bool = False
    eng_shuffled: bool = False
    # the width's ``numa_table`` regions in two copies, one on
    # each I/O die, in the runner's dual area (address and copy word in the epoch buffer)
    numa: bool = False
    # an index source's K2 also scores and selects its
    # top-512 on a FULL step (``indexer.select_stage``) for columns up to this bound (0: SGLang's
    # top-k after K1 always)
    isel: int = 0
    shared_packed: bool = False  # shared-expert FP8 weights in 16x16 tiles
    stats_mode: int = 0  # 1: lane gather; 2/3: early stats, 3 also early exp2
    scales: int = 0  # two bits each for UG and down: 1=LDS byte, 2=direct
    warm_kib: int = 0
    schedule: int = 0  # TP4 plain K2 width, 0 for generic
    # issue split weights during the direct slice
    wqkv_overlap: bool = False
    uniform_chain: bool = False

    @property
    def resident(self):
        return self.joined >> 3

    un: int = 0
    wire: int = 0
    ka_mode: int = 0
    joined: int = 0
    dy_linear: bool = False
    ix_ff: int = 0
    proj_pipe: bool = False  # WO at 6/12, paired UG loads and RTG at 24
    smid_live: bool = False  # TP4 ordinary layer: only reduce live pairs, load both tiles together at 24
    mid_ac: bool = False  # TP4 plain width 12: bound first MID load and MIDS
    exchange_kt: bool = False  # external split selection, one request per TP4 rank


def overlap_split_weights(key: MonoBuild) -> bool:
    """TP4 target verify steps: one direct slice round, no separate norm or compressor."""
    s = key.tokens
    if not key.wqkv_overlap or key.tp != 4:
        return False
    if (s, key.tok_par) not in ((6, False), (12, True), (24, True)):
        return False
    own = s // key.tp if key.tok_par else s
    return (
        key.experts == EXPERTS
        and key.topk == TOPK
        and key.swa_width == WINDOW
        and not (key.iq or key.comp or key.comp_k or key.iw_split)
        and slice_x8(own, key.fold, key.index)
        and wqkv_split(s, own)
        and seam.slice_direct_rounds(own) == 1
    )


ROUTE = ("experts", "topk", "ug_groups", "swa_width")


def route_of(key: MonoBuild) -> dict:
    return {f: getattr(key, f) for f in ROUTE}


def _variant(key: MonoBuild) -> dict:
    """A kernel name's route parameters, where they are not the target's."""
    base = MonoBuild(key.tokens, key.tp)
    short = {"experts": "e", "topk": "k", "ug_groups": "u", "swa_width": "w"}
    out = {short[f]: v for f, v in route_of(key).items() if v != getattr(base, f)}
    return (
        out
        | ({"tl": 1} if key.timeline else {})
        | ({"p": 1} if key.tok_par else {})
        | ({"sh": 1} if key.shuffled else {})
        | ({"ps": key.stats_mode} if key.stats_mode else {})
        | ({"mac": 1} if key.mid_ac else {})
        | ({"proj": 1} if key.proj_pipe else {})
        | ({"iff": key.ix_ff} if key.ix_ff else {})
        | ({"dy": 2} if key.dy_linear else {})
        | ({"sr": key.resident} if key.resident else {})
        | ({"j17": key.joined} if key.joined else {})
        | ({"smid": 1} if key.smid_live else {})
        | ({"sc": key.scales} if key.scales else {})
        | ({"uc": 1} if key.uniform_chain else {})
        | ({"text": key.warm_kib} if key.warm_kib else {})
        | ({"sched": key.schedule} if key.schedule else {})
        | ({"sp": 1} if key.shared_packed else {})
        | ({"wov": 1} if overlap_split_weights(key) else {})
        | ({"c": key.comp} if key.comp else {})
        | ({"ck": 1} if key.comp_k else {})
        | ({"is": 1} if key.iw_split else {})
        | ({"eh": 2 if key.eng_shuffled else 1} if key.eng_host else {})
        | ({"n": 1} if key.numa else {})
        | ({"ix": 1} if key.isel else {})
        | ({"exkt": 1} if key.exchange_kt else {})
        | (
            {"dl": f"{key.delay_slot}x{key.delay_us}x{key.delay_base}x{key.delay_n}"}
            if key.delay_slot
            else {}
        )
    )


def _moe_key(key: MonoBuild) -> MoeBuild:
    return MoeBuild(
        key.tokens, key.tp, key.experts, key.topk, key.ug_groups, not key.tok_par
    )


def _back_key(key: MonoBuild):
    # 0: the window only (compress ratio 0); 1: also top-k compressed rows
    return mb_back.BackBuild(
        key.tokens, key.tp, 1 if key.compressed else 0, shuffled=key.shuffled
    )


def scratch_layout(s: int, tp: int, timeline: bool = False, **route) -> dict:
    """Return each scratch region of width s -> (byte offset, bytes), without overlap."""
    d = Dims(tp)
    out: dict = {}
    off = 0

    def place(regions):
        nonlocal off
        base = off
        for name, (o, n) in regions.items():
            assert name not in out or name in SHARED_REGIONS, name
            out[name] = (base + o, n)
        off = max(off, base + max(o + n for o, n in regions.values()))
        off = -(-off // 256) * 256

    place(front_scratch(s, d))
    place(seam.scratch_layout(s))
    place(back_scratch(s, d, start=0))
    regions = moe.scratch_layout(_moe_key(MonoBuild(s, tp, **route))).items()
    mr = {n: v for n, v in regions if n not in COUNTERS}
    lo = min(o for o, _ in mr.values())
    place({n: (o - lo, n_) for n, (o, n_) in mr.items()})
    place({"normed": (0, s * HIDDEN * 2), "xrdy_moe": (s * HIDDEN * 2 + 256, s * 8)})
    place({"krdy": (0, s * 8)})  # an index source's key table, a flag a token
    place(compressor.comp_scratch(s))
    place(index_query.iw_scratch(s))
    # K12's hand-off: a counter a XCD, then a flag a XCD, each on its own line
    place({"k12": (0, 2 * K12_XCDS * K12_LINE)})
    place(index_query.k12_scratch(s))
    if tp == 4 and s in (6, 12, 24):
        place({"pmsg": (0, 2 * out["pstat"][1])})
    if timeline:
        place({"timeline": (0, BLOCKS * TL_POINTS * 8)})
    return out


def _numa_items(s: int, tp: int, **route) -> list:
    lay = scratch_layout(s, tp, False, **route)
    items = []
    for name in DUAL_REGIONS:
        if name not in lay or (name in ("xo8", "xo8s") and not xo_tagged(s, tp)):
            continue
        nbytes = lay[name][1]
        if dual_bytes(nbytes) > NUMA_PAGE:
            continue
        if dual_layout(items + [(name, nbytes)])[1] > NUMA_PAGES * NUMA_PAGE:
            continue
        items.append((name, nbytes))
    return items


def numa_table(s: int, tp: int, **route) -> dict:
    """The s-row step's dual regions: name -> (byte offset in the dual area, page). One
    table for K1, K2 and the FFN launch of the width (a region two of them name has one
    place); a region whose copies outgrow a page, or would take the area past
    ``NUMA_PAGES``, stays single; XO8 / XO8S only where tagged (``xo_tagged``). Widths
    share the area: a launch's tag is its own, so a pair another width left is stale."""
    table, _ = dual_layout(_numa_items(s, tp, **route))
    return {name: (off, page) for name, off, page in table}


class Dual:
    """A launch's dual regions (``numa_table``): the area's address and copy word from
    the epoch buffer (each rank's own, calibrated at start-up), this CTA's copy a page
    found once."""

    def __init__(self, table: dict, epoch):
        self.table = table
        self.base = sload64(epoch + fx.Int64(4 * NUMA0))
        word = sload64(epoch + fx.Int64(4 * (NUMA0 + 2)))
        xcc = xcc_id()
        pages = sorted({p for _, p in table.values()})
        self.copies = {p: local_copy(word, p, xcc) for p in pages}

    def addr(self, region, name=None):
        off, page = self.table[region]
        return dreg(self.base, off, name or region, self.copies[page])

    def patch(self, c, names, alias=None):
        """``c``'s entries ``names`` that are dual regions (``alias``: c's name -> the
        scratch region's) -> their dual ``Addr``s."""
        for n in names:
            region = (alias or {}).get(n, n)
            if region in self.table:
                c[n] = self.addr(region, n)


def _dual(table, epoch):
    return None if table is None else Dual(table, epoch)


def _patch(dual, c, names, alias=None):
    if dual is not None:
        dual.patch(c, [n for n in names if n in c], alias)


def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions (``token_par.peer_layout``)."""
    return max(o + n for o, n in peer_layout(MAX_TOKENS, tp).values())


def ekv_offset(tp: int) -> int:
    """The EKV region's byte offset in the peer buffer: past both parities and the guard
    flags (``stages.engram``; one copy, not a parity's)."""
    return -(-(2 * peer_half_bytes(tp) + guard.FLAG_BYTES) // 256) * 256


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


# ---------------------------------------------------------------- K1


K2_LATE_PARAMS = (
    ("q", 8),
    ("swa", 8),
    ("swa_stride", 8),
    ("swa_block", 4),
    ("comp", 8),
    ("comp_stride", 8),
    ("comp_block", 4),
    ("kt", 8),
    ("klen", 8),
    ("slot", 8),
    ("slot_words", 4),
    ("swa_idx", 8),
    ("swa_lens", 8),
    ("topk", 8),
    ("topk_lens", 8),
    ("pos", 8),
    ("sink", 8),
    ("qk_scale", 4),
    ("cos_sin", 8),
    ("woa", 8),
    ("woa_s", 8),
    ("wob", 8),
    ("wob_s", 8),
    ("zrec", 8),
    ("res_in", 8),
    ("post_in", 8),
    ("comb_in", 8),
    ("pre_in", 8),
    ("hc_fn", 8),
    ("hc_scale", 8),
    ("hc_base", 8),
    ("ffn_w", 8),
    ("res_out", 8),
    ("post_out", 8),
    ("comb_out", 8),
    ("pre_out", 8),
    ("gate_w", 8),
    ("bias", 8),
    ("w13", 8),
    ("w13_s", 8),
    ("w2", 8),
    ("w2_s", 8),
    ("sgu", 8),
    ("sgu_s", 8),
    ("sw2", 8),
    ("sw2_s", 8),
    ("out", 8),
    ("scratch", 8),
    ("sym", 8),
    ("peers", 8),
    ("rank", 4),
    ("epoch", 8),
    ("eng_w", 8),
    ("eng_ws", 8),
    ("eng_x", 8),
    ("eng_xs", 8),
    ("eng_slot", 4),
    ("iq", 8),
    ("iqs", 8),
    ("iw", 8),
    ("plane", 8),
    ("pscale", 8),
    ("iplan", 8),
    ("itab", 8),
    ("ibatch", 8),
    ("ibound", 8),
    ("ilog", 8),
    ("raw_out", 8),
    ("iscr", 8),
    ("iact", 4),
    ("itab_stride", 4),
    ("itab_len", 4),
    ("lstride", 4),
)

K2_ARGS = (
    "q",
    "swa",
    "swa_stride",
    "swa_block",
    "comp",
    "comp_stride",
    "comp_block",
    "kt",
    "klen",
    "slot",
    "slot_words",
    "swa_idx",
    "swa_lens",
    "topk",
    "topk_lens",
    "pos",
    "sink",
    "qk_scale",
    "cos_sin",
    "woa",
    "woa_s",
    "wob",
    "wob_s",
    "zrec",
    "res_in",
    "post_in",
    "comb_in",
    "pre_in",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "ffn_w",
    "res_out",
    "post_out",
    "comb_out",
    "pre_out",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
    "scratch",
    "sym",
    "peers",
    "rank",
    "epoch",
    "eng_w",
    "eng_ws",
    "eng_x",
    "eng_xs",
    "eng_slot",
    "iq",
    "iqs",
    "iw",
    "plane",
    "pscale",
    "iplan",
    "itab",
    "ibatch",
    "ibound",
    "ilog",
    "raw_out",
    "iscr",
    "iact",
    "itab_stride",
    "itab_len",
    "lstride",
)  # fmt: skip
# ---------------------------------------------------------------- the FFN launch


@flyc.jit
def store_normed(normed, t, col, ys, live):
    """Store the FFN seam's norm output as the MoE input row (bf16, device scope), the 8
    values in one 16 B store: as 8 stores of 2 B they held the norm's publish back."""
    words = [
        fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for i in range(4)
    ]
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(normed),
            (t * HIDDEN + col) // 2,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def push_attn_pair(c, bases, own, s, t, col, vs):
    """Push this rank's wo_b partial pair of row t at ``col`` to every rank's ATTN region.

    The pairs are ``seam.stage_push``'s; token parallel (``own`` rows a rank), only the
    row's owner gets it, at its row there."""
    for p in range_constexpr(len(bases)):
        dst = preg(bases[p], 0, "attn")
        if const_expr(own is None):
            c["put_bf"](dst, 2 * seam.attn_region_pair(c["rank"], t, s, col), vs)
        else:
            if t // own == p:
                pair = seam.attn_region_pair(c["rank"], t - p * own, own, col)
                c["put_bf"](dst, 2 * pair, vs)


@flyc.jit
def push_bf_row(c, bases, off, t, col, ys, live):
    """Row t's 8 bf16 values at ``col`` to every other rank's peer region ``off``."""
    if live:
        for p in range_constexpr(c["d"].tp):
            if c["rank"] != p:
                dst = preg(bases[p], off, "gather")
                for h in range_constexpr(2):
                    at = t * HIDDEN + 2 * half_pair(HIDDEN // 2, col // 8, h)
                    c["put_bf"](dst, at, ys[4 * h : 4 * h + 4])


@flyc.jit
def gather_row(c, src, t, dst):
    """Row t of a bf16 [row][HIDDEN] peer region ``src`` -> ``dst`` (device scope)."""
    tid = c["tid"]
    for k in range_constexpr(-(-(HIDDEN // 4) // THREADS)):
        q = tid + THREADS * k
        if q < HIDDEN // 4:
            (w,) = c["poll"]([(src, t * (HIDDEN // 2) + 2 * q, 2)])
            bo.buffer_store(
                fx.Vector.from_elements([w[0], w[1]], fx.Int32),
                rsrc(dst),
                t * (HIDDEN // 2) + chunk_pairs(HIDDEN // 2, q),
                cache_modifier=CM_DEV,
            )


def _seam_lds(s):
    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, s * seam.KT, 16]
        fl: fx.Array[fx.Float32, seam.MIX * seam.KT, 16]
        pl: fx.Array[fx.Float32, s * seam.COLS, 16]

    return SeamLds


@flyc.jit
def run_ffn(
    key: MonoBuild,
    lds,
    a: dict,
    amb,
    bases,
    own,
    rank,
    ep,
    part=None,
    host=None,
    dual=None,
):
    """Run the FFN seam, the MoE, its all-reduce into ``a["out"]``, and the epoch update
    (``host``: the hosted Engram projection's arguments, ``stages.engram.project``)."""
    s, tp = key.tokens, key.tp
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    # token parallel: the seam, norm and gates on this rank's rows
    own_n = s // tp if const_expr(key.tok_par) else s
    GATE0 = SLICES
    NORM0 = SLICES + own_n
    ff_schedule = s if key.ix_ff & 1 else key.schedule
    GATHER0 = moe.XQ0 if ff_schedule in (12, 24) else NORM0 + own_n
    assert not key.tok_par or GATHER0 + s <= BLOCKS
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    sl = lds.seam.peek()
    scratch = a["scratch"]
    seam_args = (
        "res_in",
        "post_in",
        "comb_in",
        "pre_in",
        "hc_fn",
        "hc_scale",
        "hc_base",
        "res_out",
        "post_out",
        "comb_out",
        "pre_out",
    )
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "red": sl.red.ptr,
        "pend_lds": sl.pl.ptr,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": own,
        "args": {n: a[n] for n in seam_args} | {"norm_w": a["ffn_w"]},
        "d": StageDims(tp),
        # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
        "sgl": True,
        # fold and collapse in registers, pre with the rows (``seam.slice_direct``)
        "direct": True,
    }
    if const_expr(key.timeline):
        ca["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
    stamp(ca, 16)
    t0 = 0
    if const_expr(key.tok_par):
        t0 = rank * own_n
        ca = own_view(ca, t0, own_n)
        xg = peer_offsets(s, tp)["xg"]
    normed = scratch + fx.Int64(layout["normed"][0])
    # LSSQ: the norm's rstd from the slices' sums of squares (``seam.lin_rstd``)
    for region in ("lin", "pmix", "lssq"):
        ca[region] = sreg(scratch, layout[region][0], region)
    _patch(dual, ca, ("lin", "pmix", "lssq"))
    mlayout = {n: layout[n] for n in moe.scratch_layout(mkey) if n not in COUNTERS}
    mlayout["xrdy"] = layout["xrdy_moe"]
    margs = moe.moe_args(
        normed,
        a["gate_w"],
        a["bias"],
        a["w13"],
        a["w13_s"],
        a["w2"],
        a["w2_s"],
        a["sgu"],
        a["sgu_s"],
        a["sw2"],
        a["sw2_s"],
        a["out"],
    )
    cb = moe.moe_context(
        s, rs, lds.moe.peek(), amb, bases, mlayout, scratch, margs, rank, own
    )
    _patch(dual, cb, mlayout, {"xrdy": "xrdy_moe"})
    cb["dy_linear"] = key.dy_linear
    ca["inline_tp"] = key.resident
    cb["xload"] = (1 if s == 12 else 7 if s == 24 else 0) if key.joined & 1 else 0
    cb["scan_mode"] = 7 if s == 24 and key.joined & 4 else 0
    cb["dy_poll"] = amb.poll_masked if key.joined & 4 else amb.poll
    cb["pair_out"] = s in (6, 12) and bool(key.joined & 2)
    cb["tag"] = ep & 255
    cb["wire"] = key.wire
    cb["un"] = key.un
    cb["wire_stride"] = 168 if key.wire == 3 else 162
    cb["shared_packed"] = key.shared_packed
    cb["pipe24"] = (key.proj_pipe and key.schedule == 24) or (
        s == 24 and bool(key.ix_ff & 2)
    )
    cb["fast_prefix"] = ff_schedule != 0
    cb["fast_wide"] = ff_schedule in (12, 24)
    cb["mid_ac"] = key.mid_ac or (s == 12 and bool(key.ix_ff & 4))
    cb["smid_live"] = key.smid_live or (s in (12, 24) and bool(key.ix_ff & 4))
    cb["ug_scale"] = 2 if key.ix_ff & 2 and s == 24 else key.scales & 3
    cb["dn_scale"] = (
        2
        if key.ix_ff & 4 and s == 6
        else 1
        if key.ix_ff & 2 and s == 24
        else key.scales >> 2
    )
    if const_expr(rs.router_reads_seam):
        cb["dot_norm"] = {
            "lin": ca["lin"],
            "lssq": ca["lssq"],
            "w": a["ffn_w"],
            "sgl": ca["sgl"],
        }
    if const_expr(key.timeline):
        cb["tl"] = ca["tl"]
    if const_expr(key.tok_par):
        # the router and route on this rank's rows once its own norm is done, each row's
        # routes pushed to every rank's RTG, where the ug / down stages read them
        rtg = peer_offsets(s, tp)["rtg"]
        cb["route"] = preg(own, rtg, "rtg")
        cb["route_dsts"] = [preg(b, rtg, "rtg") for b in bases]
        cb["own_routes"] = {"t0": t0, "n": own_n}
    for i, region in enumerate(COUNTERS):
        cb[region] = sreg(a["epoch"], 4 * (EPOCH_COUNTERS + i * moe.TAGS), region)
    if const_expr(key.tok_par):
        # the down sums reduce-scattered: each rank sums its own rows into ``out``
        cb["own"] = own_n
        out_own = a["out"] + fx.Int64(t0) * fx.Int64(HIDDEN * 2)
        cb["own_view"] = {**cb, "S": own_n, "args": {**margs, "out": out_own}}
    for task in range(first_task(bid, 0), SLICES, BLOCKS):
        # the slice's own loads go out ahead of the wait on the ranks' partials
        pre = seam.slice_prefetch(ca, task)
        if const_expr(part is not None):
            seam.stage_push(ca, task, part)
        assert s == 6 and own_n == 6 and tp == 4
        seam.stage_slice(ca, task, pre)
    stamp(ca, 17)

    def store(t, col, ys, live):
        store_normed(normed, plus(t0, t), col, ys, live)
        if const_expr(key.tok_par):
            # the row for every other rank's MoE (``gather_row``)
            push_bf_row(ca, bases, xg, plus(t0, t), col, ys, live)
        if const_expr(rs.xq_in_norm):
            moe.norm_xq(cb, t, col, ys, live)

    for t in range(first_task(bid, NORM0), own_n, BLOCKS):
        seam.stage_norm(ca, t, store)
        publish(cb["put"], cb["xrdy"], plus(t0, t), 1, tid == 0)
        if const_expr(rs.xq_in_norm):
            # X8R / X8 drained with the row by the publish above
            if tid == 1:
                cb["put"](cb["x8rdy"], t, fx.Int32(1))
    if const_expr(key.tok_par):
        for t in range(first_task(bid, GATHER0), s, BLOCKS):
            if t // own_n != rank:
                gather_row(ca, preg(own, xg, "xg"), t, normed)
                publish(cb["put"], cb["xrdy"], t, 1, tid == 0)
    gpu.barrier()
    stamp(ca, 18)

    def gates():
        # only the next launch reads the mixes; later MoE stages reload the LDS the gate clobbers
        gpu.barrier()
        if const_expr(host is not None):
            # the CTAs waiting for the routes project a later Engram layer's kv
            eng_stage.run_host(s, rs, host, lds.eng.peek())
            gpu.barrier()
        for t in range(first_task(bid, GATE0), own_n, BLOCKS):
            seam.stage_gate(ca, t)
        stamp(ca, 23)

    if const_expr(key.ka_mode & 2):
        mka = KernArgs(K2_LATE_PARAMS)(
            *("w13", "w13_s", "w2", "w2_s", "sgu", "sgu_s", "sw2", "sw2_s")
        )
        cb["args"]["w13"] = mka.w13
        cb["args"]["w13_s"] = mka.w13_s
        cb["args"]["w2"] = mka.w2
        cb["args"]["w2_s"] = mka.w2_s
        cb["args"]["sgu"] = mka.sgu
        cb["args"]["sgu_s"] = mka.sgu_s
        cb["args"]["sw2"] = mka.sw2
        cb["args"]["sw2_s"] = mka.sw2_s
    moe.run_moe(cb, mkey, bid, before_ug=gates)
    stamp(ca, 27)

    def reset():
        # the MoE counter slot 128 launch pairs ahead: its last use is long done
        slot = (ep + 128) & 255
        for region in COUNTERS:
            gstore(cb[region].value + fx.Int64(slot * 4), fx.Int32(0), words=1)

    epoch_end({"bid": bid, "tid": tid}, a["epoch"], ep, reset)


# ---------------------------------------------------------------- K2


EX_HALF = 24 * 512 * 16  # [row, lane, (raw, tag, page, tag)] in a private PeerBuffer


def address_slot(pos, addr, row, tid):
    c = ld_i32(pos, row * 512 + tid)
    safe = fx.min(fx.max(c, 0), 16383)
    pair = fx.Vector(
        bo.buffer_load(
            rsrc(addr), (row * 2048 + safe // 8) * 2, vec_width=2, dtype=T.i32
        )
    )
    live = (c >= 0) & (c < 16384)
    delta = safe & 7
    return live.select(pair[0] + delta, fx.Int32(-1)), live.select(
        pair[1] + delta, fx.Int32(-1)
    )


@flyc.jit
def exchange_kt(ckt, t, rank, raw, peers, mine, calls, pos, addr):
    """The CTA for q's row sends r's same-offset row to q, before any wait."""
    assert guard.current() is not None
    tid = ckt["tid"]
    page = ckt["args"]["topk"]
    q = t // 6
    own = rank * 6 + t % 6
    src = own * 512 + tid
    dst = t * 512 + tid
    local, value = address_slot(pos, addr, t % 6, tid)
    if q == rank:
        bo.buffer_store(local, rsrc(raw), dst, cache_modifier=CM_DEV)
        bo.buffer_store(value, rsrc(page), dst, cache_modifier=CM_DEV)
    if q != rank:
        # Private per-CTA sequence: never infer exchange parity from layer epoch.
        # All lanes read before lane 0 advances it; both peers execute every slot.
        # Even cycle length preserves parity; neither half ever accepts tag zero.
        prev = ld_i32(calls, t, CM_DEV)
        call = (prev == 0x7FFFFFFE).select(fx.Int32(1), prev + 1)
        par = fx.Int64(call & 1) * fx.Int64(EX_HALF)
        mb = Mailbox(call)
        out = preg(load_ptr64(peers, q) + par, 0, "exkt")
        inp = preg(mine + par, 0, "exkt")
        mb.put_words(out, 2 * src, [local, value])
        wait_vmem()
        ((got, value),) = mb.poll([(inp, 2 * dst, 2)])
        bo.buffer_store(got, rsrc(raw), dst, cache_modifier=CM_DEV)
        bo.buffer_store(value, rsrc(page), dst, cache_modifier=CM_DEV)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(call, rsrc(calls), t, cache_modifier=CM_DEV)
    mb_front.stage_kt(ckt, t, value)


@flyc.jit
def k2_body(key: MonoBuild, lds, A: dict, early=None):
    """K2's stages on this CTA, under the launch's guard: ``build_mono_k2``'s kernel and
    K12's second part (``lds``: K2Lds's members, ``A``: K2_ARGS by name). ``early`` (K12
    of an in-layer selection, ``k1_body(k12_index=True)``): the index stage runs before
    K12's hand-off ``early["handoff"]``, its scorer on K1's flags (``early["k1"]``:
    ``select_stage.await_k1``)."""
    s, tp = key.tokens, key.tp
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    ntable = numa_table(s, tp, **route_of(key)) if key.numa else None
    bkey = _back_key(key)
    rs = route_shape(_moe_key(key))
    half = peer_half_bytes(tp)
    ilayout = ip.isel_layout(s, key.isel) if key.isel else {}
    plan = eng_stage.host_plan(s, tp, rs) if key.eng_host else None
    (
        q,
        swa,
        swa_stride,
        swa_block,
        comp,
        comp_stride,
        comp_block,
        kt,
        klen,
        slot,
        slot_words,
        swa_idx,
        swa_lens,
        topk,
        topk_lens,
        pos,
        sink,
        qk_scale,
        cos_sin,
        woa,
        woa_s,
        wob,
        wob_s,
        zrec,
        res_in,
        post_in,
        comb_in,
        pre_in,
        hc_fn,
        hc_scale,
        hc_base,
        ffn_w,
        res_out,
        post_out,
        comb_out,
        pre_out,
        gate_w,
        bias,
        w13,
        w13_s,
        w2,
        w2_s,
        sgu,
        sgu_s,
        sw2,
        sw2_s,
        out,
        scratch,
        sym,
        peers,
        rank,
        epoch,
        eng_w,
        eng_ws,
        eng_x,
        eng_xs,
        eng_slot,
        iq,
        iqs,
        iw,
        plane,
        pscale,
        iplan,
        itab,
        ibatch,
        ibound,
        ilog,
        raw_out,
        iscr,
        iact,
        itab_stride,
        itab_len,
        lstride,
    ) = (A[n] for n in K2_ARGS)
    bid = fx.block_idx.x
    ep = _epoch(epoch)
    tag = (ep << 1) + 2
    dual = _dual(ntable, epoch)
    par = fx.Int64(uniform(ep & 1)) * fx.Int64(half)
    bases = [b + par for b in peer_bases(peers, tp)]
    own = sym + par
    bargs = {
        "q": q,
        "swa": swa,
        "swa_stride": swa_stride,
        "swa_block": swa_block,
        "comp": comp,
        "comp_stride": comp_stride,
        "comp_block": comp_block,
        "kt": kt,
        "klen": klen,
        "pos": pos,
        "sink": sink,
        "qk_scale": qk_scale,
        "cos_sin": cos_sin,
        "woa": woa,
        "woa_s": woa_s,
        "wob": wob,
        "wob_s": wob_s,
        "zrec": zrec,
    }
    blayout = {n: layout[n] for n in back_scratch(s, Dims(tp))}
    views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
    c = mb_back.back_context(bkey, views, bargs, scratch, tag, blayout)
    _patch(dual, c, blayout)
    if const_expr(key.stats_mode):
        assert key.tp == 4 and s in (6, 12, 24) and not key.index
        c["stats_mode"] = key.stats_mode
        c["pmsg"] = scratch + fx.Int64(layout["pmsg"][0])
    c["wo_pair"] = (key.proj_pipe and key.schedule in (6, 12)) or (
        bool(key.ix_ff & 2) and s in (6, 12)
    )
    c["pv_mode"] = int(bool(key.joined & (1 if s == 6 else 2 if s == 24 else 0)))
    c["qk_half"] = 3 if s == 6 and key.joined & 1 else 0
    c["early_kt"] = key.schedule == 6
    c["shift_pages"] = key.schedule == 12
    if const_expr(key.timeline):
        c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
    amb = Mailbox(tag)

    cp = {"put_bf": amb.put_bf, "rank": rank}
    c["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
        cp, bases, s // tp if key.tok_par else None, s, t, col, [v0, v1]
    )
    epoch_begin({"bid": bid, "tid": fx.thread_idx.x}, epoch, ep)
    if const_expr(key.index):
        # the indexer's top-k came after K1; each split task waits on its token's krdy
        c["krdy"] = scratch + fx.Int64(layout["krdy"][0])
        _patch(dual, c, ("krdy",))
        ckt = {
            "S": s,
            "tid": c["tid"],
            "dev": True,
            "args": {
                "slot": slot,
                "slot_words": slot_words,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
                "kt": kt,
                "klen": klen,
            },
        }
        if const_expr(key.isel):
            lv = lds.isel.peek()
            ci = {
                "tid": c["tid"], "lane": c["lane"], "wave": c["wave"],
                "mb": c["mb"], "rows_lds": lv.rows.ptr, "isel_lds": lv.sel.ptr,
                "args": {
                    "iq": iq, "iqs": iqs, "iw": iw, "plane": plane,
                    "pscale": pscale, "iplan": iplan, "itab": itab,
                    "itab_stride": itab_stride, "itab_len": itab_len,
                    "ibatch": ibatch, "ishift": fx.Int32(3), "ibound": ibound,
                    "ilog": ilog, "lstride": lstride, "reindex": fx.Int32(0),
                    "raw_out": raw_out,
                },
                "isf": iscr + fx.Int64(ilayout["isf"]),
                "il": [iscr + fx.Int64(ilayout[f"il{v}"]) for v in range(ip.levels(key.isel))],
                "ilf": [iscr + fx.Int64(ilayout[f"ilf{v}"]) for v in range(ip.levels(key.isel))],
                "bound_max": key.isel,
                "kt_args": ckt["args"],
                "stage_kt": lambda t, slot: mb_front.stage_kt(ckt, t, slot),
                "publish": lambda t: mb_back.publish(c, c["krdy"], t),
            }  # fmt: skip
            if const_expr(key.timeline):
                ci["tl"] = c["tl"]
            if const_expr(early is not None):
                ci["k1"] = early["k1"]
                ci["await_k1"] = lambda lead, span, ch1: select_stage.await_k1(
                    ci, lead, span, ch1
                )

            def kt_all():
                for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
                    mb_front.stage_kt(ckt, t)
                    mb_back.publish(c, c["krdy"], t)

            select_stage.run_or_kt(ci, s, bid, key.isel, iact, kt_all)
        else:
            for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
                if const_expr(key.exchange_kt):
                    # Only this non-isel build uses the four spare pointer slots.
                    exchange_kt(ckt, t, rank, raw_out, iq, iqs, iw, plane, pscale)
                else:
                    ri, pi = address_slot(plane, pscale, t, c["tid"])
                    at = t * 512 + c["tid"]
                    bo.buffer_store(ri, rsrc(raw_out), at, cache_modifier=CM_DEV)
                    bo.buffer_store(pi, rsrc(topk), at, cache_modifier=CM_DEV)
                    mb_front.stage_kt(ckt, t, pi)
                mb_back.publish(c, c["krdy"], t)
    if const_expr(early is not None):
        assert key.isel, key
        early["handoff"]()
    mb_back.run_back(c, bkey, bid)
    gpu.barrier()
    if const_expr(key.ka_mode & 1):
        fka = KernArgs(K2_LATE_PARAMS)(
            *(
                "res_in",
                "post_in",
                "comb_in",
                "pre_in",
                "hc_fn",
                "hc_scale",
                "hc_base",
                "ffn_w",
                "res_out",
                "post_out",
                "comb_out",
                "pre_out",
                "gate_w",
                "bias",
                "w13",
                "w13_s",
                "w2",
                "w2_s",
                "sgu",
                "sgu_s",
                "sw2",
                "sw2_s",
                "out",
            )
        )
        res_in = fka.res_in
        post_in = fka.post_in
        comb_in = fka.comb_in
        pre_in = fka.pre_in
        hc_fn = fka.hc_fn
        hc_scale = fka.hc_scale
        hc_base = fka.hc_base
        ffn_w = fka.ffn_w
        res_out = fka.res_out
        post_out = fka.post_out
        comb_out = fka.comb_out
        pre_out = fka.pre_out
        gate_w = fka.gate_w
        bias = fka.bias
        w13 = fka.w13
        w13_s = fka.w13_s
        w2 = fka.w2
        w2_s = fka.w2_s
        sgu = fka.sgu
        sgu_s = fka.sgu_s
        sw2 = fka.sw2
        sw2_s = fka.sw2_s
        out = fka.out
    a = dict(
        res_in=res_in,
        post_in=post_in,
        comb_in=comb_in,
        pre_in=pre_in,
        hc_fn=hc_fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        ffn_w=ffn_w,
        res_out=res_out,
        post_out=post_out,
        comb_out=comb_out,
        pre_out=pre_out,
        gate_w=gate_w,
        bias=bias,
        w13=w13,
        w13_s=w13_s,
        w2=w2,
        w2_s=w2_s,
        sgu=sgu,
        sgu_s=sgu_s,
        sw2=sw2,
        sw2_s=sw2_s,
        out=out,
        scratch=scratch,
        epoch=epoch,
    )
    host = None
    if const_expr(plan is not None):
        if (bid == 0) & (fx.thread_idx.x == 0) & (eng_w != fx.Int64(0)):
            # the tag this rank's Engram gate polls the slot's pairs for
            gstore(epoch + fx.Int64(4) * fx.Int64(eng_slot + EKV_TAG0), tag, words=1)
        host = {
            "tp": tp, "ctas": plan[0], "per": plan[1], "rank": rank,
            "w": eng_w, "ws": eng_ws, "x": eng_x, "xs": eng_xs,
            "shuffled": key.eng_shuffled, "put_bf": amb.put_bf,
            "ekv": eng_stage.ekv_bases(
                peer_bases(peers, tp), ekv_offset(tp), eng_slot
            ),
        }  # fmt: skip
    run_ffn(key, lds, a, amb, bases, own, rank, ep, host=host, dual=dual)


def build_mono_k2(key: MonoBuild):
    """Build K2: the attention back on K1's q, its wo_b partial pushed to every rank,
    then ``run_ffn``."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    ntable = numa_table(s, tp, **route_of(key)) if key.numa else None
    bkey = _back_key(key)
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    back_m = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = back_m["split"], back_m["gemv"]
    if key.resident:
        assert (
            key.ix_ff == 7
            and key.tokens == 6
            and (key.joined & 7) == 1
            and key.scales == 8
        )
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s)
    assert not key.isel or key.index
    assert key.ix_ff == 7 and key.index and key.isel == 0 and not key.schedule
    assert not key.stats_mode and key.tp == 4 and not key.eng_host
    if key.joined:
        assert {6: 1, 12: 3, 24: 7}[s] == (key.joined & 7)
    if key.ix_ff:
        assert key.ix_ff == 7 and not key.schedule and key.index and key.compressed
        assert key.shuffled and key.shared_packed and key.numa and tp == 4 and key.kt
        assert (s, key.tok_par, key.exchange_kt) in (
            (6, False, False),
            (12, True, False),
            (24, True, True),
        )
        assert not (key.timeline or key.eng_host or key.fault_site or key.dy_linear)
    if key.exchange_kt:
        assert (tp, s, BLOCKS, THREADS) == (4, 24, 256, 512)
        assert key.index and key.kt and key.tok_par and key.compressed
        assert key.shuffled and key.shared_packed and key.numa and not key.schedule
        assert not (key.isel or key.eng_host or key.fault_site or key.timeline)
    IselLds = select_stage.isel_lds(key.isel)
    ilayout = ip.isel_layout(s, key.isel) if key.isel else {}
    plan = None
    if key.eng_host:
        assert not key.tok_par and s <= eng_stage.EKV_ROWS
        plan = eng_stage.host_plan(s, tp, rs)
        assert plan is not None, f"too few CTAs idle before ug to host at {s} rows"
        EngLds = eng_stage.host_smem(s)

        @fx.union
        class K2Lds:
            split: SplitLds  # type: ignore[valid-type]
            gemv: GemvLds  # type: ignore[valid-type]
            seam: SeamLds  # type: ignore[valid-type]
            moe: MoeLds  # type: ignore[valid-type]
            eng: EngLds  # type: ignore[valid-type]
            isel: IselLds  # type: ignore[valid-type]

    else:

        @fx.union
        class K2Lds:
            split: SplitLds  # type: ignore[valid-type]
            gemv: GemvLds  # type: ignore[valid-type]
            seam: SeamLds  # type: ignore[valid-type]
            moe: MoeLds  # type: ignore[valid-type]
            isel: IselLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_stp_xa6_k2",
        addr=1,
        ext=1,
        un=key.un,
        wire=key.wire,
        ka=key.ka_mode,
        s=s,
        tp=tp,
        c=key.compressed,
        i=key.index,
        **_variant(key),
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        eng_w: Int64,
        eng_ws: Int64,
        eng_x: Int64,
        eng_xs: Int64,
        eng_slot: Int32,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        iplan: Int64,
        itab: Int64,
        ibatch: Int64,
        ibound: Int64,
        ilog: Int64,
        raw_out: Int64,
        iscr: Int64,
        iact: Int32,
        itab_stride: Int32,
        itab_len: Int32,
        lstride: Int32,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            if const_expr(key.warm_kib > 0):
                warm_text(key.warm_kib)
            lds = fx.SharedAllocator().allocate(K2Lds)
            k2_body(
                key,
                lds,
                {
                    "q": q,
                    "swa": swa,
                    "swa_stride": swa_stride,
                    "swa_block": swa_block,
                    "comp": comp,
                    "comp_stride": comp_stride,
                    "comp_block": comp_block,
                    "kt": kt,
                    "klen": klen,
                    "slot": slot,
                    "slot_words": slot_words,
                    "swa_idx": swa_idx,
                    "swa_lens": swa_lens,
                    "topk": topk,
                    "topk_lens": topk_lens,
                    "pos": pos,
                    "sink": sink,
                    "qk_scale": qk_scale,
                    "cos_sin": cos_sin,
                    "woa": woa,
                    "woa_s": woa_s,
                    "wob": wob,
                    "wob_s": wob_s,
                    "zrec": zrec,
                    "res_in": res_in,
                    "post_in": post_in,
                    "comb_in": comb_in,
                    "pre_in": pre_in,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "ffn_w": ffn_w,
                    "res_out": res_out,
                    "post_out": post_out,
                    "comb_out": comb_out,
                    "pre_out": pre_out,
                    "gate_w": gate_w,
                    "bias": bias,
                    "w13": w13,
                    "w13_s": w13_s,
                    "w2": w2,
                    "w2_s": w2_s,
                    "sgu": sgu,
                    "sgu_s": sgu_s,
                    "sw2": sw2,
                    "sw2_s": sw2_s,
                    "out": out,
                    "scratch": scratch,
                    "sym": sym,
                    "peers": peers,
                    "rank": rank,
                    "epoch": epoch,
                    "eng_w": eng_w,
                    "eng_ws": eng_ws,
                    "eng_x": eng_x,
                    "eng_xs": eng_xs,
                    "eng_slot": eng_slot,
                    "iq": iq,
                    "iqs": iqs,
                    "iw": iw,
                    "plane": plane,
                    "pscale": pscale,
                    "iplan": iplan,
                    "itab": itab,
                    "ibatch": ibatch,
                    "ibound": ibound,
                    "ilog": ilog,
                    "raw_out": raw_out,
                    "iscr": iscr,
                    "iact": iact,
                    "itab_stride": itab_stride,
                    "itab_len": itab_len,
                    "lstride": lstride,
                },
            )

    @flyc.jit
    def launch(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        eng_w: Int64,
        eng_ws: Int64,
        eng_x: Int64,
        eng_xs: Int64,
        eng_slot: Int32,
        iq: Int64,
        iqs: Int64,
        iw: Int64,
        plane: Int64,
        pscale: Int64,
        iplan: Int64,
        itab: Int64,
        ibatch: Int64,
        ibound: Int64,
        ilog: Int64,
        raw_out: Int64,
        iscr: Int64,
        iact: Int32,
        itab_stride: Int32,
        itab_len: Int32,
        lstride: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            q,
            swa,
            swa_stride,
            swa_block,
            comp,
            comp_stride,
            comp_block,
            kt,
            klen,
            slot,
            slot_words,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            pos,
            sink,
            qk_scale,
            cos_sin,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            eng_w,
            eng_ws,
            eng_x,
            eng_xs,
            eng_slot,
            iq,
            iqs,
            iw,
            plane,
            pscale,
            iplan,
            itab,
            ibatch,
            ibound,
            ilog,
            raw_out,
            iscr,
            iact,
            itab_stride,
            itab_len,
            lstride,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- K12: K1 + K2 in one launch
