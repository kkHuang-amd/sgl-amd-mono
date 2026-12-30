# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build K1 (attention seam and front), K2 (attention back, seam, MoE and TP
all-reduces) and the FFN launch (seam, MoE and TP all-reduce)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import EPOCH_MARKS, kernel_symbol
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_DEV,
    butterfly,
    fp8_pack4,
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
    sreg,
)

from .attention import compressor
from .attention import d2front as mb_front
from .attention import index_query
from .attention.device import ld_i32
from .attention.plan import (
    WINDOW,
    WQKV_TASKS,
    Dims,
    back_scratch,
    front_scratch,
    slice_x8,
    wqkv_split,
    x8_tagged,
    xo_tagged,
)
from .stages import direct_seam as seam
from .stages import moe
from .stages.dims import Dims as StageDims
from .stages.gemv import plus
from .stages.moe_shape import EXPERTS, TOPK, MoeBuild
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
X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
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
    qp: int = 0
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


def _front_key(key: MonoBuild):
    return mb_front.FrontBuild(
        key.tokens,
        key.tp,
        key.kt,
        key.swa_width,
        shuffled=key.shuffled,
        uniform_chain=key.uniform_chain,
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


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


# ---------------------------------------------------------------- K1


@flyc.jit
def store_x8(c, t, col, ys, live, tagged=False):
    """Store the seam's norm output at ``col`` as MXFP8 X8 / X8S for the front (``tagged``:
    as X8G / X8GS pairs, ``x8_tagged``)."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = moe.vllm_mx_code(butterfly(amax, (1, 2), fx.max))
    mul = ((254 - code) << 23).bitcast(fx.Float32)
    w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
    w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
    if const_expr(tagged):
        if live:
            c["mb"].put_words(c["x8g"], t * X_WORDS + col // 4, [w0, w1])
            if c["tid"] % 4 == 0:
                c["mb"].put(c["x8gs"], t * X_GROUPS + col // 32, code)
    elif live:
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["x8"]),
            t * X_WORDS + col // 4,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % 4 == 0:
            bo.buffer_store(
                code, rsrc(c["x8s"]), t * X_GROUPS + col // 32, cache_modifier=CM_DEV
            )


@flyc.jit
def publish_x8(c, t):
    """Token t's two XRDY flags (one a wqkv K half) once its X8 / X8S landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] < 2:
        c["mb"].put(c["xrdy"], 2 * t + c["tid"], fx.Int32(1))
    gpu.barrier()


@flyc.jit
def spin_ctas(bid, base, n, us):
    """Timing only: CTAs base .. base + n stay busy for ``us`` microseconds."""
    if first_task(bid, base) < n:
        t0 = guard.clock()
        while (guard.clock() - t0) < fx.Int64(us * (guard.CLOCK_HZ // 1_000_000)):
            rocdl.s_sleep(1)
    gpu.barrier()


def k1_ctas(s: int, tp: int, tok_par: bool, iq: bool) -> dict:
    """K1's first CTAs of the norms, gates, head weights, qkv and the compressor's rows."""
    # token parallel: the seam, wqkv and qkv on this rank's rows
    own_n = s // tp if tok_par else s
    # the norms past the slices' CTAs (the wqkv waits on them), and past a split wqkv's
    NORM0 = 2 * WQKV_TASKS if wqkv_split(s, own_n) else SLICES
    GATE0 = NORM0 + own_n
    IW0 = (GATE0 + own_n) % BLOCKS  # the head weights' CTAs, past the gates'
    iw = 2 * -(-own_n // 16) if iq else 0
    QKV0 = IW0 + iw if GATE0 + 2 * own_n + iw <= BLOCKS else 0
    # ``iw_split``: the split head weights just below the norms' CTAs, summed past the
    # compressor's rows
    iws = 2 * -(-own_n // 16) * index_query.IW_SPLITS
    return dict(
        own_n=own_n, NORM0=NORM0, GATE0=GATE0, IW0=IW0, iw=iw, QKV0=QKV0,
        FIN0=QKV0 + own_n, IWS0=NORM0 - iws, RED0=QKV0 + 2 * own_n,
    )  # fmt: skip


def iw_split_fits(s: int, tp: int, tok_par: bool) -> bool:
    """Whether an s-row index source's K1 has the split head weights' CTAs."""
    if not index_query.fused(s, tok_par):
        return False
    k = k1_ctas(s, tp, tok_par, True)
    return k["QKV0"] > 0 and k["RED0"] < BLOCKS and k["IWS0"] >= compressor.GEMM_TASKS


def comp_fits(s: int, tp: int, tok_par: bool, iq: bool | None = None) -> bool:
    """Whether an s-row index source's K1 (``iq``: with its index query; None: where
    fused) has the compressor's CTAs: its GEMM's on CTAs 0 .., its rows' past the qkv
    CTAs."""
    k = k1_ctas(s, tp, tok_par, index_query.fused(s, tok_par) if iq is None else iq)
    return (
        k["GATE0"] + k["own_n"] <= BLOCKS
        and k["QKV0"] > 0
        and compressor.GEMM_TASKS <= k["FIN0"] < BLOCKS
    )


# K1's and K2's kernel arguments, in order (``k1_body`` / ``k2_body`` take them by name)
K1_ARGS = (
    "res_in",
    "pend",
    "post_in",
    "comb_in",
    "pre_in",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "attn_w",
    "res_out",
    "aux_out",
    "aux_stride",
    "post_out",
    "comb_out",
    "pre_out",
    "wqkv",
    "wqkv_s",
    "qn_w",
    "kvn_w",
    "wqb",
    "wqb_s",
    "cos_sin",
    "pos",
    "slot",
    "slot_words",
    "swa",
    "swa_stride",
    "swa_block",
    "swa_idx",
    "swa_lens",
    "topk",
    "topk_lens",
    "kt",
    "klen",
    "q",
    "normed_out",
    "qr_out",
    "iq_w",
    "iq_ws",
    "iw_w",
    "iw_scale",
    "num_pos",
    "iq_out",
    "iqs_out",
    "iw_out",
    "comp_w",
    "comp_nw",
    "comp_freqs",
    "comp_req",
    "comp_loc",
    "comp_iloc",
    "comp_ring",
    "comp_pool",
    "comp_pool_stride",
    "comp_wk",
    "comp_kn",
    "comp_ipay",
    "comp_iscale",
    "comp_loc_words",
    "comp_ring_size",
    "comp_block",
    "comp_eps",
    "comp_keps",
    "scratch",
    "sym",
    "peers",
    "rank",
    "epoch",
)  # fmt: skip


@flyc.jit
def k1_body(key: MonoBuild, lds, A: dict, k12_index: bool = False):
    """K1's stages on this CTA, under the launch's guard: ``build_mono_k1``'s kernel and
    K12's first part (``lds``: ``.seam`` / ``.front``, ``A``: K1_ARGS by name).
    ``k12_index``: K12 whose K2 scores in the launch before its hand-off: the index query,
    head weights and compressor keys flagged (``index_query.k12_scratch``)."""
    s, tp = key.tokens, key.tp
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    ntable = numa_table(s, tp, **route_of(key)) if key.numa else None
    fkey = _front_key(key)
    ctas = k1_ctas(s, tp, key.tok_par, key.iq)
    own_n, NORM0, GATE0 = ctas["own_n"], ctas["NORM0"], ctas["GATE0"]
    IW0, QKV0 = ctas["IW0"], ctas["QKV0"]
    FIN0 = ctas["FIN0"]
    NFIN = BLOCKS - FIN0
    COMP_FROM0 = 2 * MAX_TOKENS
    IWS0, RED0 = ctas["IWS0"], ctas["RED0"]
    half = peer_half_bytes(tp)
    (
        res_in,
        pend,
        post_in,
        comb_in,
        pre_in,
        hc_fn,
        hc_scale,
        hc_base,
        attn_w,
        res_out,
        aux_out,
        aux_stride,
        post_out,
        comb_out,
        pre_out,
        wqkv,
        wqkv_s,
        qn_w,
        kvn_w,
        wqb,
        wqb_s,
        cos_sin,
        pos,
        slot,
        slot_words,
        swa,
        swa_stride,
        swa_block,
        swa_idx,
        swa_lens,
        topk,
        topk_lens,
        kt,
        klen,
        q,
        normed_out,
        qr_out,
        iq_w,
        iq_ws,
        iw_w,
        iw_scale,
        num_pos,
        iq_out,
        iqs_out,
        iw_out,
        comp_w,
        comp_nw,
        comp_freqs,
        comp_req,
        comp_loc,
        comp_iloc,
        comp_ring,
        comp_pool,
        comp_pool_stride,
        comp_wk,
        comp_kn,
        comp_ipay,
        comp_iscale,
        comp_loc_words,
        comp_ring_size,
        comp_block,
        comp_eps,
        comp_keps,
        scratch,
        sym,
        peers,
        rank,
        epoch,
    ) = (A[n] for n in K1_ARGS)
    bid = fx.block_idx.x
    sl = lds.seam.peek()
    ep = _epoch(epoch)
    tag = (ep << 1) + 1
    dual = _dual(ntable, epoch)
    fargs = {
        "x": 0,
        "x_stride": 0,
        "wqkv": wqkv,
        "wqkv_s": wqkv_s,
        "qn_w": qn_w,
        "kvn_w": kvn_w,
        "wqb": wqb,
        "wqb_s": wqb_s,
        "cos_sin": cos_sin,
        "pos": pos,
        "slot": slot,
        "slot_words": slot_words,
        "swa": swa,
        "swa_stride": swa_stride,
        "swa_block": swa_block,
        "swa_idx": swa_idx,
        "swa_lens": swa_lens,
        "topk": topk,
        "topk_lens": topk_lens,
        "kt": kt,
        "klen": klen,
        "q": q,
        "qr_out": qr_out,
        "normed_out": normed_out,
        "iq_w": iq_w,
        "iq_ws": iq_ws,
        "iw_w": iw_w,
        "iw_scale": iw_scale.bitcast(fx.Float32),
        "num_pos": num_pos,
        "iq_out": iq_out,
        "iqs_out": iqs_out,
        "iw_out": iw_out,
    }
    if const_expr(key.comp):
        fargs |= {
            "comp_w": comp_w,
            "comp_nw": comp_nw,
            "comp_freqs": comp_freqs,
            "comp_req": comp_req,
            "comp_loc": comp_loc,
            "comp_iloc": comp_iloc,
            "comp_ring": comp_ring,
            "comp_pool": comp_pool,
            "comp_pool_stride": comp_pool_stride,
            "comp_wk": comp_wk,
            "comp_kn": comp_kn,
            "comp_ipay": comp_ipay,
            "comp_iscale": comp_iscale,
            "comp_loc_words": comp_loc_words,
            "comp_ring_size": comp_ring_size,
            "comp_block": comp_block,
            "comp_eps": comp_eps.bitcast(fx.Float32),
            "comp_keps": comp_keps.bitcast(fx.Float32),
        }
    flayout = {n: layout[n] for n in front_scratch(s, Dims(tp))}
    c = mb_front.front_context(fkey, lds.front.peek(), fargs, scratch, tag, flayout)
    if const_expr(key.comp):
        for region in ("cpart", "cprdy"):
            c[region] = scratch + fx.Int64(layout[region][0])
    if const_expr(key.iw_split):
        for region in ("iwp", "iwr"):
            c[region] = scratch + fx.Int64(layout[region][0])
    _patch(dual, c, (*flayout, "cprdy", "iwr"))
    if const_expr(k12_index):
        assert key.iq and not key.tok_par, key
        for region in index_query.k12_scratch(s):
            c[region] = scratch + fx.Int64(layout[region][0])
    c["index"] = key.index
    if const_expr(key.iq):
        c["iq_chains"] = index_query.iq_chains(s)
    if const_expr(key.timeline):
        c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
    amb = Mailbox(tag)
    tid = fx.thread_idx.x
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "red": sl.red.ptr,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "args": {
            "res_in": res_in,
            "pend": pend,
            "post_in": post_in,
            "comb_in": comb_in,
            "pre_in": pre_in,
            "hc_fn": hc_fn,
            "hc_scale": hc_scale,
            "hc_base": hc_base,
            "norm_w": attn_w,
            "res_out": res_out,
            "post_out": post_out,
            "comb_out": comb_out,
            "pre_out": pre_out,
            # DSpark's capture of this layer: its streams' mean (0: none), rows
            # ``aux_stride`` elements apart (a column block of the packed captures)
            "aux_out": aux_out,
            "aux_stride": aux_stride,
        },
        "d": StageDims(tp),
        # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
        "sgl": True,
        "fold": key.fold,
        # fold and collapse in registers (``seam.slice_direct``)
        "direct": True,
        # before own_view moves the row arguments
        "aux_on": aux_out != 0,
    }
    for region in ("lin", "pmix"):
        ca[region] = sreg(scratch, layout[region][0], region)
    _patch(dual, ca, ("lin", "pmix"))
    sx8 = slice_x8(own_n, key.fold, key.index)
    if const_expr(sx8):
        ca |= {
            "slice_x8": True,
            "x8g": c["x8g"],
            "x8gs": c["x8gs"],
            # the front's mailbox: X8G / X8GS are its regions (raw addresses)
            "x8_put": c["mb"].put,
            "x8_put_words": c["mb"].put_words,
            "x8_code": moe.vllm_mx_code,
        }
    t0 = 0
    comp_halo = None
    if const_expr(key.tok_par):
        t0 = rank * own_n
        ca = own_view(ca, t0, own_n)
        ca["rank"] = rank
        par = fx.Int64(ep & 1) * fx.Int64(half)
        bases = [b + par for b in peer_bases(peers, tp)]
        pl = peer_offsets(s, tp)
        mb_front.token_par_context(c, own_n, t0, rank, bases, sym + par, pl)
        if const_expr(key.comp):
            regions = ("crg", "cpg", "cig")
            c["comp_dsts"] = {r: [preg(b, pl[r], r) for b in bases] for r in regions}
            c["comp_srcs"] = {r: preg(sym + par, pl[r], r) for r in regions}
            if const_expr(own_n % key.comp != 0):
                # a request split across ranks: its first row here pairs with the row
                # before it, whose normed input its owner pushed to NBG
                comp_halo = {
                    "src": preg(sym + par, pl["nbg"], "nbg"),
                    "row": fx.Int32(fx.max(fx.Int32(t0) - 1, fx.Int32(0))),
                    "need": (fx.Int32(t0) % key.comp) != 0,
                }

    def seam_slice():
        stamp(c, 32)
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            seam.stage_slice(ca, task)
        gpu.barrier()
        stamp(c, 33)

    def overlap_slice(issue, ops):
        # A CTA owns at most one slice (first_task(bid, 0) == bid). Its fold
        # and mix inputs take priority; only immutable weights move up, not
        # the X8G/GS poll or any use of the seam's aliased LDS.
        assert SLICES <= BLOCKS and sx8
        stamp(c, 32)
        if bid < SLICES:
            pre = seam.slice_prefetch(ca, bid)
            ops = issue()
            seam.stage_slice(ca, bid, pre)
            gpu.barrier()
            stamp(c, 33)
        else:
            # CTA-uniform split: keep non-slice loads past the barrier as in R.
            gpu.barrier()
            stamp(c, 33)
            ops = issue()
        return ops

    tagged = x8_tagged(own_n, bool(key.comp))

    def store(t, col, ys, live):
        store_x8(c, t, col, ys, live, tagged)
        if const_expr(key.index):
            # the normed input, SGLang's compressor and indexer's input
            store_normed(normed_out, plus(t0, t), col, ys, live)
            if const_expr(key.tok_par):
                push_bf_row(ca, bases, pl["nbg"], plus(t0, t), col, ys, live)

    def seam_norm():
        # ``slice_x8``: the slices put X8G themselves
        if const_expr(not sx8):
            for t in range(first_task(bid, NORM0), own_n, BLOCKS):
                seam.stage_norm(ca, t, store)
                if const_expr(not tagged or key.index):
                    # XRDY: wqkv_a's wait on plain X8, the index's on normed rows
                    publish_x8(c, t)
            gpu.barrier()
        stamp(c, 34)

    def seam_gate():
        # only K2 reads the mixes, so they fill q's wait; the gate's LDS aliases the front's
        gpu.barrier()
        for t in range(first_task(bid, GATE0), own_n, BLOCKS):
            seam.stage_gate(ca, t)
        if const_expr(key.iq):
            # the head weights fill the same wait: the wqkv's LDS is free by now
            if const_expr(key.iw_split):
                index_query.run_iw_split(c, c["args"], own_n, IWS0, t0)
            else:
                index_query.run_iw(c, c["args"], own_n, IW0, c["xl"], t0, iw_push())
        if const_expr(key.comp):
            # read past this launch only: the GEMM fills q's wait too
            compressor.run_gemm(c, c["args"], own_n, t0, 0, early["comp_w"], comp_halo)
            # the rows' wk operands in flight through wq_b
            early["wk"] = (
                compressor.wk_weights(c, c["args"], FIN0, NFIN) if key.comp_k else None
            )
            if const_expr(key.tok_par):
                # the tail waits on the gathers: the rows (and their pushes)
                # here, where the CTAs past the qkv's wait on q longest
                finish()
        if const_expr(key.delay_slot == 1):
            spin_ctas(bid, key.delay_base, key.delay_n, key.delay_us)

    def iw_push():
        """Token parallel: a head pair on to the other ranks' IWG."""
        cp = {"put_bf": amb.put_bf, "rank": rank, "d": ca["d"]}
        return (
            (
                lambda row, h, w0, w1: push_head_pair(
                    cp, bases, pl["iwg"], row, h, [w0, w1]
                )
            )
            if key.tok_par
            else None
        )

    def finish():
        compressor.run_finish(
            c, c["args"], own_n, t0, FIN0, NFIN, key.comp, early["wk"]
        )

    def tail():
        if const_expr(key.iw_split):
            index_query.run_iw_reduce(
                c, c["args"], own_n, RED0, BLOCKS - RED0, t0, iw_push()
            )
        if const_expr(key.comp and not key.tok_par):
            # past their wq_b, which every CTA runs: the rows wait on the GEMM
            finish()
        if const_expr(key.delay_slot == 2):
            spin_ctas(bid, key.delay_base, key.delay_n, key.delay_us)

    early = {}

    def prefetch(seen):
        if const_expr(seen is None):
            early["w"] = compressor.gemm_weights(c, c["args"], 0)
        else:
            rows = None
            if const_expr(seen):
                rows = compressor.gemm_rows(c, c["args"], 0, own_n, t0, comp_halo)
            early["comp_w"] = (early["w"], rows)

    overlap = overlap_split_weights(key)
    c["qp"] = key.qp
    mb_front.run_front(
        c,
        fkey,
        bid,
        x8_given=True,
        before_wqkv=None if overlap else seam_slice,
        overlap_slice=overlap_slice if overlap else None,
        after_wqkv=seam_norm,
        before_wqb=seam_gate,
        after_wqb=tail if key.comp or key.iw_split or key.delay_slot == 2 else None,
        prefetch=prefetch if key.comp else None,
        # past the slices, norms and gates where the grid has room: a slice CTA
        # issues its weights after its slice, and the norms' publish (vmcnt(0))
        # waited for them to land
        qkv_first=QKV0,
    )
    if const_expr(key.tok_par):
        # K1's outputs hold every row: copy in the rows the other ranks computed
        own = sym + par
        for t in range(first_task(bid, 0), s, BLOCKS):
            if t // own_n != rank:
                mb_front.record_from(c, preg(own, pl["kg"], "kg"), t)
                if const_expr(key.index):
                    gather_row(ca, preg(own, pl["nbg"], "nbg"), t, normed_out)
                    mb_front.qr_from(c, preg(own, pl["qrg"], "qrg"), t)
                if const_expr(key.iq):
                    index_query.iw_from(c, preg(own, pl["iwg"], "iwg"), t)
        if const_expr(key.comp):
            # the other ranks' compressor rows, on CTAs past the copies above
            for t in range(first_task(bid, COMP_FROM0), s, BLOCKS):
                if t // own_n != rank:
                    compressor.comp_from(c, c["args"], t, key.comp_k)
    stamp(c, 40)


def _k1_seam_lds(s: int):
    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, s * seam.KT, 16]
        fl: fx.Array[fx.Float32, seam.MIX * seam.KT, 16]

    return SeamLds


def build_mono_k1(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    ntable = numa_table(s, tp, **route_of(key)) if key.numa else None
    fkey = _front_key(key)
    FrontLds = mb_front.front_lds(s, Dims(tp))
    ctas = k1_ctas(s, tp, key.tok_par, key.iq)
    own_n, NORM0, GATE0 = ctas["own_n"], ctas["NORM0"], ctas["GATE0"]
    assert GATE0 + own_n <= BLOCKS

    SeamLds = _k1_seam_lds(s)

    @fx.union
    class K1Lds:
        seam: SeamLds  # type: ignore[valid-type]
        front: FrontLds  # type: ignore[valid-type]

    # the index query here (``index_query``) only where it is reproduced
    assert not key.iq or (key.index and index_query.fused(s, key.tok_par)), key
    IW0, QKV0 = ctas["IW0"], ctas["QKV0"]
    # the compressor's GEMM on CTAs 0 .., its rows' finish on the CTAs past the qkv's
    FIN0 = ctas["FIN0"]
    NFIN = BLOCKS - FIN0
    # token parallel: the other ranks' compressor rows past the window copies' CTAs
    COMP_FROM0 = 2 * MAX_TOKENS
    assert not key.comp or (key.index and comp_fits(s, tp, key.tok_par, key.iq)), key
    # a request split across ranks: the halo row must fit the GEMM's tiles
    assert (
        not key.comp or not key.tok_par or own_n % key.comp == 0 or own_n % 16 != 0
    ), key
    assert not key.iw_split or (key.iq and iw_split_fits(s, tp, key.tok_par)), key
    IWS0, RED0 = ctas["IWS0"], ctas["RED0"]
    name = kernel_symbol(
        "dsv41_d2_k1",
        mhcreg=1,
        qp=key.qp,
        s=s,
        tp=tp,
        kt=key.kt,
        f=key.fold,
        i=key.index,
        **({"q": 1} if key.iq else {}),
        **_variant(key),
    )
    keyed = key_tuple(key, SOURCES)
    half = peer_half_bytes(tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        comp_w: Int64,
        comp_nw: Int64,
        comp_freqs: Int64,
        comp_req: Int64,
        comp_loc: Int64,
        comp_iloc: Int64,
        comp_ring: Int64,
        comp_pool: Int64,
        comp_pool_stride: Int64,
        comp_wk: Int64,
        comp_kn: Int64,
        comp_ipay: Int64,
        comp_iscale: Int64,
        comp_loc_words: Int32,
        comp_ring_size: Int32,
        comp_block: Int32,
        comp_eps: Int32,
        comp_keps: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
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
            lds = fx.SharedAllocator().allocate(K1Lds)
            k1_body(
                key,
                lds,
                {
                    "res_in": res_in,
                    "pend": pend,
                    "post_in": post_in,
                    "comb_in": comb_in,
                    "pre_in": pre_in,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "attn_w": attn_w,
                    "res_out": res_out,
                    "aux_out": aux_out,
                    "aux_stride": aux_stride,
                    "post_out": post_out,
                    "comb_out": comb_out,
                    "pre_out": pre_out,
                    "wqkv": wqkv,
                    "wqkv_s": wqkv_s,
                    "qn_w": qn_w,
                    "kvn_w": kvn_w,
                    "wqb": wqb,
                    "wqb_s": wqb_s,
                    "cos_sin": cos_sin,
                    "pos": pos,
                    "slot": slot,
                    "slot_words": slot_words,
                    "swa": swa,
                    "swa_stride": swa_stride,
                    "swa_block": swa_block,
                    "swa_idx": swa_idx,
                    "swa_lens": swa_lens,
                    "topk": topk,
                    "topk_lens": topk_lens,
                    "kt": kt,
                    "klen": klen,
                    "q": q,
                    "normed_out": normed_out,
                    "qr_out": qr_out,
                    "iq_w": iq_w,
                    "iq_ws": iq_ws,
                    "iw_w": iw_w,
                    "iw_scale": iw_scale,
                    "num_pos": num_pos,
                    "iq_out": iq_out,
                    "iqs_out": iqs_out,
                    "iw_out": iw_out,
                    "comp_w": comp_w,
                    "comp_nw": comp_nw,
                    "comp_freqs": comp_freqs,
                    "comp_req": comp_req,
                    "comp_loc": comp_loc,
                    "comp_iloc": comp_iloc,
                    "comp_ring": comp_ring,
                    "comp_pool": comp_pool,
                    "comp_pool_stride": comp_pool_stride,
                    "comp_wk": comp_wk,
                    "comp_kn": comp_kn,
                    "comp_ipay": comp_ipay,
                    "comp_iscale": comp_iscale,
                    "comp_loc_words": comp_loc_words,
                    "comp_ring_size": comp_ring_size,
                    "comp_block": comp_block,
                    "comp_eps": comp_eps,
                    "comp_keps": comp_keps,
                    "scratch": scratch,
                    "sym": sym,
                    "peers": peers,
                    "rank": rank,
                    "epoch": epoch,
                },
            )

    @flyc.jit
    def launch(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        comp_w: Int64,
        comp_nw: Int64,
        comp_freqs: Int64,
        comp_req: Int64,
        comp_loc: Int64,
        comp_iloc: Int64,
        comp_ring: Int64,
        comp_pool: Int64,
        comp_pool_stride: Int64,
        comp_wk: Int64,
        comp_kn: Int64,
        comp_ipay: Int64,
        comp_iscale: Int64,
        comp_loc_words: Int32,
        comp_ring_size: Int32,
        comp_block: Int32,
        comp_eps: Int32,
        comp_keps: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            res_in,
            pend,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            attn_w,
            res_out,
            aux_out,
            aux_stride,
            post_out,
            comb_out,
            pre_out,
            wqkv,
            wqkv_s,
            qn_w,
            kvn_w,
            wqb,
            wqb_s,
            cos_sin,
            pos,
            slot,
            slot_words,
            swa,
            swa_stride,
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            kt,
            klen,
            q,
            normed_out,
            qr_out,
            iq_w,
            iq_ws,
            iw_w,
            iw_scale,
            num_pos,
            iq_out,
            iqs_out,
            iw_out,
            comp_w,
            comp_nw,
            comp_freqs,
            comp_req,
            comp_loc,
            comp_iloc,
            comp_ring,
            comp_pool,
            comp_pool_stride,
            comp_wk,
            comp_kn,
            comp_ipay,
            comp_iscale,
            comp_loc_words,
            comp_ring_size,
            comp_block,
            comp_eps,
            comp_keps,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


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
def push_head_pair(c, bases, off, t, h, vs):
    """Row t's index head weights h, h + 1 to every other rank's IWG."""
    for p in range_constexpr(c["d"].tp):
        if c["rank"] != p:
            c["put_bf"](preg(bases[p], off, "iwg"), t * index_query.HEADS + h, vs)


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


# ---------------------------------------------------------------- K2


EX_HALF = 24 * 512 * 16  # [row, lane, (raw, tag, page, tag)] in a private PeerBuffer


@flyc.jit
def exchange_kt(ckt, t, rank, raw, peers, mine, calls):
    """The CTA for q's row sends r's same-offset row to q, before any wait."""
    assert guard.current() is not None
    tid = ckt["tid"]
    page = ckt["args"]["topk"]
    q = t // 6
    own = rank * 6 + t % 6
    src = own * 512 + tid
    dst = t * 512 + tid
    value = ld_i32(page, src)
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
        mb.put_words(out, 2 * src, [ld_i32(raw, src), value])
        wait_vmem()
        ((got, value),) = mb.poll([(inp, 2 * dst, 2)])
        bo.buffer_store(got, rsrc(raw), dst, cache_modifier=CM_DEV)
        bo.buffer_store(value, rsrc(page), dst, cache_modifier=CM_DEV)
        gpu.barrier()
        if tid == 0:
            bo.buffer_store(call, rsrc(calls), t, cache_modifier=CM_DEV)
    mb_front.stage_kt(ckt, t, value)


# ---------------------------------------------------------------- K12: K1 + K2 in one launch
