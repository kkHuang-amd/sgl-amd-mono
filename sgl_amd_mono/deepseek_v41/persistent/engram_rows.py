# SPDX-License-Identifier: Apache-2.0
"""Every Engram layer's shard rows of a step in one gather launch:
SGLang's ``engram_gather`` arithmetic (``_dequant_rows``) for up to two layers, reading each layer's ids
straight from ``hash_ids`` [T, hash layers, heads] (no transposed copy) into ``out`` [layers, T, heads, dim].

``peer_rows`` reads every row from the rank whose shard holds it,
through each rank's device tables mapped here once (``connect``), or from SGLang's per_node host table
(``shared``): the whole rows on every rank, no all-reduce."""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO, _dequant_rows
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.kernels.ops.quantization.fp8_bytes import fp8_loads_from_bytes

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/embeddings/engram_gather.py": (
        "_dequant_rows",
        "_dequant_rows(MXFP4)",
        "_dequant_rows(FP8_FROM_BYTES)",
        "_E8M0_ZERO",
    ),
    "kernels/ops/quantization/fp4_fake_quant.py": ("FP8_BLOCK_SIZE",),
    "kernels/ops/quantization/fp8_bytes.py": ("fp8_loads_from_bytes",),
    # the quant peer_rows repeats: wkv's input as aiter_mxfp8_blockscaled_linear quantizes it
    "kernels/ops/quantization/mxfp8_amd_gfx95.py": (
        "_mxfp8_quant_rows_kernel",
        "mxfp8_e4m3_quantize",
        "mxfp8_operand",
    ),
    # a device shard of the table (no host table, peer shards or offload), as connect reads it
    "srt/layers/engram.py": (
        "_table_ptrs",
        "row_start",
        "rows",
        "dim",
        "mxfp4",
        "_shared",
        "host_table",
        "peer",
        "_offload_backend",
        "weight",
        # hash_plan: the hasher's buffers, as its forward passes them to the kernel
        "EngramHasher",
        "_cuda_kernels",
        "history",
        "token_map",
        "multipliers",
        "primes",
        "offsets",
        "pad_id",
        "image_token_id",
        "max_ngram_size",
    ),
    # the kernel _lookbacks / _hash_id / _commit_kernel repeat (decode and static verify)
    "kernels/ops/embeddings/engram_hash.py": (
        "_engram_hash_kernel",
        "MODE_DECODE",
        "MODE_VERIFY",
        "engram_hash_ids_and_commit",
        "engram_hash_ids_and_commit(out_cache_loc)",
    ),
    "srt/managers/req_types.py": ("MM_PAD_SHIFT_VALUE",),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "positions",
        "req_pool_indices",
        "out_cache_loc",
        "ragged_verify_layout",
        "spec_info",
    ),
    "srt/model_executor/forward_mode.py": ("is_decode", "is_target_verify", "is_idle"),
    "srt/speculative/*.py": ("draft_token_num",),
}


MAX_LAYERS = 2

_sglang_dequant_rows = _dequant_rows


@triton.jit
def _dequant_rows(  # noqa: F811
    w_base, s_base, row, offs, mask, DIM: tl.constexpr, BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr, MXFP4: tl.constexpr,
):  # fmt: skip
    # SGLang's rows, e4m3 loaded as FP8: FP8_FROM_BYTES False, as its _engram_gather_kernel
    # passes it. Every kernel here and in native/tb_meta.py calls this one; _check_fp8_loads
    # holds the choice against SGLang's own at each launch.
    return _sglang_dequant_rows(
        w_base, s_base, row, offs, mask, DIM, BLK, E8M0_ZERO, MXFP4, False
    )


def _check_fp8_loads() -> None:
    """SGLang's ``engram_gather`` launches its byte-decoding kernel where this is True (CUDA
    before SM89, never on HIP); these kernels have the FP8 loads only."""
    assert not fp8_loads_from_bytes(), (
        "SGLang decodes Engram's e4m3 rows from bytes here"
    )


@triton.jit
def _layer_rows(H, hs0, hs1, hs2, t, c, j, W, S, LO, HI, OUT, row, DIM: tl.constexpr, BLK: tl.constexpr,
                E8M0_ZERO: tl.constexpr, MX: tl.constexpr):  # fmt: skip
    idx = tl.load(H + t * hs0 + c * hs1 + j * hs2).to(tl.int64)
    owned = (idx >= LO) & (idx < HI)
    local = tl.where(owned, idx - LO, 0)
    offs = tl.arange(0, DIM)
    vals = _dequant_rows(
        W.to(tl.int64), S.to(tl.int64), local, offs, owned, DIM, BLK, E8M0_ZERO, MX
    )
    tl.store(OUT + row * DIM + offs, tl.where(owned, vals, 0.0).to(tl.bfloat16))


@triton.jit
def _engram_rows_kernel(
    H, hs0, hs1, hs2, T, HEADS,
    W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1, C1, OUT,
    DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr, MX0: tl.constexpr, MX1: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    per = T * HEADS
    k = pid // per
    r = pid % per
    t, j = r // HEADS, r % HEADS
    if k == 0:
        _layer_rows(
            H,
            hs0,
            hs1,
            hs2,
            t,
            C0,
            j,
            W0,
            S0,
            LO0,
            HI0,
            OUT,
            pid,
            DIM,
            BLK,
            E8M0_ZERO,
            MX0,
        )
    else:
        _layer_rows(
            H,
            hs0,
            hs1,
            hs2,
            t,
            C1,
            j,
            W1,
            S1,
            LO1,
            HI1,
            OUT,
            pid,
            DIM,
            BLK,
            E8M0_ZERO,
            MX1,
        )


def engram_rows(
    hash_ids: torch.Tensor, layers: list, out: torch.Tensor, block_size: int
) -> None:
    """``layers``: (hash index, embed) per Engram layer (at most MAX_LAYERS); ``out`` [layers, T, heads, dim]
    bf16 contiguous gets each layer's rows of this rank's shard (zeros elsewhere)."""
    assert (
        1 <= len(layers) <= MAX_LAYERS
        and out.is_contiguous()
        and out.dtype == torch.bfloat16
    )
    t, _, heads = hash_ids.shape
    dim = out.shape[-1]
    args = []
    mx = []
    for c, embed in layers + layers[-1:] * (MAX_LAYERS - len(layers)):
        w, s = embed._table_ptrs()
        args += [w, s, embed.row_start, embed.row_start + embed.rows, c]
        mx.append(bool(getattr(embed, "mxfp4", False)))
    n = len(layers) * t * heads
    if n:
        _check_fp8_loads()
        _engram_rows_kernel[(n,)](
            hash_ids, hash_ids.stride(0), hash_ids.stride(1), hash_ids.stride(2), t, heads, *args, out,
            DIM=dim, BLK=block_size, E8M0_ZERO=_E8M0_ZERO, MX0=mx[0], MX1=mx[1],
        )  # fmt: skip


class PeerTables:
    """Every Engram layer's shards on every rank: ``tab`` [layers, 4, ranks] int64 holds each
    rank's first row, its end, and its row and E8M0 scale bases biased by the first row, so a
    global id addresses them (the bases of the other ranks are IPC mappings)."""

    def __init__(self, tab: torch.Tensor, hash_index: list, dim: int, mxfp4: bool):
        self.tab, self.hash_index, self.dim, self.mxfp4 = tab, hash_index, dim, mxfp4
        self.world = tab.shape[-1]


def _local_shards(engrams: list):
    """This rank's (row_start, rows, (base index, offset) of the rows and of the scales) a
    layer and the IPC handles of the bases, or a reason the tables cannot be mapped."""
    from sgl_amd_mono.common.peer import allocation_base, export_handle

    embeds = [e.embed for e in engrams]
    if not embeds or len(embeds) > MAX_LAYERS:
        return f"{len(embeds)} Engram layers"
    for b in embeds:
        if b._shared or getattr(b, "host_table", None) is not None:
            return "a host table"
        if getattr(b, "peer", None) is not None or getattr(b, "_offload_backend", None):
            return "SGLang's peer shards or offload"
        if b.dim != embeds[0].dim or bool(getattr(b, "mxfp4", False)) != bool(
            getattr(embeds[0], "mxfp4", False)
        ):
            return "layers of different tables"
    bases, layers = [], []
    for b in embeds:
        at = []
        for ptr in b._table_ptrs():
            base = allocation_base(ptr)
            if base not in bases:
                bases.append(base)
            at.append((bases.index(base), ptr - base))
        layers.append((int(b.row_start), int(b.rows), *at))
    return layers, [export_handle(base) for base in bases], bases


def connect(engrams: list, group, rank: int, world: int, device) -> PeerTables | None:
    """Collective over the TP group (``group`` its CPU group): map every rank's table
    allocations of every Engram layer here. None on every rank where any rank refuses."""
    from sgl_amd_mono.common.peer import open_handle

    try:
        mine = _local_shards(engrams)
    except RuntimeError as err:
        mine = f"{type(err).__name__}: {err}"
    every = [None] * world
    dist.all_gather_object(every, mine, group=group)
    refused = [r for r, m in enumerate(every) if isinstance(m, str)]
    if refused:
        return None
    bases, failure = [], None
    try:
        for r, (_, handles, own) in enumerate(every):
            bases.append(own if r == rank else [open_handle(h) for h in handles])
    except RuntimeError as err:  # every rank must still reach the agreement
        failure = err
    ok = torch.tensor([int(failure is None)], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if not ok.item():
        return None
    return tables(engrams, [m[0] for m in every], bases, device)


def shared(engrams: list, device) -> PeerTables | None:
    """SGLang's per_node host tables (``_shared``: every row of every layer mapped in this
    process): one owner of all rows, no collective. None where a layer is not one."""
    embeds = [e.embed for e in engrams]
    if not embeds or len(embeds) > MAX_LAYERS or not all(b._shared for b in embeds):
        return None
    b0 = embeds[0]
    if any(
        b.dim != b0.dim
        or bool(getattr(b, "mxfp4", False)) != bool(getattr(b0, "mxfp4", False))
        for b in embeds
    ):
        return None
    tab = torch.zeros(len(embeds), 4, 1, dtype=torch.int64)
    for k, b in enumerate(embeds):
        w, s = b._table_ptrs()
        tab[k, :, 0] = torch.tensor([0, b.weight.shape[0], w, s])
    return PeerTables(
        tab.to(device), [e.layer_hash_index for e in engrams], int(b0.dim),
        bool(getattr(b0, "mxfp4", False)),
    )  # fmt: skip


def tables(engrams: list, shards: list, bases: list, device) -> PeerTables:
    """PeerTables from each rank's ``_local_shards`` layers and its bases as mapped here."""
    b0 = engrams[0].embed
    dim, mxfp4 = int(b0.dim), bool(getattr(b0, "mxfp4", False))
    row_bytes, scales = (dim // 2 if mxfp4 else dim), dim // FP8_BLOCK_SIZE
    tab = torch.zeros(len(engrams), 4, len(shards), dtype=torch.int64)
    for r, layers in enumerate(shards):
        for k, (start, rows, (wi, wo), (si, so)) in enumerate(layers):
            tab[k, 0, r], tab[k, 1, r] = start, start + rows
            tab[k, 2, r] = bases[r][wi] + wo - start * row_bytes
            tab[k, 3, r] = bases[r][si] + so - start * scales
    return PeerTables(tab.to(device), [e.layer_hash_index for e in engrams], dim, mxfp4)


@triton.jit
def _owner(TAB, k, idx, WORLD: tl.constexpr):
    """(owned, biased row base, biased scale base) of global row ``idx`` of layer ``k``."""
    at = TAB + k * 4 * WORLD
    owned = idx != idx
    wb = idx * 0
    sb = idx * 0
    for r in tl.static_range(WORLD):
        mine = (idx >= tl.load(at + r)) & (idx < tl.load(at + WORLD + r))
        owned = owned | mine
        wb = tl.where(mine, tl.load(at + 2 * WORLD + r), wb)
        sb = tl.where(mine, tl.load(at + 3 * WORLD + r), sb)
    return owned, wb, sb


@triton.jit
def _lookbacks(IDS, POS, SLOTS, HIST, t, image_token_id, mm_pad_shift,
               VB: tl.constexpr, N: tl.constexpr, HAS_IMAGE: tl.constexpr):  # fmt: skip
    """SGLang _engram_hash_kernel's predecessors of token ``t`` (a decode step: VB 1, a
    static verify step: VB its block), history by request slot: (tok [N], blocked [N],
    history row)."""
    r = t // VB
    off = t - r * VB
    hrow = tl.load(SLOTS + r).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int32)
    s = tl.arange(0, N)
    from_batch = tl.load(IDS + tl.maximum(t - s, 0)).to(tl.int64)
    hcol = tl.minimum(tl.maximum(N - 2 - (s - off - 1), 0), N - 2)
    from_hist = tl.load(HIST + hrow * (N - 1) + hcol).to(tl.int64)
    tok = tl.where(s <= off, from_batch, from_hist)
    blk = pos < s
    if HAS_IMAGE:
        tok = tl.where(tok >= mm_pad_shift, image_token_id, tok)
        blk = blk | (tok == image_token_id)
    blocked = tl.cumsum(blk.to(tl.int32), axis=0) > 0
    return tok, blocked, hrow


@triton.jit
def _hash_id(IDS, POS, SLOTS, HIST, TMAP, MULT, PRIMES, OFFS, t, c, j, pad_id,
             image_token_id, mm_pad_shift, VB: tl.constexpr, N: tl.constexpr,
             HH: tl.constexpr, HAS_IMAGE: tl.constexpr):  # fmt: skip
    """Hash id of column ``j`` (an (n-gram, head) pair) of hash layer ``c`` for token ``t``:
    SGLang _engram_hash_kernel's integer ops for that column."""
    COLS: tl.constexpr = (N - 1) * HH
    tok, blocked, _ = _lookbacks(
        IDS, POS, SLOTS, HIST, t, image_token_id, mm_pad_shift, VB, N, HAS_IMAGE
    )
    s = tl.arange(0, N)
    mapped = tl.load(TMAP + tok).to(tl.int64)
    comp = tl.where(blocked, pad_id, mapped)
    prod = comp * tl.load(MULT + c * N + s)
    i = j // HH + 1
    rolling = tl.xor_sum(tl.where(s <= i, prod, 0), axis=0)
    return rolling % tl.load(PRIMES + c * COLS + j) + tl.load(OFFS + c * COLS + j)


@triton.jit
def _commit_kernel(IDS, POS, SLOTS, HIST, OUT_LOC, num_tokens, image_token_id, mm_pad_shift,
                   N: tl.constexpr, HAS_IMAGE: tl.constexpr, BLOCK_T: tl.constexpr):  # fmt: skip
    # SGLang _engram_hash_kernel's COMMIT of a decode step, after the rows launch read
    # the history: each live token and its n - 2 newest predecessors, oldest first
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    real = t < num_tokens
    hrow = tl.load(SLOTS + t, mask=real, other=0).to(tl.int64)
    t2 = t[:, None]
    s = tl.arange(0, N)[None, :]
    real2 = real[:, None] & (s >= 0)
    from_batch = tl.load(IDS + tl.maximum(t2 - s, 0), mask=real2, other=0).to(tl.int64)
    hcol = tl.minimum(tl.maximum(N - 2 - (s - 1), 0), N - 2)
    from_hist = tl.load(HIST + hrow[:, None] * (N - 1) + hcol, mask=real2, other=0).to(
        tl.int64
    )
    tok = tl.where(s <= 0, from_batch, from_hist)
    tok = tl.where(real2, tok, 0)
    if HAS_IMAGE:
        tok = tl.where(tok >= mm_pad_shift, image_token_id, tok)
    live = tl.load(OUT_LOC + t, mask=real, other=0) != 0
    cmask = real2 & live[:, None] & (s <= N - 2)
    tl.store(HIST + hrow[:, None] * (N - 1) + (N - 2 - s), tok.to(tl.int32), mask=cmask)


class HashPlan:
    """A step's hash inputs for ``peer_rows`` (``hash_plan``); ``out_loc`` a decode step's
    (its history commit, ``commit_history``), None on a static verify step (no commit)."""

    def __init__(self, hasher, input_ids, positions, slots, block, out_loc):
        self.ids, self.pos, self.slots, self.block = input_ids, positions, slots, block
        self.hist, self.out_loc = hasher.history, out_loc
        self.tmap, self.mult = hasher.token_map, hasher.multipliers
        self.primes, self.offs = hasher.primes, hasher.offsets
        self.pad_id, self.image = int(hasher.pad_id), hasher.image_token_id
        self.n, self.heads = hasher.multipliers.shape[1], hasher.primes.shape[-1]
        self.cols = self.offs.shape[1]


def hash_plan(hasher, input_ids: torch.Tensor, forward_batch) -> HashPlan | None:
    """The hash of a decode or static
    verify step for the rows launch, as ROCm/ATOM hashes (history read only, a decode
    step's commit after); None keeps SGLang's hasher (other modes, other hashers)."""
    from sglang.srt.layers.engram import EngramHasher, _cuda_kernels

    if type(hasher) is not EngramHasher:
        return None
    t = input_ids.shape[0]
    mode = forward_batch.forward_mode
    hist = hasher.history
    if t == 0 or mode.is_idle() or hist is None or not _cuda_kernels(input_ids):
        return None
    slots, pos = forward_batch.req_pool_indices, forward_batch.positions
    out_loc = None
    if mode.is_decode():
        block, out_loc = 1, forward_batch.out_cache_loc
        if out_loc is None or out_loc.shape[0] != t or not out_loc.is_contiguous():
            return None
    elif mode.is_target_verify() and forward_batch.ragged_verify_layout is None:
        block = int(forward_batch.spec_info.draft_token_num)
    else:
        return None
    L, n = hasher.multipliers.shape
    heads = hasher.primes.shape[-1]
    if not (
        t == slots.shape[0] * block
        and n == hasher.max_ngram_size
        and n & (n - 1) == 0
        and heads & (heads - 1) == 0
        and tuple(hasher.primes.shape) == (L, n - 1, heads)
        and tuple(hasher.offsets.shape) == (L, (n - 1) * heads)
        and tuple(hist.shape[1:]) == (n - 1,)
        and hist.is_contiguous()
        and all(x.is_contiguous() for x in (input_ids, pos, slots))
    ):
        return None
    return HashPlan(hasher, input_ids, pos, slots, block, out_loc)


def commit_history(plan: HashPlan) -> None:
    """A decode step's history commit (``engram_hash_ids_and_commit``'s), after the rows."""
    from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

    t = plan.ids.shape[0]
    if plan.out_loc is None or not t:
        return
    block_t = 32
    _commit_kernel[(triton.cdiv(t, block_t),)](
        plan.ids, plan.pos, plan.slots, plan.hist, plan.out_loc, t,
        plan.image if plan.image is not None else -1, MM_PAD_SHIFT_VALUE,
        N=plan.n, HAS_IMAGE=plan.image is not None, BLOCK_T=block_t, num_warps=4,
    )  # fmt: skip


@triton.jit
def _peer_rows_kernel(
    H, hs0, hs1, hs2, T, HEADS, C0, C1, TAB, OUT, XQ, XS,
    IDS, POS, SLOTS, HIST, TMAP, MULT, PRIMES, OFFS, IDS_OUT, pad_id, image_token_id,
    mm_pad_shift,
    DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr, MX: tl.constexpr,
    WORLD: tl.constexpr, ROWS: tl.constexpr, QUANT: tl.constexpr, HASH: tl.constexpr,
    VB: tl.constexpr, N: tl.constexpr, HH: tl.constexpr, HAS_IMAGE: tl.constexpr,
    WRITE_IDS: tl.constexpr,
):  # fmt: skip
    # a (layer, token, column) row a program, from the rank that owns it: the owner's
    # bits, as SGLang's full-table gather (and its integer all-reduce) leave them
    pid = tl.program_id(0).to(tl.int64)
    per = T * HEADS
    k = pid // per
    r = pid % per
    t, j = r // HEADS, r % HEADS
    c = tl.where(k == 0, C0, C1)
    if HASH:
        idx = _hash_id(
            IDS, POS, SLOTS, HIST, TMAP, MULT, PRIMES, OFFS, t, c, j, pad_id,
            image_token_id, mm_pad_shift, VB, N, HH, HAS_IMAGE,
        ).to(tl.int64)  # fmt: skip
    else:
        idx = tl.load(H + t * hs0 + c * hs1 + j * hs2).to(tl.int64)
    if WRITE_IDS:
        tl.store(IDS_OUT + pid, idx)
    owned, wb, sb = _owner(TAB, k, idx, WORLD)
    offs = tl.arange(0, DIM)
    vals = _dequant_rows(wb, sb, idx, offs, owned, DIM, BLK, E8M0_ZERO, MX)
    row = tl.where(owned, vals, 0.0).to(tl.bfloat16)
    if ROWS:
        tl.store(OUT + pid * DIM + offs, row)
    if QUANT:
        # _mxfp8_quant_rows_kernel's groups of 32 on the bf16 row (wkv's input)
        xg = tl.reshape(row.to(tl.float32), (DIM // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-30)
        scale_biased = tl.ceil(tl.log2(amax / 448.0)) + 127.0
        scale_biased = tl.minimum(tl.maximum(scale_biased, 0.0), 254.0)
        descale = tl.exp2(scale_biased - 127.0)
        xq = tl.clamp(xg / descale[:, None], -448.0, 448.0).to(XQ.dtype.element_ty)
        tl.store(XQ + pid * DIM + offs, tl.reshape(xq, (DIM,)))
        tl.store(
            XS + pid * (DIM // 32) + tl.arange(0, DIM // 32), scale_biased.to(tl.uint8)
        )


def quant_fits(heads: int, dim: int) -> bool:
    """Whether wkv's [T, heads dim] input is quantized by ``_mxfp8_quant_rows_kernel``
    (``mxfp8_e4m3_quantize``'s 256-column tiles), whose arithmetic ``peer_rows`` repeats."""
    return dim % 32 == 0 and heads * dim % 256 == 0


def peer_rows(
    hash_ids: torch.Tensor | None,
    tables: PeerTables,
    out: torch.Tensor | None,
    block_size: int,
    quant: tuple | None = None,
    hashed: HashPlan | None = None,
    ids_out: torch.Tensor | None = None,
) -> None:
    """Every Engram layer's rows of ``hash_ids`` [T, hash layers, heads] (or, with
    ``hashed``, of the ids the launch hashes itself), each from its owner's shard: bf16
    into ``out`` [layers, T, heads, dim] (contiguous), and with ``quant`` = (fp8 e4m3
    [layers T, heads dim], E8M0 uint8 [layers T, heads dim / 32]) their MXFP8 bits as
    ``mxfp8_e4m3_quantize`` gives them. ``ids_out`` [layers, T, heads] int64: the ids
    read (a check's). A decode step's history commit is ``commit_history``, after."""
    from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

    layers = len(tables.hash_index)
    if hashed is not None:
        t, heads = hashed.ids.shape[0], hashed.cols
    else:
        t, _, heads = hash_ids.shape
    dim = tables.dim
    assert block_size == FP8_BLOCK_SIZE and (out is not None or quant is not None)
    assert out is None or (
        out.is_contiguous()
        and out.dtype == torch.bfloat16
        and tuple(out.shape) == (layers, t, heads, dim)
    )
    xq = xs = out
    if quant is not None:
        xq, xs = quant
        assert quant_fits(heads, dim)
        assert xq.is_contiguous() and xq.dtype == torch.float8_e4m3fn
        assert xs.is_contiguous() and xs.dtype == torch.uint8
        assert tuple(xq.shape) == (layers * t, heads * dim)
        assert tuple(xs.shape) == (layers * t, heads * dim // 32)
    assert ids_out is None or (
        ids_out.is_contiguous() and tuple(ids_out.shape) == (layers, t, heads)
    )
    c = tables.hash_index + tables.hash_index[-1:] * (MAX_LAYERS - layers)
    n = layers * t * heads
    h = hashed
    if h is not None:
        hash_ids = h.ids  # unread pointer slots under HASH
        hash_args = (h.ids, h.pos, h.slots, h.hist, h.tmap, h.mult, h.primes, h.offs)
        hash_consts = dict(VB=h.block, N=h.n, HH=h.heads, HAS_IMAGE=h.image is not None)
        scalars = (h.pad_id, h.image if h.image is not None else -1, MM_PAD_SHIFT_VALUE)
    else:
        hash_args = (hash_ids,) * 8
        hash_consts = dict(VB=1, N=1, HH=1, HAS_IMAGE=False)
        scalars = (0, -1, 0)
    strides = (0, 0, 0) if h is not None else hash_ids.stride()
    if n:
        _check_fp8_loads()
        _peer_rows_kernel[(n,)](
            hash_ids, *strides, t, heads,
            c[0], c[1], tables.tab, out if out is not None else xq, xq, xs,
            *hash_args, ids_out if ids_out is not None else xq, *scalars,
            DIM=dim, BLK=block_size, E8M0_ZERO=_E8M0_ZERO, MX=tables.mxfp4,
            WORLD=tables.world, ROWS=out is not None, QUANT=quant is not None,
            HASH=h is not None, WRITE_IDS=ids_out is not None, **hash_consts,
        )  # fmt: skip
