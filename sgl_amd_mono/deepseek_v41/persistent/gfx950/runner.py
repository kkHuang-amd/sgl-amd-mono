# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host runner and buffers of the mono decode launches."""

from __future__ import annotations

import logging
import struct

import msgspec
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.cache import ensure_writable_flydsl_cache
from sgl_amd_mono.common.hooks import parse_fault_injection, timeline_enabled
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.dual import NUMA_PAGE
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.numa import scratch_word

from .attention.index_query import DIM as IQ_DIM
from .attention.index_query import HEADS as IQ_HEADS
from .attention.index_query import fused as iq_fused
from .attention.plan import DATA, HEAD_DIM, KEYS, Q_RANK, TOPK, WINDOW, Dims
from .layer import (
    EKV_TAG0,
    EPOCH_WORDS,
    EX_HALF,
    HIDDEN,
    ISEL_ARGS32,
    ISEL_ARGS64,
    MAX_TOKENS,
    NO_COMP,
    NO_ISEL,
    NUMA0,
    MonoBuild,
    build_mono_ffn,
    build_mono_k1,
    build_mono_k2,
    comp_fits,
    ekv_offset,
    iw_split_fits,
    numa_area_bytes,
    scratch_bytes,
    scratch_layout,
)
from .stages import engram as eng_stage
from .stages.dims import Dims as MoeDims
from .stages.moe_shape import EXPERTS
from .stages.moe_shape import TOPK as ROUTE_TOPK
from .token_par import TOKEN_PAR_FROM, token_par

# the index split pays from TP4: at TP2 a bs8 step's indexer sheds ~90 us and the exchange
# costs ~65
INDEX_SPLIT_MIN_TP = 4


HC = 4
# below this many rows an ug task takes one FP4 group (``route_at``)
FINE_UG_ROWS = 7
RECORD = DATA + 8  # a token's KV record: 576 B of data, then 8 B of scales
_LOG2E = 1.4426950408889634
# a wait's deadline until the framework sets one from its watchdog timeout
DEFAULT_DEADLINE_S = 60.0


def _check_tensors(owner, tag: str, want: dict) -> None:
    """Raise unless each named tensor has the expected shape and dtype and is contiguous."""
    for name, (shape, dtype) in want.items():
        t = getattr(owner, name)
        if not (
            tuple(t.shape) == shape
            and t.dtype == dtype
            and t.is_contiguous()
            and t.is_cuda
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype}, want {shape} {dtype}"
            )


def check_rows(tag: str, rows: int, device, want: dict) -> None:
    """Raise unless each (tensor, row size, dtype) is ``rows`` contiguous rows on ``device``."""
    for name, (t, size, dtype) in want.items():
        if not (
            t.dtype == dtype
            and t.numel() == rows * size
            and t.is_contiguous()
            and t.device == device
        ):
            raise RuntimeError(
                f"{tag} {name}: {tuple(t.shape)} {t.dtype} {t.device}, want {rows} x {size} {dtype}"
            )


# SWA cache slots as SGLang's backends hand them out; the kernels read the low word
SLOT_DTYPES = (torch.int32, torch.int64)


def slot_words(slot: torch.Tensor) -> int:
    """A slot's stride in int32 words."""
    return slot.element_size() // 4


def check_cache(tag: str, cache: torch.Tensor, block: int) -> None:
    """Raise unless ``cache`` is uint8 [pages, page bytes] with ``block`` records a page."""
    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.stride(1) == 1
        and cache.stride(0) >= block * RECORD
    ):
        raise RuntimeError(
            f"{tag}: {cache.dtype} {tuple(cache.shape)} {cache.stride()}, "
            f"want uint8 pages of {block} x {RECORD} B"
        )


def no_capture(what: str) -> None:
    """Raise inside a CUDA graph capture: builds and allocations run eagerly."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"DSv4.1 mono decode: {what} first reached inside a CUDA graph capture"
        )


class FFNWeights(msgspec.Struct):
    """One layer's FFN-launch tensors on this rank, in SGLang's loaded layout."""

    hc_ffn_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_ffn_scale: torch.Tensor  # [3] f32
    hc_ffn_base: torch.Tensor  # [24] f32
    ffn_norm: torch.Tensor  # [5120] bf16
    gate_w: torch.Tensor  # [384, 5120] bf16
    bias: torch.Tensor  # [384] f32 (e_score_correction_bias)
    w13: torch.Tensor  # [384, 2 inter, 2560] fp4x2, aiter (16, 16) shuffle
    w13_s: torch.Tensor  # its scales, aiter shuffle_scale order
    w2: torch.Tensor  # [384, 5120, inter / 2] fp4x2
    w2_s: torch.Tensor
    sgu: torch.Tensor  # shared gate_up [2 inter, 5120] e4m3, row-major
    sgu_s: torch.Tensor  # [2 inter / 32, 160] E8M0
    sw2: torch.Tensor  # shared down [5120, inter] e4m3
    sw2_s: torch.Tensor

    shared_packed: bool = False

    def pack_shared(self) -> None:
        """Reorder only the private FP8 weights for contiguous wave loads.

        No conversion: each lane reads 16 adjacent K bytes, 16 rows at a time.
        The 32x32 scale blocks keep their original order.
        """
        if self.shared_packed:
            return

        def pack(t):
            n, k = t.shape
            return (
                t.view(torch.uint8)
                .view(n // 16, 16, k // 16, 16)
                .transpose(1, 2)
                .contiguous()
                .view(n, k)
                .view(t.dtype)
            )

        self.sgu, self.sw2 = pack(self.sgu), pack(self.sw2)
        self.shared_packed = True

    def check(self, tp: int, experts: int = EXPERTS) -> None:
        """Raise unless the MoE tensors have SGLang's loaded layout."""
        d, fp4, e4m3, u8 = (
            MoeDims(tp),
            torch.float4_e2m1fn_x2,
            torch.float8_e4m3fn,
            torch.uint8,
        )
        want = {
            "gate_w": ((experts, HIDDEN), torch.bfloat16),
            "bias": ((experts,), torch.float32),
            "w13": ((experts, 2 * d.inter, HIDDEN // 2), fp4),
            "w13_s": ((experts * 2 * d.inter, HIDDEN // 32), u8),
            "w2": ((experts, HIDDEN, d.inter // 2), fp4),
            "w2_s": ((experts * HIDDEN, d.down_scale_cols), u8),
            "sgu": ((2 * d.sh_inter, HIDDEN), e4m3),
            "sgu_s": ((2 * d.sh_inter // 32, HIDDEN // 32), u8),
            "sw2": ((HIDDEN, d.sh_inter), e4m3),
            "sw2_s": ((HIDDEN // 32, d.sh_inter // 32), u8),
        }
        _check_tensors(self, "MoE", want)


class K1Weights(msgspec.Struct):
    """One layer's attention-seam and attention-front tensors on this rank, as K1 reads them."""

    hc_fn: torch.Tensor  # [24, 4 * 5120] f32
    hc_scale: torch.Tensor  # [3] f32
    hc_base: torch.Tensor  # [24] f32
    norm: torch.Tensor  # [5120] input_layernorm
    wqkv: torch.Tensor  # [1792, 5120] e4m3, row-major: wq_a then wkv_a
    wqkv_s: torch.Tensor  # [56, 160] E8M0 (32 x 32 blocks)
    q_norm: torch.Tensor  # [1280] bf16
    kv_norm: torch.Tensor  # [512] bf16
    wqb: torch.Tensor  # [heads * 512, 1280] e4m3, row-major
    wqb_s: torch.Tensor  # [heads * 16, 40] E8M0
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin
    # an index source's indexer (replicated), for K1's index query; None without one
    iq_w: torch.Tensor | None = None  # wq_b [4096, 1280] e4m3
    iq_ws: torch.Tensor | None = None  # its E8M0 blocks [128, 40]
    iw_w: torch.Tensor | None = None  # weights_proj [32, 5120] bf16
    iw_scale: float = 0.0

    def check(self, d: Dims) -> None:
        """Raise unless the attention-front tensors have K1's layout."""
        e4m3, u8, f32, bf = (
            torch.float8_e4m3fn,
            torch.uint8,
            torch.float32,
            torch.bfloat16,
        )
        want = {
            "hc_fn": ((24, HC * HIDDEN), f32),
            "hc_scale": ((3,), f32),
            "hc_base": ((24,), f32),
            "wqkv": ((1792, HIDDEN), e4m3),
            "wqkv_s": ((1792 // 32, HIDDEN // 32), u8),
            "q_norm": ((1280,), bf),
            "kv_norm": ((512,), bf),
            "wqb": ((d.heads * HEAD_DIM, 1280), e4m3),
            "wqb_s": ((d.heads * HEAD_DIM // 32, 1280 // 32), u8),
        }
        if self.iq_w is not None:
            want |= {
                "iq_w": ((IQ_HEADS * IQ_DIM, 1280), e4m3),
                "iq_ws": ((IQ_HEADS * IQ_DIM // 32, 1280 // 32), u8),
                "iw_w": ((IQ_HEADS, HIDDEN), bf),
            }
        _check_tensors(self, "K1", want)
        if not (
            self.norm.shape == (HIDDEN,)
            and self.norm.is_contiguous()
            and self.norm.is_cuda
        ):
            raise RuntimeError(f"K1 norm: {tuple(self.norm.shape)}")
        cs = self.cos_sin
        if not (
            cs.dtype == f32
            and cs.dim() == 2
            and cs.shape[1] == 64
            and cs.is_contiguous()
        ):
            raise RuntimeError(
                f"K1 cos_sin: {tuple(cs.shape)} {cs.dtype}, want [positions, 64] f32"
            )


class K2Weights(msgspec.Struct):
    """One layer's attention-back tensors on this rank, as K2 reads them."""

    woa: torch.Tensor  # [G * 1024, 4096] e4m3, row-major
    woa_s: torch.Tensor  # [G * 32, 128] E8M0 (32 x 32 blocks)
    wob: torch.Tensor  # [5120, G * 1024] e4m3, row-major
    wob_s: torch.Tensor  # [160, G * 32] E8M0
    sink: torch.Tensor  # [heads] f32, this rank's
    cos_sin: torch.Tensor  # [positions, 64] f32: 32 cos, then 32 sin

    def check(self, d: Dims) -> None:
        """Raise unless the attention-back tensors have K2's layout."""
        g, e4m3, u8 = d.groups, torch.float8_e4m3fn, torch.uint8
        want = {
            "woa": ((g * 1024, d.group_k), e4m3),
            "woa_s": ((g * 32, d.group_k // 32), u8),
            "wob": ((HIDDEN, g * 1024), e4m3),
            "wob_s": ((HIDDEN // 32, g * 32), u8),
            "sink": ((d.heads,), torch.float32),
        }
        _check_tensors(self, "K2", want)
        cs = self.cos_sin
        if not (cs.dtype == torch.float32 and cs.dim() == 2 and cs.shape[1] == 64):
            raise RuntimeError(f"K2 cos_sin: {tuple(cs.shape)} {cs.dtype}")


# TP4, plain target widths: overlap, uniform, K1 text KiB; K2 schedule, text KiB.
_PLAIN_K1 = {6: (False, True, 0), 12: (True, False, 64), 24: (True, False, 64)}
# Schedule is the verified row count, 0 for the general path.
_PLAIN_K2 = {6: (6, 0), 12: (12, 128), 24: (24, 128)}
# (statistics mode, scale mode), chosen jointly per width.
_COMBINE = {0: (0, 0), 6: (3, 8), 12: (2, 0), 24: (1, 6)}


class DSV41MonoRunner:
    """The mono decode runner of one TP rank (``group``: gloo, for the peer handle exchange).

    The route and window are the target's by default; the DSpark draft's runner has its
    own (128 experts, top-3, a FP4 group an ug task, and a window of 128 plus the block's
    keys)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        group,
        device: torch.device | str = "cuda",
        experts: int = EXPERTS,
        topk: int = ROUTE_TOPK,
        ug_groups: int | None = None,
        swa_width: int = WINDOW,
        shuffled: bool = False,
        shared_packed: bool = False,
    ):
        self.shared_packed = shared_packed
        ensure_writable_flydsl_cache()
        from sgl_amd_mono.common.peer import PeerBuffer

        self.tp, self.rank = tp, rank
        self.route = dict(experts=experts, topk=topk, swa_width=swa_width)
        if ug_groups not in (None, 1, 2):
            raise ValueError(
                f"ug_groups is the FP4 groups an ug task takes, 1 or 2 (None: by "
                f"width), got {ug_groups}"
            )
        self.ug_groups = ug_groups
        self.timeline_on = timeline_enabled()
        self.token_par_on = True
        # a KV source's ratio-2 compressor in K1 (``attention.compressor``), where it fits
        self.comp_on = True
        # ... token parallel too
        self.comp_tok_par = True
        # ... also where a request's rows split across ranks (a rank projects the row
        # before its first, ``compressor._halo_rows``)
        self.comp_halo = True
        # the index head weights split over CTAs (``index_query.run_iw_split``) on every
        # index source; on the compressor's layers with it regardless
        self.iw_split_on = True
        # K1 / K2 read wqkv, wq_b and wo_b in aiter's (16, 16) preshuffle
        self.shuffled = shuffled
        self.d = Dims(tp)
        dev = torch.device(device)
        if dev.index is None:
            dev = torch.device(dev.type, torch.cuda.current_device())
        self.device = dev
        self._scratch: dict[int, torch.Tensor] = {}
        # [epoch, the guard block (deadline, error words), a mark per CTA, the MoE's counters]
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
        self.set_deadline(DEFAULT_DEADLINE_S)
        self.q = torch.zeros(
            MAX_TOKENS, self.d.heads, HEAD_DIM, dtype=torch.bfloat16, device=dev
        )
        # K1's outputs: the attention seam's residual and mixes
        self.res_mid = torch.zeros(
            MAX_TOKENS, HC, HIDDEN, dtype=torch.bfloat16, device=dev
        )
        self.post_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.comb_a = torch.zeros(MAX_TOKENS, HC, HC, dtype=torch.float32, device=dev)
        self.pre_a = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        # K2's key table, by K1 (by K2 on an index source): a slot a key, (kv_len, ntopk) a token
        self.kt = torch.zeros(MAX_TOKENS * KEYS, dtype=torch.int32, device=dev)
        self.klen = torch.zeros(2 * MAX_TOKENS, dtype=torch.int32, device=dev)
        # a window-only layer's top-k: none (K1 reads the table, ntopk is 0)
        self.no_topk = torch.zeros(MAX_TOKENS, TOPK, dtype=torch.int32, device=dev)
        self.no_topk_lens = torch.zeros(MAX_TOKENS, dtype=torch.int32, device=dev)
        # the first layer's incoming pre mix: copy 0 of the broadcast embedding
        self.first_pre = torch.zeros(MAX_TOKENS, HC, dtype=torch.float32, device=dev)
        self.first_pre[:, 0] = 1.0
        # an index source's K1 outputs, its compressor and indexer's inputs
        self.normed = torch.zeros(MAX_TOKENS, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.qr = torch.zeros(MAX_TOKENS, Q_RANK, dtype=torch.bfloat16, device=dev)
        # K1's index query (``index_query``) in SGLang's index_q_rope_pack_weights_flydsl layout
        self.iq = torch.zeros(
            MAX_TOKENS, IQ_HEADS, IQ_DIM // 2, dtype=torch.int8, device=dev
        )
        self.iqs = torch.zeros(MAX_TOKENS, 1, 4, 16, 4, dtype=torch.uint8, device=dev)
        self.iw = torch.zeros(MAX_TOKENS, IQ_HEADS, dtype=torch.bfloat16, device=dev)
        # the record an absent key reads: zero data and scales, masked anyway
        self.zero_rec = torch.zeros(1024, dtype=torch.uint8, device=dev)
        self.qk_scale = (
            torch.tensor([HEAD_DIM**-0.5 * _LOG2E], dtype=torch.float32)
            .view(torch.int32)
            .item()
        )
        # two parity halves, then the guard's flags: rank r's failed wait sets word r on every rank;
        # then the hosted Engram projections' kv (``stages.engram``)
        self.peer = PeerBuffer(
            ekv_offset(tp) + eng_stage.EKV_BYTES, group, rank, tp, dev
        )
        self.peer.bytes.zero_()
        # the hand-offs in two copies, one on each I/O die
        self.numa_on = True
        # a FULL step's index sources score and select
        # their top-512 inside K2 (``indexer.select_stage``), not K2i + SGLang's top-k
        self.isel_on = True
        self.joined = True
        self.post_tune = True
        self.external_k2 = {}
        self.addr_flow = None
        self.proj_pipe = True
        self.smid_live = True
        self.mid_ac = True
        self._place_dual(dev)
        self._tune_target = (
            tp == 4
            and experts == 384
            and topk == 6
            and swa_width == WINDOW
            and shuffled
            and shared_packed
        )
        # the index sources' rows from their owner ranks (``index_rows``), collective
        self.index_exchange = None
        if tp >= INDEX_SPLIT_MIN_TP:
            from .index_exchange.launch import IndexExchange

            self.index_exchange = IndexExchange(
                group, rank, tp, dev, DEFAULT_DEADLINE_S
            )
        self._mix_weights = {}
        self._mix_kernels = {}
        self._kernels: dict = {}
        # the index sources' indexer (``enable_k2i``): the target's runner only
        self.k2i = None
        self.exchange_k2 = None

    def prepare_exchange_kt(self, group):
        """Target attach only, before capture. Keep both ordinary K2 and K2i available.

        Like the rest of this runner, all graphs share one serial launch sequence.
        Counters and mappings live with the runner, not a step or a layer.
        """
        from sgl_amd_mono.common.peer import PeerBuffer

        no_capture("split K2 exchange")
        assert self.exchange_k2 is None
        eligible = (
            self._tune_target
            and self.numa_on
            and self.ug_groups is None
            and self.tok_par(24)
            and self.index_exchange is not None
            and self.isel_bound()
            and not (self.timeline_on or self.fault_site or parse_fault_injection())
        )
        vote = torch.tensor([int(bool(eligible))], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=group
        )
        if not vote.item():
            return
        # K2i scores this rank's six rows, even if width 6 is not a capture width.
        compile_only(self.k2i.kernel(6))
        build = self._k2_build(24, compressed=True, index=True, tok_par=True)
        tuned = self.post_tune and self.isel_bound() == 1048704
        if tuned:
            # A FULL step still uses the original launcher. The two variants below
            # consume the already selected rows. Keep them alive with the runner.
            for width in (6, 12):
                config = self._k2_build(
                    width, compressed=True, index=True, tok_par=width == 12
                )
                self.external_k2[width] = selected_external(
                    msgspec.structs.replace(config, ix_ff=7)
                )
                compile_only(self.external_k2[width])
        launch = selected_external(
            msgspec.structs.replace(
                build, isel=0, exchange_kt=True, ix_ff=7 if tuned else 0
            )
        )
        compile_only(launch)
        self.exchange_peer = PeerBuffer(
            2 * EX_HALF, group, self.rank, self.tp, self.device
        )
        self.exchange_peer.bytes.zero_()
        self.exchange_calls = torch.zeros(24, dtype=torch.int32, device=self.device)
        torch.cuda.synchronize(self.device)
        torch.distributed.barrier(group=group)
        self.exchange_k2 = launch
        if tuned:
            from .addr_flow import AddrFlow

            self.addr_flow = AddrFlow(self)

    def can_exchange_kt(self, raw, page, ranges, per_req, rows):
        # No collective or device read during capture. Like IndexExchange the TP
        # ranks must share the same plan, metadata layout and selection branch.
        return (
            self.exchange_k2 is not None
            and (self.tp, rows, per_req) == (4, 24, 6)
            and ranges == [(0, 6), (6, 12), (12, 18), (18, 24)]
            and all(
                t.dtype == torch.int32
                and t.device == self.device
                and t.shape == (24, 512)
                and t.stride() == (512, 1)
                and t.data_ptr() % 16 == 0
                for t in (raw, page)
            )
            and abs(raw.data_ptr() - page.data_ptr()) >= 24 * 512 * 4
        )

    def enable_k2i(self, bound_max: int):
        """K2i's buffers and builds, for column bounds up to ``bound_max`` (the
        server's longest context: a ratio-1 source's compressed length)."""
        from .indexer.runner import K2iRunner

        no_capture("the K2i buffers")
        self.k2i = K2iRunner(device=self.device, bound_max=bound_max)
        return self.k2i

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline (below the server's watchdog timeout)."""
        ticks = guard.deadline_ticks(seconds)
        exchange = getattr(
            self, "index_exchange", None
        )  # None before __init__ builds it
        if exchange is not None:
            exchange.deadline_s = seconds
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def _place_dual(self, dev) -> None:
        """The dual area every width's two-copy regions share (``layer.numa_table``), page
        aligned, and its copy word (``numa.scratch_word``: this rank's pages' homes) beside
        its address in the epoch buffer."""
        self.dual, self.numa_word = None, 0
        area = 0
        if self.numa_on:
            area = max(
                numa_area_bytes(s, self.tp, **self.route_at(s))
                for s in range(1, MAX_TOKENS + 1)
            )
        if area == 0:
            self.numa_on = False
            return
        self._dual_raw = torch.zeros(area + NUMA_PAGE, dtype=torch.uint8, device=dev)
        shift = -self._dual_raw.data_ptr() % NUMA_PAGE
        self.dual = self._dual_raw[shift : shift + area]
        pages = -(-area // NUMA_PAGE)
        word = scratch_word(self.dual, area, f"DSV4.1 rank {self.rank}")
        self.numa_word = word
        for i, v in enumerate((self.dual.data_ptr(), word)):
            for h in range(2):
                w = (v >> (32 * h)) & 0xFFFFFFFF
                self.epoch[NUMA0 + 2 * i + h] = w - (1 << 32) if w >= 1 << 31 else w
        logging.getLogger(__name__).info(
            "DSV4.1 mono numa: rank %d, dual area %.1f MB (%d pages), word 0x%x",
            self.rank, area / 2**20, pages, word,
        )  # fmt: skip

    def scratch(self, tokens: int) -> torch.Tensor:
        """Return this width's scratch, allocated before graph capture."""
        buf = self._scratch.get(tokens)
        if buf is None:
            no_capture(f"step width {tokens}")
            buf = torch.zeros(
                scratch_bytes(
                    tokens, self.tp, self.timeline_on, **self.route_at(tokens)
                ),
                dtype=torch.uint8,
                device=self.device,
            )
            self._scratch[tokens] = buf
        return buf

    def route_at(self, tokens: int) -> dict:
        """The route every launch and the scratch of this width share.

        Below ``FINE_UG_ROWS`` rows an ug task takes one FP4 group, so twice the tasks
        end closer together (ROCm/ATOM's fine ug); the draft fixes its own."""
        ug = self.ug_groups
        if ug is None:
            ug = 1 if tokens < FINE_UG_ROWS else 2
        return {**self.route, "ug_groups": ug}

    def timeline(self, tokens: int) -> torch.Tensor:
        """The last launch's stage marks at this width: int64 [BLOCKS, TL_POINTS],
        100 MHz ticks (SGLANG_AMD_MONO_TIMELINE=1 builds only)."""
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.stamps import TL_POINTS

        lay = scratch_layout(tokens, self.tp, True, **self.route_at(tokens))
        off, n = lay["timeline"]
        return (
            self.scratch(tokens)[off : off + n]
            .view(torch.int64)
            .view(BLOCKS, TL_POINTS)
        )

    def tok_par(self, tokens: int) -> bool:
        """Whether a target step of this width runs token parallel (``token_par``)."""
        return self.token_par_on and token_par(tokens, self.tp)

    @staticmethod
    def supports(tokens: int) -> bool:
        return 1 <= tokens <= MAX_TOKENS

    def index_ranges(self, tokens: int, per_req: int) -> list[tuple[int, int]] | None:
        """Every rank's rows [lo, hi) of an index source's top-k when they split by
        request (whole requests a rank, so a request's rows share one key load), or None."""
        if self.tp < INDEX_SPLIT_MIN_TP or tokens < TOKEN_PAR_FROM:
            return None
        nreq = tokens // per_req
        if nreq * per_req != tokens or nreq < self.tp:
            return None
        return [
            (q * nreq // self.tp * per_req, (q + 1) * nreq // self.tp * per_req)
            for q in range(self.tp)
        ]

    def comp_ok(self, tokens: int, per_req: int, tok_par: bool, iq: bool) -> bool:
        """Whether an index source's K1 at this width runs the compressor of steps of
        ``per_req`` rows a request (``attention.compressor``): its CTAs fit, and token
        parallel a rank's rows are whole requests, or (``comp_halo``) the row before
        them still fits the GEMM's 16-row tiles."""
        iq = iq and self.iq_fused(tokens, tok_par)
        own = tokens // self.tp if tok_par else tokens
        return (
            self.comp_on
            and per_req > 0
            and tokens % per_req == 0
            and (self.comp_tok_par or not tok_par)
            and (own % per_req == 0 or (self.comp_halo and own % 16 != 0))
            and comp_fits(tokens, self.tp, tok_par, iq)
        )

    def iq_fused(self, tokens: int, tok_par: bool = False) -> bool:
        """Whether an index source's K1 at this width computes its index query
        (``index_query``); else SGLang's chain does, after K1."""
        return iq_fused(tokens, tok_par)

    def prepare_mix(self, layers):
        """Keep originals AND packed copies for the lifetime of the runner/graphs."""
        if not self._tune_target or self.tp != 4:
            return
        no_capture("target mix packing")
        for i, layer in layers.items():
            if (
                i not in range(2, 40)
                or i in (2, 8, 14, 20, 24, 28, 32, 36)
                or layer.index
            ):
                continue
            w = layer.k1
            x = w.hc_fn
            if (
                x.shape == (24, 20480)
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.is_cuda
                and x.device == self.device
            ):
                self._mix_weights[id(w)] = (w, x, x.data_ptr(), _pack_mix(x))

    def _mix_pair(self, w, k1v):
        # The two outputs are inseparable: no packed operand on a stock launch.
        pair = self._mix_weights.get(id(w))
        if (
            pair is not None
            and pair[0] is w
            and pair[1] is w.hc_fn
            and pair[2] == w.hc_fn.data_ptr()
        ):
            launch = self._mix_kernels.get(self._k1_build(*k1v))
            if launch is not None:
                return launch, pair[3]
        return None, w.hc_fn

    def k1_kernel(
        self,
        tokens: int,
        fold: bool = True,
        index: bool = False,
        iq: bool = False,
        tok_par: bool = False,
        comp: int = 0,
        comp_k: bool = False,
    ):
        """K1 at this width; it writes K2's key table unless the layer is an index
        source (whose top-k comes after K1). ``iq``: the index query too, where
        ``iq_fused``; ``comp``: a KV source's compressor, ``comp`` rows a request
        (``comp_k``: and its index keys)."""
        mk = self._k1_build(tokens, fold, index, iq, tok_par, comp, comp_k)
        key = (tokens, "k1", mk)
        if key not in self._kernels:
            no_capture(f"K1 width {tokens}")
            self._kernels[key] = selected_k1(mk)
        return self._kernels[key]

    def _k1_build(
        self,
        tokens,
        fold=True,
        index=False,
        iq=False,
        tok_par=False,
        comp=0,
        comp_k=False,
    ) -> MonoBuild:
        """K1's build at this width (``k1_kernel``'s arguments)."""
        enabled = (
            self._tune_target
            and fold
            and not index
            and not iq
            and not comp
            and not comp_k
            and tok_par == (tokens >= 12)
        )
        overlap, uniform, warm = _PLAIN_K1.get(
            tokens if enabled else 0, (False, False, 0)
        )
        iq = iq and self.iq_fused(tokens, tok_par)
        iw_split = bool(
            iq
            and (self.iw_split_on or comp)
            and iw_split_fits(tokens, self.tp, tok_par)
        )
        return MonoBuild(
            tokens,
            self.tp,
            warm_kib=warm,
            kt=not index,
            fold=fold,
            index=index,
            shuffled=self.shuffled,
            fault_site=self.fault_site,
            fault_after=self.fault_after,
            timeline=self.timeline_on,
            numa=self.numa_on,
            tok_par=tok_par,
            iq=iq,
            comp=comp,
            comp_k=comp_k,
            iw_split=iw_split,
            wqkv_overlap=overlap,
            uniform_chain=uniform,
            **self.route_at(tokens),
        )

    def precompile(
        self,
        tokens: int,
        k1=(),
        k2=(),
        ffn: bool = False,
        k2i: bool = False,
        tok_par: bool = False,
    ) -> None:
        """Allocate this width's scratch and compile its launches without running them.

        K1 for each (fold, index, iq[, comp, comp_k]) in ``k1``, K2 for each
        (compressed, index[, host]) in ``k2``, the FFN launch, and K2i (``enable_k2i`` first)."""
        self.scratch(tokens)
        kernels = [
            self.k1_kernel(
                tokens, *v[:3], tok_par=tok_par, comp=v[3] if len(v) > 3 else 0,
                comp_k=len(v) > 4 and v[4],
            )
            for v in sorted(k1)
            if len(v) < 4 or self.comp_ok(tokens, v[3], tok_par, v[2])
        ]  # fmt: skip
        kernels += [
            self.k2_kernel(tokens, *v[:2], tok_par=tok_par, host=v[2] if len(v) > 2 else None)
            for v in sorted(k2, key=str)
        ]  # fmt: skip
        if self._mix_weights and (True, False, False) in k1:
            mk = self._k1_build(tokens, tok_par=tok_par)
            if _mix_key(mk):
                if mk not in self._mix_kernels:
                    no_capture("packed target K1")
                    self._mix_kernels[mk] = _mix_launch(mk)
                kernels.append(self._mix_kernels[mk])
        if ffn:
            kernels.append(self.ffn_kernel(tokens))
        if k2i:
            kernels.append(self.k2i.kernel(tokens))
        for launch in kernels:
            compile_only(launch)

    def ffn_kernel(self, tokens: int):
        key = (tokens, "ffn")
        if key not in self._kernels:
            no_capture(f"FFN launch width {tokens}")
            self._kernels[key] = build_mono_ffn(
                MonoBuild(
                    tokens,
                    self.tp,
                    fault_site=self.fault_site,
                    fault_after=self.fault_after,
                    timeline=self.timeline_on,
                    numa=self.numa_on,
                    shared_packed=self.shared_packed,
                    **self.route_at(tokens),
                )
            )
        return self._kernels[key]

    def k2_kernel(
        self,
        tokens: int,
        compressed: bool = True,
        index: bool = False,
        tok_par=False,
        host: bool | None = None,
    ):
        """``host``: None, or the build hosting an Engram projection, its weight in aiter's
        (16, 16) preshuffle where True."""
        key = (tokens, "k2", compressed, index, tok_par, host)
        if key not in self._kernels:
            no_capture(f"K2 width {tokens}")
            self._kernels[key] = selected_k2(
                self._k2_build(tokens, compressed, index, tok_par, host)
            )
        return self._kernels[key]

    def _k2_build(
        self, tokens, compressed=True, index=False, tok_par=False, host=None
    ) -> MonoBuild:
        """K2's build at this width (``k2_kernel``'s arguments)."""
        enabled = (
            self._tune_target
            and compressed
            and not index
            and host is None
            and tok_par == (tokens >= 12)
        )
        schedule, warm = _PLAIN_K2.get(tokens if enabled else 0, (0, 0))
        return MonoBuild(
            tokens,
            self.tp,
            kt=True,
            index=index,
            compressed=compressed,
            shuffled=self.shuffled,
            fault_site=self.fault_site,
            fault_after=self.fault_after,
            timeline=self.timeline_on,
            numa=self.numa_on,
            tok_par=tok_par,
            warm_kib=warm,
            schedule=schedule,
            stats_mode=_COMBINE[schedule][0],
            scales=_COMBINE[schedule][1],
            mid_ac=schedule == 12 and self.mid_ac,
            joined=(
                {6: 9, 12: 3, 24: 31}.get(schedule, 0)
                if self.joined and self.post_tune
                else 0
            ),
            dy_linear=schedule == 12 and self.post_tune,
            proj_pipe=schedule in (6, 12, 24) and self.proj_pipe,
            smid_live=schedule in (12, 24) and self.smid_live,
            eng_host=host is not None,
            eng_shuffled=bool(host),
            shared_packed=self.shared_packed,
            isel=self.isel_bound() if index else 0,
            **self.route_at(tokens),
        )

    def host_fits(self, tokens: int, tok_par: bool) -> bool:
        """Whether an s-row K2 can host an Engram projection (``stages.engram``)."""
        from .stages.moe_shape import MoeBuild, route_shape

        if tok_par or tokens > eng_stage.EKV_ROWS:
            return False
        r = self.route_at(tokens)
        rs = route_shape(
            MoeBuild(tokens, self.tp, r["experts"], r["topk"], r["ug_groups"], True)
        )
        return eng_stage.host_plan(tokens, self.tp, rs) is not None

    def ekv(self, slot: int, rows: int) -> torch.Tensor:
        """EKV slot ``slot``'s first ``rows`` rows: int64 (bf16 pair, tag) [rows, pairs]."""
        off = ekv_offset(self.tp) + slot * eng_stage.EKV_SLOT_BYTES
        n = rows * eng_stage.EKV_PAIRS * 8
        return self.peer.bytes[off : off + n].view(torch.int64).view(rows, -1)

    def ekv_tag(self, slot: int) -> torch.Tensor:
        """The tag of the K2 that last hosted slot ``slot`` (int32 [1])."""
        return self.epoch[EKV_TAG0 + slot : EKV_TAG0 + slot + 1]

    @staticmethod
    def _outs(M: int, residual: torch.Tensor) -> tuple:
        dev = residual.device
        return (
            torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.empty_like(residual),
            torch.empty(M, HC, 1, dtype=torch.float32, device=dev),
            torch.empty(M, HC, HC, dtype=torch.float32, device=dev),
            torch.empty(M, HC, dtype=torch.float32, device=dev),
        )

    def ffn(
        self,
        w: FFNWeights,
        part: torch.Tensor,  # [M, 5120] bf16: this rank's unreduced wo_b output
        residual: torch.Tensor,  # [M, 4, 5120] bf16, after the attention seam
        post_mix: torch.Tensor,  # [M, 4, 1] f32, the attention seam's
        res_mix: torch.Tensor,  # [M, 4, 4] f32
        pre_mix: torch.Tensor,  # [M, 4] f32
        outs: tuple | None = None,
    ):
        """Run the FFN launch: attention TP reduce, FFN seam, MoE and all-reduce."""
        if self.shared_packed != w.shared_packed:
            raise ValueError("FFN shared-expert layout does not match runner")
        M = part.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "part": (part, HIDDEN, bf),
                "residual": (residual, HC * HIDDEN, bf),
                "post": (post_mix, HC, f32),
                "comb": (res_mix, HC * HC, f32),
                "pre": (pre_mix, HC, f32),
            },
        )
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        check_rows(
            "FFN",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        _run_compiled(
            self.ffn_kernel(M),
            part.data_ptr(),
            residual.data_ptr(),
            post_mix.data_ptr(),
            res_mix.data_ptr(),
            pre_mix.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            torch.cuda.current_stream(),
        )
        return outs

    def k1(
        self,
        w: K1Weights,
        x: torch.Tensor | None,  # [M, 5120] bf16: the prior layer's pending MoE output
        residual: torch.Tensor,  # [M, 4, 5120] bf16: its pending residual
        post: torch.Tensor | None,  # [M, 4, 1] f32: its pending FFN post mix
        comb: torch.Tensor | None,  # [M, 4, 4] f32
        pre: torch.Tensor,  # [M, 4] f32: the incoming pre mix (its FFN pre mix)
        pos: torch.Tensor,  # [>= M] int64 positions
        slot: torch.Tensor,  # [>= M] int32 or int64 SWA cache slots
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        keys: tuple,  # int32 [>= M, ...]: window slots, window lengths, top-k slots, top-k lengths
        index: bool = False,
        tok_par: bool = False,
        aux: torch.Tensor | None = None,  # [>= M, 5120] bf16, any row stride: a capture
        comp: tuple | None = None,  # (rows a request, owns_k, ``layer.COMP_ARGS*``)
    ):
        """Run K1: the pending post, this layer's attention seam and the attention front.

        It writes the step's SWA KV records and K2's key table, and returns (q, residual,
        post, comb, pre) as views of the runner's buffers. ``x`` None: the residual
        arrives settled, with no post to fold in (the first layer, after an Engram
        write). ``index``: an index source, whose top-k comes after K1, so K1 writes
        ``normed`` and ``qr`` for the indexer and leaves the key table to K2.
        ``tok_par`` (``token_par``): the residual, post, comb and pre rows in and out
        are this rank's alone. ``aux`` receives the residual streams' mean for DSpark."""
        M = residual.shape[0]
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        bf, f32 = torch.bfloat16, torch.float32
        fold = x is not None
        want = {
            "residual": (residual, HC * HIDDEN, bf),
            "pre": (pre, HC, f32),
        }
        if fold:
            want |= {
                "x": (x, HIDDEN, bf),
                "post": (post, HC, f32),
                "comb": (comb, HC * HC, f32),
            }
        check_rows("K1", M, self.device, want)
        if aux is not None and not (
            aux.dtype == bf
            and aux.shape[0] >= M
            and aux.shape[-1] == HIDDEN
            and aux.stride(-1) == 1
            and aux.stride(0) % 8 == 0
            and aux.device == self.device
        ):
            raise RuntimeError(f"K1 aux: {tuple(aux.shape)} {aux.stride()} {aux.dtype}")
        if not fold:  # unread: the seam takes the residual as it is
            x = post = comb = residual
        for name, t, dtypes in (
            ("positions", pos, (torch.int64,)),
            ("slots", slot, SLOT_DTYPES),
        ):
            if not (t.dtype in dtypes and t.numel() >= M and t.is_contiguous()):
                raise RuntimeError(f"K1 {name}: {tuple(t.shape)} {t.dtype}")
        check_cache("K1 SWA cache", swa, swa_block)
        for name, t, width in zip(
            ("window slots", "window lengths", "top-k slots", "top-k lengths"),
            keys,
            ((self.route["swa_width"],), None, (TOPK,), None),
        ):
            if not (
                t is not None
                and t.dtype == torch.int32
                and t.is_contiguous()
                and t.shape[0] >= M
                and (width is None or tuple(t.shape[1:]) == width)
            ):
                raise RuntimeError(
                    f"K1 {name}: "
                    + ("None" if t is None else f"{tuple(t.shape)} {t.dtype}")
                )
        swa_idx, swa_lens, topk, topk_lens = (t.data_ptr() for t in keys)
        iq = w.iq_w is not None and self.iq_fused(M, tok_par)
        iqa = (
            (w.iq_w.data_ptr(), w.iq_ws.data_ptr(), w.iw_w.data_ptr())
            if iq
            else (0, 0, 0)
        )
        iw_bits = struct.unpack("<i", struct.pack("<f", w.iw_scale))[0]
        per_req, comp_k, comp_args = (0, False, NO_COMP) if comp is None else comp
        k1v = (M, fold, index, iq, tok_par, per_req, comp_k)
        direct, hc = self._mix_pair(w, k1v)
        args = (
            residual.data_ptr(),
            x.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            hc.data_ptr(),
            w.hc_scale.data_ptr(),
            w.hc_base.data_ptr(),
            w.norm.data_ptr(),
            self.res_mid.data_ptr(),
            0 if aux is None else aux.data_ptr(),
            HIDDEN if aux is None else aux.stride(0),
            self.post_a.data_ptr(),
            self.comb_a.data_ptr(),
            self.pre_a.data_ptr(),
            w.wqkv.data_ptr(),
            w.wqkv_s.data_ptr(),
            w.q_norm.data_ptr(),
            w.kv_norm.data_ptr(),
            w.wqb.data_ptr(),
            w.wqb_s.data_ptr(),
            w.cos_sin.data_ptr(),
            pos.data_ptr(),
            slot.data_ptr(),
            slot_words(slot),
            swa.data_ptr(),
            swa.stride(0),
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            self.q.data_ptr(),
            self.normed.data_ptr(),
            self.qr.data_ptr(),
            *iqa,
            iw_bits,
            w.cos_sin.shape[0],
            self.iq.data_ptr(),
            self.iqs.data_ptr(),
            self.iw.data_ptr(),
            *comp_args,
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
        )
        launch = self.k1_kernel(*k1v) if direct is None else direct
        _run_compiled(launch, *args, torch.cuda.current_stream())
        return (
            self.q[:M],
            self.res_mid[:M],
            self.post_a[:M],
            self.comb_a[:M],
            self.pre_a[:M],
        )

    def k2(
        self,
        aw: K2Weights,
        w: FFNWeights,
        rows: int,
        pos: torch.Tensor,  # [>= rows] int64, K1's positions
        swa: torch.Tensor,  # the layer's SWA cache: uint8 [pages, page bytes]
        swa_block: int,
        comp: torch.Tensor | None,  # its compressed cache, the same layout
        comp_block: int,
        outs: tuple | None = None,
        slot: torch.Tensor | None = None,  # an index source's: K1's slots and keys
        keys: tuple | None = None,
        index: bool = False,
        tok_par: bool = False,
        host: dict | None = None,
        isel: tuple | None = None,
        exchange_raw: torch.Tensor | None = None,
        address=None,
    ):
        """Run K2 on K1's outputs: attention back, TP reduce, FFN seam, MoE and all-reduce.

        ``comp`` None: a window-only layer. ``index``: an index source; K2 first builds
        the key table from ``keys``, whose top-k the indexer selected after K1. ``host``:
        a later Engram layer's projection on the CTAs idle before ug, its kv pushed to
        every rank's EKV slot (``stages.engram``): w (fp8 [(HC + 1) H, K]), ws (E8M0
        [(HC + 1) H / 32, K / 32]), shuffled (w in aiter's (16, 16) preshuffle), x / xs
        (the rows' MXFP8: fp8 [rows, K], E8M0 [rows, K / 32]) and slot."""
        if self.shared_packed != w.shared_packed:
            raise ValueError("FFN shared-expert layout does not match runner")
        M = rows
        if not self.supports(M):
            raise RuntimeError(f"DSv4.1 mono decode: {M} rows")
        residual = self.res_mid[:M]
        post, comb, pre = self.post_a[:M], self.comb_a[:M], self.pre_a[:M]
        if outs is None:
            outs = self._outs(M, residual)
        out, res_out, post_out, comb_out, pre_out = outs
        bf, f32 = torch.bfloat16, torch.float32
        check_rows(
            "K2",
            M,
            self.device,
            {
                "out": (out, HIDDEN, bf),
                "res_out": (res_out, HC * HIDDEN, bf),
                "post_out": (post_out, HC, f32),
                "comb_out": (comb_out, HC * HC, f32),
                "pre_out": (pre_out, HC, f32),
            },
        )
        check_cache("K2 SWA cache", swa, swa_block)
        compressed = comp is not None
        if compressed:
            check_cache("K2 compressed cache", comp, comp_block)
        else:  # unread: the window's keys only
            comp, comp_block = swa, swa_block
        if not (pos.dtype == torch.int64 and pos.numel() >= M and pos.is_contiguous()):
            raise RuntimeError(f"K2 positions: {tuple(pos.shape)} {pos.dtype}")
        if index:
            if slot is None or keys is None:
                raise RuntimeError("K2 of an index source needs K1's slots and keys")
            table = (slot, *keys)
        else:  # unread
            table = (self.klen, self.klen, self.klen, self.no_topk, self.no_topk_lens)
        slot_ptr, *key_ptrs = (t.data_ptr() for t in table)
        eng = (0, 0, 0, 0, 0)
        if host is not None:
            eng = self._host_args(M, host, tok_par)
        k2v = (
            M,
            compressed,
            index,
            tok_par,
            None if host is None else bool(host["shuffled"]),
        )
        if exchange_raw is not None:
            if not (
                k2v == (24, True, True, True, None)
                and isel is None
                and self.exchange_k2 is not None
            ):
                raise RuntimeError(
                    "split exchange requires the standalone precompiled index K2"
                )
            peer = self.exchange_peer
            pointers = dict(
                iq=peer.addresses.data_ptr(),
                iqs=peer.local,
                iw=self.exchange_calls.data_ptr(),
                raw_out=exchange_raw.data_ptr(),
            )
            isel = tuple(pointers.get(k, 0) for k in ISEL_ARGS64 + ISEL_ARGS32)
        if address is not None:
            if not (
                self.addr_flow is not None
                and M in (6, 12, 24)
                and k2v == (M, True, True, M != 6, None)
                and keys[2] is address.page
                and address.kernel is self.addr_flow.kernels[M]
                and (
                    (M == 24 and exchange_raw is address.raw)
                    or (M != 24 and exchange_raw is None and isel is None)
                )
            ):
                raise RuntimeError("unmatched reindex handoff")
            values = dict(
                zip(
                    ISEL_ARGS64 + ISEL_ARGS32,
                    NO_ISEL if isel is None else isel,
                    strict=True,
                )
            )
            values.update(
                plane=address.pos.data_ptr(),
                pscale=address.pairs.data_ptr(),
                raw_out=address.raw.data_ptr(),
            )
            isel = tuple(values[k] for k in ISEL_ARGS64 + ISEL_ARGS32)
        args = (
            self.q.data_ptr(),
            swa.data_ptr(),
            swa.stride(0),
            swa_block,
            comp.data_ptr(),
            comp.stride(0),
            comp_block,
            self.kt.data_ptr(),
            self.klen.data_ptr(),
            slot_ptr,
            slot_words(table[0]),
            *key_ptrs,
            pos.data_ptr(),
            aw.sink.data_ptr(),
            self.qk_scale,
            aw.cos_sin.data_ptr(),
            aw.woa.data_ptr(),
            aw.woa_s.data_ptr(),
            aw.wob.data_ptr(),
            aw.wob_s.data_ptr(),
            self.zero_rec.data_ptr(),
            residual.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            w.hc_ffn_fn.data_ptr(),
            w.hc_ffn_scale.data_ptr(),
            w.hc_ffn_base.data_ptr(),
            w.ffn_norm.data_ptr(),
            res_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            pre_out.data_ptr(),
            w.gate_w.data_ptr(),
            w.bias.data_ptr(),
            w.w13.data_ptr(),
            w.w13_s.data_ptr(),
            w.w2.data_ptr(),
            w.w2_s.data_ptr(),
            w.sgu.data_ptr(),
            w.sgu_s.data_ptr(),
            w.sw2.data_ptr(),
            w.sw2_s.data_ptr(),
            out.data_ptr(),
            self.scratch(M).data_ptr(),
            self.peer.local,
            self.peer.addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            *eng,
            *(NO_ISEL if isel is None else isel),
        )
        if address is not None:
            kernel = address.kernel
        elif (
            isel is None
            and exchange_raw is None
            and M in self.external_k2
            and k2v == (M, True, True, M == 12, None)
        ):
            kernel = self.external_k2[M]
        else:
            kernel = self.k2_kernel(*k2v) if exchange_raw is None else self.exchange_k2
        _run_compiled(kernel, *args, torch.cuda.current_stream())
        return outs

    def isel_bound(self) -> int:
        """The in-layer selection's column bound of an index source's K2 (0: off)."""
        return self.k2i.bound_max if self.isel_on and self.k2i is not None else 0

    def _host_args(self, M: int, host: dict, tok_par: bool) -> tuple:
        """K2's eng_* arguments of ``k2``'s ``host``."""
        K = eng_stage.ENGRAM_K
        N = (HC + 1) * HIDDEN
        w, ws, x, xs, slot = (host[n] for n in ("w", "ws", "x", "xs", "slot"))
        fp8, e8 = torch.float8_e4m3fn, (torch.uint8, torch.float8_e8m0fnu)
        if not (
            self.host_fits(M, tok_par)
            and 0 <= slot < eng_stage.EKV_SLOTS
            and w.dtype == fp8 and tuple(w.shape) == (N, K) and w.is_contiguous()
            and ws.dtype in e8 and tuple(ws.shape) == (N // 32, K // 32)
            and ws.is_contiguous()
            and x.dtype == fp8 and x.shape[0] >= M and x.shape[-1] == K
            and x.is_contiguous()
            and xs.dtype in e8 and xs.shape[0] >= M and xs.shape[-1] == K // 32
            and xs.is_contiguous()
        ):  # fmt: skip
            raise RuntimeError(
                f"K2 Engram host at {M} rows: w {tuple(w.shape)} {w.dtype}, ws "
                f"{tuple(ws.shape)} {ws.dtype}, x {tuple(x.shape)} {x.dtype}, xs "
                f"{tuple(xs.shape)} {xs.dtype}, slot {slot}"
            )
        return (w.data_ptr(), ws.data_ptr(), x.data_ptr(), xs.data_ptr(), slot)


def selected_k1(key):
    # Only the tuned split, non-index, ordinary front; no change to diagnostics.
    if not (
        key.tp == 4
        and key.tokens in (6, 12, 24)
        and key.kt
        and key.fold
        and not key.index
        and not key.iq
        and not key.comp
        and not key.comp_k
        and key.shuffled
        and key.numa
        and key.tok_par == (key.tokens >= 12)
        and (key.wqkv_overlap, key.uniform_chain, key.warm_kib) == _PLAIN_K1[key.tokens]
        and not key.timeline
        and not key.fault_site
    ):
        return build_mono_k1(key)
    from . import qp

    return qp.build_mono_k1(qp.MonoBuild(qp=1, **msgspec.structs.asdict(key)))


def _lcv_regular(key):
    """Exact TP4 ordinary builds only. Preserve the previous dispatcher otherwise."""
    w = key.tokens
    return w in (6, 12, 24) and key == MonoBuild(
        tokens=w,
        tp=4,
        kt=True,
        experts=384,
        topk=6,
        swa_width=128,
        tok_par=w != 6,
        ug_groups=1 if w == 6 else 2,
        shuffled=True,
        shared_packed=True,
        numa=True,
        proj_pipe=True,
        schedule=w,
        stats_mode={6: 3, 12: 2, 24: 1}[w],
        scales={6: 8, 12: 0, 24: 6}[w],
        warm_kib=0 if w == 6 else 128,
        joined={6: 9, 12: 3, 24: 31}[w],
        smid_live=w != 6,
        mid_ac=w == 12,
        dy_linear=w == 12,
    )


def _ldb_index(key, external=False):
    """Only validated TP4 unsharded index keys. Leave every other variant on its original path."""
    w = key.tokens
    return w in (6, 12) and key == MonoBuild(
        tokens=w,
        tp=4,
        kt=True,
        experts=384,
        topk=6,
        swa_width=128,
        index=True,
        tok_par=w == 12,
        ug_groups=1 if w == 6 else 2,
        shuffled=True,
        shared_packed=True,
        numa=True,
        isel=1048704,
        ix_ff=7 if external else 0,
    )


def _ldd_window(key):
    """Verified window-only builds. Preserve all compressed/other routes."""
    w = key.tokens
    if w in (5, 10, 20) and key == MonoBuild(
        tokens=w,
        tp=4,
        kt=True,
        compressed=False,
        experts=128,
        topk=3,
        ug_groups=1,
        swa_width=192,
        shuffled=True,
        shared_packed=True,
        numa=True,
    ):
        return "db1"
    if w in (6, 12) and key == MonoBuild(
        tokens=w,
        tp=4,
        kt=True,
        compressed=False,
        experts=384,
        topk=6,
        swa_width=128,
        tok_par=w == 12,
        ug_groups=1 if w == 6 else 2,
        eng_host=w == 6,
        shuffled=True,
        shared_packed=True,
        numa=True,
    ):
        return "ini" + str(w)
    return None


def selected_k2(key):
    window = _ldd_window(key)
    if window is not None:
        from importlib import import_module

        mod = import_module(f"{__package__}.{window}")
        args = msgspec.structs.asdict(key)
        if window != "db1":
            args["ka_mode"] = 1
        return mod.build_mono_k2(mod.MonoBuild(**args))
    if _ldb_index(key):
        from importlib import import_module

        mod = import_module(f"{__package__}.fk{key.tokens}")
        return mod.build_mono_k2(mod.MonoBuild(**msgspec.structs.asdict(key)))
    if _lcv_regular(key):
        from importlib import import_module

        w = key.tokens
        name = {6: "gu6", 12: "ew12", 24: "qr4w24"}[w]
        mod = import_module(f"{__package__}.{name}")
        extra = dict(un=3, wire=3) if w == 6 else dict(m7=2 if w == 12 else 3)
        return mod.build_mono_k2(
            mod.MonoBuild(ka_mode=1, **extra, **msgspec.structs.asdict(key))
        )
    # sr / rx, the only builds of joined 9 and 31 outside the regular keys, served no width
    assert key.joined not in (9, 31), key
    return build_mono_k2(key)


def selected_external(key):
    """Only called for pinned external rows or an exchange, never FULL."""
    if not key.ix_ff:
        return build_mono_k2(key)
    from importlib import import_module

    w = key.tokens
    assert key.ix_ff == 7 and key.index and key.compressed and not key.eng_host
    assert key.tp == 4 and key.kt and key.shuffled and key.numa and key.shared_packed
    assert (
        key.experts == 384 and key.topk == 6 and key.ug_groups == (1 if w == 6 else 2)
    )
    assert (
        not key.schedule and not key.joined and not key.timeline and not key.fault_site
    )
    assert (w, key.tok_par, key.exchange_kt, key.isel) in (
        (6, False, False, 1048704),
        (12, True, False, 1048704),
        (24, True, True, 0),
    )
    d = msgspec.structs.asdict(key)
    d.update(
        isel=0,
        ka_mode=1,
        joined={6: 9, 12: 3, 24: 31}[w],
        scales={6: 8, 12: 0, 24: 6}[w],
        warm_kib=0 if w == 6 else 128,
    )
    if w == 6:
        d.update(wire=3, un=3)
    else:
        d.update(m7=2 if w == 12 else 3)
    prefix = "stxt" if _ldb_index(key, True) else "xt"
    mod = import_module(f"{__package__}.{prefix}{w}")
    return mod.build_mono_k2(mod.MonoBuild(**d))


def addr_kernel(key):
    """Never substitute a producer or an in-layer FULL launcher."""
    from importlib import import_module

    w = key.tokens
    assert w in (6, 12, 24) and key.tp == 4 and key.tok_par == (w != 6)
    assert key.index and key.isel == 1048704 and not key.exchange_kt and not key.ix_ff
    assert key.shuffled and key.numa and key.shared_packed and key.kt and key.compressed
    assert not (
        key.schedule or key.joined or key.timeline or key.eng_host or key.fault_site
    )
    assert (
        key.experts == 384 and key.topk == 6 and key.ug_groups == (1 if w == 6 else 2)
    )
    prefix = "stxa" if _ldb_index(key) else "xa"
    mod = import_module(f"{__package__}.{prefix}{w}")
    d = msgspec.structs.asdict(key)
    d.update(
        ix_ff=7,
        exchange_kt=w == 24,
        isel=0,
        joined={6: 9, 12: 3, 24: 31}[w],
        scales={6: 8, 12: 0, 24: 6}[w],
        warm_kib=0 if w == 6 else 128,
    )
    if w == 6:
        d.update(un=3, wire=3)
    else:
        d.update(m7=2 if w == 12 else 3)
    return mod.build_mono_k2(mod.MonoBuild(ka_mode=1, **d))


def _mix_key(k):
    w = k.tokens
    return w in (6, 12, 24) and k == MonoBuild(
        tokens=w,
        tp=4,
        kt=True,
        fold=True,
        experts=384,
        topk=6,
        swa_width=128,
        tok_par=w != 6,
        ug_groups=1 if w == 6 else 2,
        shuffled=True,
        numa=True,
        wqkv_overlap=w != 6,
        uniform_chain=w == 6,
        warm_kib=0 if w == 6 else 64,
    )


def _mix_launch(k):
    assert _mix_key(k)
    if k.tokens == 12:
        from . import qvprwide

        return qvprwide.build_mono_k1(
            qvprwide.MonoBuild(qp=1, **msgspec.structs.asdict(k))
        )
    if k.tokens == 24:
        from . import d2mix

        return d2mix.build_mono_k1(d2mix.MonoBuild(qp=1, **msgspec.structs.asdict(k)))
    from . import direct_qp

    return direct_qp.build_mono_k1(
        direct_qp.MonoBuild(qp=1, **msgspec.structs.asdict(k))
    )


def _pack_mix(x):
    import torch

    assert x.shape == (24, 20480) and x.is_contiguous() and x.dtype == torch.float32
    u = x.view(torch.int32)
    p = u.view(24, 4, 160, 32).permute(2, 0, 1, 3).contiguous().view(160, 24, 8, 4, 4)
    p = p.permute(0, 2, 4, 1, 3).contiguous()
    assert p.data_ptr() % 16 == 0
    undo = (
        p.permute(0, 3, 1, 4, 2)
        .contiguous()
        .view(160, 24, 4, 32)
        .permute(1, 2, 0, 3)
        .contiguous()
        .view_as(u)
    )
    assert torch.equal(u, undo)
    return p.view_as(u).view(torch.float32)
