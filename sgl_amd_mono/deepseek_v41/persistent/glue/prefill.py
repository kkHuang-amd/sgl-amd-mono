# SPDX-License-Identifier: Apache-2.0
"""Prefill indexer kernels compiled once, not per context length: aiter's FP4 MQA logits with
the block-table stride an argument (bitwise aiter's, checked at the first call), the schedule's
Triton kernels unspecialized and prewarmed."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import os
import time

import torch

_LOGGER = logging.getLogger(__name__)

AITER_MODULE = "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill"
SCHEDULE_MODULE = "sglang.kernels.ops.attention.dsv4.fp4_indexer_schedule_hip"
ROW_PLAN_STEPS = 14  # aiter's row plan search: s_max up to 2**13
PREP_INTS = (
    "pt_src_stride",
    "pt_dst_stride",
    "T",
    "P",
    "s_max",
    "w_src",
    "w_dst",
    "pt_tiles_per_row",
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/attention/dsv4/fp4_indexer_schedule_hip.py": (
        "_prefill_schedule_prep_kernel",
        "MAX_FUSED_ROWS",
        "build_prefill_schedule",
        "build_prefill_schedule(page_table)",
        "build_prefill_schedule(local_ends)",
        "build_prefill_schedule(cta_info_out)",
        "build_prefill_schedule(parallel_unit_num)",
        "build_prefill_schedule(max_seq_len)",
        "build_prefill_schedule(block_k)",
    ),
    "kernels/ops/attention/dsv4/fp4_indexer_hip.py": ("_guarded_pages",),
}

# (old, new) edits of aiter's module: the table's width and stride arguments of the kernel and its launcher
_EDITS = (
    (
        "from ..tensor_shim import _run_compiled",
        "from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled",
    ),
    (
        "from .pa_mqa_logits_fp4_common import (",
        "from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_common import (",
    ),
    (
        "        stride_out_row: Int32,\n        weight_scale: fx.Float32,\n    ):\n",
        "        stride_out_row: Int32,\n        weight_scale: fx.Float32,\n"
        "        stride_bt_row: Int32,\n        blocks_bt_row: Int32,\n    ):\n",
    ),
    (
        "valid = (token_local_base < local_end) & (bi_base < max_blocks_per_seq)",
        "valid = (token_local_base < local_end) & (bi_base < blocks_bt_row)",
    ),
    (
        "phys_vec = bt_bt[batch_id * _stride_bt + safe_bi]",
        "phys_vec = bt_bt[batch_id * stride_bt_row + safe_bi]",
    ),
    (
        "        stride_out: fx.Int32,\n        weight_scale: fx.Float32,\n"
        "        gx: fx.Int32,\n        stream: fx.Stream,\n    ):\n",
        "        stride_out: fx.Int32,\n        weight_scale: fx.Float32,\n"
        "        gx: fx.Int32,\n        stride_bt: fx.Int32,\n        blocks_bt: fx.Int32,\n"
        "        stream: fx.Stream,\n    ):\n",
    ),
    (
        "kfn(out, q, qs, kv, kvs, bt, w, cta_info_, stride_out, weight_scale).launch(",
        "kfn(out, q, qs, kv, kvs, bt, w, cta_info_, stride_out, weight_scale, stride_bt, blocks_bt).launch(",
    ),
    (
        "        max_blocks_per_seq=max_blocks_per_seq,\n        num_warps=num_warps,\n        heads=heads,\n"
        "        head_dim=head_dim,\n        kv_page_stride=kv_cache.stride(0),\n"
        "        kv_scale_page_stride=kv_scale.stride(0),\n        block_table_stride=block_tables.stride(0),\n",
        "        max_blocks_per_seq=0,\n        num_warps=num_warps,\n        heads=heads,\n"
        "        head_dim=head_dim,\n        kv_page_stride=kv_cache.stride(0),\n"
        "        kv_scale_page_stride=kv_scale.stride(0),\n        block_table_stride=0,\n",
    ),
    (
        "        float(weight_scale),\n        n_ctas,\n        stream,\n    )\n    return out\n",
        "        float(weight_scale),\n        n_ctas,\n        block_tables.stride(0),\n"
        "        max_blocks_per_seq,\n        stream,\n    )\n    return out\n",
    ),
)


def _strided_module():
    from sgl_amd_mono.common.hip_ext import cache_dir

    spec = importlib.util.find_spec(AITER_MODULE)
    if spec is None or spec.origin is None:
        return None, "aiter has no FP4 prefill MQA logits module"
    src = open(spec.origin).read()
    for old, new in _EDITS:
        if src.count(old) != 1:
            return None, f"aiter's source differs at {old.strip()[:60]!r}"
        src = src.replace(old, new)
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    path = cache_dir() / "py" / f"pa_mqa_logits_fp4_prefill_strided_{digest}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(src)
        tmp.replace(path)
    mspec = importlib.util.spec_from_file_location(
        f"mono_pa_mqa_logits_fp4_prefill_{digest}", path
    )
    module = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(module)
    return module, None


class _Checked:
    """The strided launch, checked bitwise against aiter's at the first eager call."""

    def __init__(self, strided, original):
        self._strided, self._original = strided, original
        self._checked, self.off = False, False

    def __call__(self, *args, **kwargs):
        if self.off:
            return self._original(*args, **kwargs)
        if self._checked or torch.cuda.is_current_stream_capturing():
            return self._strided(*args, **kwargs)
        self._checked = True
        out = kwargs.pop("out", None)
        want = self._original(*args, **kwargs, out=None if out is None else out.clone())
        try:
            got = self._strided(*args, **kwargs, out=out)
        except Exception as e:  # noqa: BLE001
            _LOGGER.warning(
                "DSV4.1 prefill MQA logits: the strided kernel failed (%s); aiter's runs",
                e,
            )
            got = None
        # rows no CTA writes keep whatever they held, NaN too: compare the bits
        if got is not None and torch.equal(
            got.view(torch.int32), want.view(torch.int32)
        ):
            return got
        self.off = True
        _LOGGER.warning(
            "DSV4.1 prefill MQA logits: the strided kernel differs; aiter's runs"
        )
        if out is not None:
            out.copy_(want)
            return out
        return want


def _unspecialized(kernel):
    import triton

    names = [p.name for p in kernel.params if not p.is_constexpr]
    return triton.jit(kernel.fn, do_not_specialize=names)


class _FixedSteps:
    """aiter's row plan with ROW_PLAN_STEPS search steps (surplus steps change nothing),
    so one variant serves every context length."""

    def __init__(self, kernel):
        self.kernel, self.fn = kernel, kernel.fn

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            if kwargs.get("SEARCH_STEPS", ROW_PLAN_STEPS) <= ROW_PLAN_STEPS:
                kwargs["SEARCH_STEPS"] = ROW_PLAN_STEPS
            return launch(*args, **kwargs)

        return run


def _patch_mqa_logits() -> str:
    import aiter.ops.flydsl as flydsl_ops

    module, why = _strided_module()
    if module is None:
        return why
    flydsl_ops.flydsl_pa_mqa_logits_fp4_prefill = _Checked(
        module.flydsl_pa_mqa_logits_fp4_prefill,
        flydsl_ops.flydsl_pa_mqa_logits_fp4_prefill,
    )
    return "the block table's width and stride arguments"


def _patch_schedule() -> str:
    mod = importlib.import_module(SCHEDULE_MODULE)
    kernel = getattr(mod, "_prefill_schedule_prep_kernel", None)
    if getattr(kernel, "fn", None) is None:
        return "no _prefill_schedule_prep_kernel"
    if not set(PREP_INTS) <= set(getattr(kernel, "arg_names", PREP_INTS)):
        return "its integer arguments differ"
    mod._prefill_schedule_prep_kernel = _unspecialized(kernel)
    aiter_mod = importlib.import_module(AITER_MODULE)
    cta = getattr(aiter_mod, "_prefill_cta_info_kernel", None)
    if getattr(cta, "fn", None) is not None:
        aiter_mod._prefill_cta_info_kernel = _unspecialized(cta)
    return "arguments unspecialized"


def _patch_row_plan() -> str:
    mod = importlib.import_module(AITER_MODULE)
    kernel = getattr(mod, "_prefill_row_plan_kernel", None)
    if getattr(kernel, "fn", None) is None or not {
        "T",
        "P",
        "block_k",
        "s_max",
        "SEARCH_STEPS",
    } <= set(getattr(kernel, "arg_names", ())):
        return "aiter's row plan kernel differs"
    mod._prefill_row_plan_kernel = _FixedSteps(_unspecialized(kernel))
    return f"{ROW_PLAN_STEPS} search steps, arguments unspecialized"


_KERNELS = "sglang.kernels.ops.attention.dsv4."
# Triton launches of a prefill with integers that follow the context: (module, kernel, those integers)
_COLUMNS = (
    ("attn_glue_hip", "_page_table_from_req_to_token_kernel", ("num_cols",)),
    ("attn_glue_hip", "_expand_index_page_table_kernel", ("n_pages", "pt_stride")),
    (
        "candidate_blocks_hip",
        "_candidate_block_scores_kernel",
        ("width", "num_blocks", "out_stride"),
    ),
    ("candidate_blocks_hip", "_map_compact_selection_kernel", ("pt_stride", "n_pages")),
    ("metadata_kernel", "_init_compressed_attn_metadata_kernel", ("max_pages",)),
    (
        "fp4_indexer_schedule_hip",
        "_pad_page_table_kernel",
        ("src_stride", "dst_stride", "w_src", "w_dst"),
    ),
)


class _ByLength:
    """A Triton launch in one build for every length; a captured graph keeps SGLang's own."""

    def __init__(self, kernel):
        self.kernel, self.fn, self.one = kernel, kernel.fn, _unspecialized(kernel)
        self.gpu = torch.cuda.is_available()

    def __getitem__(self, grid):
        own = self.gpu and torch.cuda.is_current_stream_capturing()
        return (self.kernel if own else self.one)[grid]


def _patch_columns() -> str:
    found = []
    for name, kernel, ints in _COLUMNS:
        mod = importlib.import_module(_KERNELS + name)
        k = getattr(mod, kernel, None)
        if getattr(k, "fn", None) is None or not set(ints) <= {
            p.name for p in k.params
        }:
            return f"{kernel} differs, SGLang's own launches stay"
        found.append((mod, kernel, k))
    for mod, kernel, k in found:
        setattr(mod, kernel, _ByLength(k))
    return f"{len(found)} launches without the context's length"


def _made_up(device, rows=32, pages=40, width=36):
    """Arguments of one score launch as the prefill gives them: a CTA a row, lengths from none to the whole table."""
    from sgl_amd_mono.deepseek_v41.config import HF_CONFIG

    heads = HF_CONFIG["index_n_heads"]
    g = torch.Generator(device).manual_seed(1)
    i32 = dict(dtype=torch.int32, device=device)

    def u8(*shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device=device, generator=g
        )

    ends = torch.arange(rows, **i32) * (width * 64) // (rows - 1)
    row = torch.arange(rows, **i32)
    zero = torch.zeros(rows, **i32)
    info = (
        torch.stack([row, row, zero, ((ends + 255) // 256).clamp(min=1), zero, ends], 1)
        .to(torch.int32)
        .contiguous()
    )
    args = (
        u8(rows, heads, 64),
        u8(rows, 1, 4, 16, 4, lo=120, hi=134),
        u8(pages, 1, 4, 64, 16),
        u8(pages, 1, 4, 64, lo=120, hi=134),
        torch.randint(0, pages, (rows, width), generator=g, **i32),
        torch.randn((rows, heads), device=device, generator=g).to(torch.bfloat16),
        row,
        zero,
        ends,
        width * 64,
    )
    return args, dict(
        weight_scale=1.0,
        block_k=256,
        kv_block_size=64,
        num_warps=4,
        cta_info=info,
        n_ctas=rows,
        out=torch.zeros((rows, width * 64), dtype=torch.float32, device=device),
    )


def _build_width(device) -> str:
    """The score launch built and compared with aiter's now, not in the first long request."""
    import aiter.ops.flydsl as flydsl_ops

    launch = flydsl_ops.flydsl_pa_mqa_logits_fp4_prefill
    if not isinstance(launch, _Checked):
        return "aiter's build for each width"
    args, kwargs = _made_up(device)
    try:
        launch(*args, **kwargs)
    except Exception:
        launch._checked = False  # not compared: the first prefill does it
        raise
    return (
        "aiter's build for each width"
        if launch.off
        else "one build for every width, equal to aiter's"
    )


def _build_columns(device) -> str:
    glue = importlib.import_module(_KERNELS + "attn_glue_hip")
    blocks = importlib.import_module(_KERNELS + "candidate_blocks_hip")
    i32 = dict(dtype=torch.int32, device=device)
    page, wide = 256, 1024
    slots, req = (
        torch.zeros((1, wide * page), **i32),
        torch.zeros(1, dtype=torch.int64, device=device),
    )
    for k in range(
        wide.bit_length()
    ):  # its block is a power of two of the columns, 1024 at most
        glue.page_table_from_req_to_token(slots, req, page << k, page)
    for n in (2, 4):  # index-K pages in a page, at ratio 2 and 1
        glue.expand_index_page_table(torch.zeros((1, 16), **i32), n)
    one = torch.ones(1, **i32)
    blocks.candidate_block_scores(
        torch.zeros((1, 4096), device=device), one, block_size=8, fill_tail=False
    )
    top = 512
    for raw in (False, True):
        blocks._map_compact_selection_kernel[(1,)](
            torch.full((1, top), -1, **i32), torch.zeros((1, 2048), **i32), one, torch.zeros((1, 16), **i32),
            torch.zeros((1, top), **i32), torch.zeros((1, top), **i32), 2048, 16, top, 16,
            BLOCK_SIZE=8, PAGE_SIZE=64, TOPK=top, BLOCK=top, WRITE_RAW=raw, SORT=False, PAD_KEY=torch.iinfo(torch.int32).max,
        )  # fmt: skip
    return "columns built"


def _build_lengths(device) -> None:
    t0, said = time.perf_counter(), []
    for build in (_build_width, _build_columns):
        try:
            said.append(build(device))
            torch.cuda.synchronize(device)
        except Exception as e:  # noqa: BLE001 (a prefill builds what is missing, as before)
            said.append(f"{build.__name__}: {type(e).__name__}: {e}"[:200])
    _LOGGER.info(
        "DSV4.1 prefill lengths: %s, %.1f s", "; ".join(said), time.perf_counter() - t0
    )


_ACTIVE = []


def install() -> None:
    _ACTIVE.append(True)
    for name, patch in (
        ("mqa_logits", _patch_mqa_logits),
        ("schedule", _patch_schedule),
        ("row_plan", _patch_row_plan),
        ("columns", _patch_columns),
    ):
        try:
            how = patch()
        except Exception as e:  # noqa: BLE001
            how = f"{type(e).__name__}: {e}"
        _LOGGER.info("DSV4.1 prefill %s: %s", name, how)


def prewarm(device) -> None:
    """The prefill schedule's kernel variants (a power of two of the rows) compiled now,
    not at the first prefill of each row count."""
    if not _ACTIVE:
        return
    _build_lengths(device)
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import _guarded_pages
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_schedule_hip import (
        MAX_FUSED_ROWS,
        build_prefill_schedule,
    )

    t0 = time.perf_counter()
    rows = [16 << i for i in range(16) if 16 << i <= MAX_FUSED_ROWS] + [
        2 * MAX_FUSED_ROWS
    ]
    try:
        for t in rows:
            ctas = max(1024, t)
            build_prefill_schedule(
                page_table=torch.zeros((t, 4), dtype=torch.int32, device=device),
                local_ends=torch.full((t,), 64, dtype=torch.int32, device=device),
                cta_info_out=torch.empty((ctas, 6), dtype=torch.int32, device=device),
                parallel_unit_num=ctas,
                max_seq_len=_guarded_pages(4, 4) * 64,
                block_k=256,
            )
        torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001
        _LOGGER.warning("DSV4.1 prefill schedule prewarm: %s: %s", type(e).__name__, e)
        return
    _LOGGER.info(
        "DSV4.1 prefill schedule: %d row counts compiled in %.1f s",
        len(rows),
        time.perf_counter() - t0,
    )
