"""The in-layer indexer's selection (``common.select.radix_select``) on one gfx950.

``select``: a CTA a row ranks up to 8192 fp32 values (an index segment, 32 keys a thread) and writes
its top 512 places in place order; checked against the stable lowest-index top-k of the same order
keys (ties, -0 / +0, +-inf, NaN, rows shorter than 512, rows of exactly 512), and timed per select
with the select repeated inside one launch (one CTA's latency, as inside K2).

  python check_index_select.py select [--rows 6] [--reps 200]
"""

import argparse
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import rsrc
from sgl_amd_mono.common.plan import THREADS
from sgl_amd_mono.deepseek_v41.persistent.gfx950.common.select import (
    order_key,
    radix_select,
    radix_slot,
    select_words,
)

SEG = 8192
TOPK = 512
PER = SEG // THREADS
_STREAM = fx.Stream(None)


def build_select_check(rows):
    name = kernel_symbol("dsv41_isel_check", k=TOPK, s=rows)
    words = (select_words(TOPK) + 3) // 4 * 4

    @fx.struct
    class SelLds:
        sel: fx.Array[fx.Int32, words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def isel(vals: Int64, lens: Int64, out: Int64, reps: Int32):
        tid = fx.thread_idx.x
        row = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(SelLds).peek().sel.ptr
        n = fx.Int32(bo.buffer_load(rsrc(lens), row, vec_width=1, dtype=T.i32))
        base = tid * PER
        keys = []
        for q in range_constexpr(PER // 4):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(vals), row * SEG + base + 4 * q, vec_width=4, dtype=T.i32
                )
            )
            keys += [order_key(fx.Int32(v[e])) for e in range(4)]
        n_out = Int32(0)
        for _ in range(reps):
            n_out = radix_select(lds, tid, keys, base, n, TOPK)
        for r in range_constexpr(TOPK // THREADS):
            p = tid + THREADS * r
            _, place = radix_slot(lds, p, n_out, TOPK)
            bo.buffer_store(place, rsrc(out), row * TOPK + p)

    @flyc.jit
    def launch(
        vals: Int64, lens: Int64, out: Int64, reps: Int32, stream: fx.Stream = _STREAM
    ):
        isel(vals, lens, out, reps).launch(
            grid=(rows,), block=(THREADS,), stream=stream
        )

    return launch


def order_keys_u32(vals: torch.Tensor) -> torch.Tensor:
    """``order_key`` on the host, as int64 holding the u32."""
    b = vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    neg = b >= 1 << 31
    return torch.where(neg, (~b) & 0xFFFFFFFF, b | (1 << 31))


def reference(vals: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Each row's top TOPK places by order key, ties to the lower place, in place order, -1 padded."""
    rows, w = vals.shape
    key = order_keys_u32(vals)
    col = torch.arange(w, device=vals.device)[None]
    key = torch.where(col < lens[:, None], key, torch.full_like(key, -1))
    idx = torch.sort(key, dim=1, descending=True, stable=True).indices[:, :TOPK]
    n = lens.clamp(max=TOPK)
    idx = torch.where(
        torch.arange(TOPK, device=vals.device)[None] < n[:, None], idx, w + 1
    )
    idx = idx.sort(1).values
    return torch.where(idx > w, torch.full_like(idx, -1), idx).to(torch.int32)


def cases(rows: int, dev):
    g = torch.Generator(device="cpu").manual_seed(0)
    full = torch.full((rows,), SEG, dtype=torch.int32)
    mixed = torch.randint(1, SEG + 1, (rows,), generator=g, dtype=torch.int32)
    mixed[0], mixed[-1] = TOPK, TOPK - 1 if rows > 1 else TOPK
    yield "float", torch.randn(rows, SEG, generator=g), full
    yield "float mixed lens", torch.randn(rows, SEG, generator=g), mixed
    yield "ties", torch.randint(0, 40, (rows, SEG), generator=g).float(), full
    yield (
        "ties mixed lens",
        torch.randint(0, 40, (rows, SEG), generator=g).float(),
        mixed,
    )
    yield "all equal", torch.full((rows, SEG), 0.5), full
    sp = torch.randn(rows, SEG, generator=g)
    m = torch.randint(0, 8, (rows, SEG), generator=g)
    sp[m == 0] = 0.0
    sp[m == 1] = -0.0
    sp[m == 2] = float("inf")
    sp[m == 3] = float("-inf")
    sp[m == 4] = float("nan")
    sp[m == 5] = -float("nan")
    yield "specials", sp, full
    yield (
        "short",
        torch.randn(rows, SEG, generator=g),
        torch.randint(0, TOPK + 1, (rows,), generator=g, dtype=torch.int32),
    )


def check_select(args) -> bool:
    dev = torch.device("cuda")
    launch = build_select_check(args.rows)
    ok = True
    for name, vals, lens in cases(args.rows, dev):
        vals, lens = vals.to(dev).contiguous(), lens.to(dev).contiguous()
        out = torch.full((args.rows, TOPK), -7, dtype=torch.int32, device=dev)
        _run_compiled(launch, vals.data_ptr(), lens.data_ptr(), out.data_ptr(), 1,
                      torch.cuda.current_stream())  # fmt: skip
        torch.cuda.synchronize()
        ref = reference(vals, lens)
        bad = int((out != ref).any(1).sum())
        ok &= bad == 0
        print(f"select {name}: rows differing {bad}/{args.rows}")
    vals = torch.randn(args.rows, SEG, device=dev)
    lens = torch.full((args.rows,), SEG, dtype=torch.int32, device=dev)
    out = torch.empty(args.rows, TOPK, dtype=torch.int32, device=dev)
    times = {}
    for reps in (1, args.reps):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for it in range(4):
            if it == 3:
                ev[0].record()
            _run_compiled(launch, vals.data_ptr(), lens.data_ptr(), out.data_ptr(), reps,
                          torch.cuda.current_stream())  # fmt: skip
        ev[1].record()
        torch.cuda.synchronize()
        times[reps] = ev[0].elapsed_time(ev[1]) * 1e3
    per = (times[args.reps] - times[1]) / (args.reps - 1)
    print(
        f"select time: {per:.2f} us a select of {SEG} keys ({args.rows} rows, launch of 1 rep "
        f"{times[1]:.1f} us)"
    )
    return ok


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["select"])
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--reps", type=int, default=200)
    args = p.parse_args()
    ok = check_select(args)
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
