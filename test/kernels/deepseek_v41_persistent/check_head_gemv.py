# SPDX-License-Identifier: Apache-2.0
"""The one-launch simulated-accept head (``verify_head_gemv``) on every TP rank: its
rounded logits against torch's bf16 LM head GEMM, and its outputs bit for bit against
``verify_head`` (four launches) run on those same logits; graph replays; timings
against the LM head GEMM + ``verify_head``. An output or a replay that differs fails
every rank; the logits beyond one ulp have no limit and are only printed.

torchrun --nproc-per-node 4 --master-port 29631 check_head_gemv.py [--vocab 129280] [--trials 10]
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from check_ffn import finish


class Case:
    def __init__(
        self, g, bs, slots, vocab, rank, tp, device, *, greedy, sim_len, hidden=5120
    ):
        per = vocab // tp
        self.start, self.width = rank * per, per
        self.x = (
            torch.randn(bs * slots, hidden, generator=g, device=device)
        ).bfloat16()
        self.cand = torch.randint(0, vocab, (bs, slots), generator=g, device=device)
        temps = torch.tensor(
            [1.0, 0.7, 1.3, 1.0, 0.9, 1.1, 1.0, 0.8] * 2, device=device
        )[:bs]
        self.temps = torch.zeros(bs, device=device) if greedy else temps
        self.sim_temps = self.temps.clone()
        self.sim_len = torch.full((1,), sim_len, dtype=torch.int64, device=device)
        self.sim_seed = torch.randint(0, 2**31, (1,), generator=g, device=device).int()
        self.offset = torch.zeros(1, dtype=torch.int64, device=device)
        self.seq_lens = torch.randint(100, 10000, (bs,), generator=g, device=device)
        self.verify_lens = torch.full((bs,), slots, dtype=torch.int64, device=device)
        self.gate = torch.ones(1, dtype=torch.int32, device=device)
        self.bs, self.slots, self.vocab = bs, slots, vocab


class Heads:
    def __init__(self, ex, device, w, max_bs, slots, start, width, vocab):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

        self.ex, self.ops, self.w = ex, head.ops(), w
        self.start, self.width, self.vocab = start, width, vocab
        self.part = torch.empty(
            head.part_words(max_bs, slots, width), dtype=torch.float32, device=device
        )
        self.best = torch.zeros(
            head.gemv_best_words(max_bs, width), dtype=torch.float32, device=device
        )
        self.dbg = torch.zeros(max_bs, width, dtype=torch.float32, device=device)
        self.draft = torch.zeros(
            max_bs, slots - 1, width, dtype=torch.float32, device=device
        )
        self.key = torch.zeros(1, dtype=torch.int64, device=device)

        def outs():
            return dict(
                correct=torch.zeros(max_bs, dtype=torch.int64, device=device),
                bonus=torch.zeros(max_bs, dtype=torch.int64, device=device),
                trim=torch.zeros(max_bs, dtype=torch.int32, device=device),
                commit=torch.zeros(max_bs, dtype=torch.int32, device=device),
                new_seq=torch.zeros(max_bs, dtype=torch.int64, device=device),
                tokens=torch.zeros(max_bs, slots, dtype=torch.int64, device=device),
                gated=torch.zeros(max_bs, dtype=torch.int32, device=device),
            )

        self.o_new, self.o_old = outs(), outs()

    def gemv(self, c: Case, dbg: bool = False):
        o = self.o_new
        self.ops.verify_head_gemv(
            c.x, self.w, self.start, self.width, self.vocab, c.cand, c.temps, c.sim_temps,
            c.sim_len, c.sim_seed, c.seq_lens, c.verify_lens, c.gate, self.best,
            self.dbg if dbg else None, o["correct"], o["bonus"], o["trim"], o["commit"],
            o["new_seq"], o["tokens"], o["gated"], None, self.ex.calls, self.ex.peers,
            self.ex.rank, 5.0,
        )  # fmt: skip
        return {k: v[: c.bs] for k, v in o.items()}

    def old(self, c: Case, logits: torch.Tensor):
        o = self.o_old
        self.ops.verify_head(
            logits, 0, self.start, self.width, self.vocab, 0.0, self.draft, None, c.cand,
            c.temps, c.sim_temps, c.sim_len, c.sim_seed, self.key, c.offset, c.seq_lens,
            c.verify_lens, c.gate, self.part, o["correct"], o["bonus"], o["trim"], o["commit"],
            o["new_seq"], o["tokens"], o["gated"], None, self.ex.calls, self.ex.peers,
            self.ex.rank, 5.0,
        )  # fmt: skip
        return {k: v[: c.bs] for k, v in o.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=129280)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--wscale", type=float, default=0.03)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument(
        "--prof", type=int, default=0, help="bs of a profiled round (0: none)"
    )
    args = ap.parse_args()
    dist.init_process_group("nccl")
    rank, tp = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda")
    gloo = dist.new_group(backend="gloo")
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.head import launch as head

    ex = head.Exchange(gloo, rank, tp, device)
    S, V = 6, args.vocab
    per = V // tp
    gw = torch.Generator(device=device).manual_seed(100 + rank)
    w = (
        torch.randn(per, args.hidden, generator=gw, device=device) * args.wscale
    ).bfloat16()
    hs = Heads(ex, device, w, 12, S, rank * per, per, V)
    g = torch.Generator(device=device).manual_seed(7)
    fails, ulp_bad, exact, total = [], 0, 0, 0
    for t in range(args.trials):
        for bs in (1, 2, 3, 4, 8, 12):
            for greedy in (True, False):
                for sim in (0, 2, S - 1):
                    c = Case(
                        g,
                        bs,
                        S,
                        V,
                        rank,
                        tp,
                        device,
                        greedy=greedy,
                        sim_len=sim,
                        hidden=args.hidden,
                    )
                    got = {k: v.clone() for k, v in hs.gemv(c, dbg=True).items()}
                    xs = c.x.view(bs, S, -1)[:, sim]
                    want_logits = F.linear(xs, w).float()
                    mine = hs.dbg[:bs]
                    exact += int((mine == want_logits).sum())
                    total += mine.numel()
                    # within one bf16 ulp of torch's
                    ulp = (want_logits.abs() * 2.0**-7).clamp_min(2.0**-126)
                    ulp_bad += int(((mine - want_logits).abs() > ulp * 1.01).sum())
                    # the four-launch head on the same logits: rows other than the simulated one unread
                    logits = torch.zeros(
                        bs * S, per, dtype=torch.bfloat16, device=device
                    )
                    logits.view(bs, S, per)[:, sim] = mine.bfloat16()
                    want = hs.old(c, logits)
                    torch.cuda.synchronize()
                    bad = [
                        k
                        for k in want
                        if not torch.equal(want[k].long(), got[k].long())
                    ]
                    if bad:
                        fails.append((t, bs, greedy, sim, bad))
    # graph replays (call tags advance on the device)
    c = Case(g, 4, S, V, rank, tp, device, greedy=False, sim_len=2, hidden=args.hidden)
    want = {k: v.clone() for k, v in hs.gemv(c).items()}
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = hs.gemv(c)
    replay_bad = []
    for _ in range(5):
        graph.replay()
        torch.cuda.synchronize()
        replay_bad += [k for k in want if not torch.equal(want[k], got[k])]
    # timings in graphs, 20 calls a replay: one launch vs the LM head GEMM + four launches
    times = {}
    for bs in (1, 2, 4, 8):
        c = Case(
            g, bs, S, V, rank, tp, device, greedy=False, sim_len=2, hidden=args.hidden
        )
        logits = torch.empty(bs * S, per, dtype=torch.bfloat16, device=device)

        def old_path():
            torch.matmul(c.x, w.t(), out=logits)
            hs.old(c, logits)

        def gemm_only():
            torch.matmul(c.x, w.t(), out=logits)

        for name, fn in (
            ("new", lambda: hs.gemv(c)),
            ("old", old_path),
            ("gemm", gemm_only),
        ):
            fn()
            torch.cuda.synchronize()
            dist.barrier()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for _ in range(20):
                    fn()
            gr.replay()
            torch.cuda.synchronize()
            dist.barrier()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            ev[0].record()
            for _ in range(10):
                gr.replay()
            ev[1].record()
            torch.cuda.synchronize()
            times[(bs, name)] = ev[0].elapsed_time(ev[1]) * 1e3 / 200
    if args.prof:
        c = Case(
            g,
            args.prof,
            S,
            V,
            rank,
            tp,
            device,
            greedy=bool(os.environ.get("PROF_GREEDY")),
            sim_len=2,
            hidden=args.hidden,
        )
        logits = torch.empty(c.bs * S, per, dtype=torch.bfloat16, device=device)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(20):
                hs.gemv(c)
                torch.matmul(c.x, w.t(), out=logits)
                hs.old(c, logits)
            torch.cuda.synchronize()
        if rank == 0:
            for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[
                :8
            ]:
                print(
                    f"prof bs{c.bs} {e.count:4d} x {e.device_time_total / max(e.count, 1):8.2f} us {e.key[:70]}"
                )
    tline = " ".join(
        f"bs{b} new {times[(b, 'new')]:.1f} old {times[(b, 'old')]:.1f} gemm {times[(b, 'gemm')]:.1f} |"
        for b in (1, 2, 4, 8)
    )
    print(
        f"rank {rank}: fails {len(fails)} {fails[:3]} | logits exact {exact}/{total} beyond-1ulp {ulp_bad}"
        f" | replay {replay_bad or 'ok'} | us: {tline}",
        flush=True,
    )
    ex.close()
    judged = (
        ("outputs", fails),
        ("replay", replay_bad),
    )
    finish([name for name, bad in judged if bad], device)


if __name__ == "__main__":
    main()
