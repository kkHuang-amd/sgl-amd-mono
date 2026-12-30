"""Check K2, the attention back fused into the FFN launch, stage by stage (torchrun, TP2 or TP4).

XO against a torch attention, X8B and the pushed wo_b partial against wo_a / wo_b of K2's own
XO / X8B, the output bit for bit against the FFN launch fed that partial; the index-source,
window-only and token-parallel (this rank's rows) K2 bit for bit against the K2 of the same keys;
at the widths a K2 hosts an Engram projection (``stages.engram``), the hosting K2's outputs bit
for bit against the plain K2's and the kv it pushed to every rank's EKV slot against ``kv_ref``
(f64 of the dequantized operands; not bit for bit: the GEMV sums in its own order, so each
element within ``HOST_REL`` |ref| + ``HOST_SUM`` sum|x w| and at most ``HOST_SHARE`` of them off
bf16(ref)); then a graph replay (the hosted kv too).

``--served``: the same with the runner as the server makes it (the shared expert's weights
packed, the in-layer selection's bound that of the model's context), which takes the tuned
builds at 6, 12 and 24 rows (``runner.selected_k2``)."""

import argparse
import itertools
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from check_ffn import (
    HIDDEN,
    bf16_ulps,
    cos,
    deq_fp8_block,
    finish,
    make_weights,
    mono_weights,
    mxfp8_qdq,
    rel,
    scratch_region,
    seam_inputs,
)

from sgl_amd_mono.deepseek_v41.spec import NUMERICS, SPEC

HEAD_DIM, NOPE, ROPE = 512, 448, 64
DATA, SCALE_BYTES, REC = 576, 8, 584
WINDOW, TOPK = 128, 512
O_RANK = 1024
SWA_BLOCK, COMP_BLOCK = 64, 128
SWA_PAGES, COMP_PAGES = 48, 32
POSITIONS = 4096
WIDTHS = SPEC.devices["gfx950"].widths
# the hosted kv's bound (module docstring): a bf16 ulp, f32 summation slack, flipped roundings
HOST_REL, HOST_SUM, HOST_SHARE = 2.0**-7, 2.0**-14, 0.02
ENGRAM_K = 6144


def host_inputs(tp, shuffled, dev):
    """The hosted projection's wkv (alike on every rank: each rank reads its own rows),
    its MXFP8 rows for 6 steps' tokens and the f64 reference pieces: (host args less the
    slot, dequantized x, dequantized w)."""
    g = torch.Generator(device=dev).manual_seed(4242)
    n = 5 * HIDDEN
    w = (torch.randn(n, ENGRAM_K, generator=g, device=dev) * 4).clamp(-448, 448)
    w = w.to(torch.float8_e4m3fn)
    ws = torch.randint(118, 124, (n // 32, ENGRAM_K // 32), generator=g, device=dev)
    ws = ws.to(torch.uint8)
    x = (torch.randn(6, ENGRAM_K, generator=g, device=dev) * 2).clamp(-448, 448)
    x = x.to(torch.float8_e4m3fn)
    xs = torch.randint(118, 130, (6, ENGRAM_K // 32), generator=g, device=dev)
    xs = xs.to(torch.uint8)
    x_deq = x.float() * torch.exp2(xs.float() - 127).repeat_interleave(32, 1)
    wk = w
    if shuffled:
        from aiter.ops.shuffle import shuffle_weight

        wk = shuffle_weight(w, (16, 16))
    return dict(w=wk, ws=ws, x=x, xs=xs, shuffled=shuffled), x_deq, deq_fp8_block(w, ws)


def ekv_kv(words):
    """EKV pairs int64 [M, P] -> (kv bf16 [M, 2 P], tags int32 [M, P])."""
    lo = (words & 0xFFFF).to(torch.int16)
    hi = ((words >> 16) & 0xFFFF).to(torch.int16)
    kv = torch.stack([lo, hi], -1).view(torch.bfloat16).reshape(words.shape[0], -1)
    return kv, (words >> 32).to(torch.int32)


def page_bytes(block):
    """A V4 page: ``block`` data rows, then ``block`` scale rows, padded to 576 B."""
    return -(-block * REC // DATA) * DATA


def make_cache(pages, block, g, dev):
    """A paged V4 cache of random records: (raw bytes [pages, page bytes], nope f32, rope f32)."""
    nope = (torch.randn(pages, block, NOPE, generator=g, device=dev) * 64).clamp(
        -448, 448
    )
    nope = nope.to(torch.float8_e4m3fn)
    rope = torch.randn(pages, block, ROPE, generator=g, device=dev).to(torch.bfloat16)
    # 7 UE8M0 codes (a 64-value tile each) and a pad byte
    codes = torch.randint(
        118, 126, (pages, block, 7), generator=g, device=dev, dtype=torch.uint8
    )
    scales = torch.cat([codes, torch.zeros_like(codes[..., :1])], -1)
    raw = torch.zeros(pages, page_bytes(block), dtype=torch.uint8, device=dev)
    data = torch.cat([nope.view(torch.uint8), rope.view(torch.uint8)], -1)
    raw[:, : block * DATA] = data.reshape(pages, -1)
    raw[:, block * DATA : block * REC] = scales.reshape(pages, -1)
    k_nope = nope.float() * torch.exp2(codes.float() - 127).repeat_interleave(64, -1)
    keys = torch.cat([k_nope, rope.float()], -1).reshape(pages * block, HEAD_DIM)
    return raw, keys


def key_lists(M, g, dev, pad_rows=()):
    """Each token's window slots and top-k compressed slots (-1: an invalid one), and the K2 key table."""
    kt = torch.full((M, WINDOW + TOPK), -1, dtype=torch.int32, device="cpu")
    klen = torch.zeros(2 * M, dtype=torch.int32, device="cpu")
    lists = []
    for t in range(M):
        if t in pad_rows:
            lists.append(([], []))
            continue
        nswa = int(torch.randint(1, WINDOW + 1, (1,), generator=g))
        ntopk = int(torch.randint(0, TOPK + 1, (1,), generator=g))
        swa = torch.randperm(SWA_PAGES * SWA_BLOCK, generator=g)[:nswa].tolist()
        comp = torch.randperm(COMP_PAGES * COMP_BLOCK, generator=g)[:ntopk].tolist()
        if ntopk > 2:
            comp[ntopk // 2] = -1  # an invalid top-k slot reads the zero record, masked
        for k, c in enumerate(comp):
            kt[t, k] = -1 if c < 0 else c | -(2**31)
        for j, s in enumerate(swa):
            kt[t, ntopk + j] = s
        klen[t], klen[M + t] = ntopk + nswa, ntopk
        lists.append((swa, comp))
    return kt.to(dev), klen.to(dev), lists


def source_keys(M, lists, dev):
    """The key table's sources, as K1 and an index source's K2 read them: SWA slots
    (-1 on a pad row), window slots and lengths, top-k slots and lengths."""
    slot = torch.full((M,), -1, dtype=torch.int64)
    swa_idx = torch.full((M, WINDOW), -1, dtype=torch.int32)
    topk = torch.full((M, TOPK), -1, dtype=torch.int32)
    swa_lens = torch.zeros(M, dtype=torch.int32)
    topk_lens = torch.zeros(M, dtype=torch.int32)
    for t, (swa, comp) in enumerate(lists):
        if not swa:
            continue  # a pad row
        slot[t] = swa[0]
        swa_idx[t, : len(swa)] = torch.tensor(swa, dtype=torch.int32)
        topk[t, : len(comp)] = torch.tensor(comp, dtype=torch.int32)
        swa_lens[t], topk_lens[t] = len(swa), len(comp)
    keys = tuple(x.to(dev) for x in (swa_idx, swa_lens, topk, topk_lens))
    return slot.to(dev), keys


def window_only(M, lists, dev):
    """The key table of the same windows without top-k rows (a compress ratio 0 layer)."""
    kt = torch.full((M, WINDOW + TOPK), -1, dtype=torch.int32)
    klen = torch.zeros(2 * M, dtype=torch.int32)
    for t, (swa, _) in enumerate(lists):
        kt[t, : len(swa)] = torch.tensor(swa, dtype=torch.int32)
        klen[t] = len(swa)
    return kt.to(dev), klen.to(dev)


def attention_xo(q, swa_keys, comp_keys, lists, sink, pos, cos_sin):
    """[M, H * 512] XO as K2 computes it: attention with the sink, bf16 o, inverse GPT-J
    RoPE of dims 448.., bf16 (exact softmax: K2 rounds p and partials to bf16)."""
    M, H, _ = q.shape
    o = torch.zeros(M, H, HEAD_DIM, device=q.device)
    for t, (swa, comp) in enumerate(lists):
        rows = [comp_keys[c] for c in comp if c >= 0] + [swa_keys[s] for s in swa]
        if not rows:
            continue
        k = torch.stack(rows).bfloat16().float()
        s = (q[t].float() @ k.T) * HEAD_DIM**-0.5  # [H, keys]
        m = torch.maximum(s.amax(1), sink)
        p = torch.exp(s - m[:, None])
        o[t] = (p @ k) / (p.sum(1) + torch.exp(sink - m))[:, None]
    o = o.bfloat16().float()
    cs = cos_sin[pos]  # [M, 64]: 32 cos, then 32 sin
    c, sn = cs[:, None, :32], cs[:, None, 32:]
    e, od = o[..., NOPE::2], o[..., NOPE + 1 :: 2]
    r = torch.stack([e * c + od * sn, od * c - e * sn], -1).flatten(-2)
    return torch.cat([o[..., :NOPE], r], -1).reshape(M, H * HEAD_DIM).bfloat16().float()


def pushed_partials(runner, rows, tp):
    """[tp, rows, 5120] bf16: every rank's wo_b partial as the last K2 pushed it into this
    rank's ATTN region (bf16 pairs next to their tags, ``seam.attn_region_pair``)."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.layer import (
        peer_half_bytes,
    )

    ep = int(runner.epoch[0].item()) - 1  # the K2 launch's epoch (run_ffn moved it on)
    base = (ep & 1) * peer_half_bytes(tp)
    words = runner.peer.bytes[base : base + tp * rows * HIDDEN // 2 * 8].view(
        torch.int32
    )
    return (
        words.view(tp, rows, HIDDEN // 2, 2)[..., 0].contiguous().view(torch.bfloat16)
    )


def tagged_words(region, name, words):
    """The first ``words`` value words of a scratch region of (value, tag) pairs
    (``region(name)``: its bytes, a dual region's copy 0)."""
    return region(name)[: words * 8].view(torch.int32).view(-1, 2)[:, 0].contiguous()


def mx_region(region, name, rows, cols):
    """A tagged scratch region of MXFP8 rows (e4m3 words, then an i32 E8M0 code a 32) dequantized."""
    q = (
        tagged_words(region, name, rows * cols // 4)
        .view(torch.float8_e4m3fn)
        .view(rows, cols)
        .float()
    )
    code = tagged_words(region, name + "s", rows * cols // 32).view(rows, -1)
    return (q.view(rows, -1, 32) * torch.exp2(code.float() - 127)[..., None]).view(
        rows, cols
    )


def mx_plain(scratch, layout, name, rows, cols):
    """A plain scratch region of MXFP8 rows (e4m3, then an i32 E8M0 code a 32) dequantized."""
    o, oc = layout[name][0], layout[name + "s"][0]
    q = scratch[o : o + rows * cols].view(torch.float8_e4m3fn).view(rows, cols).float()
    code = scratch[oc : oc + rows * cols // 8].view(torch.int32).view(rows, -1)
    return (q.view(rows, -1, 32) * torch.exp2(code.float() - 127)[..., None]).view(
        rows, cols
    )


def k2_timeline(M, tl) -> str:
    """Every mark K2 passed (the back's 0 .., the FFN's 16 ..) in median order, in µs."""
    marks = [k for k in range(28) if bool((tl[:, k] != 0).all())]
    t0 = tl[:, marks[0]].min()
    rel = (tl[:, marks] - t0).double() / 100.0  # 100 MHz ticks
    order = sorted(range(len(marks)), key=lambda i: rel[:, i].median().item())
    last = int(tl[:, 27].argmax()) if 27 in marks else 0
    lines = [f"M={M} K2 timeline (median CTA / last CTA / CTA {last}), us:"]
    for i in order:
        lines.append(
            f"  mark {marks[i]:2d} {rel[:, i].median().item():8.2f}"
            f" {rel[:, i].max().item():8.2f} {rel[last, i].item():8.2f}"
        )
    return "\n".join(lines)


ISEL_BOUND = 1 << 15  # two levels: up to 4 segments a row
SERVED_BOUND = (
    1 << 20
) + 128  # the model's longest context, as the server's runner has it
ISEL_CTXS = (20000, 700, 9000, 16400, 300, 8192, 513, 12000)


def isel_checks(runner, aw, mw, M, pos, swa_raw, slot, keys, dev):
    """The in-layer selection of M rows against K2i + SGLang's top-k of the same rows (sets,
    where no tie sits at the 512th value; the multiset of selected values always), the stable
    lowest-index top-k of K2i's logits (bit for bit, ascending column), the paged slots, and
    the K2 outputs and key table against the same build fed that selection after K1."""
    import importlib.util

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.token_par import token_par

    spec = importlib.util.spec_from_file_location(
        "k2i_test",
        os.path.join(os.path.dirname(__file__), "..", "test_deepseek_v41_k2i.py"),
    )
    kt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kt_mod)
    per_req = 6 if M % 6 == 0 else 1
    ctxs = [ISEL_CTXS[(M + r) % len(ISEL_CTXS)] for r in range(M // per_req)]
    case = kt_mod.fp4_case(ctxs=ctxs, seed=4000 + M, per_req=per_req, dev=dev)
    k2i = runner.k2i
    # a logit the scorer owes but does not write is then seen in both runs
    k2i.ilog.fill_(float("nan"))
    raw_ref, page_ref, _ = kt_mod.run_k2i(k2i=k2i, case=case, kind="full", ratio=1)
    torch.cuda.synchronize()
    bounds = case["bounds"]
    width = min(case["table"].shape[1] * 64, k2i.bound_max)
    ilog_ref = k2i.ilog[: M * width].view(M, width).clone()
    # the compressed cache every selected slot reads (the plane's pages, COMP_BLOCK rows a page)
    pages = case["payload"].shape[0] * 64 // COMP_BLOCK + 1
    comp_raw, _ = make_cache(
        pages, COMP_BLOCK, torch.Generator(device=dev).manual_seed(9), dev
    )
    swa_idx, swa_lens, _, _ = keys
    lens = bounds.clamp(max=TOPK).to(torch.int32)
    raw = torch.full((M, TOPK), -9, dtype=torch.int32, device=dev)
    page = torch.full_like(raw, -9)
    args = k2i.isel_args(
        rows=M, per_req=per_req, ratio=1, query=(case["q"], case["qscale"], case["w"]),
        plane=(case["payload"], case["kscale"]), page_table=case["table"], bounds=bounds,
        raw_out=raw,
    )  # fmt: skip
    k2 = lambda topk, isel, tok_par=False: runner.k2(  # noqa: E731
        aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK, slot=slot,
        keys=(swa_idx, swa_lens, topk, lens), index=True, isel=isel, tok_par=tok_par,
    )  # fmt: skip
    k2i.ilog.fill_(float("nan"))
    got = [t.clone() for t in k2(page, args)]
    torch.cuda.synchronize()
    kt_got = runner.kt[: M * (WINDOW + TOPK)].clone()
    ilog = k2i.ilog[: M * width].view(M, width)
    col = torch.arange(width, device=dev)[None]
    valid = col < bounds[:, None]
    same_logits = bool(((ilog == ilog_ref) | ~valid | (bounds[:, None] <= TOPK)).all())
    # the stable lowest-index top-k of the same logits, by order key
    b = ilog_ref.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where(b >= 1 << 31, (~b) & 0xFFFFFFFF, b | (1 << 31))
    key = torch.where(valid, key, torch.full_like(key, -1))
    idx = torch.sort(key, dim=1, descending=True, stable=True).indices[:, :TOPK]
    keep = torch.arange(TOPK, device=dev)[None] < lens[:, None]
    idx = torch.where(keep, idx, width + 1).sort(1).values
    stable = torch.where(idx > width, -1, idx).to(torch.int32)
    pt = case["table"].long()
    paged = torch.where(
        raw >= 0, pt.gather(1, (raw.clamp(min=0) // 64).long()) * 64 + raw % 64, -1
    ).to(torch.int32)

    def vals(r):
        # a row of at most TOPK columns selects them all and has no logits (``index_plan``):
        # its columns themselves
        v = torch.where(r >= 0, ilog_ref.gather(1, r.clamp(min=0).long()), 0.0)
        return torch.where(bounds[:, None] <= TOPK, r.float(), v)

    diff = (raw.sort(1).values != raw_ref.sort(1).values).any(1)
    same_vals = torch.equal(vals(raw).sort(1).values, vals(raw_ref).sort(1).values)
    ref = [t.clone() for t in k2(page.clone(), None)]
    torch.cuda.synchronize()
    again = k2(page, args)
    torch.cuda.synchronize()
    out = {
        "isel logits": same_logits,
        "isel stable top-k": torch.equal(raw, stable),
        "isel paged": torch.equal(page, paged),
        "isel SGLang multiset": same_vals,
        "isel outputs": all(torch.equal(a, b) for a, b in zip(got, ref))
        and torch.equal(kt_got, runner.kt[: M * (WINDOW + TOPK)]),
        "isel again": all(torch.equal(a, b) for a, b in zip(got, again)),
    }
    if token_par(M, runner.tp):
        # token parallel: the same selection, this rank's rows of the same outputs
        n = M // runner.tp
        mine = slice(runner.rank * n, (runner.rank + 1) * n)
        raw.fill_(-9)
        page.fill_(-9)
        tpo = k2(page, args, tok_par=True)
        torch.cuda.synchronize()
        out["isel token parallel"] = (
            torch.equal(raw, stable)
            and torch.equal(page, paged)
            and all(torch.equal(a[mine], b[mine]) for a, b in zip(tpo, got))
        )
    print(
        f"M={M} isel: ctxs {ctxs}, rows whose set differs from SGLang's {int(diff.sum())}/{M} "
        f"(ties), {' '.join(n for n, v in out.items() if not v) or 'ok'}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument(
        "--timeline", action="store_true", help="print each width's stage timeline"
    )
    ap.add_argument("--widths", default="", help="comma-separated widths to run")
    # K2 reads wo_b in aiter's (16, 16) preshuffle; the references keep row-major
    ap.add_argument("--shuffled", action="store_true")
    # an index source's in-layer selection on synthetic
    # FP4 planes: against K2i + SGLang's top-k of the same rows, and the K2 fed its selection
    ap.add_argument("--isel", action="store_true")
    ap.add_argument(
        "--served", action="store_true", help="the server's runner and its tuned builds"
    )
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.attention.plan import (
        Dims,
        xo_tagged,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.layer import (
        scratch_layout,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import (
        DSV41MonoRunner,
        K2Weights,
        _lcv_regular,
        _ldb_index,
        _ldd_window,
    )
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.token_par import token_par

    d = Dims(tp)
    w, _, _ = make_weights(tp, rank, dev)
    mw = mono_weights(w)
    mw.check(tp)
    if args.timeline:  # the runner builds its launches with stage marks
        os.environ["SGLANG_AMD_MONO_TIMELINE"] = "1"
    if args.served:
        if tp != 4 or not args.shuffled or args.timeline:
            ap.error("--served is TP4 with --shuffled, without --timeline")
        mw.pack_shared()
    runner = DSV41MonoRunner(
        tp, rank, cpu, dev, shuffled=args.shuffled, shared_packed=args.served
    )
    print(
        f"rank {rank} numa: {runner.numa_on}, word 0x{runner.numa_word:x}", flush=True
    )
    if args.isel:
        runner.enable_k2i(SERVED_BOUND if args.served else ISEL_BOUND)
        print(f"rank {rank} isel: bound {runner.isel_bound()}", flush=True)

    # the KV caches are alike on every rank; the heads, wo_a and wo_b are this rank's
    gc = torch.Generator(device=dev).manual_seed(5)
    swa_raw, swa_keys = make_cache(SWA_PAGES, SWA_BLOCK, gc, dev)
    comp_raw, comp_keys = make_cache(COMP_PAGES, COMP_BLOCK, gc, dev)
    gr = torch.Generator(device=dev).manual_seed(77 + rank)
    o_rows = d.groups * O_RANK

    def e8m0(*shape):
        return torch.randint(
            118, 124, shape, generator=gr, device=dev, dtype=torch.uint8
        )

    woa = (torch.randn(o_rows, d.group_k, generator=gr, device=dev) * 4).clamp(
        -448, 448
    )
    wob = (torch.randn(HIDDEN, o_rows, generator=gr, device=dev) * 4).clamp(-448, 448)
    woa = (woa.to(torch.float8_e4m3fn), e8m0(o_rows // 32, d.group_k // 32))
    wob = (wob.to(torch.float8_e4m3fn), e8m0(HIDDEN // 32, o_rows // 32))
    freqs = torch.outer(
        torch.arange(POSITIONS, device=dev).float(),
        1.0 / 10000 ** (torch.arange(32, device=dev).float() / 32),
    )
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()
    sink = torch.randn(d.heads, generator=gr, device=dev)
    wob_k = wob[0]
    if args.shuffled:
        from aiter.ops.shuffle import shuffle_weight

        wob_k = shuffle_weight(wob[0], (16, 16))
    aw = K2Weights(
        woa=woa[0], woa_s=woa[1], wob=wob_k, wob_s=wob[1], sink=sink, cos_sin=cos_sin
    )
    aw.check(d)

    fails, steps = [], []
    widths = tuple(int(w) for w in args.widths.split(",")) if args.widths else WIDTHS
    host_w = None
    if any(runner.host_fits(M, False) for M in widths):
        # the tuned window-only build hosts a row-major wkv
        host_w, x_deq, w_deq = host_inputs(tp, args.shuffled and not args.served, dev)
        kv_full = x_deq.double() @ w_deq.double().T  # [6, (HC + 1) HIDDEN]
        kv_sum = x_deq.double().abs() @ w_deq.double().abs().T
        del w_deq
    for M in widths:
        # alike on every rank: the step's metadata
        gk = torch.Generator().manual_seed(1000 + M)
        pad = (M - 1,) if M >= 6 else ()
        kt, klen, lists = key_lists(M, gk, dev, pad_rows=pad)
        pos = torch.randint(0, POSITIONS, (M,), generator=gk).to(dev)
        _, res, post, comb, pre = seam_inputs(M, tp, rank, dev)
        q = (
            torch.randn(M, d.heads, HEAD_DIM, generator=gr, device=dev) * 0.05
        ).bfloat16()
        runner.q[:M] = q
        runner.res_mid[:M], runner.post_a[:M] = res, post
        runner.comb_a[:M], runner.pre_a[:M] = comb, pre
        runner.kt[: M * (WINDOW + TOPK)] = kt.reshape(-1)
        runner.klen[: 2 * M] = klen
        out, res_o, post_o, comb_o, pre_o = runner.k2(
            aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK
        )
        torch.cuda.synchronize()
        if args.timeline:
            for _ in range(5):
                runner.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK)
            torch.cuda.synchronize()
            if rank == 0:
                print(k2_timeline(M, runner.timeline(M).cpu()), flush=True)
        lay, sc = scratch_layout(M, tp, **runner.route_at(M)), runner.scratch(M)
        region = lambda n, M=M: scratch_region(runner, M, n)  # noqa: E731
        live = torch.tensor([t not in pad for t in range(M)], device=dev)
        # XO: the attention, combine, inverse RoPE and MXFP8 (dequantized)
        if xo_tagged(M, tp):
            xo = mx_region(region, "xo8", M, d.q_rows)
        else:
            xo = mx_plain(sc, lay, "xo8", M, d.q_rows)
        xo_bf = attention_xo(q, swa_keys, comp_keys, lists, sink, pos, cos_sin)
        xo_ref = mxfp8_qdq(xo_bf, "vllm")
        row_cos = F.cosine_similarity(xo[live], xo_ref[live], dim=1)
        # X8B: wo_a of K2's own XO
        x8b = mx_region(region, "x8b", M, o_rows)
        wa = deq_fp8_block(*woa).reshape(d.groups, O_RANK, -1)
        ya = torch.einsum("tgk,grk->tgr", xo.view(M, d.groups, -1), wa)
        x8b_ref = mxfp8_qdq(ya.bfloat16().float().reshape(M, -1), "vllm")
        # wo_b: the partial K2 pushed (before the FFN launch below overwrites the region)
        pushed = pushed_partials(runner, M, tp)
        own = pushed[rank]
        part_ref = (x8b @ deq_fp8_block(*wob).T).bfloat16()
        part_ulps, part_share = bf16_ulps(own[live], part_ref[live])
        gathered = [torch.empty_like(own) for _ in range(tp)]
        dist.all_gather(gathered, own.contiguous())
        # the output: bit for bit the FFN launch fed K2's own partial
        ref = runner.ffn(mw, own.contiguous(), res, post, comb, pre)
        same = all(
            torch.equal(a, b) for a, b in zip(ref, (out, res_o, post_o, comb_o, pre_o))
        )
        checks = {
            "finite": all(
                torch.isfinite(x).all().item()
                for x in (out, res_o, post_o, comb_o, pre_o)
            ),
            # bf16 p / partials against an exact softmax, then MXFP8 rounding flips: ~1% rel
            "xo": cos(xo[live], xo_ref[live]) > NUMERICS.bound("k2.attn_out.cosine")
            and row_cos.min().item() > 0.999,
            "pad rows read nothing": bool((xo[~live] == 0).all()),
            "x8b": rel(x8b, x8b_ref) < NUMERICS.bound("k2.wo_a.rel"),
            # the GEMV's summation order: few elements apart (a near-cancelling sum by more ulps)
            "wo_b partial": rel(own[live], part_ref[live])
            < NUMERICS.bound("k2.wo_b.rel")
            and part_share <= 0.02,
            "pushes arrive": all(
                torch.equal(g, pushed[src]) for src, g in enumerate(gathered)
            ),
            "ffn stages": same,
        }
        if args.served and M in (6, 12, 24):
            tp_build = M >= 12
            checks["tuned build"] = _lcv_regular(runner._k2_build(M, tok_par=tp_build))
            if M != 24:
                checks["tuned window build"] = bool(
                    _ldd_window(
                        runner._k2_build(
                            M, False, tok_par=tp_build, host=None if tp_build else False
                        )
                    )
                )
            if args.isel and M != 24:
                checks["tuned index build"] = _ldb_index(
                    runner._k2_build(M, index=True, tok_par=tp_build)
                )
        outs = (out, res_o, post_o, comb_o, pre_o)
        # an index source's K2 builds the table from K1's slots and top-k: same table and outputs
        slot, keys = source_keys(M, lists, dev)
        runner.kt.fill_(-7)
        runner.klen.fill_(-7)
        got = runner.k2(
            aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
            slot=slot, keys=keys, index=True,
        )  # fmt: skip
        torch.cuda.synchronize()
        checks["index source"] = (
            all(torch.equal(a, b) for a, b in zip(got, outs))
            and torch.equal(runner.kt[: M * (WINDOW + TOPK)], kt.reshape(-1))
            and torch.equal(runner.klen[: 2 * M], klen)
        )
        if args.isel:
            checks.update(isel_checks(runner, aw, mw, M, pos, swa_raw, slot, keys, dev))
        # a window-only K2 (no compressed cache) against the full K2 on a window-keys-only table
        kt0, klen0 = window_only(M, lists, dev)
        pair = []
        for comp in (comp_raw, None):
            runner.kt[: M * (WINDOW + TOPK)] = kt0.reshape(-1)
            runner.klen[: 2 * M] = klen0
            pair.append(runner.k2(aw, mw, M, pos, swa_raw, SWA_BLOCK, comp, COMP_BLOCK))
        torch.cuda.synchronize()
        checks["window only"] = all(torch.equal(a, b) for a, b in zip(*pair))
        if token_par(M, tp):
            # token parallel: this rank's rows of every output, bit for bit
            n = M // tp
            mine = slice(rank * n, (rank + 1) * n)
            for index in (False, True):
                runner.kt[: M * (WINDOW + TOPK)] = kt.reshape(-1)
                runner.klen[: 2 * M] = klen
                extra = dict(slot=slot, keys=keys, index=True) if index else {}
                tpo = runner.k2(
                    aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
                    tok_par=True, **extra,
                )  # fmt: skip
                torch.cuda.synchronize()
                checks[f"token parallel{' index' if index else ''}"] = all(
                    torch.equal(a[mine], b[mine]) for a, b in zip(tpo, outs)
                )
            runner.kt[: M * (WINDOW + TOPK)] = kt0.reshape(-1)
            runner.klen[: 2 * M] = klen0
            tpo = runner.k2(
                aw, mw, M, pos, swa_raw, SWA_BLOCK, None, COMP_BLOCK, tok_par=True
            )
            torch.cuda.synchronize()
            checks["token parallel window only"] = all(
                torch.equal(a[mine], b[mine]) for a, b in zip(tpo, pair[1])
            )
        host_note = ""
        if runner.host_fits(M, False):
            # the hosting K2 (window only and full, both EKV slots): outputs as the plain
            # K2's, kv pushed to every rank
            ok_out = ok_kv = ok_tag = ok_ranks = True
            hosting = [(None, kt0, klen0, pair[1]), (comp_raw, kt, klen, outs)]
            for (comp, kt_h, klen_h, plain), es in itertools.product(hosting, (0, 1)):
                runner.kt[: M * (WINDOW + TOPK)] = kt_h.reshape(-1)
                runner.klen[: 2 * M] = klen_h
                runner.ekv(es, M).fill_(-1)
                runner.ekv_tag(es).zero_()
                # another rank's idle CTAs push before its seam waits on anything
                torch.cuda.synchronize()
                dist.barrier()
                got = runner.k2(
                    aw, mw, M, pos, swa_raw, SWA_BLOCK, comp, COMP_BLOCK,
                    host={**host_w, "slot": es},
                )  # fmt: skip
                torch.cuda.synchronize()
                dist.barrier()
                ok_out &= all(torch.equal(a, b) for a, b in zip(got, plain))
                kv, tags = ekv_kv(runner.ekv(es, M))
                tag = runner.ekv_tag(es).item()
                ok_tag &= tag != 0 and bool((tags == tag).all())
                ref = kv_full[:M]
                err = (kv.double() - ref).abs()
                tol = HOST_REL * ref.abs() + HOST_SUM * kv_sum[:M]
                off = (kv != ref.to(torch.bfloat16)).float().mean().item()
                ok_kv &= bool((err <= tol).all()) and off <= HOST_SHARE
                r0 = kv.clone()
                dist.broadcast(r0, 0)
                ok_ranks &= torch.equal(r0.view(torch.int16), kv.view(torch.int16))
            checks["host outputs"] = ok_out
            checks["host kv"] = ok_kv
            checks["host tags"] = ok_tag
            checks["host ranks agree"] = ok_ranks
            host_note = (
                f" | host kv rel {rel(kv, ref):.2e}, {100 * off:.2f}% off bf16(ref), "
                f"max err/tol {(err / tol).max().item():.3f}"
            )
            steps.append(
                (M, pos, kt, klen, q, res, post, comb, pre, False, runner._outs(M, res),
                 {**host_w, "slot": 1})
            )  # fmt: skip
        ref0 = out.clone()
        dist.broadcast(ref0, 0)
        checks["ranks agree"] = torch.equal(ref0, out)
        bad = [k for k, v in checks.items() if not v]
        if rank == 0:
            print(
                f"M={M:2d} {'PASS' if not bad else 'FAIL ' + ','.join(bad)} | "
                f"xo cos {cos(xo[live], xo_ref[live]):.6f} rel {rel(xo[live], xo_ref[live]):.4f} "
                f"min-row {row_cos.min().item():.5f} (vs bf16 cos "
                f"{cos(xo[live], xo_bf[live]):.6f}) | x8b rel {rel(x8b, x8b_ref):.5f} | "
                f"wo_b partial rel {rel(own[live], part_ref[live]):.2e}, {100 * part_share:.3f}% differ "
                f"(max {part_ulps:.0f} ulp) | "
                f"ffn stages bit for bit {same}{host_note}",
                flush=True,
            )
        fails += [f"M={M} {k}" for k in bad]
        steps.append(
            (M, pos, kt, klen, q, res, post, comb, pre, False, runner._outs(M, res))
        )
        steps.append(
            (
                M,
                pos,
                (slot, keys),
                None,
                q,
                res,
                post,
                comb,
                pre,
                False,
                runner._outs(M, res),
            )
        )
        if token_par(M, tp):
            steps.append(
                (M, pos, kt, klen, q, res, post, comb, pre, True, runner._outs(M, res))
            )

    # the hand-offs under replay: every width's K2 in one graph, bit for bit against eager
    def run_all():
        for M, pos, kt, klen, q, res, post, comb, pre, tok_par, outs, *host in steps:
            runner.q[:M].copy_(q)
            runner.res_mid[:M].copy_(res)
            runner.post_a[:M].copy_(post)
            runner.comb_a[:M].copy_(comb)
            runner.pre_a[:M].copy_(pre)
            if klen is None:  # an index source's K2: it builds the table
                slot, keys = kt
                runner.k2(
                    aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK,
                    outs=outs, slot=slot, keys=keys, index=True,
                )  # fmt: skip
                continue
            runner.kt[: M * (WINDOW + TOPK)].copy_(kt.reshape(-1))
            runner.klen[: 2 * M].copy_(klen)
            runner.k2(
                aw, mw, M, pos, swa_raw, SWA_BLOCK, comp_raw, COMP_BLOCK, outs=outs,
                tok_par=tok_par, host=host[0] if host else None,
            )  # fmt: skip

    # token-parallel steps write only their rows; a sentinel elsewhere, as NaN never compares equal
    sentinel = -3.25
    for st in steps:
        if st[9]:
            for t in st[10]:
                t.fill_(sentinel)

    def ekv_values():
        # the last hosting K2's kv values (the tags change every launch) on this rank
        if host_w is None:
            return []
        torch.cuda.synchronize()
        dist.barrier()
        return [runner.ekv(1, 6) & 0xFFFFFFFF]

    run_all()
    torch.cuda.synchronize()
    eager = [t.clone() for s in steps for t in s[10]] + ekv_values()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all()
    bad_replays = 0
    for i in range(args.replays):
        graph.replay()
        if i % 50 == 49 or i == args.replays - 1:
            torch.cuda.synchronize()
            got = [t for s in steps for t in s[10]] + ekv_values()
            bad_replays += sum(not torch.equal(a, b) for a, b in zip(got, eager))
    for M, *_, tok_par, outs in (st[:11] for st in steps):
        if tok_par:
            others = torch.ones(M, dtype=torch.bool, device=dev)
            others[rank * (M // tp) : (rank + 1) * (M // tp)] = False
            if any((t[others].float() != sentinel).any().item() for t in outs):
                fails.append(f"M={M} token parallel wrote another rank's rows")
    if rank == 0:
        print(f"replay check: {args.replays} replays of widths {widths} in one graph: "
              f"{bad_replays} mismatching checks", flush=True)  # fmt: skip
    if bad_replays:
        fails.append("replay")
    finish(fails, dev)


if __name__ == "__main__":
    main()
