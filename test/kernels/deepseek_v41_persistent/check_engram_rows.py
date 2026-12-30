"""Check deepseek_v41/engram_rows.py against SGLang's engram_gather per layer (the transposed-ids path in
spec._engram_rows): bitwise rows, then the time of one launch against the copy + per-layer gathers. Also,
bitwise: fused.post_gate on the all-gather's strided kv and its startup verdict; peer_rows on fake peers
and per_node tables vs the full-table gather, with its MXFP8 vs mxfp8_e4m3_quantize; the rows launch's own
hash (decode / static verify) vs SGLang's EngramHasher, with the history a decode step commits.

HIP_VISIBLE_DEVICES=4 python check_engram_rows.py"""

import sys

import torch
from sglang.kernels.ops.embeddings.engram_gather import engram_gather

from sgl_amd_mono.deepseek_v41.persistent.engram_rows import engram_rows

BLK = 32  # FP8_BLOCK_SIZE


class Embed:
    def __init__(self, rows, dim, row_start, g, dev):
        self.rows, self.dim, self.row_start, self.mxfp4 = rows, dim, row_start, False
        self.weight = (torch.randn(rows, dim, generator=g, device=dev) * 2).to(
            torch.float8_e4m3fn
        )
        self.scale = torch.randint(
            110, 135, (rows, dim // BLK), generator=g, device=dev, dtype=torch.uint8
        )

    def _table_ptrs(self):
        return self.weight.data_ptr(), self.scale.data_ptr()


def old(hash_ids, layers, out):
    by_layer = hash_ids.transpose(0, 1).contiguous()
    for k, (c, e) in enumerate(layers):
        engram_gather(*e._table_ptrs(), by_layer[c].view(-1), out[k].view(-1, e.dim), e.dim, BLK,
                      row_lo=e.row_start, row_hi=e.row_start + e.rows)  # fmt: skip


def _kv_views(every, tp, L, T, n, one_gemm):
    """spec._engram_kv's per-layer kv views of its all-gather output ``every``."""
    if one_gemm:
        kv = torch.diagonal(every.view(tp, L, T, L, n), dim1=1, dim2=3).permute(
            3, 1, 0, 2
        )
    else:
        kv = every.view(tp, T, L, n).permute(2, 1, 0, 3)
    return [kv[j] for j in range(L)]


class _Gate:
    def __init__(self, hc, h, image, g, dev):
        self.q_weight = (1 + torch.randn(hc, h, generator=g, device=dev) / 8).bfloat16()
        self.k_weight = (1 + torch.randn(hc, h, generator=g, device=dev) / 8).bfloat16()
        self.eps, self.clamp_value, self.image_token_id = 1e-6, 1e-6, image


class _Layer:
    def __init__(self, engram=None):
        self.engram = engram

    def hc_post(self, x, residual, post, comb):
        from sglang.kernels.ops.layernorm.mhc import mhc_post

        return mhc_post(x, residual, post, comb)


def check_post_gate(dev) -> int:
    """fused._post_gate reading kv in the all-gather's layout (both of _engram_kv's)
    vs the contiguous kv, bitwise, image rows too; then the startup verdict (prewarm)
    on the strided kv."""
    from sgl_amd_mono.deepseek_v41 import glue
    from sgl_amd_mono.deepseek_v41.persistent import fused

    g = torch.Generator(device=dev).manual_seed(5)
    hc, h, bf, bad = 4, 5120, torch.bfloat16, 0
    for tp in (2, 4):
        n = (hc + 1) * h // tp
        for T, L, one in ((6, 2, True), (6, 2, False), (12, 2, False), (1, 1, False)):
            cols = L * n
            every = torch.randn(
                tp * (L * T if one else T), cols, generator=g, device=dev
            ).to(bf)
            pending = (
                torch.randn(T, h, generator=g, device=dev).to(bf),
                torch.randn(T, hc, h, generator=g, device=dev).to(bf),
                torch.rand(T, hc, generator=g, device=dev) * 2,
                torch.rand(T, hc, hc, generator=g, device=dev),
            )
            for image in (None, 7):
                engram = _Gate(hc, h, image, g, dev)
                ids = torch.randint(0, 100, (T,), generator=g, device=dev)
                if image is not None:
                    ids[::2] = image
                ok = True
                for kv in _kv_views(every, tp, L, T, n, one):
                    want = fused._post_gate(
                        *pending, kv.contiguous().view(T, -1), engram, ids
                    )
                    got = fused._post_gate(*pending, kv, engram, ids)
                    ok &= torch.equal(want.view(torch.int16), got.view(torch.int16))
                print(f"post_gate tp {tp} T {T} L {L} {'one GEMM' if one else 'a GEMM a layer'} "
                      f"image {image}: {'PASS' if ok else 'FAIL'}")  # fmt: skip
                bad += not ok

    # the startup verdict, on a two-layer model whose second layer is an Engram layer
    import sglang.srt.runtime_context as rc

    class _P:  # one process: sizes 1 (SGLang's mhc_post asks for the CP size), TP 4
        tp_size = 4

        def __getattr__(self, k):
            return 1 if k.endswith("_size") else 0

    glue._on_every_rank = lambda ok: ok
    rc.get_parallel = lambda: _P()
    m = type("M", (), {})()
    m.hc_mult, m.start_layer, m.end_layer = hc, 0, 2
    m.layers = [_Layer(), _Layer(_Gate(hc, h, 7, g, dev))]
    for L in m.layers:
        L.input_layernorm = type(
            "N", (), {"weight": torch.ones(h, dtype=bf, device=dev)}
        )()
    fused.prewarm(type("LM", (), {"model": m})())
    ok = glue._AGREED.get("post_gate") is True
    print(f"post_gate startup verdict on the strided kv: {'PASS' if ok else 'FAIL'} "
          f"(post_combine {glue._AGREED.get('post_combine')})")  # fmt: skip
    return bad + (not ok)


def _ekv_words(kv, tag):
    """kv bf16 [T, 2 P] as the hosted projection pushes it: (bf16 pair, tag) int64 [T, P]."""
    bits = kv.view(torch.int16).to(torch.int64) & 0xFFFF
    return bits[:, 0::2] | (bits[:, 1::2] << 16) | (tag << 32)


def check_post_gate_polled(dev) -> int:
    """fused.post_gate_polled on EKV pairs vs fused._post_gate on the same kv, bitwise
    (image rows too); then a push that lands late (a second stream, after the gate
    started): the gate spins until the tags are current, the same bits, no timeout."""
    from sgl_amd_mono.deepseek_v41.persistent import fused

    g = torch.Generator(device=dev).manual_seed(11)
    hc, h, bf, bad, tag = 4, 5120, torch.bfloat16, 0, 1234
    layer = _Layer()
    tag_t = torch.tensor([tag], dtype=torch.int32, device=dev)
    for T in (1, 6):
        kv = torch.randn(T, (hc + 1) * h, generator=g, device=dev).to(bf)
        pending = (
            torch.randn(T, h, generator=g, device=dev).to(bf),
            torch.randn(T, hc, h, generator=g, device=dev).to(bf),
            torch.rand(T, hc, generator=g, device=dev) * 2,
            torch.rand(T, hc, hc, generator=g, device=dev),
        )
        good = _ekv_words(kv, tag)
        for image in (None, 7):
            engram = _Gate(hc, h, image, g, dev)
            ids = torch.randint(0, 100, (T,), generator=g, device=dev)
            if image is not None:
                ids[::2] = image
            want = fused._post_gate(*pending, kv, engram, ids)
            err = torch.zeros(1, dtype=torch.int32, device=dev)
            ekv = good.clone()
            got = fused.post_gate_polled(engram, layer, pending, ekv, tag_t, err, ids)
            ok = got is not None and torch.equal(
                want.view(torch.int16), got.view(torch.int16)
            )
            # the late push: stale tags until a second stream rewrites the pairs
            ekv = _ekv_words(kv, tag - 2)
            side = torch.cuda.Stream()
            torch.cuda.synchronize()
            late = fused.post_gate_polled(engram, layer, pending, ekv, tag_t, err, ids)
            with torch.cuda.stream(side):
                torch.cuda._sleep(20_000_000)
                ekv.copy_(good)
            torch.cuda.synchronize()
            ok_late = late is not None and torch.equal(
                want.view(torch.int16), late.view(torch.int16)
            )
            ok_err = err.item() == 0
            print(f"post_gate polled T {T} image {image}: {'PASS' if ok else 'FAIL'}; "
                  f"late push {'PASS' if ok_late and ok_err else 'FAIL'}")  # fmt: skip
            bad += not (ok and ok_late and ok_err)
    return bad


class _Shard:
    """A rank's device shard of an EngramEmbedding, as engram_rows.connect reads it."""

    def __init__(self, w, s, start, dim, mxfp4):
        self.weight, self.scale = w.clone(), s.clone()  # allocations of their own
        self.row_start, self.rows, self.dim, self.mxfp4 = start, w.shape[0], dim, mxfp4
        self._shared, self.host_table, self.peer, self._offload_backend = (
            False,
            None,
            None,
            None,
        )

    def _table_ptrs(self):
        return self.weight.data_ptr(), self.scale.data_ptr()


class _Engram:
    def __init__(self, embed, c):
        self.embed, self.layer_hash_index = embed, c


def _full_table(vocab, dim, mxfp4, g, dev):
    """[vocab, row bytes] e4m3 (or E2M1 pairs) with some -0 bytes, [vocab, dim / BLK] E8M0 with zeros."""
    if mxfp4:
        w = torch.randint(
            0, 256, (vocab, dim // 2), generator=g, device=dev, dtype=torch.uint8
        )
        w[::7, :5] = 0x88  # -0 nibbles
    else:
        w = (torch.randn(vocab, dim, generator=g, device=dev) * 2).to(
            torch.float8_e4m3fn
        )
        w.view(torch.uint8)[::7, :5] = 0x80
    s = torch.randint(
        110, 135, (vocab, dim // BLK), generator=g, device=dev, dtype=torch.uint8
    )
    s[::11, 0] = 0
    w.view(torch.uint8)[::13] = 0  # whole zero rows: the quant's amax floor
    return w, s


def peer_case(dev, g, *, t, heads, dim, mxfp4, bounds, vocab, per_node=False):
    """engram_rows.peer_rows on fake peers (every rank's shard a local allocation, mapped by
    the same _local_shards / tables as connect), or with ``per_node`` on SGLang's shared
    host table (every row here, ``shared``), and SGLang's full-table gather per layer."""
    from sgl_amd_mono.deepseek_v41.persistent import engram_rows as er

    cs = (2, 0)[: len(bounds)]
    full = [_full_table(vocab, dim, mxfp4, g, dev) for _ in cs]
    if per_node:
        engrams = [
            _Engram(_Shard(w, s, 0, dim, mxfp4), c) for (w, s), c in zip(full, cs)
        ]
        for e in engrams:
            e.embed._shared = True
        keep.append(engrams)
        tables = er.shared(engrams, dev)
    else:
        shards, bases = [], []
        for r in range(len(bounds[0]) - 1):
            engrams = []
            for (w, s), c, b in zip(full, cs, bounds):
                engrams.append(
                    _Engram(
                        _Shard(
                            w[b[r] : b[r + 1]], s[b[r] : b[r + 1]], b[r], dim, mxfp4
                        ),
                        c,
                    )
                )
            layers, _, own = er._local_shards(engrams)
            shards.append(layers)
            bases.append(own)
            keep.append(engrams)
        tables = er.tables(keep[-1], shards, bases, dev)
    hash_ids = torch.randint(
        0, vocab, (t, 3, heads), generator=g, device=dev, dtype=torch.int64
    )
    edges = torch.tensor([x for b in bounds for x in b[1:-1]] * 2, device=dev)
    edges[: len(edges) // 2] -= 1
    flat = hash_ids.view(-1)
    flat[: min(len(edges), flat.numel())] = edges[: flat.numel()]
    want = torch.empty(len(cs), t, heads, dim, dtype=torch.bfloat16, device=dev)
    for k, ((w, s), c) in enumerate(zip(full, cs)):
        engram_gather(w.data_ptr(), s.data_ptr(), hash_ids[:, c].contiguous().view(-1),
                      want[k].view(-1, dim), dim, BLK, mxfp4=mxfp4)  # fmt: skip
    got = torch.full_like(want, 9.0)
    er.peer_rows(hash_ids, tables, got, BLK)
    ok = torch.equal(want.view(torch.int16), got.view(torch.int16))
    if not er.quant_fits(heads, dim):
        return ok, None
    # the launch's MXFP8 quant vs mxfp8_e4m3_quantize of the gathered rows, with and without them
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_e4m3_quantize

    wq, ws = mxfp8_e4m3_quantize(want.view(len(cs) * t, -1))
    q_ok = True
    for with_rows in (True, False):
        q = (
            torch.full_like(wq.view(torch.uint8), 0x7F).view(wq.dtype),
            torch.full_like(ws, 3),
        )
        o = torch.full_like(want, 9.0) if with_rows else None
        er.peer_rows(hash_ids, tables, o, BLK, q)
        q_ok &= torch.equal(
            q[0].view(torch.uint8), wq.view(torch.uint8)
        ) and torch.equal(q[1], ws)
        q_ok &= o is None or torch.equal(o.view(torch.int16), want.view(torch.int16))
    return ok, q_ok


keep = []  # the fake ranks' shards outlive their tables


def check_peer(dev) -> int:
    g = torch.Generator(device=dev).manual_seed(13)
    vocab, bad, quants = 1 << 16, 0, 0
    splits = {
        4: ([0, 9000, 30000, 41000, vocab], [0, 16384, 32768, 49152, vocab]),
        2: ([0, 30001, vocab], [0, 1, vocab]),
        "per_node": ([0, vocab], [0, vocab]),
    }
    for world, bounds in splits.items():
        for mxfp4 in (False, True):
            for dim, heads in ((256, 24), (1024, 8)):
                for t in (1, 6, 12, 48):
                    for layers in (2, 1):
                        ok, q_ok = peer_case(dev, g, t=t, heads=heads, dim=dim, mxfp4=mxfp4,
                                             bounds=bounds[:layers], vocab=vocab,
                                             per_node=world == "per_node")  # fmt: skip
                        quants += q_ok is not None
                        for what, good in (("rows", ok), ("quant", q_ok)):
                            if good is False:
                                bad += 1
                                print(f"peer {what} FAIL: world {world} mxfp4 {mxfp4} dim {dim} "
                                      f"heads {heads} t {t} layers {layers}")  # fmt: skip
    print(f"peer rows vs SGLang's full-table gather ({3 * 32} cases: TP4, TP2, per_node) and their "
          f"MXFP8 vs mxfp8_e4m3_quantize ({quants} cases): {'PASS' if not bad else 'FAIL'}")  # fmt: skip
    return bad


def _hasher(dev, g, image):
    """An SGLang EngramHasher on the checkpoint's shapes (2 hash layers, 4-grams, 8 heads),
    its multipliers the real ones, the other buffers random."""
    from sglang.srt.layers.engram import EngramHasher, compute_hash_multipliers
    from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

    L, N, H, vocab, slots = 2, 4, 8, 99092, 64
    h = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(h)
    h.max_ngram_size, h.image_token_id, h.pad_row, h._cpu_hash_params = (
        N,
        image,
        slots,
        None,
    )
    h.token_map = torch.randint(0, vocab, (130000,), generator=g, device=dev)
    h.multipliers = compute_hash_multipliers((1, 14), N, vocab).to(dev)
    h.primes = torch.randint(750, 1300, (L, N - 1, H), generator=g, device=dev) * 2 + 1
    flat = h.primes.view(L, -1)
    h.offsets = torch.cumsum(flat, 1) - flat
    h.pad_id = int(h.token_map[2])
    h.history = torch.randint(
        0, 130000, (slots + 1, N - 1), generator=g, device=dev
    ).int()
    if image is not None:
        h.history.view(-1)[::5] = image
        h.history.view(-1)[1::7] = MM_PAD_SHIFT_VALUE
    return h


def _step(dev, g, h, mode, bs, block):
    """(input_ids, forward batch) of a decode (block 1) or static verify step: padded
    rows at the end (graph padding: the pad row's slot, out_cache_loc 0), some requests
    at their sequence's start (positions below n - 1), image tokens where the hasher has."""
    from types import SimpleNamespace

    from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

    t = bs * block
    ids = torch.randint(0, 130000, (t,), generator=g, device=dev)
    if h.image_token_id is not None:
        ids[::4] = h.image_token_id
        ids[1::9] = MM_PAD_SHIFT_VALUE + 3
    pad = bs // 3
    slots = torch.randperm(h.pad_row, generator=g, device=dev)[:bs]
    slots[bs - pad :] = h.pad_row
    start = torch.randint(0, 9, (bs,), generator=g, device=dev)
    start[::2] = torch.randint(0, 3, (start[::2].numel(),), generator=g, device=dev)
    pos = (start[:, None] + torch.arange(block, device=dev)).view(-1)
    loc = torch.randint(1, 1 << 20, (t,), generator=g, device=dev)
    loc[(bs - pad) * block :] = 0
    fb = SimpleNamespace(
        forward_mode=mode, positions=pos, req_pool_indices=slots, out_cache_loc=loc,
        spec_info=SimpleNamespace(draft_token_num=block), ragged_verify_layout=None,
        extend_seq_lens_cpu=None, engram_history=None,
    )  # fmt: skip
    return ids, fb


def check_hash(dev) -> int:
    """The rows launch's own hash (engram_rows.hash_plan) vs SGLang's EngramHasher
    forward, bitwise: the ids of both Engram layers, the history a decode step commits
    (commit_history after the rows), the rows and their MXFP8."""
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_e4m3_quantize
    from sglang.srt.model_executor.forward_mode import ForwardMode

    from sgl_amd_mono.deepseek_v41.persistent import engram_rows as er

    g = torch.Generator(device=dev).manual_seed(17)
    dim, vocab, cs, bad, n = 256, 1 << 16, (1, 0), 0, 0
    full = [_full_table(vocab, dim, False, g, dev) for _ in cs]
    engrams = [_Engram(_Shard(w, s, 0, dim, False), c) for (w, s), c in zip(full, cs)]
    for e in engrams:
        e.embed._shared = True
    keep.append(engrams)
    tables = er.shared(engrams, dev)
    for image in (None, 7):
        h = _hasher(dev, g, image)
        for mode, block in ((ForwardMode.DECODE, 1), (ForwardMode.TARGET_VERIFY, 6)):
            for bs in (1, 2, 5, 8):
                ids, fb = _step(dev, g, h, mode, bs, block)
                hist0 = h.history.clone()
                want_ids = h(ids, fb)
                want_hist, h.history = h.history, hist0.clone()
                plan = er.hash_plan(h, ids, fb)
                if plan is None:
                    print(f"hash {mode.name} bs {bs} image {image}: FAIL (no plan)")
                    bad += 1
                    continue
                t, heads = ids.shape[0], want_ids.shape[-1]
                got_ids = torch.full(
                    (len(cs), t, heads), -5, dtype=torch.int64, device=dev
                )
                got = torch.full(
                    (len(cs), t, heads, dim), 9.0, dtype=torch.bfloat16, device=dev
                )
                q = (torch.empty(len(cs) * t, heads * dim, dtype=torch.float8_e4m3fn, device=dev),
                     torch.empty(len(cs) * t, heads * dim // 32, dtype=torch.uint8, device=dev))  # fmt: skip
                er.peer_rows(None, tables, got, BLK, q, plan, got_ids)
                er.commit_history(plan)
                want = torch.empty_like(got)
                er.peer_rows(want_ids, tables, want, BLK)
                wq, ws = mxfp8_e4m3_quantize(want.view(len(cs) * t, -1))
                ok = all(
                    torch.equal(got_ids[k], want_ids[:, c]) for k, c in enumerate(cs)
                )
                # a decode step commits (its live rows); a verify step leaves the history
                ok_hist = torch.equal(h.history, want_hist) and (
                    torch.equal(want_hist, hist0) == (mode == ForwardMode.TARGET_VERIFY)
                )
                ok_rows = torch.equal(got.view(torch.int16), want.view(torch.int16))
                ok_q = torch.equal(
                    q[0].view(torch.uint8), wq.view(torch.uint8)
                ) and torch.equal(q[1], ws)
                n += 1
                if not (ok and ok_hist and ok_rows and ok_q):
                    bad += 1
                    print(f"hash {mode.name} bs {bs} image {image}: FAIL ids {ok} history "
                          f"{ok_hist} rows {ok_rows} quant {ok_q}")  # fmt: skip
                h.history = want_hist
    print(f"hashed rows launch vs SGLang's EngramHasher ({n} steps: decode / verify, "
          f"image or not; ids, committed history, rows, MXFP8): {'PASS' if not bad else 'FAIL'}")  # fmt: skip
    return bad


def main():
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(3)
    dim, vocab = 1024, 1 << 16
    bad = check_post_gate(dev) + check_post_gate_polled(dev) + check_peer(dev)
    bad += check_hash(dev)
    for t in (6, 48):
        for heads in (4, 8):
            embeds = [
                Embed(vocab // 4, dim, vocab // 4, g, dev),
                Embed(vocab // 4, dim, 0, g, dev),
            ]
            hash_ids = torch.randint(
                0, vocab // 2, (t, 3, heads), generator=g, device=dev, dtype=torch.int64
            )
            layers = [(2, embeds[0]), (0, embeds[1])]
            want = torch.full((2, t, heads, dim), 7.0, dtype=torch.bfloat16, device=dev)
            got = torch.full_like(want, 9.0)
            old(hash_ids, layers, want)
            engram_rows(hash_ids, layers, got, BLK)
            torch.cuda.synchronize()
            same = torch.equal(want.view(torch.int16), got.view(torch.int16))
            times = []
            for fn, o in (
                (lambda: old(hash_ids, layers, want), want),
                (lambda: engram_rows(hash_ids, layers, got, BLK), got),
            ):
                gr = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    fn()
                torch.cuda.synchronize()
                with torch.cuda.graph(gr, stream=s):
                    for _ in range(20):
                        fn()
                gr.replay()
                torch.cuda.synchronize()
                e0, e1 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                e0.record()
                for _ in range(5):
                    gr.replay()
                e1.record()
                torch.cuda.synchronize()
                times.append(e0.elapsed_time(e1) / 100 * 1e3)
            print(
                f"t {t} heads {heads}: {'PASS' if same else 'FAIL'} | old {times[0]:.1f} us vs one launch {times[1]:.1f} us"
            )
            bad += not same
    print("FAILED" if bad else "ALL PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
