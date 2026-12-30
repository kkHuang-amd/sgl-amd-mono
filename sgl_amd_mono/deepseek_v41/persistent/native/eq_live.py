# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""Engram's projection of a wide (12/24/48 rows) step fetched by the rows' owners
(kernel: eq_meta.py).

Without it each rank projects its quarter of
the columns of every row and an all-gather brings all of them to all ranks, though a wide step's
gates and layers read a row on its owner alone. Here the installed projection kernel writes into
a buffer the other ranks have mapped, ordinary cached memory as today's, and one launch in place
of the gather reads this rank's own rows out of the four buffers: a quarter of the bytes, the
same direction as aiter's gather (a rank reads the others). The installed gate kernel then runs
on the own rows. No arithmetic changes.

Order between ranks: the fetch waits for every rank's step count, written by that rank's own
fetch, which starts behind its projection. A rank writes its buffer again in the next step,
behind all layers of this one, and those need every rank behind its fetch.

Before first use at a width, at an eager step, all ranks run made-up rows: what was fetched must
be the installed kernel's product with whole weights (no other rank has a part in it), and the
gates' own rows the installed gate's on all rows, bit for bit. One rank's no counts for all;
then, and in a capture before that, the launches it replaces run.
"""

import ctypes
from typing import NamedTuple

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


# rows a tile, columns a tile, K step, warps, stages, as the installed launches (wkv_pair, w4_wkv)
ARMS = {12: (16, 32, 512, 2, 2), 24: (32, 32, 512, 4, 2), 48: (64, 64, 512, 8, 2)}
TP, COLS, OUT = 4, 6400, 25600  # a rank's columns a layer, all of them
CHUNK, WARPS = 4096, 8  # values a program, 16 bytes a thread
SPINS, PROOF_SPINS = 1 << 26, 1 << 20  # polls of about 1 us
_box = None


class Pulled(NamedTuple):
    """An Engram layer's projection of this rank's own rows: [own rows, ranks, columns a rank]."""

    kv: torch.Tensor
    rows: int


def size(rows):
    """Values of the own rows in one rank's buffer: own rows x two layers' columns."""
    return rows // TP * 2 * COLS


def layout():
    """({rows: (offset of the projection, offset of the counts)}, bytes of each)"""
    part = cell = 0
    out = {}
    for t in ARMS:
        out[t] = (part, cell)
        part += t * 2 * COLS * 2  # a multiple of 256
        cell += (TP * -(-size(t) // CHUNK) * 4 + 255) // 256 * 256
    return out, part, cell


def plain_shared(nbytes, group, rank, npes, device):
    """(this rank's bytes, every rank's address of its own buffer as int64 on the CPU): ordinary
    device memory, as torch's, mapped by all ranks. ``PeerBuffer``'s handshake; that class offers
    uncached memory only, and today's projection writes cached memory."""
    import torch.distributed as dist

    from sgl_amd_mono.common import peer as p

    total = -(-nbytes // p._GRANULE) * p._GRANULE
    ptr, failure, made = ctypes.c_void_p(), None, None
    try:
        p._check(
            p.hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), total, 0),
            "hipExtMallocWithFlags",
        )
        p._check(p.hip_runtime().hipMemset(ptr, 0, total), "hipMemset")
        made = (nbytes, p.export_handle(int(ptr.value)))
    except RuntimeError as e:
        failure = e
    every = [None] * npes
    dist.all_gather_object(every, made, group=group)
    at, opened = [], []
    if failure is None:
        try:
            for r, got in enumerate(every):
                if got is None or got[0] != nbytes:
                    raise RuntimeError(f"rank {r} offers no such buffer")
                if r == rank:
                    at.append(int(ptr.value))
                else:
                    opened.append(p.open_handle(got[1]))
                    at.append(opened[-1])
        except RuntimeError as e:  # every rank must still reach the agreement
            failure = e
    ok = torch.tensor([int(failure is None)], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if ptr.value:
        p._RETIRED.append((int(ptr.value), opened))  # never freed, as that module's own
    if not ok.item():
        raise p.PeerMemoryError(
            f"no shared projection buffer on {'this' if failure else 'another'} rank"
        ) from failure
    return torch.as_tensor(
        p.DeviceBytes(int(ptr.value), nbytes), device=device
    ), torch.tensor(at, dtype=torch.int64)


class Far:
    """An address of another rank's buffer as Triton takes a pointer argument (SGLang's
    ``_RawPointer`` in minimax_sparse), with the extent that lets it use buffer loads."""

    dtype = torch.bfloat16

    def __init__(self, at, nbytes):
        self.at, self.nbytes = int(at), int(nbytes)

    def data_ptr(self):
        return self.at

    def ptr_range(self):
        return self.nbytes


class Box:
    """Per width: this rank's projection where the others can read it, and the counts."""

    def __init__(self, part, addresses, peers, rank, device):
        self.rank, self.device, self.sets = rank, device, {}
        peers.bytes.zero_()
        self.kept = (part, peers)
        for t, (at, cell) in layout()[0].items():
            n = size(t)
            chunks = -(-n // CHUNK)
            first = addresses + at + rank * n * 2  # this rank's own rows in each buffer
            if bool((first % 16).any()):
                raise RuntimeError("unaligned projection buffer")
            self.sets[t] = dict(
                chunks=chunks,
                part=part[at : at + t * 2 * COLS * 2]
                .view(torch.bfloat16)
                .view(t, 2 * COLS),
                parts=[Far(a, n * 2) for a in first.tolist()],
                boxes=peers.addresses + cell,
                here=peers.bytes[cell : cell + TP * chunks * 4].view(torch.int32),
                seen=torch.zeros(TP * chunks, dtype=torch.int32, device=device),
            )
        self.err = torch.zeros(1, dtype=torch.int32, device=device)

    def project(self, x, xs, w, ws, rows):
        """The installed projection launch, its output in the shared buffer."""
        from ..wkv_pair import _wkv2

        m, n, k, warps, stages = ARMS[rows]
        _wkv2[(2 * (COLS // n),)](
            x,
            xs,
            w,
            ws,
            self.sets[rows]["part"],
            rows,
            m,
            n,
            k,
            False,
            num_warps=warps,
            num_stages=stages,
            matrix_instr_nonkdim=16,
            waves_per_eu=0,
        )

    def pull(self, rows, proof=False, plain=False):
        """[2 layers, own rows, ranks, columns a rank], as views the installed gate reads."""
        from .eq_meta import _pull

        s, n = self.sets[rows], size(rows)
        out = torch.empty(TP * n, dtype=torch.bfloat16, device=self.device)
        _pull[(TP * s["chunks"],)](
            *s["parts"],
            s["boxes"],
            s["here"],
            s["seen"],
            out,
            self.err,
            PROOF_SPINS if proof else SPINS,
            0 if proof else 2,
            self.rank,
            n,
            s["chunks"],
            CHUNK,
            WARPS,
            plain,
            num_warps=WARPS,
        )
        return out.view(TP, rows // TP, 2, COLS).permute(2, 1, 0, 3)

    def gate(self, x, residual, post, comb, kv, engram, ids):
        """``fused._post_gate`` of this rank's rows; the other rows of its output are not written."""
        import triton

        from sgl_amd_mono.deepseek_v41.persistent import fused

        t, hc, d = residual.shape
        o = own(t, self.rank)
        out = torch.empty_like(residual)
        image = engram.image_token_id
        fused._post_gate_kernel[(t // TP * hc,)](
            x[o],
            residual[o],
            post[o],
            comb[o],
            kv,
            kv.stride(0),
            kv.stride(1),
            engram.q_weight,
            engram.k_weight,
            ids[o],
            out[o],
            image if image is not None else 0,
            post,
            post,
            d,
            hc,
            engram.eps,
            engram.clamp_value,
            triton.next_power_of_2(d),
            image is not None,
            kv.shape[2],
            False,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out


def own(rows, rank):
    return slice(rank * (rows // TP), (rank + 1) * (rows // TP))


# ---- which steps ----


def serves(spec, rows, hosted):
    """The step's (x, scales, w, scales of w, Engram layers) where every fact this form needs
    holds, else None. Facts of the set-up and the width: the same on all ranks."""
    r = spec.runner
    if hosted or not rows:
        return None
    L, T, _, quant, keys = getattr(spec, "_engram_stack", (0, 0, None, None, None))
    if (
        r.tp != TP
        or T not in ARMS
        or L != 2
        or quant is None
        or keys is None
        or len(keys) != 2
        or list(keys) != sorted(set(keys))
        or not r._tune_target
        or not r.tok_par(T)
    ):
        return None
    if T == 48:
        from .w4_wkv import ARM

        if tuple(ARM) != (*ARMS[48], False):
            return None
    slices = spec._split_slices(T)
    if (
        slices is None
        or "all" not in slices
        or any(slices[k][2] for k in (*keys, "all"))
    ):
        return None
    (x, xs), (w, ws, _) = quant, slices["all"]
    if (
        not x.dtype == w.dtype == torch.float8_e4m3fn
        or not xs.dtype == ws.dtype == torch.uint8
        or x.shape != (2 * T, 6144)
        or xs.shape != (2 * T, 192)
        or w.shape != (2 * COLS, 6144)
        or ws.shape != (2 * COLS // 32, 192)
        or any(slices[k][0].shape != (COLS, 6144) for k in keys)
        or not all(a.is_contiguous() and a.device == x.device for a in (x, xs, w, ws))
    ):
        return None
    m = spec.model
    layers = [
        i for i in range(m.start_layer, m.end_layer) if m.layers[i].engram is not None
    ]
    # an exchange lies between a fetch and the next step's projection: any layer behind it
    if (
        len(layers) != 2
        or layers[0] <= m.start_layer
        or layers[1] >= m.end_layer - 1
        or [m.layers[i].engram.layer_hash_index for i in layers] != list(keys)
        or any(
            a.numel() != 4 * 5120 or not a.is_contiguous()
            for i in layers
            for a in (m.layers[i].engram.q_weight, m.layers[i].engram.k_weight)
        )
    ):
        return None
    return x, xs, w, ws, layers


def projection(spec, rows, hosted):
    """In place of ``_engram_kv``."""
    got = serves(spec, rows, hosted)
    if got is None:
        return spec._engram_kv(rows, hosted)
    from sgl_amd_mono.deepseek_v41.glue import agreed

    *args, layers = got
    T = args[0].shape[0] // 2
    if not agreed(f"eq_own_{T}", lambda: proof(spec, T, args[2:], layers)):
        return spec._engram_kv(rows, hosted)
    _box.project(*args, T)
    kv = _box.pull(T)
    return {
        spec.model.layers[i].engram.layer_hash_index: Pulled(kv[j], T)
        for j, i in enumerate(layers)
    }


def gate(engram, pending, kv, input_ids):
    """In place of ``fused.post_gate`` on fetched rows."""
    from sgl_amd_mono.deepseek_v41.persistent import fused

    x, residual, post, comb = pending
    if (
        x is None
        or not fused._fits(x, residual, post, comb)
        or tuple(residual.shape) != (kv.rows, 4, 5120)
        or not input_ids.is_contiguous()
        or input_ids.shape != (kv.rows,)
    ):
        # the same on every rank, and no launch has the other rows' projection
        raise RuntimeError(("Engram gate behind fetched rows", kv.rows))
    return _box.gate(x, residual, post, comb, kv.kv, engram, input_ids)


# ---- before first use ----


def share(device, rank):
    """The buffers, once a process, all ranks together."""
    global _box
    if _box is None:
        from sglang.srt.runtime_context import get_parallel

        from sgl_amd_mono.common.peer import PeerBuffer

        group = get_parallel().tp_group.cpu_group
        _, parts, cells = layout()
        part, addresses = plain_shared(parts, group, rank, TP, device)
        _box = Box(
            part, addresses, PeerBuffer(cells, group, rank, TP, device), rank, device
        )
    return _box


def whole(spec, layers, x, xs, rows):
    """[2, T, 25600] by the installed projection kernel on whole weights, a quarter of a layer's
    columns a launch: no other rank has a part in it."""
    from ..wkv_pair import _wkv2

    m, n, k, warps, stages = ARMS[rows]
    out = torch.empty((2, rows, OUT), dtype=torch.bfloat16, device=x.device)
    for j, i in enumerate(layers):
        lin = spec.model.layers[i].engram.wkv
        for r in range(TP):
            part = torch.empty((rows, 2 * COLS), dtype=torch.bfloat16, device=x.device)
            _wkv2[(COLS // n,)](
                x[j * rows : (j + 1) * rows],
                xs[j * rows : (j + 1) * rows],
                lin.weight[r * COLS : (r + 1) * COLS],
                lin.weight_scale_mx_e8m0[r * COLS // 32 : (r + 1) * COLS // 32].view(
                    torch.uint8
                ),
                part,
                rows,
                m,
                n,
                k,
                False,
                num_warps=warps,
                num_stages=stages,
                matrix_instr_nonkdim=16,
                waves_per_eu=0,
            )
            out[j, :, r * COLS : (r + 1) * COLS] = part[:, :COLS]
    return out


def made_up(rows, device, seed):
    """Rows and an owed post, the same on every rank."""
    g = torch.Generator().manual_seed(seed)
    x = (
        (torch.randint(0, 256, (2 * rows, 6144), generator=g, dtype=torch.uint8) & 0xB7)
        .to(device)
        .view(torch.float8_e4m3fn)
    )
    xs = torch.randint(121, 128, (2 * rows, 192), generator=g, dtype=torch.uint8).to(
        device
    )
    bf = lambda *s: torch.randn(s, generator=g).to(device, torch.bfloat16)
    pending = (
        bf(rows, 5120),
        bf(rows, 4, 5120),
        (torch.rand((rows, 4), generator=g) * 2).to(device),
        torch.rand((rows, 4, 4), generator=g).to(device),
    )
    return x, xs, pending, torch.randint(3, 90000, (rows,), generator=g).to(device)


def wrong(spec, rows, w, ws, layers, seed):
    """What of one made-up step is not the installed launches' bits on this rank. The caller
    must let every rank come here before anyone projects again."""
    from sgl_amd_mono.deepseek_v41.persistent import fused

    box = _box
    x, xs, pending, ids = made_up(rows, box.device, seed)
    mine, bits = own(rows, box.rank), lambda t: t.contiguous().view(torch.int16)
    box.project(x, xs, w, ws, rows)
    kv = box.pull(rows, proof=True)
    out = []
    for j, i in enumerate(layers):
        e = spec.model.layers[i].engram
        batch = ids.clone()
        if e.image_token_id is not None:
            batch[1::3] = e.image_token_id
        out.append((e, batch, box.gate(*pending, kv[j], e, batch)))
    if int(box.err):
        box.err.zero_()
        return [f"a rank did not come at {rows} rows"]
    want = whole(spec, layers, x, xs, rows)
    bad = []
    for j, (e, batch, got) in enumerate(out):
        if not torch.equal(bits(kv[j].reshape(rows // TP, -1)), bits(want[j, mine])):
            bad.append(f"layer {j}: projection differs")
        if not torch.equal(
            bits(got[mine]), bits(fused._post_gate(*pending, want[j], e, batch)[mine])
        ):
            bad.append(f"layer {j}: gate differs")
    return bad


def proof(spec, rows, weights, layers):
    """None, or why this width keeps today's launches. Twice: the counts must move on."""
    from sgl_amd_mono.deepseek_v41 import glue

    w, ws = weights
    for i in layers:
        lin = spec.model.layers[i].engram.wkv
        scale = getattr(lin, "weight_scale_mx_e8m0", None)
        if (
            lin.weight.shape != (OUT, 6144)
            or scale is None
            or scale.shape != (OUT // 32, 192)
            or not (lin.weight.is_contiguous() and scale.is_contiguous())
        ):
            return "another weight layout"
    bad = []
    for seed in (5, 6):
        try:
            share(w.device, spec.runner.rank)
            bad += wrong(spec, rows, w, ws, layers, seed)
        except Exception as e:  # noqa: BLE001 (a kernel that does not build): every rank must come to the same meetings
            bad.append(f"{type(e).__name__}: {e}")
        # no layer lies behind this fetch: the next projection waits until every rank has read this one
        glue._on_every_rank(True)
    return "; ".join(bad) or None
