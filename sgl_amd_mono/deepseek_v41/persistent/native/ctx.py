# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The verify's draft context rows in one launch (ATOM v41_draft_ctx, SGLang's 584 B records).

Runs right after layer 39 on the publish owner's epoch and peers, at most once an
epoch: `issue` is given there, `write` takes it. Only captured steps use it. A width
is served after its launch agreed with SGLang's own path on random rows, all ranks.
"""

import sys

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import draft_ctx as dc
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.uncached import (
    uncached_bytes,
)

from . import fl_live, place

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/speculative/dspark/dspark_draft_model.py": ("_stacked_wkv_weight",),
    "srt/models/deepseek_v4_dspark.py": (
        "DeepseekV4ForCausalLMDSpark",
        "write_target_hidden_kv",
        "CommitKvProj",
        "main_proj",
        "main_norm",
    ),
}


_active = None
WIDTH = 6


class Context:
    def __init__(self, target):
        global _active
        owner = target.owner
        dev, rows = owner.scratch.device, max(target.widths)
        self.owner, self.rank = owner, target.rank
        self.widths = tuple(target.widths)
        self.parts = uncached_bytes(dc.parts_bytes(rows, 4), dev)
        self.h8 = uncached_bytes(dc.h8_bytes(rows), dev)
        self.kvp = uncached_bytes(dc.kvp_bytes(rows), dev)
        # a ready slot list goes through the same loads as a commit list
        self.no_map = torch.zeros(1, dtype=torch.int64, device=dev)
        self.no_commit = torch.full((rows,), WIDTH, dtype=torch.int32, device=dev)
        self.token = self.weights = self.table = self.key = None
        if _active is None:
            install()
        _active = self

    def note(self, **kw):
        place.note("ctx", kw)

    def issue(self, rows):
        self.token = rows if torch.cuda.is_current_stream_capturing() else None

    def bind(self, model, st):
        from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
            _stacked_wkv_weight,
        )

        from .loader import pack

        stage = model.stages[0]
        dev = self.parts.device
        proj, norm = stage.main_proj, stage.main_norm
        wkv = _stacked_wkv_weight(wkv_linears=st.wkv)
        found = []
        for w, s, n, k, shuffled in (
            (
                proj.weight,
                proj.weight_scale_mx_e8m0,
                5120,
                15360,
                getattr(proj, "mxfp8_aiter_preshuffled", False),
            ),
            (
                wkv.weight,
                wkv.mxfp8_scale,
                1536,
                5120,
                getattr(st.wkv[0], "mxfp8_aiter_preshuffled", False),
            ),
        ):
            if (
                w.dtype != torch.float8_e4m3fn
                or w.shape != (n, k)
                or not w.is_contiguous()
                or w.device != dev
                or s is None
                or s.shape != (n // 32, k // 32)
                or s.element_size() != 1
                or not s.is_contiguous()
                or s.device != dev
                or w.data_ptr() % 16
                or s.data_ptr() % 16
            ):
                raise ValueError(
                    (
                        "context weight",
                        tuple(w.shape),
                        None if s is None else tuple(s.shape),
                    )
                )
            found += [w if shuffled else pack(w), s]
        key = self.owner.unit.ctx_key
        eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 0)))
        if (key.mnorm_eps, key.kv_eps) != (eps, float(st.eps)):
            raise ValueError(
                ("context eps", key.mnorm_eps, key.kv_eps, eps, float(st.eps))
            )
        if (
            norm.weight.dtype != torch.bfloat16
            or norm.weight.shape != (5120,)
            or not norm.weight.is_contiguous()
        ):
            raise ValueError("main_norm")
        if (
            st.v41
            or len(st.layers) != 3
            or any(not w.is_contiguous() for w in st.weights)
            or any(
                f.dtype != torch.float32 or not torch.equal(f, st.freqs[0])
                for f in st.freqs
            )
        ):
            raise ValueError("context stages")
        self.weights = (*found, norm.weight.data, *st.weights, st.freqs[0])

    def launch(self, rows, hidden, loc, positions, caches, page_size, table):
        """``loc``: ready i32 slots (-1: none), or (cache_loc, mapping, commit)."""
        words = {torch.int32: 1, torch.int64: 2}
        base = caches[0]
        bits = page_size.bit_length() - 1
        if (
            hidden.shape != (rows, 15360)
            or hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous()
            or positions.shape != (rows,)
            or positions.dtype not in words
            or not positions.is_contiguous()
            or hidden.data_ptr() % 16
            or page_size != 1 << bits
        ):
            raise ValueError(
                ("context rows", tuple(hidden.shape), tuple(positions.shape))
            )
        for c in caches:
            if (
                c.dtype != torch.uint8
                or c.dim() != 2
                or c.shape != base.shape
                or c.stride() != base.stride()
                or c.stride(1) != 1
                or c.stride(0) < 584 * page_size
                or c.stride(0) % 16
                or c.data_ptr() % 16
            ):
                raise ValueError("context pool")
        if isinstance(loc, tuple):
            where, mapping, commit = loc
            kinds = (torch.int64, torch.int64, torch.int32)
        else:
            where, mapping, commit = loc, self.no_map, self.no_commit[: rows // WIDTH]
            kinds = (torch.int32, torch.int64, torch.int32)
        if (
            where.numel() != rows
            or commit.numel() != rows // WIDTH
            or not 0 < mapping.numel() < 2**28
            or any(
                t.dtype != k or not t.is_contiguous()
                for t, k in zip((where, mapping, commit), kinds)
            )
        ):
            raise ValueError("context slots")
        wp, wps, wk, wks, norm, kv0, kv1, kv2, freqs = self.weights
        r = self.owner
        p = torch.Tensor.data_ptr
        peers = r.peers.kernel_args()
        args = dict(
            tap0=p(hidden),
            tap1=0,
            tap2=0,
            wp=p(wp),
            wps=p(wps),
            wk=p(wk),
            wks=p(wks),
            mnorm_w=p(norm),
            kvn0=p(kv0),
            kvn1=p(kv1),
            kvn2=p(kv2),
            pos=p(positions),
            pos_w=words[positions.dtype],
            ring_pos=p(where),
            ring_pos_w=words[where.dtype],
            batch=p(mapping),
            cu=p(commit),
            slots=0,
            cached=0,
            cached_w=mapping.numel(),
            wptrs=p(table),
            layer0=bits,
            layer1=base.shape[0],
            layer2=base.stride(0),
            ring=WIDTH,
            cos=p(freqs),
            sin=0,
            max_pos=freqs.shape[0],
            parts=p(self.parts),
            h8=p(self.h8),
            kvp=p(self.kvp),
            scratch=p(r.draft_ctx.scratch),
            sym=peers["sym"],
            peers=peers["peers"],
            rank=peers["rank"],
        )
        unit = r._variants[rows][3]
        _run_compiled(
            unit.held[unit.ctx_key], *dc.ABI.pack(args), torch.cuda.current_stream()
        )

    def pointers(self, caches):
        return torch.tensor(
            [c.data_ptr() for c in caches], dtype=torch.int64, device=self.parts.device
        )

    def disagrees(self, rows, model, st, pool, reference):
        """SGLang's path against the launch, then spoiled slots, on scratch pages."""
        if self.weights is None:
            self.bind(model, st)
        r = self.owner
        if r.rows != rows:
            return f"owner at {r.rows} rows"
        dev = self.parts.device
        g = torch.Generator(device=dev).manual_seed(23 + rows)
        size = pool.get_swa_raw_buffer(st.layers[0]).stride(0)
        ps, pages = pool.swa_page_size, 2 + rows // pool.swa_page_size
        last = st.freqs[0].shape[0]
        hidden = torch.randn(rows, 15360, generator=g, device=dev).mul_(2).bfloat16()
        pos = torch.randint(0, last, (rows,), generator=g, device=dev)
        pos[1] = last
        where = torch.randperm(pages * ps, generator=g, device=dev)[:rows]
        mapping = torch.randperm(pages * ps, generator=g, device=dev)
        where[2] -= pages * ps
        commit = torch.tensor(
            [4, 6, 0, 5, 1, 6, 2, 3][: rows // WIDTH], dtype=torch.int32, device=dev
        )
        full = (where, mapping, commit)
        blank = lambda: [
            torch.zeros(pages, size, dtype=torch.uint8, device=dev) for _ in st.layers
        ]
        ready, want = reference(hidden, pos, full, blank())
        result = []
        cases = (
            (full, pos),
            (ready, pos),
            (ready, pos.int()),
            ((where, mapping + pages * ps, commit), pos),
            ((where + 4 * pages * ps, mapping, commit), pos),
            (ready, pos - 2**33),
            (torch.full_like(ready, -1), pos),
        )
        for n, (loc, at) in enumerate(cases):
            got = blank()
            table = self.pointers(got)
            r.begin()
            self.launch(rows, hidden, loc, at, got, ps, table)
            torch.cuda.synchronize()
            if n >= 3:
                if any(x.any().item() for x in got):
                    return f"case {n} stored a refused row"
                continue
            for s, (a, b) in enumerate(zip(want, got, strict=True)):
                a, b = (x[:, : 584 * ps] for x in (a, b))
                rel, same = compare(a, b, ps, ready, at, last)
                result.append((n, s, rel, int((a != b).sum())))
                if not same or not rel < 0.02 or got[s][:, 584 * ps :].any().item():
                    self.note(rows=rows, agree=False, result=result, same=same)
                    return f"case {n} stage {s}: {rel} {same}"
        self.note(rows=rows, agree=True, result=result)
        return None

    def write(self, model, st, hidden, loc, positions, pool, reference):
        rows = positions.numel()
        token, self.token = self.token, None
        if rows not in self.widths:
            return False
        from sgl_amd_mono.deepseek_v41.glue import agreed

        if not torch.cuda.is_current_stream_capturing() and self.owner.rows != rows:
            return False
        if not agreed(
            f"ctx_launch{rows}",
            lambda: self.disagrees(rows, model, st, pool, reference),
        ):
            return False
        if token != rows or not torch.cuda.is_current_stream_capturing():
            return False
        caches = [pool.get_swa_raw_buffer(i) for i in st.layers]
        key = tuple(c.data_ptr() for c in caches)
        if key != self.key:
            raise RuntimeError("the draft pool moved after its table was made")
        self.launch(
            rows, hidden, loc, positions, caches, pool.swa_page_size, self.table
        )
        fl_live.waits += 1  # the flags of a graph go ahead of this
        self.note(rows=rows, captured=True, ready=not isinstance(loc, tuple))
        return True

    def prepare(self, st, pool):
        """The pool's table, outside capture."""
        if self.key is None and not torch.cuda.is_current_stream_capturing():
            caches = [pool.get_swa_raw_buffer(i) for i in st.layers]
            self.table, self.key = (
                self.pointers(caches),
                tuple(c.data_ptr() for c in caches),
            )


def compare(a, b, ps, loc, pos, last):
    """(relative L2 of the decoded rows, only the committed rows were written)."""

    def rows(x):
        d = x[:, : 576 * ps].reshape(-1, 576)
        c = x[:, 576 * ps : 584 * ps].reshape(-1, 8)
        head = d[:, :448].contiguous().view(torch.float8_e4m3fn).float().view(-1, 7, 64)
        head = head * torch.exp2(c[:, :7].float() - 127)[:, :, None]
        return (
            d,
            c,
            torch.cat(
                (head.flatten(1), d[:, 448:].contiguous().view(torch.bfloat16).float()),
                1,
            ),
        )

    (da, ca, fa), (db, cb, fb) = rows(a), rows(b)
    live = torch.zeros(da.shape[0], dtype=torch.bool, device=a.device)
    live[loc[(loc >= 0) & (pos >= 0) & (pos < last)].long()] = True
    clean = not (
        db[~live].any() or cb[~live].any() or cb[:, 7].any() or da[~live].any()
    ).item()
    wrote = bool((cb[live][:, :7] > 0).all().item())
    return float((fa - fb).norm() / fa.norm()), clean and wrote


def write(orig, model, *, main_hidden, swa_loc, positions, pool, **kwargs):
    """In front of the glue's own inject hook."""
    from sgl_amd_mono.deepseek_v41.glue import inject

    given = dict(
        main_hidden=main_hidden, swa_loc=swa_loc, positions=positions, pool=pool
    )
    st = None if kwargs or _active is None else inject._stages(model, pool)
    many = isinstance(swa_loc, inject._Committed)
    if st is None or (many and swa_loc.width != WIDTH):
        return orig(model, **given, **kwargs)

    def reference(hidden, pos, full, out):
        rows = inject._Committed(*full, WIDTH)
        kvs = sys.modules[inject.DSPARK].CommitKvProj.execute(
            main_x=model.stages[0].main_norm(model.stages[0].main_proj(hidden)[0]),
            wkv_linears=st.wkv,
            allow_strided_output=True,
        )
        inject._store(st, kvs, pos, out, pool.swa_page_size, committed=rows)
        return rows.slots().to(torch.int32).contiguous(), out

    _active.prepare(st, pool)
    loc = tuple(swa_loc[:3]) if many else swa_loc.to(torch.int32).contiguous()
    if not _active.write(
        model, st, main_hidden, loc, positions.contiguous(), pool, reference
    ):
        return orig(model, **given)


def install():
    from sgl_amd_mono.deepseek_v41.glue import inject, route

    owner = sys.modules[inject.DSPARK].DeepseekV4ForCausalLMDSpark
    if not hasattr(owner.write_target_hidden_kv, "__wrapped__"):
        raise RuntimeError("the inject hook is not installed yet")
    route(owner, "write_target_hidden_kv", write)
