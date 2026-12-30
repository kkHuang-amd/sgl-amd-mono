# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The step's small launches folded (kernels in tl2_meta.py and ATOM's sgl_target_tail.py).

Its parts:
  dw  draft start: the three layers' window tables in one launch; the embedding and its
      four copies in the target's own one-launch kernel
  ad  one-request step: layers 0 and 1's window tables with the embedding's lane check;
      layer 2's and layer 20's address, page and row checks each in one launch
  tt  the target's end: taps, position record, combine and final norm in one launch
      (one request), or one each side of the all-gather (wider steps)

Every host check runs as before: the old host functions launch into a ``Tap``, which
issues, or records for the folded launch. A folded launch is used in captured steps only,
after it left the same bytes as the old launches in every output, on every rank. That
comparison runs while SGLang warms the graph up, so it uses no SGLang collective: there
an all-gather only clears its output.
"""

import logging
from dataclasses import replace
from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
    "srt/distributed/parallel_state.py": ("get_tp_group",),
}


logger = logging.getLogger(__name__)
POISON = 0x5A
_open = None  # the recording under way: [(name, original, grid, args, kwargs)]


def note(**kw):
    logger.debug("tl2 %s", kw)


def capturing():
    return torch.cuda.is_current_stream_capturing()


# ---- the address and check launches ----


class Tap:
    """A kernel under its old name: issues it, or records the launch while one is open."""

    def __init__(self, name, kernel):
        self.name, self.kernel = name, kernel

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            if _open is None:
                self.kernel[grid](*args, **kwargs)
            else:
                _open.append((self, grid, args, kwargs))

        return launch


def tap():
    """Every folded kernel's name in its home module becomes a ``Tap``, once."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import step_meta

    from . import c2_meta, mono_meta, win_meta, window

    for home, names in (
        (c2_meta, ("_rows", "_checked_pages")),
        (win_meta, ("_windows",)),
        (mono_meta, ("_groups",)),
        (step_meta, ("_step_meta_kernel",)),
        (window, ("_window", "_lead")),
    ):
        for name in names:
            if not isinstance(getattr(home, name), Tap):
                setattr(home, name, Tap(name, getattr(home, name)))


def begin(part):
    global _open
    if _open is not None:
        raise RuntimeError("a folded launch inside another")
    tap()
    _open = []


def end(part, piece, fold):
    """Issue what was recorded since ``begin``: folded in a captured step whose piece was
    proven, else one by one, and prove the piece at the first eager step. ``fold(calls)``:
    the folded launch, a function."""
    global _open
    calls, _open = _open, None
    if calls is None:
        raise RuntimeError("no launches recorded")
    from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

    def apart():
        for t, grid, args, kwargs in calls:
            t.kernel[grid](*args, **kwargs)

    if capturing():
        if verdict(f"tl2_{piece}") is True:
            fold(calls)()
            note(piece=piece, captured=True, launches=len(calls))
        else:
            apart()
        return
    if verdict(f"tl2_{piece}") is None:
        agreed(f"tl2_{piece}", lambda: prove(piece, fold, calls, apart))
    apart()


def written(calls):
    """Every tensor the recorded launches write, by the kernels' own parameter names."""
    from .tl2_meta import WRITES

    out = {}
    for call in calls:
        own, _ = named(call)
        for name in WRITES[call[0].name]:
            if name == "SEEN" and not own.get("RECORD", True):
                continue  # then it is the input's own tensor, not written
            for t in own[name] if isinstance(own[name], tuple) else (own[name],):
                out.setdefault((t.data_ptr(), t.nbytes), t)
    return list(out.values())


def bytes_of(t):
    if not t.is_contiguous():
        raise ValueError("an output with holes")
    return t.reshape(-1).view(torch.uint8)


def prove(piece, fold, calls, apart):
    """Both ways from the same poison: equal bytes in every output, stored or not."""
    outputs = [bytes_of(t) for t in written(calls)]
    before = [t.clone() for t in outputs]
    try:
        run = fold(calls)
        got = []
        for way in (apart, run):
            for t in outputs:
                t.fill_(POISON)
            way()
            got.append([t.clone() for t in outputs])
        wrong = [n for n, (a, b) in enumerate(zip(*got)) if not torch.equal(a, b)]
        # a comparison of poison with poison proves nothing
        idle = [n for n, a in enumerate(got[0]) if bool((a == POISON).all())]
    finally:
        for t, b in zip(outputs, before):
            t.copy_(b)
    note(
        piece=piece,
        agree=not wrong,
        launches=len(calls),
        outputs=len(outputs),
        idle=idle,
        wrong=wrong,
    )
    return f"outputs {wrong} differ" if wrong else None


def named(call):
    from .tl2_meta import NAMES

    t, grid, args, kwargs = call
    names = NAMES[t.name]
    out = dict(zip(names, args))
    out.update({k: v for k, v in kwargs.items() if k != "num_warps"})
    if set(out) != set(names):
        raise RuntimeError((t.name, "arguments", sorted(set(names) ^ set(out))))
    count = 1
    for n in grid:
        count *= n
    return out, count


def chain(name, tags, ratio):
    """The folded launch of ``_two`` / ``_one``: every original's arguments under its tag."""

    def fold(calls):
        from . import tl2_meta

        want = [t for _, t in tags]
        if [c[0].name for c in calls] != want:
            raise RuntimeError(("recorded", [c[0].name for c in calls]))
        args, total, first = {}, 0, {}
        for (tag, kind), call in zip(tags, calls):
            own, count = named(call)
            first[kind] = own
            if kind == "_step_meta_kernel":
                (plan,) = own["walk_plans"]
                own = dict(own, walk_plans=plan)
            args.update({f"{tag}_{k}": v for k, v in own.items()})
            args[f"{tag}_N"] = count
            total += count
        if ratio == 2:
            r, w = first["_rows"], first["_windows"]
            # the rows' visible columns: ``_rows`` makes them of these, and wrote them where the others read
            same = (w["VIS"], first["_checked_pages"]["CAP"])
            src, slot, cols, top = r["BOUND"], r["SLOTS"], r["COLUMNS"], r["MAXPOS"]
            written, walked = r["VIS"], r["WP"]
        else:
            g = first["_groups"]
            same = (first["_checked_pages"]["CAP"],)
            src, slot, cols, top = g["POS"], g["SLOT"], g["COLUMNS"], g["MAXPOS"]
            written, walked = g["VIS"], g["WP"]
        if (
            any(t.data_ptr() != written.data_ptr() for t in same)
            or first["_step_meta_kernel"]["positions"].data_ptr() != walked.data_ptr()
        ):
            raise RuntimeError("a value handed on from another place")
        args.update(V_SRC=src, V_SLOT=slot, V_COLUMNS=cols, V_MAXPOS=top)
        return lambda: getattr(tl2_meta, name)[(total,)](**args, num_warps=2)

    return fold


TWO = chain(
    "_two",
    (
        ("W", "_windows"),
        ("R", "_rows"),
        ("P", "_checked_pages"),
        ("M", "_step_meta_kernel"),
    ),
    2,
)
ONE = chain(
    "_one", (("G", "_groups"), ("P", "_checked_pages"), ("M", "_step_meta_kernel")), 1
)


def two(calls):
    """Layer 2 issues its rows first, its windows last; the folded kernel's order is by size."""
    order = {"_windows": 0, "_rows": 1, "_checked_pages": 2, "_step_meta_kernel": 3}
    return TWO(sorted(calls, key=lambda c: order[c[0].name]))


def spans(calls):
    """``_window`` a layer, equal but for the pool, the table and the status plane, and ``_lead``."""
    from . import tl2_meta

    rows = [named(c)[0] for c in calls if c[0].name == "_window"]
    leads = [named(c)[0] for c in calls if c[0].name == "_lead"]
    if len(rows) + len(leads) != len(calls) or len(leads) > 1 or not rows:
        raise RuntimeError("not window launches")
    a = rows[0]
    n = a["N"]
    span = n * (128 if n == 6 else 192)
    for h, b in enumerate(rows):
        for k, v in b.items():
            if k in ("SWA", "OUT"):
                if b["OUT"].data_ptr() != b["SWA"].data_ptr():
                    raise RuntimeError("a private window output")
            elif k == "TAB":
                if v.data_ptr() != a["TAB"].data_ptr() + h * (640 * n + 129) * 16:
                    raise RuntimeError("window tables not in a row")
            elif k == "BAD":
                if v.data_ptr() != a["BAD"].data_ptr() + h * span:
                    raise RuntimeError("window status planes not in a row")
            elif k in ("SEEN", "RECORD"):
                continue  # the positions, stored alike by every layer
            elif (
                (v.data_ptr() != a[k].data_ptr())
                if isinstance(v, torch.Tensor)
                else v != a[k]
            ):
                raise RuntimeError(("windows differ in", k))
    if not a["RECORD"] or a["PRIVATE"]:
        raise RuntimeError("the first window keeps the positions")
    lead = (
        leads[0] if leads else dict(SRC=a["CUR"], DST=a["CUR"], BAD=a["CUR"], WIDTH=0)
    )
    total = len(rows) * span + (n * 5 if leads else 0)
    return lambda: tl2_meta._spans[(total,)](
        tuple(b["SWA"] for b in rows),
        a["IDS"],
        a["LEN"],
        a["SLOT"],
        a["POS"],
        a["CUR"],
        a["TAB"],
        a["SEL"],
        a["META"],
        a["REL"],
        a["ABS"],
        a["BAD"],
        a["SEEN"],
        lead["SRC"],
        lead["DST"],
        lead["BAD"],
        n,
        a["B"],
        a["P"],
        a["STRIDE"],
        a["LIMIT"],
        len(rows),
        lead["WIDTH"],
        num_warps=2,
    )


class Windows:
    """The window tables of an owner's first layers, all made before the first of them."""

    def __init__(self, part, piece, owner, planes, flags):
        self.part, self.piece, self.owner, self.planes, self.flags = (
            part,
            piece,
            owner,
            planes,
            flags,
        )
        n = planes.positions.numel()
        self.tables = torch.zeros(
            (flags.shape[0], 640 * n + 129, 2),
            dtype=torch.int64,
            device=planes.pool.device,
        )
        self.views = [replace(planes, pool=t) for t in self.tables]
        self.key = None

    def make(self, L, keys, slot, pos, seen, lead=None):
        """At layer 0; ``lead``: its embedding check's arguments."""
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        from . import window

        r = self.owner
        layers = [r._staged_layers[i] for i in range(len(self.views))]
        if layers[0] is not L:
            raise ValueError("layer owner changed")
        for x in layers:
            if x.swa is None:
                pool = get_token_to_kv_pool()
                if pool.get_swa_raw_buffer(L.i).data_ptr() != L.swa.data_ptr():
                    raise ValueError("SWA owner changed")
                x.swa, x.swa_block = (
                    pool.get_swa_raw_buffer(x.i),
                    pool.get_swa_key_page_size(),
                )
        begin(self.part)
        for h, x in enumerate(layers):
            window.prepare(
                x,
                keys,
                slot,
                pos,
                self.views[h],
                self.flags[h],
                r.bindings[h].cos.shape[0],
                kvrow=r.unit.kvrow,
                reduce=False,
                seen=seen if h == 0 else None,
            )
        if lead is not None:
            window.lead(*lead)
        end(self.part, self.piece, spans)
        self.key = self.identity(keys, slot, pos)
        self.layers = layers

    @staticmethod
    def identity(keys, slot, pos):
        return tuple(
            (t.data_ptr(), tuple(t.shape), t.dtype) for t in (*keys[:2], slot, pos)
        )

    def use(self, h, L, keys, slot, pos):
        """Layer h reads its own table; only the one made for these rows."""
        if self.key != self.identity(keys, slot, pos) or self.layers[h] is not L:
            raise RuntimeError(("no window table", L.i))
        self.owner.unit.use_table = (h, self.tables[h], self.views[h])


def initial(host, L, keys, slot, pos, state):
    """Layers 0 and 1 (``WindowHosts.stage``), in place of their ``prepare`` and ``lead``."""
    made = host.tl2_windows
    if L.i == 0:
        made.make(
            L,
            keys,
            slot,
            pos,
            host.positions,
            (state.contiguous(), host.lead, host.mixed),
        )
    made.use(L.i, L, keys, slot, pos)


def draft(pair, L, keys, slot, pos):
    """The draft's three layers (``DraftPair.issue``), in place of their ``prepare``."""
    made = pair.tl2_windows
    if L.i == 0:
        made.make(L, keys, slot, pos, pair.positions)
    made.use(L.i, L, keys, slot, pos)


# ---- the draft's embedding ----


class Broadcast:
    """What ``_Draft.forward`` asks of the embedding: ``unsqueeze(1).repeat(1, hc, 1)``."""

    def __init__(self, table, ids):
        self.table, self.ids = table, ids

    def unsqueeze(self, dim):
        assert dim == 1
        return self

    def repeat(self, *n):
        from sgl_amd_mono.deepseek_v41.persistent import fused

        one, hc, last = n
        assert (one, last) == (1, 1)
        plain = lambda: (
            torch.nn.functional.embedding(self.ids, self.table)
            .unsqueeze(1)
            .repeat(1, hc, 1)
        )
        from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

        def why():
            got = fused.embed_hc(self.table, self.ids, hc)
            same = got is not None and torch.equal(
                bytes_of(got), bytes_of(plain().contiguous())
            )
            note(piece="embed", agree=same)
            return None if same else "embedding differs"

        ok = verdict("tl2_embed") if capturing() else agreed("tl2_embed", why)
        if ok is not True:
            return plain()
        if capturing():
            note(piece="embed", captured=True)
        return fused.embed_hc(self.table, self.ids, hc)


class Spec:
    """The draft's view of the target's spec module, its ``embed`` alone replaced."""

    def __init__(self, spec):
        self.__dict__["_spec"] = spec

    def __getattr__(self, name):
        return getattr(self._spec, name)

    def __setattr__(self, name, value):
        setattr(self._spec, name, value)

    def embed(self, module, ids):
        full = module.__dict__.get(self._spec.FULL_EMBEDDING)
        if (
            full is None
            or full.dim() != 2
            or not full.is_contiguous()
            or not ids.is_contiguous()
        ):
            return self._spec.embed(module, ids)
        return Broadcast(full, ids)


# ---- the target's end ----


class Tail:
    """The launch between layer 39 and the head. ``publish`` hands the last layer's state
    over (``last``); the backbone's own calls then find the work done: ``post_combine``
    launches, the final norm and the gather hand on what the launch wrote."""

    def __init__(self, target, norm):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            sgl_target_tail as tt,
        )

        self.tt, self.target, self.norm = tt, target, norm
        self.r = target.owner
        dev = target.device
        self.normed = torch.zeros(
            (max(target.widths), 5120), dtype=torch.bfloat16, device=dev
        )
        self.send = torch.zeros(
            (max(target.widths) // 4, 4 * 5120), dtype=torch.bfloat16, device=dev
        )
        self.last = self.stage = None

    def key(self, rows):
        return self.r._variants[rows][3].tail

    def refusal(self, rows, taps):
        w = self.norm.weight
        key = self.key(rows)
        if (
            type(self.norm).__name__ != "RMSNorm"
            or float(self.norm.variance_epsilon) != key.eps
            or key.rows != rows
        ):
            return "final norm"
        if (
            w.dtype != torch.bfloat16
            or w.shape != (5120,)
            or not w.is_contiguous()
            or w.data_ptr() % 16
        ):
            return "final norm's weight"
        if (
            self.norm.cast_x_before_out_mul
            or self.norm.override_orig_dtype is not None
            or self.norm.variance_size_override is not None
            or getattr(self.norm, "x_pad_to_multiple", 0)
        ):
            return "a norm of another kind"
        if len(taps) != 3 or any(
            t.shape != (rows, 5120)
            or t.dtype != torch.bfloat16
            or t.stride() != (15360, 1)
            for t in taps
        ):
            return "taps"
        if [t.data_ptr() - taps[0].data_ptr() for t in taps] != [
            0,
            10240,
            20480,
        ] or taps[0].data_ptr() % 16:
            return "taps not packed in order"
        return None

    def launch(self, rows, pos, frame, out, packed):
        r = self.r
        p = torch.Tensor.data_ptr
        if (
            r.rows != rows
            or pos.shape != (rows,)
            or pos.dtype != torch.int64
            or not pos.is_contiguous()
            or frame.shape != pos.shape
        ):
            raise ValueError("target tail rows")
        pre, post, comb = r.gates_ffn
        taps = r.aux.buffers
        args = dict(
            res=p(r.res_ffn),
            sub=p(r.ffn_out),
            post=p(post),
            comb=p(comb),
            pre=p(pre),
            norm_w=p(self.norm.weight),
            tap0=p(taps[0]),
            tap1=p(taps[1]),
            tap2=p(taps[2]),
            pos=p(pos),
            frame=p(frame),
            out=p(out),
            packed=p(packed),
            **r.peers.kernel_args(),
        )
        if any(v % 16 for k, v in args.items() if k not in ("rank", "pos", "frame")):
            raise ValueError("target tail alignment")
        unit = r._variants[rows][3]
        _run_compiled(
            unit.held[unit.tail], *self.tt.ABI.pack(args), torch.cuda.current_stream()
        )

    def owes(self, rows, pos, taps):
        """At layer 39: whether the taps, the record and the columns are left to the launch
        (then the record's tensor), and what the step hands over either way."""
        from sgl_amd_mono.deepseek_v41.glue import verdict

        if self.stage is not None:
            raise RuntimeError("the target's end was never finished")
        take = capturing() and verdict(f"tl2_tail{rows}") is True
        self.last = SimpleNamespace(
            rows=rows,
            pos=pos,
            taps=tuple(taps),
            frame=torch.empty_like(pos) if take else None,
        )
        if take:
            why = self.refusal(rows, taps)
            if why:
                raise RuntimeError(
                    f"the target's end changed after it was checked: {why}"
                )
            self.stage = "combine"
            return self.last.frame
        return None

    def combine(self, orig, last, pending, pre, hc):
        """``fused.post_combine``."""
        t, self.last = self.last, None
        if self.stage is None:
            residual, combined = orig(last, pending, pre, hc)
            if t is not None and not capturing():
                self.settle(t, combined, pending, pre)
            return residual, combined
        if self.stage != "combine" or not self.owned(pending, pre):
            raise RuntimeError("not the last layer's state")
        rows = t.rows
        self.launch(
            rows, t.pos, t.frame, self.normed if rows == 6 else self.send, t.taps[0]
        )
        self.stage = "norm"
        self.rows = rows
        # the streams themselves have no reader where the taps are captured
        return pending[1], self.normed[:rows]

    def norm_forward(self, orig, x, *a, **k):
        if self.stage != "norm" or x.data_ptr() != self.normed.data_ptr() or a or k:
            if self.stage is not None:
                raise RuntimeError("the final norm out of turn")
            return orig(x, *a, **k)
        self.stage = None if self.rows == 6 else "gather"
        if self.rows == 6:
            note(piece="tail6", captured=True)
        return x

    def gather(self, orig, spec, tensors):
        if self.stage is None:
            return orig(spec, tensors)
        from sglang.srt.distributed import get_tp_group

        rows = self.rows
        hidden, packed = tensors
        if (
            self.stage != "gather"
            or hidden.data_ptr() != self.normed.data_ptr()
            or packed.shape != (rows, 15360)
            or not packed.is_contiguous()
        ):
            raise RuntimeError("the head's gather out of turn")
        self.stage = None
        every = get_tp_group().all_gather(self.send[: rows // 4].contiguous(), dim=0)
        land(every, hidden, packed)
        note(piece=f"tail{rows}", captured=True)
        return [hidden, packed]

    def owned(self, pending, pre):
        """The state handed to the combine is the owner's own, tensor for tensor."""
        r = self.r
        g = r.gates_ffn
        return [None if x is None else x.data_ptr() for x in (*pending, pre)] == [
            x.data_ptr() for x in (r.ffn_out, r.res_ffn, g[1], g[2], g[0])
        ]

    def settle(self, t, combined, pending, pre):
        from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

        rows = t.rows
        if verdict(f"tl2_tail_fits{rows}") is None:
            why = []

            def fits():
                # every rank past today's landing before any rank's launch writes to the same pairs
                torch.cuda.synchronize()
                why.append(
                    self.refusal(rows, t.taps)
                    or (None if self.owned(pending, pre) else "state of another owner")
                )
                return why[0]

            if not agreed(f"tl2_tail_fits{rows}", fits):
                note(piece=f"tail{rows}", fits=False, why=(why or ["error"])[0])
        if verdict(f"tl2_tail_fits{rows}") and verdict(f"tl2_tail{rows}") is None:
            agreed(f"tl2_tail{rows}", lambda: self.apart(t, combined))

    def apart(self, t, combined):
        """The launch once more on the step just taken, into buffers of its own, against
        today's combine, norm, taps and record. The launch comes first: every rank must
        reach it. No collective: this rank's rows only where the step is token parallel."""
        rows = t.rows
        own = (
            slice(None)
            if rows == 6
            else slice(self.r.rank * (rows // 4), (self.r.rank + 1) * (rows // 4))
        )
        dev = combined.device
        frame = torch.full_like(t.pos, -7)
        nan = float("nan")
        n = rows if rows == 6 else rows // 4
        out = torch.full(
            (n, 5120 if rows == 6 else 4 * 5120), nan, dtype=torch.bfloat16, device=dev
        )
        packed = torch.full((rows, 15360), nan, dtype=torch.bfloat16, device=dev)
        self.launch(rows, t.pos, frame, out, packed)
        torch.cuda.synchronize()
        want = self.norm(combined)[own].contiguous()
        base = t.taps[0]
        whole = base.as_strided((rows, 15360), (15360, 1))[own].contiguous()
        got = (
            (out, packed)
            if rows == 6
            else (out[:, :5120].contiguous(), out[:, 5120:].contiguous())
        )
        unlike = [
            int((bytes_of(a) != bytes_of(b)).sum()) for a, b in zip((want, whole), got)
        ]
        # NaN rows would compare as bytes too; what matters is that the step had real ones
        live = bool(want.float().abs().sum() > 0)
        landed = 0
        if rows > 6:
            g = torch.Generator(device=dev).manual_seed(rows)
            every = torch.randint(
                0, 2**15, (rows, 4 * 5120), generator=g, device=dev, dtype=torch.int16
            ).view(torch.bfloat16)
            a, b = (
                torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
                torch.empty((rows, 15360), dtype=torch.bfloat16, device=dev),
            )
            land(every, a, b)
            landed = int((bytes_of(torch.cat((a, b), 1)) != bytes_of(every)).sum())
        same = not any(unlike) and not landed and torch.equal(frame, t.pos)
        note(
            piece=f"tail{rows}",
            agree=same,
            unlike=unlike,
            landed=landed,
            record=torch.equal(frame, t.pos),
            live=live,
        )
        return (
            None if same else f"norm, taps differ in {unlike} bytes, landing {landed}"
        )


def land(every, hidden, packed):
    """Gathered rows [rows, 4 K]: the normed part and the taps, one launch."""
    from .tl2_meta import _land

    rows = every.shape[0]
    if (
        every.shape != (rows, 20480)
        or hidden.shape != (rows, 5120)
        or packed.shape != (rows, 15360)
        or not all(
            t.is_contiguous() and t.dtype == torch.bfloat16
            for t in (every, hidden, packed)
        )
    ):
        raise ValueError("gathered target rows")
    _land[(rows, 20)](every, hidden, packed, num_warps=4)


_tail = None


def tail_of(target):
    """``publish``'s handle at layer 39, None where the part is off or not bound yet."""
    return _tail if _tail is not None and _tail.target is target else None


def _backbone(orig, self, *a, **k):
    """The target's backbone: its norm is bound at the first call."""
    global _tail
    from . import publish

    target = publish._active
    if _tail is None and target is not None and target.runner is self.runner:
        norm = self.model.norm
        _tail = Tail(target, norm)
        inner = norm.forward
        norm.forward = lambda x, *a, **k: _tail.norm_forward(inner, x, *a, **k)
    return orig(self, *a, **k)


def _post_combine(orig, last, pending, pre, hc):
    if _tail is None:
        return orig(last, pending, pre, hc)
    return _tail.combine(orig, last, pending, pre, hc)


def _gather_rows(orig, self, tensors):
    if _tail is None or _tail.target.runner is not self.runner:
        return orig(self, tensors)
    return _tail.gather(orig, self, tensors)


# ---- installation ----


def install_first(hosts):
    """Layers 0 and 1's owner, when it is bound."""
    hosts.tl2_windows = Windows("ad", "first", hosts.owner, hosts.planes, hosts.flags)


def install_draft(pairs):
    """The draft's owners, a width each, when they are bound."""
    from sgl_amd_mono.deepseek_v41.persistent import draft as home

    for pair in pairs.values():
        pair.tl2_windows = Windows(
            "dw", f"draft{pair.rows}", pair.r, pair.planes, pair.flags
        )
    if not isinstance(home.target, Spec):
        home.target = Spec(home.target)


def install_target():
    """The dispatching owner, when it is bound; its norm at the backbone's first call."""
    from sgl_amd_mono.deepseek_v41.glue import route
    from sgl_amd_mono.deepseek_v41.persistent import forward as spec
    from sgl_amd_mono.deepseek_v41.persistent import fused

    route(spec._Built, "_backbone", _backbone)
    route(spec._Built, "_gather_rows", _gather_rows)
    route(fused, "post_combine", _post_combine)
