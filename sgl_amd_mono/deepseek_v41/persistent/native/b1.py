# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The one-request step's launches in front of its layers (kernels in b1_meta.py and
ATOM's sgl_step_begins.py). On top of tl2.py, whose taps and start-up comparison it uses.

Its parts:
  co  tl2's folded address and check launches with sixteen table entries a workgroup
  st  layer 2's and layer 20's address and check launches in the one before layer 0. All
      they read is there by then: the step's rows and pages, and records earlier steps
      wrote. The layers' own host code still runs in its place and with its checks; what
      it would launch must be, argument for argument, what the step's start launched,
      else it is launched as before
  bg  the three owners' step begins in one launch
"""

from types import SimpleNamespace

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.code_objects import (
    COMPILED_CODE,
)
from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.step_kernels import (
    StepKernels,
)

from . import place

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
}


K = 16
_step = None  # the captured step's batch, plan and launches made ahead
_eager = {}  # an eager step's launches: piece -> calls


def note(**kw):
    from . import tl2

    tl2.note(b1=True, **kw)


# ---- the folded launches' arguments ----


def under(tag, call, skip=()):
    from .tl2 import named

    own, count = named(call)
    if call[0].name == "_step_meta_kernel":
        (plan,) = own["walk_plans"]
        own = dict(own, walk_plans=plan)
    return own, count, {f"{tag}_{k}": v for k, v in own.items() if k not in skip}


def first(calls):
    """``spans_c``'s: tl2 checks that the windows differ in nothing but pool and table."""
    seen = []

    class Take:
        def __getitem__(self, grid):
            return lambda *a, **k: seen.append(a)

    from . import tl2_meta

    keep, tl2_meta._spans = tl2_meta._spans, Take()
    try:
        SPANS(calls)()
    finally:
        tl2_meta._spans = keep
    (a,) = seen
    names = (
        "SWAS",
        "IDS",
        "LEN",
        "SLOT",
        "POS",
        "CUR",
        "TAB",
        "SEL",
        "META",
        "REL",
        "ABS",
        "BAD",
        "SEEN",
        "SRC",
        "DST",
        "MIXED",
        "N",
        "B",
        "P",
        "STRIDE",
        "LIMIT",
        "LAYERS_",
        "WIDTH",
    )
    out = {f"F_{k}": v for k, v in zip(names, a, strict=True)}
    n, layers = out["F_N"], out["F_LAYERS_"]
    entries = n * (128 if n == 6 else 192)
    if entries % K:
        raise RuntimeError("windows not in blocks")
    out["F_ITEMS"] = layers * (entries // K) + (n * 5 if out["F_WIDTH"] else 0)
    return out


def ratio(calls, tags, view):
    """``two_c`` / ``one_c``: as tl2's ``chain``, the table entries in blocks."""
    byname = {c[0].name: c for c in calls}
    if len(byname) != len(calls) or set(byname) != {n for _, n in tags}:
        raise RuntimeError(("recorded", [c[0].name for c in calls]))
    out, own = {}, {}
    for tag, name in tags:
        own[name], count, args = under(tag, byname[name])
        if name in ("_windows", "_groups"):
            if count % (768 * own[name]["LAYERS_"]) or count % K:
                raise RuntimeError("window grid")
            count //= K
        out.update(args)
        out[f"{tag}_ITEMS"] = count
    pages, meta = own["_checked_pages"], own["_step_meta_kernel"]
    if view == "V2":
        r = own["_rows"]
        src, slot, seen = r["BOUND"], r["SLOTS"], (own["_windows"]["VIS"], pages["CAP"])
    else:
        r = own["_groups"]
        src, slot, seen = r["POS"], r["SLOT"], (pages["CAP"],)
    if (
        any(t.data_ptr() != r["VIS"].data_ptr() for t in seen)
        or meta["positions"].data_ptr() != r["WP"].data_ptr()
    ):
        raise RuntimeError("a value handed on from another place")
    out.update(
        {
            f"{view}_SRC": src,
            f"{view}_SLOT": slot,
            f"{view}_COLUMNS": r["COLUMNS"],
            f"{view}_MAXPOS": r["MAXPOS"],
        }
    )
    return out


TWO = (
    ("W", "_windows"),
    ("R", "_rows"),
    ("P2", "_checked_pages"),
    ("M2", "_step_meta_kernel"),
)
ONE = (("G", "_groups"), ("P1", "_checked_pages"), ("M1", "_step_meta_kernel"))


def launch(name, args):
    from . import b1_meta

    grid = (sum(v for k, v in args.items() if k.endswith("_ITEMS")),)
    return lambda: getattr(b1_meta, name)[grid](**args, num_warps=2)


SPANS = None  # tl2's own fold


def spans_c(calls):
    return launch("_spans_c", first(calls))


def two_c(calls):
    return launch("_two_c", ratio(calls, TWO, "V2"))


def one_c(calls):
    return launch("_one_c", ratio(calls, ONE, "V1"))


def start(found):
    """The step's start over ``found``: piece -> its recorded calls."""
    args = {**first(found["first"]), **ratio(found["two"], TWO, "V2")}
    if "one" in found:
        args.update(ratio(found["one"], ONE, "V1"))
    return launch("_start_long" if "one" in found else "_start_short", args)


# ---- the step's start ----


def same(a, b):
    """Two recordings that would launch the same thing."""

    def eq(x, y):
        if isinstance(x, torch.Tensor):
            return isinstance(y, torch.Tensor) and (
                x.data_ptr(),
                x.shape,
                x.stride(),
                x.dtype,
            ) == (y.data_ptr(), y.shape, y.stride(), y.dtype)
        if isinstance(x, tuple):
            return isinstance(y, tuple) and len(x) == len(y) and all(map(eq, x, y))
        return type(x) is type(y) and x == y

    return len(a) == len(b) and all(
        p[0] is q[0]
        and tuple(p[1]) == tuple(q[1])
        and eq(tuple(p[2]), tuple(q[2]))
        and p[3].keys() == q[3].keys()
        and all(eq(v, q[3][k]) for k, v in p[3].items())
        for p, q in zip(a, b)
    )


def _end(orig, part, piece, fold):
    """``tl2.end``: a captured step whose start made this piece's launches leaves them out."""
    from . import tl2

    global _eager
    s = _step
    if piece not in ("first", "two", "one") or tl2._open is None:
        return orig(part, piece, fold)
    if s is not None and s.collect is not None:
        s.collect[piece], tl2._open = tl2._open, None
        return
    if tl2.capturing():
        made = None if s is None else s.made.pop(piece, None)
        if made is not None and same(made, tl2._open):
            tl2._open = None
            return
        if made is not None:
            note(piece=piece, moved=True)
        return orig(part, piece, fold)
    calls = list(tl2._open)
    orig(part, piece, fold)
    if s is None:
        return
    if piece == "first":
        _eager = {}
    _eager[piece] = calls
    if piece == ("one" if s.long else "two") and set(_eager) == (
        {"first", "two", "one"} if s.long else {"first", "two"}
    ):
        name = "start_long" if s.long else "start_short"
        found, _eager = _eager, {}
        from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

        if verdict(f"b1_{name}") is None:
            every = [c for v in found.values() for c in v]

            def apart():
                for t, grid, args, kwargs in every:
                    t.kernel[grid](*args, **kwargs)

            agreed(
                f"b1_{name}",
                lambda: tl2.prove(name, lambda _: start(found), every, apart),
            )


def ahead(L, runner):
    """At layer 0 of a captured step, inside the recording of its own launches: layer 2's
    and layer 20's, by their own host code, recorded too. None where a value they need is
    not there yet (the first steps of a server)."""
    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        get_token_to_kv_pool,
    )

    from . import c2_live, publish

    s = _step
    backend = get_attn_backend()
    md = backend.forward_metadata.core_attn_metadata
    keys = lambda r: (
        md.swa_page_indices,
        md.swa_topk_lengths,
        md.sparse_page_indices(r),
        md.sparse_topk_lengths(r),
    )
    pos, slot = s.plan.state["k1"]
    c2 = c2_live._active
    two, twenty = c2.r._staged_layers[2], publish._active.owner._staged_layers[20]
    if two.plane is None or two.cw is None or (s.long and twenty.plane is None):
        return False
    s.collect = {}
    try:
        c2.ahead(two, backend, keys(2), slot, pos, get_token_to_kv_pool())
        if s.long:
            ri = publish._active.ri
            if ri.weights is None:
                return False
            ri.prepare(runner, twenty, backend, keys(1), slot, pos)
        s.made.update(s.collect)
    finally:
        s.collect = None
    return True


def _make(orig, self, L, *a, **k):
    """``tl2.Windows.make``: at layer 0 of a captured target step the whole start."""
    from sgl_amd_mono.deepseek_v41.glue import verdict

    from . import publish, tl2

    s = _step
    if (
        self.piece != "first"
        or s is None
        or not tl2.capturing()
        or verdict("b1_start_long" if s.long else "b1_start_short") is not True
        or s.made
    ):
        return orig(self, L, *a, **k)
    publish._active.owner.select(6)  # layer 3 selects it too: host state alone
    s.collect = {}
    try:
        orig(self, L, *a, **k)
        mine = s.collect["first"]
    finally:
        s.collect = None
    if not ahead(L, s.runner):
        s.made = {}
        for t, grid, args, kwargs in mine:
            t.kernel[grid](*args, **kwargs)
        note(piece="start", ahead=False)
        return
    start(dict(first=mine, **s.made))()
    note(
        piece="start_long" if s.long else "start_short",
        captured=True,
        launches=len(mine) + sum(map(len, s.made.values())),
    )


def _backbone(orig, self, *a):
    """Around a target step: what its first launch needs to know of the whole."""
    global _step
    from sglang.srt.model_executor.forward_context import get_attn_backend

    from . import publish
    from .ri_live import eligible

    target = publish._active
    if (
        len(a) != 5
        or target is None
        or target.runner is not self.runner
        or a[2].numel() != 6
        or self.runner.tok_par(6)
    ):
        return orig(self, *a)
    plan, _, _, forward_batch, _ = a
    _step = SimpleNamespace(
        plan=plan,
        runner=self.runner,
        long=bool(eligible(self.runner, get_attn_backend(), forward_batch)),
        made={},
        collect=None,
        begun=set(),
    )
    try:
        out = orig(self, *a)
        for piece in _step.made:
            note(piece=piece, moved=True)
        if _step.begun:
            raise RuntimeError("an owner's step begun at the start and never used")
        return out
    finally:
        _step = None


# ---- the step begins ----


class Begins:
    """The three target owners' ``begin`` in the first one's place. Each keeps its own
    peers, epoch, state and fence; the kernel is ATOM's step begin three times over."""

    def __init__(self, owners):
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode.kernels import (
            sgl_step_begins as sb,
        )
        from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime import (
            code_objects,
        )

        self.owners, self.sb = owners, sb
        group = owners[0]._group().cpu_group
        import hashlib

        from sgl_amd_mono.common.cache import flydsl_cache

        self.key = sb.StepBeginsBuild(owners=len(owners), tp=4)
        rank = owners[0].rank
        cache = place.builds() / f"b1-cache-{rank}"
        cache.mkdir()
        self.kernels = StepKernels(
            lambda _: (self.key,), group, "step begins", COMPILED_CODE
        )
        with flydsl_cache(cache):
            if not self.kernels.prepare("begins"):
                raise RuntimeError("step begins not built")
        self.fn = self.kernels["begins"][self.key]
        (info,) = code_objects.launcher_resources(self.fn)
        assert info["scratch"] == 0
        (elf,) = code_objects.launcher_code_objects(self.fn)
        place.note("b1-builds", {info["name"]: hashlib.sha256(elf).hexdigest()})
        self.rows = self.arguments()
        # read by every captured step: made here, outside a graph, and never written again
        self.table = torch.tensor(
            self.rows, dtype=torch.int64, device=owners[0].scratch.device
        )

    def arguments(self):
        return [
            self.sb.arguments(r.peers, r.mailboxes._state, *r._step_clear(6))
            for r in self.owners
        ]

    def launch(self):
        if self.arguments() != self.rows:
            raise RuntimeError("an owner's buffers moved")
        _run_compiled(self.fn, self.table.data_ptr(), torch.cuda.current_stream())

    def words(self):
        """Per owner: (its kept epoch, the epoch word its kernels read, whether every word
        no tag guards is zero)."""
        out = []
        for r in self.owners:
            (_, _), (at, every) = r._step_clear(6)
            zero = all(not self.view(r, a, n).any().item() for a, n in every)
            out.append(
                (
                    int(r.mailboxes._state[0]),
                    int(r.peers.bytes[at : at + 4].view(torch.int32)),
                    zero,
                )
            )
        return out

    @staticmethod
    def view(r, at, n):
        for t in (
            r.queue_words,
            r.scratch,
            *([] if r.compressor is None else [r.compressor.scratch]),
            *r._launch_scratch(),
        ):
            s = t.untyped_storage()
            if s.data_ptr() <= at and at + n <= s.data_ptr() + s.nbytes():
                return torch.empty(0, dtype=torch.uint8, device=t.device).set_(
                    s, at - s.data_ptr(), (n,)
                )
        raise RuntimeError("an every-step range outside the owner's buffers")

    def why(self):
        """One launch more than the step needs: three epochs on by one, counters zero."""
        torch.cuda.synchronize()
        before = self.words()
        for r in self.owners:
            (_, _), (_, every) = r._step_clear(6)
            for a, n in every:
                self.view(r, a, n).fill_(1)
        self.launch()
        torch.cuda.synchronize()
        after = self.words()
        good = all(
            a[0] == b[0] + 1 and a[1] == (a[0] & 0xFFFFFFFF) and a[2]
            for a, b in zip(after, before)
        )
        note(piece="begins", agree=good, before=before, after=after)
        return None if good else f"{before} -> {after}"


_begins = None


def _begin(orig, self):
    """``OrdinaryOwner.begin`` of the three target owners at six rows."""
    from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

    from . import tl2

    s, b = _step, _begins
    if b is None or s is None or all(self is not r for r in b.owners):
        return orig(self)
    if not tl2.capturing():
        if self is b.owners[0] and verdict("b1_begins") is None:
            # every rank is past the step before: nothing of these owners is under way
            agreed("b1_begins", b.why)
        return orig(self)
    if self is b.owners[0] and verdict("b1_begins") is True:
        b.owners[2].select(6)
        b.launch()
        s.begun = {id(r) for r in b.owners[1:]}
        note(piece="begins", captured=True)
        return
    if id(self) in s.begun:
        if self.rows != 6:
            raise RuntimeError("another width's step begun at the start")
        s.begun.discard(id(self))
        return
    orig(self)


# ---- the hosted projection ----


def codes(w, scales):
    """MXFP8 rows [n, k] with a scale a 32 x 32 block or a row's 32 columns -> f32."""
    n, k = w.shape
    s = scales.view(torch.uint8).float().sub_(127).exp2_()
    s = s.repeat_interleave(n // s.shape[0], 0).repeat_interleave(k // s.shape[1], 1)
    return w.view(torch.float8_e4m3fn).float() * s


def projected(host, i, rank, parts):
    """Layer i's hosted projection against the product itself, at the first eager step: the
    six parts of this rank's columns of the four keys and the value, added. There is no
    other build to fall back to, so a disagreement stops the server."""
    from sgl_amd_mono.deepseek_v41.glue import agreed, verdict

    from . import tl2

    name = f"b1_project{i}"
    if tl2.capturing():
        if verdict(name) is not True:
            raise RuntimeError("the hosted projection was never compared")
        return
    if verdict(name) is not None:
        return

    def why():
        data, (_, packed) = host.live[i], host.staged[i]
        x = codes(data["x"], data["xs"])
        got = parts.view(torch.float32).view(6, 6, 5, 1280).sum(0)
        worst = size = 0.0
        for b in range(5):
            first = b * 5120 + rank * 1280
            # ``loader.pack`` undone: groups of 16 rows, in blocks of 16 columns
            w = (
                packed.view(torch.uint8)[first : first + 1280]
                .view(80, 384, 16, 16)
                .transpose(1, 2)
                .reshape(1280, 6144)
            )
            want = x @ codes(w, data["ws"][first // 32 : (first + 1280) // 32]).T
            worst = max(
                worst, float((got[:, b] - want).norm() / want.norm().clamp_min(1e-30))
            )
            size = max(size, float(want.abs().max()))
        # The gate rounds this sum to bf16 (up to 2e-3 of a value) before any use, and the
        # four ranks measured 3e-5 .. 1.01e-4 for a right product (612): a wrong row,
        # column, scale or part is of order 1.
        good = worst < 5e-4
        note(piece=f"project{i}", agree=good, apart=worst, largest=size)
        return None if good else f"{worst} apart"

    if not agreed(name, why):
        raise RuntimeError("the hosted Engram projection is not the product")


# ---- installation ----


def install():
    """Behind the last of the target owners' installations."""
    global SPANS, _begins
    from sgl_amd_mono.deepseek_v41.glue import route

    from . import c2_live, initial, publish, tl2

    if None in (c2_live._active, initial._hosts, publish._active) or SPANS is not None:
        raise RuntimeError("the target's owners are not all bound, or bound twice")
    SPANS = tl2.spans
    tl2.spans, tl2.two, tl2.ONE = spans_c, two_c, one_c
    from sgl_amd_mono.deepseek_v41.persistent import forward as spec

    route(spec._Built, "_backbone", _backbone)
    route(tl2, "end", _end)
    route(tl2.Windows, "make", _make)
    from .owner import OrdinaryOwner

    _begins = Begins((initial._hosts.owner, c2_live._active.r, publish._active.owner))
    route(OrdinaryOwner, "begin", _begin)
