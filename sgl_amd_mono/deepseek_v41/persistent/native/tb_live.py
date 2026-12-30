# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""A wide (12/24/48 rows) step's launches before its layers, folded (kernels: tb_meta.py).

wp  the walk plans in the table launch
er  both in the launch that reads Engram's rows, ahead of Engram's projection. All the
    tables need is there by then: the step's rows and pages, and records earlier steps
    wrote. The two launches in between (projection, gather) write buffers of their own.

The host functions that check extents, dtypes and owners run unchanged, a little earlier
with ``er``; their launches are recorded instead of issued (``recording``) and handed to
one kernel under their own argument names. At the first eager step of a width both ways
run from poison and every output byte must be equal on every rank, else (and in a capture
before that) the old launches run. Flags are the same bytes, written before any layer.
"""

import contextlib
from types import SimpleNamespace

import torch

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
}


# the launch's warps; the widths at which its two kinds of work alternate: 1 for 12 rows, 2 for
# 24, 4 for 48 (they should at 12 rows only)
WARPS, MIX = 4, 1
POISON = 0x5A
OUT = (
    "tables",
    "errors",
    "invalid",
    "flags",
    "page_bad",
    "ring_rows",
    "positions",
    "meta",
    "bounds",
    "visible",
    "walk",
    "req",
    "loc2",
    "iloc2",
    "loc1",
    "iloc1",
    "context",
    "safe2",
    "safe1",
)
_held = None  # this forward's rows launch, recorded and not issued yet
_early = None  # this forward's tables, issued ahead of its first layer


# ---- recording and folding ----


class Record:
    def __init__(self, tag, kernel, calls):
        self.tag, self.kernel, self.calls = tag, kernel, calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((self.tag, self.kernel, tuple(grid), args, kwargs))

        return launch


@contextlib.contextmanager
def recording(*tags):
    """The launches of these kernels, in order, instead of their issue."""
    from sgl_amd_mono.deepseek_v41.persistent.gfx950.decode import step_meta

    from .. import engram_rows
    from . import w4_meta

    home = dict(
        T=(w4_meta, "_all_tables"),
        M=(step_meta, "_step_meta_kernel"),
        R=(engram_rows, "_peer_rows_kernel"),
    )
    calls = []
    kept = [(*home[t], getattr(*home[t])) for t in tags]
    for t, (m, name, kernel) in zip(tags, kept):
        setattr(m, name, Record(t, kernel, calls))
    try:
        yield calls
    finally:
        for m, name, kernel in kept:
            setattr(m, name, kernel)


def named(call):
    from .tb_meta import NAMES

    tag, _, grid, args, kwargs = call
    names = NAMES[tag]
    if len(args) > len(names):
        raise RuntimeError((tag, "too many arguments"))
    out = dict(zip(names, args))
    more = {k: v for k, v in kwargs.items() if k != "num_warps"}
    if set(out) & set(more) or set(out) | set(more) != set(names):
        raise RuntimeError(
            (tag, "arguments", sorted(set(names) ^ (set(out) | set(more))))
        )
    out.update(more)
    count = 1
    for n in grid:
        count *= n
    return out, count


def apart(calls):
    """As today: Engram's rows, the tables, the walk plans."""
    order = dict(R=0, T=1, M=2)
    for _, kernel, grid, args, kwargs in sorted(calls, key=lambda c: order[c[0]]):
        kernel[grid](*args, **kwargs)


def fold(calls, warps=None, mix=None, kernels=None):
    """The one launch over recorded calls, a function. The last three are the bench's."""
    if kernels is None:
        from . import tb_meta as kernels
    by = {c[0]: c for c in calls}
    if len(by) != len(calls) or set(by) not in ({"T", "M"}, {"T", "M", "R"}):
        raise RuntimeError(("recorded", [c[0] for c in calls]))
    args, total, own = {}, 0, {}
    for tag in "TMR":
        if tag in by:
            own[tag], count = named(by[tag])
            args.update({f"{tag}_{k}": v for k, v in own[tag].items()})
            args[f"{tag}_ITEMS"] = count
            total += count
    # the walk plans' positions are what the tables' launch stores as WALK, row by row
    if (
        own["M"]["positions"].data_ptr() != own["T"]["WALK"].data_ptr()
        or not own["T"]["PAIRS"]
        or own["M"]["n"] != own["T"]["R"]
    ):
        raise RuntimeError("a value handed on from another place")
    kernel = kernels._step_tables if "R" in by else kernels._tables_walk
    args["MIX"] = bool(MIX & own["T"]["R"] // 12 if mix is None else mix) and "R" in by
    return lambda: kernel[(total,)](**args, num_warps=warps or WARPS)


def bytes_of(t):
    if not t.is_contiguous():
        raise ValueError("an output with holes")
    return t.reshape(-1).view(torch.uint8)


def written(calls, info):
    """Every tensor these launches write."""
    out = {}

    def add(t):
        out.setdefault((t.data_ptr(), t.nbytes), t)

    for name in OUT:
        add(getattr(info, name))
    for c in calls:
        own, _ = named(c)
        if c[0] == "M":
            for t in (own["ring_rel"], own["key_meta"], *own["walk_plans"]):
                add(t)
        if c[0] == "R":
            for t in (own["OUT"], own["XQ"], own["XS"]):
                add(t)
            if own["WRITE_IDS"]:
                add(own["IDS_OUT"])
    return list(out.values())


def unequal(calls, info, run):
    """Which outputs differ between the old launches and ``run``, both from the same poison.
    Every tensor holds afterwards what it held before."""
    outputs = [bytes_of(t) for t in written(calls, info)]
    before = [t.clone() for t in outputs]
    got = []
    try:
        for way in (lambda: apart(calls), run):
            for t in outputs:
                t.fill_(POISON)
            way()
            got.append([t.clone() for t in outputs])
    finally:
        for t, b in zip(outputs, before):
            t.copy_(b)
    return [n for n, (a, b) in enumerate(zip(*got)) if not torch.equal(a, b)]


def launch(calls, info):
    """Fold what was recorded where the width's fold is proven, else as today."""
    if {c[0] for c in calls} not in ({"T", "M"}, {"T", "M", "R"}):
        return apart(calls)  # no compressing layer here: no walk plans
    from sgl_amd_mono.deepseek_v41.glue import agreed

    def why():
        wrong = unequal(calls, info, fold(calls))
        return f"outputs {wrong} differ" if wrong else None

    piece = f"tb_{'er' if len(calls) == 3 else 'wp'}_{info.rows}"
    if agreed(piece, why):
        fold(calls)()
    else:
        apart(calls)


# ---- wp: at the step's first native layer ----


def tables(index, plan, backend, keys, slots, pos):
    """``Index.prepare_step`` with its launches folded."""
    with recording("T", "M") as calls:
        index.prepare_step(plan, backend, keys, slots, pos)
    launch(calls, index.full[pos.numel()])


# ---- er: at Engram's rows ----


def owner(spec, rows):
    """The wide dispatcher that serves this step's width, or None."""
    from . import publish

    host = publish._active
    if (
        host is None
        or host.runner is not spec.runner
        or host.wix is None
        or rows not in host.wix.widths
    ):
        return None
    return host.wix if spec.runner.tok_par(rows) else None


def rows(issue, spec, hash_ids, peer, out, block, quant, hashed):
    """spec.py's rows launch: issued as ever, or recorded for ``ahead``, which the same
    forward calls next. One left over belongs to a forward that raised in between."""
    global _held, _early
    _held = _early = None
    args = (hash_ids, peer, out, block, quant, hashed)
    if (
        hashed is None
        or hashed.out_loc is not None
        or hashed.block != 6
        or owner(spec, hashed.ids.shape[0]) is None
    ):
        return issue(*args)
    with recording("R") as calls:
        issue(*args)
    if len(calls) != 1:
        raise RuntimeError(("rows launches", len(calls)))
    _held = calls[0]


def ahead(spec, plan, positions, batch, n):
    """Behind ``rows``, before anything reads them: the step's tables by the first native
    layer's own host code, in one launch with the rows."""
    global _held, _early
    if _held is None:
        return
    row, _held = _held, None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    from sgl_amd_mono.deepseek_v41.persistent.gfx950.runner import SLOT_DTYPES

    index, backend = owner(spec, n), get_attn_backend()
    # ``_backbone`` sets the same value before its first layer; ``decide`` reads it
    plan.state["tok_par"] = tok_par = spec.runner.tok_par(n)
    first = spec._layers[spec.model.start_layer]
    if index is None or first.i != 0:
        return apart([row])
    index.first(spec.runner, plan, first, backend, batch, n, tok_par)
    if 2 not in index.heads:
        return apart([row])  # no walk plans in this step
    if "k1" not in plan.state:
        # what ``_launch`` does at the first layer, and then finds done
        slot = backend.get_swa_out_cache_loc(batch)[:n]
        if not (slot.dtype in SLOT_DTYPES and slot.is_contiguous()):
            slot = slot.long().contiguous()
        plan.state["k1"] = (positions[:n].long().contiguous(), slot)
    pos, slot = plan.state["k1"]
    md = backend.forward_metadata.core_attn_metadata
    keys = (md.swa_page_indices, md.swa_topk_lengths)
    host = index.parent
    host.owner.select(n)
    # the step's flag lists are made by its begin (``NativeTarget.start``), at the first
    # native layer: this launch's wait here until ``ready``
    kept = [getattr(host, k, None) for k in ("bad_keys", "bad_slots")]
    host.bad_keys, host.bad_slots = [], []
    try:
        with recording("T", "M") as calls:
            index.prepare_step(plan, backend, keys, slot, pos)
        made = SimpleNamespace(
            index=index,
            plan=plan,
            rows=n,
            heads=index.heads,
            bad_keys=host.bad_keys,
            bad_slots=host.bad_slots,
        )
    finally:
        host.bad_keys, host.bad_slots = kept
    launch([*calls, row], index.full[n])
    _early = made


def ready(index, plan, keys, slots, pos):
    """At the step's first native layer: whether its tables are made. They must be this
    step's, of these very tensors; their flags join the step's."""
    global _early
    made, _early = _early, None
    if made is None:
        return False
    from .wx2 import names

    if (
        made.index is not index
        or made.plan is not plan
        or made.rows != pos.numel()
        or made.heads != index.heads
        or names(*keys[:2], slots, pos) != index.names[0]
    ):
        raise RuntimeError("tables of another step")
    index.parent.bad_keys.extend(made.bad_keys)
    index.parent.bad_slots.extend(made.bad_slots)
    return True
