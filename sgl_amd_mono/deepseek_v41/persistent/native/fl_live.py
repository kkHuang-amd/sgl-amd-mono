# SPDX-License-Identifier: Apache-2.0
# Parts adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.: NOTICE
"""The failure flags of a decode step brought to the host with its tokens (kernels in fl_meta.py).

in the target graph, in the launch that commits the Engram history behind the acceptance
  (``sm_meta._commit_relay``): further workgroups read every flag this step's launches wrote
  (target, first layers, draft) and write what is raised into every rank's box. No wait: the
  draft context behind it needs every rank's part, which a rank sends behind this launch, so
  when the step ends on one rank all four parts of its box are there. A step count in each
  part proves that; if it is wrong the server stops, it never guesses. A graph of SGLang's round
  has a launch of its own for them, ahead of SGLang's epilogue and so ahead of the same wait
  (``Round.tail``). A step without that wait, in a graph or not, waits on the host (``settle``).
with the tokens, in their own copy to the host: the box, 8 KB (``round.py``). A step of SGLang's
  round has a copy of its own.
on the host: raised flags are written to the log with their requests. Every rank decides from the same numbers.

``MODE`` "end": such a request ends with an error where SGLang takes the step's
  result up, before a token of it goes out (``due``, ``kv_end.py``). "log": only logged, at a later decode step, once the
  copy has arrived (``judged``); the request goes on with what it read.
"""

import logging
from dataclasses import dataclass

import torch

from sgl_amd_mono.deepseek_v41.persistent.gfx950.mono.runtime.lifecycle import (
    owned_peer_buffer,
)

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "srt/managers/req_types.py": ("FINISH_ABORT",),
    "srt/runtime_context.py": ("get_parallel",),
}


TP, CELLS, HEAD, VARIANTS = 4, 512, 2, 64
TAIL = 4096  # behind the box: a step's tokens and lengths (``Reader.seat``)
WIDTHS = (1, 2, 4, 8)
logger = logging.getLogger(__name__)
_reader = None
waits = 0  # draft context launches in graphs (``ctx.py``): each waits for a part of every rank


# what a raised flag does to its request: "end" (``kv_end.py``) or "log"
MODE = "end"


# ---- what a task reads ----


def tasks(sources, m):
    """(the kernel's table, [(name, request, own row or None)], long tasks) of ``sources``:
    (name, tensor, requests its last dimension is made of), or in place of a number the flags
    each of this rank's own rows has, segment by segment: which request an own row is of
    depends on the rank and is worked out in ``judge``. ``m``: fl_meta."""
    long, short = [], []
    piece = m.WORDS * 4

    def add(name, q, at, size):
        """A plane's bytes of one request: the pieces of long tasks; what is too small or not
        aligned becomes short ones."""
        out = (
            [at + lo for lo in range(0, size - piece + 1, piece)]
            if at % 16 == 0
            else []
        )
        done = len(out) * piece
        if out and done < size and (at + size) % 16 == 0:
            out.append(at + size - piece)  # over the end of the one before it
            done = size
        for lo in range(done, size, m.SMALL):
            short.append(([at + lo, min(m.SMALL, size - lo)], (name, q)))
        return out

    for name, t, reqs in sources:
        # whole, or the first columns of wider planes
        if (
            not t.numel()
            or not t.is_contiguous()
            and (t.ndim != 2 or t.stride(1) != 1 or not reqs)
        ):
            raise ValueError(("flags", name, tuple(t.shape)))
        at, size = t.data_ptr(), t.element_size()
        if isinstance(reqs, tuple):
            own, rest = divmod(t.numel(), sum(reqs))
            if rest or size != 1 or max(reqs) >= piece:
                raise ValueError(("flags of whole rows", name, tuple(t.shape), reqs))
            for n in reqs:
                for j in range(own):
                    add(name, ("own", j), at + j * n, n)
                at += own * n
            continue
        last = t.shape[-1] if reqs else t.numel()
        if last % (reqs or 1):
            raise ValueError(("flags of whole requests", name, tuple(t.shape), reqs))
        planes, stride, each = (
            t.numel() // last,
            (last if t.is_contiguous() else t.stride(0)) * size,
            last // (reqs or 1) * size,
        )
        for q in range(reqs) if reqs else (None,):
            found = [
                x
                for p in range(planes)
                for x in add(name, q, at + (q or 0) * each + p * stride, each)
            ]
            for lo in range(0, len(found), m.UNITS):
                part = found[lo : lo + m.UNITS]
                long.append((part + part[:1] * (m.UNITS - len(part)), (name, q)))
    if len(long) > 1023 or len(short) > 1023 or len(long) + len(short) > CELLS - HEAD:
        raise ValueError(("too many flags", len(long), len(short)))
    return (
        [r + [0] * (m.UNITS - len(r)) for r, _ in long + short],
        [c for _, c in long + short],
        len(long),
    )


# ---- the device side ----


class Reader:
    def __init__(self, peers, rank, device, meta):
        """``peers``: a peer buffer of TP x CELLS words, every rank's address in ``addresses``."""
        self.peers, self.rank, self.device, self.meta = peers, rank, device, meta
        self.box = peers.bytes[: TP * CELLS * 4].view(torch.int32)
        self.box.zero_()
        self.tail = peers.bytes[TP * CELLS * 4 :]  # until our epilogue takes it
        self.tail.zero_()
        self.joined = self.apart = 0  # copies with the tokens, by itself
        self.own = torch.zeros(CELLS, dtype=torch.int32, device=device)
        self.table = torch.zeros(
            (VARIANTS, CELLS, meta.UNITS), dtype=torch.int64, device=device
        )
        self.side = torch.cuda.Stream() if device.type == "cuda" else None
        self.known, self.cells = (
            {},
            [],
        )  # a step's sources -> its number; that number's cells
        self.long = []  # its long tasks
        self.drafted = []  # whether the draft's flags are among them
        self.pending = None  # a step's number whose flags no launch has read yet
        self.seen = None
        self.eager = self.replayed = self.first = (
            0  # launches this host knows of; the count before them
        )

    def variant(self, sources):
        key = tuple(
            (name, t.data_ptr(), tuple(t.shape), reqs) for name, t, reqs in sources
        )
        if key not in self.known:
            rows, cells, long = tasks(sources, self.meta)
            n = len(self.cells)
            if n >= VARIANTS:
                raise RuntimeError("too many kinds of steps")
            made = torch.tensor(rows, dtype=torch.int64)
            if self.side is None:
                self.table[n, : len(rows)] = made
            else:
                # beside the step's own stream: it may be recording a graph. Streams come out of
                # a pool: a new one can be one that is in use
                for _ in range(65):
                    if self.side.cuda_stream != torch.cuda.current_stream().cuda_stream:
                        break
                    self.side = torch.cuda.Stream()
                else:
                    raise RuntimeError("no stream beside the step's own")
                with torch.cuda.stream(self.side):
                    self.table[n, : len(rows)].copy_(made)
                self.side.synchronize()
            self.cells.append(cells)
            self.long.append(long)
            self.drafted.append(any(name == "draft" for name, _ in cells))
            self.known[key] = n
        return self.known[key]

    def pend(self, sources):
        """Behind the last layer: these flags wait for a launch to ride on. Ones left over
        are of a forward that ended early; its step was never counted."""
        self.pending = self.variant(sources)

    def take(self, rows):
        """(programs, arguments) of what waits, on a launch of ``rows`` programs of its own."""
        n, self.pending = self.pending, None
        info, programs = 1 << 40 | rows << 29 | self.rank << 27 | 1, 0
        if n is not None:
            long, items = self.long[n], len(self.cells[n])
            info |= n << 21 | (items - long) << 11 | long << 1
            programs = items + 1
            self.eager += not (
                self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            )
        m = self.meta
        return programs, dict(
            INFO=info,
            TASKS=self.table[n or 0],
            OWN=self.own,
            PEERS=self.peers.addresses,
            CELLS=CELLS,
            HEAD=HEAD,
            UNITS_=m.UNITS,
            WORDS_=m.WORDS,
            SMALL_=m.SMALL,
            TP=TP,
        )

    def alone(self):
        """A launch of its own for what waits."""
        if self.pending is not None:
            programs, args = self.take(0)
            self.meta._collect[(programs,)](**args, num_warps=4)

    def ride(self, name, own, rows):
        """The commit of ``rows`` requests and what waits, if anything does, in one launch."""
        programs, args = self.take(rows)
        getattr(self.meta, name)[(rows + programs,)](**own, **args, num_warps=4)

    def collect(self, sources):
        self.pend(sources)
        self.alone()

    # ---- the host side ----

    def start(self):
        """Before the first served step: what warm-up steps on made-up rows have raised. No
        rank can be past this step's layers yet: they need this rank's."""
        if self.seen is None:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.seen = self.box.cpu().view(TP, CELLS).clone()
            steps = self.seen[:, 0].tolist()
            if len(set(steps)) != 1:
                raise RuntimeError(f"KV failure flags before the first step: {steps}")
            self.first = steps[0] - self.eager - self.replayed

    def count(self):
        """The step count the box shows once every target step issued so far is over. A replayed graph does not
        pass through ``take``: ``round.py`` counts it."""
        return self.first + self.eager + self.replayed

    def seat(self, size):
        """``size`` bytes right behind the box, once, or None."""
        tail, self.tail = self.tail, None
        return None if tail is None or size > tail.numel() else tail[:size]

    def judge(self, box, bs, step, width=None):
        """{row: [names]} of the requests whose flags the step of this ``box`` raised, the
        same on every rank. Results are judged in the order of their steps. ``width``: the
        requests of the graph it ran in, where SGLang filled it up: the filling is no request."""
        width = width or bs
        now = box.cpu().view(TP, CELLS)
        steps, kinds = now[:, 0].tolist(), now[:, 1].tolist()
        moved = now[:, HEAD:] != self.seen[:, HEAD:]
        if width > bs and len(set(kinds)) == 1 and 0 <= kinds[0] < len(self.cells):
            from .wp_live import filling

            moved &= ~filling(self, kinds[0], bs, width)
        raised = moved.nonzero().tolist()
        if set(steps) != {step} or len(set(kinds)) != 1:
            raise RuntimeError(
                f"KV failure flags out of step: {steps} for {step}, {bs} requests, kinds {kinds}"
            )
        if (
            raised
            and max(kinds) >= len(self.cells)
            or width in WIDTHS
            and not self.drafted[kinds[0]]
        ):
            raise RuntimeError(
                f"KV failure flags of an unknown kind of step, or without the draft's: {kinds}"
            )
        self.seen = now.clone()
        out = {}
        for src, cell in raised:
            cells = self.cells[kinds[src]]
            if cell >= len(cells):
                raise RuntimeError(("a flag of no known kind", src, cell))
            name, q = cells[cell]
            if isinstance(q, tuple):
                q = (src * (6 * width // 4) + q[1]) // 6
            if q is not None and bs <= q < width:
                continue
            for row in range(bs) if q is None else (q,):
                out.setdefault(row, set()).add(f"{name} (rank {src})")
        return {row: sorted(names) for row, names in sorted(out.items())}


# ---- which flags a step has ----


def sources(host, rows):
    """Every plane ``publish``, ``c2_live``, ``initial`` and ``draft_unit`` check in their
    receipts, for the step that ends now."""
    from . import c2_live, draft_unit, initial

    bs = rows // 6
    wix = host.wix
    # the receipt's own choice (``NativeTarget.run``)
    keys = (
        host.bad_keys
        if rows == 6 or host.reused or wix.on or wix.serves(3)
        else [host.malformed[:, : 640 * rows]]
    )
    # a page table's status is by this rank's own rows: tiles of each ratio's table, one a list of blocks
    apart = {}
    if rows > 6:
        if hasattr(wix.full[rows], "page_bad"):
            apart[wix.full[rows].page_bad.data_ptr()] = tuple(
                -(-wix.tables[q].shape[1] // 256)
                for q in (2, 1)
                if q in getattr(wix, "tables", {})
            )
        apart[wix.info[rows].page_bad.data_ptr()] = (1,)
    out = []
    for name, ts in (("target key", keys), ("target row", host.bad_slots)):
        for t in ts:
            out.append(
                (
                    name if t.data_ptr() not in apart else "page table",
                    t,
                    1 if rows == 6 else apart.get(t.data_ptr(), bs),
                )
            )
    if rows == 6:
        c2, first = c2_live._active, initial._hosts
        if c2 is None or first is None:
            raise RuntimeError("one-request flags without their owners")
        # the page table layer 2 took this step: the last but one of what its followers compare
        _, (_, width), _, _ = c2.signature[-2]
        out += [
            ("layers 2-19", t, 1)
            for t in (c2.info.errors, c2.info.flags, c2.invalid, c2.buffers[width][1])
        ]
        out += [("layers 0, 1", t, 1) for t in first.planes_bad]
    pair = draft_unit._pairs.get(5 * bs)
    if pair is not None:
        out += [("draft", t, bs) for t in pair.planes_bad]
    return out


def collect(host, rows):
    """Behind layer 39: the flags wait for the commit of this forward."""
    if _reader is not None:
        _reader.pend(sources(host, rows))


def alone():
    """What still waits, by a launch of its own."""
    if _reader is not None:
        _reader.alone()


def settle():
    """Behind a step in which nothing waits for the other ranks' flags: every rank's launches are over before its box
    is read. Collective; every rank comes here for the same steps."""
    from sgl_amd_mono.deepseek_v41.glue import _on_every_rank

    if _reader.device.type == "cuda":
        torch.cuda.synchronize()
    _on_every_rank(True)


def late():
    """Behind a target forward outside a graph (``spec._Built.forward``)."""
    if _reader is None or _reader.pending is None:
        return
    _reader.alone()
    from . import round as rounds

    if rounds._active is not None:
        rounds._active.box_alone()


# ---- the launch they ride on ----


class Commit:
    """``sm_meta._commit_relay`` under its old name, with the flags that wait: its own start-up comparison (``sm.commit_why``)
    thereby runs the joint kernel."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            (n,) = grid
            names = _reader.meta.NAMES["_relay_flags"]
            own = dict(
                zip(names, args),
                **{k: v for k, v in kwargs.items() if k != "num_warps"},
            )
            if set(own) != set(names):
                raise RuntimeError(
                    ("_relay_flags", "arguments", sorted(set(names) ^ set(own)))
                )
            if n in WIDTHS:
                return _reader.ride("_relay_flags", own, n)
            _reader.alone()
            return self.kernel[grid](*args, **kwargs)

        return launch


# ---- the host side ----


@dataclass
class Sent:
    """A step's box on its way to the host."""

    box: torch.Tensor
    done: object  # the event behind its copy
    reqs: tuple
    step: int
    width: int
    iteration: int = 0  # SGLang's own number of the step (``batch.forward_iter``)


def read(s):
    """[(request, names)] of the flags one step raised, its box on the host. In the order of the steps."""
    global _judged
    s.done.synchronize()
    raised = [
        (s.reqs[row], names)
        for row, names in _reader.judge(s.box, len(s.reqs), s.step, s.width).items()
    ]
    _judged += 1
    if raised or _judged == 1 or _judged % EVERY == 0:
        note(
            judged=_judged,
            **(
                {"raised": {q.rid: list(n) for q, n in raised}, "mode": MODE}
                if raised
                else {}
            ),
        )
    return raised


def judged(pending, wait=False):
    """For the log: the boxes that have arrived. SGLang holds two unread results at most, and gives an event out again at the
    fourth step behind it: with more than two here the first has been read. When a box arrives differs from rank to rank:
    nothing may be decided here."""
    while pending and (wait or len(pending) > 2 or pending[0].done.query()):
        for q, names in read(pending.popleft()):
            logger.error(
                "KV failure flags raised for request %s: %s",
                q.rid,
                "; ".join(names[:8]),
            )


def due(pending, iteration):
    """[(request, names)] of every step up to number ``iteration``, whose result SGLang takes up now: its copy has arrived, and
    every rank is at the same result."""
    found = []
    while pending and pending[0].iteration <= iteration:
        found += read(pending.popleft())
    return found


EVERY = 256
_judged = 0


def note(**kw):
    logger.debug("fl %s", kw)


def graph_width(model_runner, bs, replayed):
    """The requests of the graph SGLang replays for ``bs``: the next captured size."""
    graphs = getattr(model_runner, "decode_cuda_graph_runner", None)
    sizes = sorted(n for n in (getattr(graphs, "capture_bs", None) or ()) if n >= bs)
    return sizes[0] if replayed and sizes else bs


def reason(names):
    from http import HTTPStatus

    from sglang.srt.managers.req_types import FINISH_ABORT

    return FINISH_ABORT(
        "The request was ended, please send it again: a cached key/value record or index of it failed its check: "
        + "; ".join(names[:3]),
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "InternalServerError",
    )


def install(host):
    """Behind the target owner's installation, before any forward. Collective."""
    global _reader

    from . import fl_meta, sm_meta

    peers, host.fl_finalizer = owned_peer_buffer(
        host,
        TP * CELLS * 4 + TAIL,
        host.owner._group().cpu_group,
        host.rank,
        TP,
        host.device,
    )
    peers.check_ranks(TP, "KV failure flags")
    _reader = Reader(peers, host.rank, host.device, fl_meta)
    sm_meta._commit_relay = Commit(sm_meta._commit_relay)
    note(mode=MODE)
