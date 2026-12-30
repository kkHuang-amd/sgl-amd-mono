# SPDX-License-Identifier: Apache-2.0
"""TP4 reindex handoff. No active addresses persist across requests or forwards."""

from typing import NamedTuple

import torch


class Ticket(NamedTuple):
    raw: torch.Tensor
    page: torch.Tensor
    pos: torch.Tensor
    pairs: torch.Tensor
    score: object
    kernel: object


def valid(t, device, shape, dtype):
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.device == device
        and tuple(t.shape) == shape
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


class AddrFlow:
    """Additional precompiled handles and a scratch table, same lifetime as K2i."""

    def __init__(self, runner):
        from .indexer.ri_flat import build
        from .runner import addr_kernel, compile_only

        self.pairs = torch.empty((12, 2048), dtype=torch.int64, device=runner.device)
        self.flat = {n: build(n) for n in (6, 12)}
        self.kernels = {
            m: addr_kernel(runner._k2_build(m, index=True, tok_par=m != 6))
            for m in (6, 12, 24)
        }
        for launch in (*self.flat.values(), *self.kernels.values()):
            compile_only(launch)

    def ticket(
        self,
        runner,
        plan,
        layer,
        meta,
        query,
        bounds,
        raw,
        page,
        target,
        m,
        per_req,
        ranges,
        lo,
        hi,
    ):
        """Shape-only decision; no device synchronization and no host length guesses."""
        n = hi - lo
        if not (
            runner.tp == 4
            and m in (6, 12, 24)
            and n == (12 if m == 12 else 6)
            and per_req == 6
            and layer.i in (24, 28, 32, 36)
            and layer.ratio == 1
            and target is page
            and layer.comp is not None
            and layer.k1.iq_w is not None
            and plan.state["tok_par"] == (m != 6)
            and runner.iq_fused(m, m != 6)
            and not runner.timeline_on
            and runner.isel_bound() == 1048704
            and meta.compressed_page_size == 64
        ):
            return None
        if m == 24:
            if not (
                runner.index_exchange is not None
                and runner.can_exchange_kt(raw, page, ranges, per_req, m)
                and lo == runner.rank * 6
            ):
                return None
        elif ranges is not None or lo or m not in runner.external_k2:
            return None
        device = runner.device
        tbl = meta.page_table
        if not (
            tbl.dtype == torch.int32
            and tbl.device == device
            and tbl.ndim == 2
            and tbl.shape[0] == m
            and 0 < tbl.shape[1] <= 32768
            and tbl.stride(1) == 1
            and tbl.shape[1] <= tbl.stride(0) <= 32768
            and all(valid(x, device, (m, 512), torch.int32) for x in (raw, page))
            and abs(raw.data_ptr() - page.data_ptr()) >= m * 512 * 4
            and bounds.device == device
            and bounds.dtype == torch.int32
            and bounds.shape == (m,)
            and bounds.is_contiguous()
        ):
            return None
        cand = plan.state.get("k2i candidates")
        if cand is None or not valid(cand.ids, device, (n, 2048), torch.int32):
            return None
        payload, scale = layer.plane
        pages = scale.shape[0]
        if not (
            0 < pages < (1 << 25)
            and payload.numel() == pages * 4096
            and scale.numel() == pages * 256
            and all(
                t.device == device
                and t.dtype == torch.uint8
                and t.is_contiguous()
                and t.data_ptr() % 16 == 0
                for t in (payload, scale)
            )
            and all(
                t.device == device and t.is_contiguous() and t.data_ptr() % 16 == 0
                for t in query
            )
            and query[0].element_size() == 1
            and query[0].numel() == m * 2048
            and query[1].element_size() == 1
            and query[1].numel() == m * 256
            and valid(query[2], device, (m, 32), torch.bfloat16)
        ):
            return None
        # One table per forward, rebuilt by the first REINDEX inside the graph.
        # Do not accept a table produced on a different path or by another request.
        token = (
            id(cand),
            tbl.data_ptr(),
            tbl.shape,
            tbl.stride(),
            bounds.data_ptr(),
            m,
            lo,
            hi,
        )
        if ("k2i reindex", 1) not in plan.state:
            if layer.i != 24 or plan.state.get("addr producer") is not cand:
                return None
            plan.state["addr table"] = token
        elif plan.state.get("addr table") != token:
            return None
        return Ticket(
            raw,
            page,
            runner.k2i.compact_pos[:n],
            self.pairs[:n],
            self.flat[n],
            self.kernels[m],
        )
