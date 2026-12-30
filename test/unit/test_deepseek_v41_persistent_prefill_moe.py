# SPDX-License-Identifier: Apache-2.0
"""``native/prefill_moe.py`` on the CPU: which prefills it takes, that its two halves are SGLang's
function, what a graph is given, and that every rank decides alike.

SGLang's function and graph runner, AITER's tuned table and the package's own ``route`` and
``agreed`` are the installed ones; the kernels are made-up numbers in which every element of every
input counts, and a graph is the body run again (``runner_of``). What this cannot say: whether the
GPU's kernels give the same bits at 500 and at 512 rows."""

import contextlib
import csv
import importlib
import logging
import math
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from test_deepseek_v4_check_collectives import GROUP, TwoRanks

from sgl_amd_mono.deepseek_v41 import glue
from sgl_amd_mono.deepseek_v41.persistent.native import prefill_moe as pm

H, LATE, LAYERS = 16, 20, 40
SIZES = sorted(
    {r + d for r in pm.ROWS for d in (-1, 0, 1)} - {2049}
    | {65, 100, 500, 777, 1472, 1537}
)
WRAPPED = pm.WRAPPED
ON_EVERY_RANK = glue._on_every_rank


# ---- a model of numbers ----


NAMES = ("x", "residual", "pre", "post", "comb")


def mix(*ts):
    """One value a row in which every element of every input counts; rows never meet."""
    s = 0
    for k, t in enumerate(ts):
        flat = t.reshape(t.shape[0], -1).double()
        s = s + (flat * (torch.arange(flat.shape[1]) * 0.37 + k + 1.3)).sum(1)
    return torch.sin(s)


def wide(seed, *shape):
    each = 1 + torch.arange(math.prod(shape)).reshape(shape)
    return (torch.sin(seed.reshape(-1, *[1] * len(shape)) * each) * 3).to(
        torch.bfloat16
    )


class Mixes:
    def __init__(self, s):
        make = lambda k, n: torch.sin(s[:, None] * k * (1 + torch.arange(n))).float()
        self.pre, self.post, self.comb = (
            make(2, 4),
            make(3, 4),
            make(5, 16).reshape(-1, 4, 4),
        )

    def tensors(self):
        return self.pre, self.post, self.comb


def boundary(layer, x, residual, post, comb, pre, *weights):
    given = [t for t in (x, residual, post, comb, pre) if t is not None]
    s = mix(*given) + sum(weights)
    return (residual if x is None else wide(s + 0.1, 4, H)), wide(s, H), Mixes(s)


def mega_input(layer, *boundary_args):
    residual, x, c = boundary(layer, *boundary_args)
    return residual, (wide(mix(x) + 0.7, H), wide(mix(x) + 0.5, H)), c


def mega_ffn(layer, *boundary_args):
    residual, x, c = boundary(layer, *boundary_args)
    return residual, wide(mix(x) + 0.9, H), c


class Attention:
    def __init__(self, k):
        self.k = k

    def maybe_use_decode_attn_tp(self, batch):
        return contextlib.nullcontext()

    def __call__(self, x, positions, forward_batch, x_quant, defer_all_reduce):
        assert defer_all_reduce is False
        return wide(mix(x, positions[:, None], x_quant) + self.k, H)


class Layer:
    def __init__(self, i):
        self.layer_id, self.self_attn = i, Attention(i)
        for k, half in enumerate(("attn", "ffn")):
            for j, n in enumerate(("fn", "scale", "base")):
                setattr(self, f"hc_{half}_{n}", i + (3 * k + j) * 0.1)

    def _input_norm(self, x, allow_aiter_quant, coefficients):
        return wide(mix(x, coefficients.post), H), wide(mix(x) + 0.5, H)

    def _run_moe_ffn_dp_sync(
        self, x, batch, *, input_ids, input_ids_global, return_moe_output=False
    ):
        assert return_moe_output is False
        assert input_ids.shape[0] == x.shape[0] == input_ids_global.shape[0]
        return wide(
            mix(x, input_ids[:, None], input_ids_global[:, None]) - self.layer_id, H
        )

    def hc_post(self, x, residual, post, comb):
        return wide(mix(x, residual, post, comb), 4, H)


def runner_of(part, rows, ran):
    """SGLang's own RowBucketGraphRunner; only what it records is the body itself, run again on the
    same static inputs. ``ran``: (bucket, layer, live rows, elements behind them that are not
    zero)"""
    module = importlib.import_module(pm.RUNNER)

    class Recorded(module.RowBucketGraphRunner):
        fail = False

        def run(self, *, key, live, **kw):
            self.now = key[0], live[0].shape[0]
            return super().run(key=key, live=live, **kw)

        def _capture(
            self,
            r,
            num_rows,
            static,
            batch,
            body,
            scope,
            *,
            global_num_rows,
            output_key,
        ):
            if self.fail:
                raise RuntimeError("out of memory")
            inputs = [buf[:r] for buf in static]
            shared = self._outputs.get(output_key)
            if shared is None:
                shared = [torch.empty_like(t) for t in body(inputs, batch)]
                self._outputs[output_key] = shared

            def replay():
                layer, n = self.now
                ran.append(
                    (r, layer, n, max(int(t[n:].count_nonzero()) for t in inputs))
                )
                module._write_shared(body(inputs, batch), shared)

            return module._Graph(NS(replay=replay), None, list(shared), None)

    r = Recorded(row_step=rows, max_rows=rows, label="test")
    r._outputs = part._Shared()
    return r


def batch_of(rows, extend=True, images=False):
    mode = NS(
        is_extend_without_speculative=lambda: extend,
        is_context_parallel_extend=lambda: False,
    )
    ids = torch.randint(0, 1000, (rows,), generator=torch.Generator().manual_seed(rows))
    return NS(
        forward_mode=mode,
        contains_image_inputs=lambda: images,
        ids=ids,
        num_token_non_padded=None,
        attn_tp_sequence_sharded=False,
    )


@pytest.fixture(params=["boundary", "mega"])
def kernels(request, monkeypatch):
    """SGLang's own function over the made-up kernels, both ways it can go."""
    stage = importlib.import_module(pm.STAGE)
    mega = request.param == "mega"
    for name, fn in dict(
        can_use_mega_mhc=lambda *a: mega,
        make_amd_hc_boundary=boundary,
        mega_hc_boundary_input_norm=mega_input,
        mega_hc_boundary_post_attention_norm=mega_ffn,
        attention_mhc_fusion=lambda *a: None,
        moe_mhc_fusion=lambda *a: None,
        _gfx95_dense_post_attention_norm=lambda layer, x, c: wide(
            mix(x, c.pre) + layer.layer_id, H
        ),
    ).items():
        monkeypatch.setattr(stage, name, fn)
    return stage


@pytest.fixture
def server(monkeypatch, kernels):
    return serve(monkeypatch, kernels)


def forget(monkeypatch):
    for name, empty in dict(
        _ps=None,
        _model=None,
        _step=None,
        _runners={},
        _have=set(),
        _filled={},
        _used=set(),
    ).items():
        monkeypatch.setattr(pm, name, empty)
    monkeypatch.setattr(glue, "_AGREED", {})


def target():
    tail = NS(runner=NS(warm=True), _can_capture_moe_bound=lambda batch: True)
    return NS(
        layers=[Layer(i) for i in range(LAYERS)],
        start_layer=0,
        late_layer_start=LATE,
        decoder_replay_tail=tail,
    )


def fitting(monkeypatch, every_rank=lambda ok: ok):
    """A server the part was written for, on one rank."""
    context = importlib.import_module("sglang.srt.runtime_context")
    moe = importlib.import_module("sglang.srt.layers.moe")
    parallel = NS(tp_size=4, attn_tp_size=4, attn_dp_size=1, tp_rank=0)
    exec_ = NS(deterministic=NS(enable_deterministic_inference=False))
    monkeypatch.setattr(context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(context, "get_exec", lambda: exec_)
    monkeypatch.setattr(moe, "get_moe_a2a_backend", lambda: NS(is_none=lambda: True))
    monkeypatch.setattr(glue, "_on_every_rank", every_rank)
    for name, value in dict(
        is_current_stream_capturing=lambda: False,
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        mem_get_info=lambda: (20 << 30, 200 << 30),
    ).items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.delenv(glue.ENV, raising=False)
    return NS(parallel=parallel, exec=exec_)


def serve(monkeypatch, stage, **kw):
    """The part installed as ``spec._build`` does it. -> its model, SGLang's own function, what
    the runners ran"""
    forget(monkeypatch)
    orig = getattr(stage, WRAPPED)
    monkeypatch.setattr(stage, WRAPPED, orig)  # taken back behind the test
    around = fitting(monkeypatch, **kw)
    model, ran = target(), []
    pm.install(NS(model=model))
    pm._runners.update({r: runner_of(pm, r, ran) for r in pm.ROWS})
    return NS(model=model, stage=stage, orig=orig, ran=ran, around=around)


def walk(fn, layers, rows, batch=None, open_after=(1, 13), pre=None):
    """All layers in a row, as the model's loop does it: the streams are open behind the layers
    whose follower reads them (Engram, a DSpark capture)."""
    batch = batch or batch_of(rows)
    g = torch.Generator().manual_seed(rows)
    streams, pending, seen = (
        torch.randn((rows, 4, H), generator=g).to(torch.bfloat16),
        None,
        [],
    )
    for layer in layers:
        defer = layer.layer_id not in open_after
        streams, pre, pending = fn(
            layer,
            positions=torch.arange(rows),
            hidden_states=streams,
            input_ids=batch.ids,
            forward_batch=batch,
            input_ids_global=batch.ids.clone(),
            prev_pre=pre,
            pending_post=pending,
            defer_post=defer,
        )
        assert (streams is None) == defer == (pending is not None)
        seen.append([t.clone() for t in ((pre, *pending) if defer else (pre, streams))])
    return seen


def same(a, b):
    return a.dtype == b.dtype and torch.equal(a, b) and not a.isnan().any()


def equal(ours, theirs):
    layers = zip(ours, theirs, strict=True)
    return all(same(s, t) for a, b in layers for s, t in zip(a, b, strict=True))


# ---- the halves ----


def test_both_halves_are_sglangs_function(server):
    layers = server.model.layers[:LATE]
    for rows in SIZES:
        server.ran.clear()
        ours = walk(getattr(server.stage, WRAPPED), layers, rows)
        assert equal(ours, walk(server.orig, layers, rows)), rows
        assert {i for _, i, _, _ in server.ran} == set(range(LATE)), rows
        assert pm._step is None


def test_a_wrong_half_is_seen(server, monkeypatch):
    """The made-up kernels show each of the five outputs, or the test above proves nothing."""
    layers, run = server.model.layers[:LATE], pm._moe
    for k in range(len(NAMES)):

        def spoiled(*args, k=k):
            out = run(*args)
            out[k] = out[k].clone()
            out[k][7].view(-1)[3] += 1
            return out

        monkeypatch.setattr(pm, "_moe", spoiled)
        ours = walk(getattr(server.stage, WRAPPED), layers, 500)
        assert not equal(ours, walk(server.orig, layers, 500)), NAMES[k]


# ---- which steps ----


def test_buckets():
    want = {
        65: 128,
        128: 128,
        129: 256,
        500: 512,
        1024: 1024,
        1025: 2048,
        1472: 2048,
        1537: 2048,
    }
    want |= {2048: 2048} | dict.fromkeys((0, 1, 64, 1473, 1536, 2049, 16384))
    assert {n: pm.bucket(n) for n in want} == want


def test_the_larger_buckets_are_recorded_once_largest_first(server):
    fn, layers = getattr(server.stage, WRAPPED), server.model.layers[:LATE]
    walk(fn, layers, 500)
    assert [r for r, i, _, _ in server.ran if i == 3] == [2048, 1024, 512]
    server.ran.clear()
    walk(fn, layers, 500)
    walk(fn, layers, 900)
    assert [r for r, i, _, _ in server.ran if i == 3] == [512, 1024]
    server.ran.clear()
    walk(fn, layers, 100)
    assert [r for r, i, _, _ in server.ran if i == 3] == [256, 128]


@pytest.mark.parametrize(
    "why",
    ["rows", "decode", "images", "cold", "bound", "capture", "recorder", "graph", "cp"],
)
def test_other_steps_are_sglangs(server, monkeypatch, why):
    rows, batch = 500, batch_of(500, extend=why != "decode", images=why == "images")
    tail = server.model.decoder_replay_tail
    at = lambda name: importlib.import_module("sglang.srt." + name)
    if why == "rows":
        rows, batch = 1500, batch_of(1500)
    elif why == "cold":
        tail.runner.warm = False
    elif why == "bound":
        tail._can_capture_moe_bound = lambda batch: False
    elif why == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif why == "recorder":
        recorder = lambda: NS(recording=True)
        module = at("eplb.expert_distribution")
        monkeypatch.setattr(module, "get_global_expert_distribution_recorder", recorder)
    elif why == "graph":
        context = at("model_executor.runner_backend_utils.breakable_cuda_graph.context")
        monkeypatch.setattr(context, "is_in_breakable_cuda_graph", lambda: True)
    elif why == "cp":
        monkeypatch.setattr(at("layers.cp.utils"), "is_cp_active", lambda batch: True)
    fn, layers = getattr(server.stage, WRAPPED), server.model.layers[:LATE]
    assert equal(walk(fn, layers, rows, batch), walk(server.orig, layers, rows, batch))
    assert not server.ran and pm._step is None


def test_one_step_is_not_mixed(server):
    """What is not the step chosen at layer 0 goes to SGLang: a late layer, another model's layer,
    another batch, another number of rows."""
    calls, model = [], server.model
    stand = lambda layer, **k: calls.append(layer.layer_id) or (None, None, None)

    def ask(layer, rows, batch):
        x = torch.ones(rows, 4, H).to(torch.bfloat16)
        return pm._layer(
            stand,
            layer,
            positions=torch.arange(rows),
            hidden_states=x,
            input_ids=batch.ids[:rows],
            forward_batch=batch,
            input_ids_global=batch.ids[:rows],
            prev_pre=None,
            pending_post=None,
            defer_post=True,
        )

    batch = batch_of(500)
    ask(model.layers[3], 500, batch)
    assert calls == [3]  # no step was chosen
    ask(model.layers[0], 500, batch)
    ask(model.layers[1], 500, batch)
    assert calls == [3] and [i for _, i, _, _ in server.ran] == [0] * 3 + [1] * 3
    ask(model.layers[LATE], 500, batch)
    ask(Layer(4), 500, batch)
    ask(model.layers[5], 499, batch)
    ask(model.layers[6], 500, batch_of(500))
    assert calls == [3, LATE, 4, 5, 6]


def test_an_exception_leaves_no_step_behind(server):
    fn, layers = getattr(server.stage, WRAPPED), server.model.layers[:LATE]
    pm._runners[512].fail = True
    with pytest.raises(RuntimeError, match="out of memory"):
        walk(fn, layers, 500)
    assert pm._step is None
    pm._runners[512].fail = False
    # a step that ended early, at layer 7: the next layer 0 decides anew
    walk(fn, layers[:7], 500)
    assert pm._step is not None
    batch = batch_of(500, extend=False)
    server.ran.clear()
    walk(fn, layers, 500, batch)
    assert not server.ran and pm._step is None


# ---- the padding ----


def test_nothing_of_a_longer_step_is_behind_the_live_rows(server):
    """Also not a row of NaN, which a request with a bad record may have left."""
    fn, layers = getattr(server.stage, WRAPPED), server.model.layers[:LATE]
    for rows in (511, 300, 400, 257, 510, 65, 128, 90):
        server.ran.clear()
        ours = walk(fn, layers, rows)
        assert {left for _, _, _, left in server.ran} == {0}, rows
        assert equal(ours, walk(server.orig, layers, rows))
        # as a longer step with a damaged row would leave the bucket's inputs
        (static,) = pm._runners[pm.bucket(rows)]._static.values()
        for t in static:
            if t.is_floating_point():
                t[rows - 1].fill_(float("nan"))


def test_the_test_sees_what_is_left(server, monkeypatch):
    monkeypatch.setattr(pm, "_clear_behind", lambda rows, live: None)
    fn, layers = getattr(server.stage, WRAPPED), server.model.layers[:LATE]
    walk(fn, layers, 511)
    server.ran.clear()
    walk(fn, layers, 300)
    assert max(left for _, _, _, left in server.ran) > 0


def test_rows_are_cleared_once_a_step(server, monkeypatch):
    fn, layers, cleared = getattr(server.stage, WRAPPED), server.model.layers[:LATE], []
    walk(fn, layers, 511)
    zero = torch.Tensor.zero_
    monkeypatch.setattr(
        torch.Tensor, "zero_", lambda t: cleared.append(t.shape[0]) or zero(t)
    )
    walk(fn, layers, 300)
    assert (
        cleared == [211] * 7
    )  # five tensors and the two of token ids, at layer 0 alone
    walk(fn, layers, 300)
    walk(fn, layers, 400)
    assert len(cleared) == 7


# ---- on or off, and every rank alike ----


def test_active_is_said_and_bound_once(monkeypatch, kernels, caplog):
    caplog.set_level(logging.INFO)
    s = serve(monkeypatch, kernels)
    assert getattr(kernels, WRAPPED).__wrapped__ is s.orig
    assert "prefill MoE half: active for layers 0-19" in caplog.text
    walk(getattr(kernels, WRAPPED), s.model.layers[:LATE], 500)
    assert caplog.text.count("bucket 512 in use, first at 500 rows") == 1
    assert "DSV4.1 glue prefill_moe_half: one launch" in caplog.text
    with pytest.raises(RuntimeError, match="already"):
        pm.install(NS(model=target()))


def test_the_pins_are_the_installed_sglangs():
    """On a change: read SGLang's function beside ``_attention`` and ``_moe``, its runner beside
    ``_Shared`` and ``_clear_behind``, then put the new digest into ``PINS``."""
    import hashlib
    import inspect

    for (module, name), want in pm.PINS.items():
        source = inspect.getsource(getattr(importlib.import_module(module), name))
        got = hashlib.sha256(source.encode()).hexdigest()
        assert got in want.split("|"), name


@pytest.mark.parametrize(
    "why",
    [
        "function",
        "runner",
        "layout",
        "all-to-all",
        "deterministic",
        "mega",
        "sort",
        "tail",
        "gone",
    ],
)
def test_another_server_is_refused(monkeypatch, kernels, caplog, why):
    forget(monkeypatch)
    orig, around, model = getattr(kernels, WRAPPED), fitting(monkeypatch), target()
    envs = importlib.import_module("sglang.srt.environ").envs
    flag = NS(get=lambda: True)
    if why in ("function", "runner"):
        at = (
            (pm.STAGE, WRAPPED)
            if why == "function"
            else (pm.RUNNER, "RowBucketGraphRunner")
        )
        monkeypatch.setitem(pm.PINS, at, "0" * 64)
    elif why == "layout":
        around.parallel.attn_dp_size = 2
    elif why == "all-to-all":
        moe = importlib.import_module("sglang.srt.layers.moe")
        monkeypatch.setattr(
            moe, "get_moe_a2a_backend", lambda: NS(is_none=lambda: False)
        )
    elif why == "deterministic":
        around.exec.deterministic.enable_deterministic_inference = True
    elif why == "mega":
        monkeypatch.setattr(type(envs), "SGLANG_OPT_DSV41_MEGA_MHC_PREFILL", flag)
    elif why == "sort":
        monkeypatch.setattr(type(envs), "SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT", flag)
    elif why == "tail":
        model.decoder_replay_tail = None
    elif why == "gone":
        del model.late_layer_start  # an attribute SGLang has renamed
    pm.install(NS(model=model))
    assert getattr(kernels, WRAPPED) is orig and pm._model is None
    assert "prefill MoE half: REFUSED, SGLang's path stays" in caplog.text


def test_too_little_memory_is_sglangs_path_for_good(server, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    fn, layers, asked = getattr(server.stage, WRAPPED), server.model.layers[:LATE], []
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: asked.append(1) or (7 << 30, 200 << 30)
    )
    for _ in range(3):
        assert equal(walk(fn, layers, 500), walk(server.orig, layers, 500))
    assert not server.ran and len(asked) == 1
    assert "DSV4.1 glue prefill_moe_half: 7.0 GiB free" in caplog.text


class PerRank(dict):
    """``glue``'s verdicts of a process, for ranks that are threads here."""

    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def __contains__(self, piece):
        return super().__contains__((self.rank(), piece))

    def __getitem__(self, piece):
        return super().__getitem__((self.rank(), piece))

    def __setitem__(self, piece, verdict):
        super().__setitem__((self.rank(), piece), verdict)


@pytest.mark.parametrize("odd", [None, 0, 3])
@pytest.mark.parametrize("piece", ["_unfit", "_short"])
@pytest.mark.parametrize("raises", [False, True])
def test_four_ranks_decide_alike(monkeypatch, kernels, piece, odd, raises):
    """The installed ``_on_every_rank`` and ``agreed``, four ranks in lock step, a copy of the part
    each. Where one rank refuses, or its question raises, all keep SGLang's path in every step; and
    each makes the same exchanges, or a real group would hang (``TwoRanks`` fails then)."""
    from sglang.srt.layers import dp_attention

    group, orig, model = TwoRanks(ranks=4), getattr(kernels, WRAPPED), target()
    fitting(monkeypatch, every_rank=ON_EVERY_RANK)
    monkeypatch.setattr(torch.distributed, "all_reduce", group.all_reduce)
    monkeypatch.setattr(
        dp_attention, "get_dp_tp_group", lambda: NS(world_size=4, cpu_group=GROUP)
    )
    monkeypatch.setattr(glue, "_AGREED", PerRank(group.rank))
    monkeypatch.setattr(
        glue, "route", lambda *a: None
    )  # one module of SGLang for four ranks

    def no(*args):
        if raises:
            raise OSError("no such text")
        return "not here"

    def rank(r):
        spec = spec_from_file_location(f"prefill_moe_of_rank_{r}", pm.__file__)
        part, ran = module_from_spec(spec), []
        spec.loader.exec_module(part)
        if r == odd:
            setattr(part, piece, no)
        part.install(NS(model=model))
        part._runners.update({n: runner_of(part, n, ran) for n in part.ROWS})
        active = part._model is not None

        def fn(layer, **k):
            return part._layer(orig, layer, **k) if active else orig(layer, **k)

        for rows in (500, 1500, 100, 500):
            assert equal(
                walk(fn, model.layers[:LATE], rows),
                walk(orig, model.layers[:LATE], rows),
            )
        return active, ran

    out, failed = group.run([lambda r=r: rank(r) for r in range(4)])
    assert not failed, failed
    assert all(x == out[0] for x in out.values())
    active, ran = out[0]
    assert active == (odd is None or piece == "_short") and bool(ran) == (odd is None)
    assert all(made == group.made[0] for made in group.made.values())
    assert len(group.made[0]) == (2 if active else 1)


@pytest.mark.parametrize("piece", ["start", "memory"])
def test_another_ranks_refusal_is_this_ranks(monkeypatch, kernels, caplog, piece):
    """This rank fits; the group's answer is no."""
    caplog.set_level(logging.INFO)
    asked = []

    def group(ok):
        asked.append(ok)
        return ok and not (piece == "start" or len(asked) > 1)

    s = serve(monkeypatch, kernels, every_rank=group)
    fn, layers = getattr(kernels, WRAPPED), s.model.layers[:LATE]
    for _ in range(2):
        assert equal(walk(fn, layers, 500), walk(s.orig, layers, 500))
    assert not s.ran and asked == [True] * (1 if piece == "start" else 2)
    assert "another rank" in caplog.text


# ---- texts of others ----


def test_live_rows_and_bucket_get_the_same_kernels():
    """AITER's tables: the router goes to F.linear at each bucket and between them but for OWN
    (``ordered_prefill._atomic_bf16_router``), the MoE table is asked for the next power of two."""
    aiter = find_spec("aiter")
    if aiter is None:
        pytest.skip("AITER is not installed: it brings the tables")
    home = Path(aiter.origin).parent
    table = home / "configs/model_configs/dsv41_bf16_tuned_gemm.csv"
    ours = ("gfx950", "256", "384", "5120", "False")
    with table.open() as f:
        rows = {
            int(r["M"]): r
            for r in csv.DictReader(f)
            if (r["gfx"], r["cu_num"], r["N"], r["K"], r["bias"]) == ours
        }
    assert rows
    up = lambda n: 1 << (n - 1).bit_length()  # aiter's get_padded_M below 32,768

    def found(n):
        """The size itself, then the two roundings of getPaddedM (gemm_common.cu)."""
        step = 16 if n <= 256 else 32 if n <= 1024 else 64
        return next(
            (rows[k] for k in (n, -(-n // step) * step, up(n)) if k in rows), None
        )

    def linear(n):
        r = found(n)
        return r is None or r["libtype"] != "flydsl" or int(r["splitK"]) > 1

    every = range(pm.LEAST, pm.ROWS[-1] + 1)
    assert {n for n in every if not linear(n)} == set(pm.OWN)
    assert all(linear(r) for r in pm.ROWS)
    assert all(up(n) == pm.bucket(n) for n in every if pm.bucket(n))


def test_outputs_are_one_set_for_all_layers():
    a = pm._Shared()
    a[("layer 1", "in", "n")] = 1
    assert a.get(("layer 2", "in", "n")) == 1 == a[("layer 3", "in", "n")]
    assert a.get(("layer 1", "other", "n")) is None and len(a) == 1


def test_a_runner_is_one_bucket(monkeypatch):
    forget(monkeypatch)
    r = pm._runner(512)
    assert pm._runner(512) is r and (r.row_step, r.max_rows) == (512, 512)
    assert (
        r.bucket_rows(65) == r.bucket_rows(512) == 512
        and type(r._outputs) is pm._Shared
    )
