"""The checks of the AMD CI and the models it runs, one entry a served model.

A job is one model and runs a list of checks (``CHECKS``; ``checks_for`` gives
the list, scripts/ci/README.md the table). A PR runs the entries whose
``packages`` it touches; a change to ``common/``, ``sgl_amd_mono/__init__.py`` or
``pyproject.toml`` runs all of them. The nightly runs the entries marked
``nightly`` on main, and the weekly run (Saturdays) those and the ones marked
``weekly``.

An entry's fields, and the check each feeds:

* ``kernel_tests``: kernel-tests;
* ``microbench`` (kernel timing scripts): kernel-speed;
* ``recipe`` (a module under ``test/e2e`` and its argument list; or ``env`` /
  ``args`` given here) and ``paths`` (env var -> Hugging Face repo ID): the server
  of server-startup, server-speed and server-accuracy;
* ``e2e_tests`` and ``server_tests_timeout`` (seconds, 6 h if unset): server-tests;
* ``concurrency``, ``gate_concurrency`` and ``tpot_loss`` ({concurrency: the TPOT
  loss that fails there, where the noise is above PERF_LOSS}): server-speed;
* ``evals`` and ``eval_args`` ({benchmark: extra sgl-eval arguments}):
  server-accuracy.

``archs`` names the architectures its server looks a spec up for, the target's and the
draft's (a draft can be another model's), as SGLang names them: a PR that only changes
registered specs runs the models that use them.

An entry the nodes cannot serve (``blocked``: why; or a GPU they do not have) still
runs its kernel tests; the report names what it could not run.
"""

# The CI nodes' GPU.
GPU = "mi355x"

# Tests every PR runs, on any change.
COMMON_KERNEL_TESTS = [
    "test/kernels/test_guard_hip.py",
    "test/kernels/test_guard_multi_rank.py",
    "test/kernels/test_compiled_dispatch.py",
    "test/kernels/test_stamps_sqtt.py",
]
# What `common` leaves out of a PR (pytest -k) and runs in the nightly and weekly: the
# TP4 fault sweep, 8 fault runs in about 9 minutes. The TP2 fault test and the clean
# TP4 run stay in every PR.
PR_COMMON_KERNEL_SELECT = "not test_fault_stops_every_rank_tp4"

# The checks, in the order a job runs them: {name: what it runs}. The one place
# that names them: run_model.py runs the method of the same name (- as _), and the
# report's rows, ``result.json["checks"]`` and the log files carry these names.
CHECKS = {
    "image-baked-mono-unit-tests": "pytest test/unit of the sgl-amd-mono baked into the SGLang image",
    "image-baked-mono-server-startup": "the model's server on the sgl-amd-mono baked into the SGLang image",
    "unit-tests": "pytest test/unit in the SGLang image: the Python logic (contract, specs, forward drift, digests); a PR fails on the failures it adds to its base branch's",
    "server-startup": "the server with the monokernels on: it starts, logs its routing lines, answers 8 requests",
    "server-tests": "the model's test/e2e/test_*_server.py",
    "kernel-tests": "the job's kernel test files (`kernel_tests`; `COMMON_KERNEL_TESTS` in `common`)",
    "kernel-speed": "the kernel timing scripts (`microbench`); the timings are shown, not judged",
    "server-accuracy": "sgl-eval benchmarks, monokernels on against off",
    "server-speed": "median ITL and TPOT of the fixed-length load (InferenceX 8k/1k) at every `concurrency` of the model; a loss gates at its `gate_concurrency`: the PR against its base, main against the monokernel-off reference",
}


def checks_for(
    model: str, run: str = "pr", speed: bool = False, accuracy: bool = False
):
    """The checks a job runs, in order. ``run``: pr, nightly or weekly. ``speed``
    and ``accuracy`` add server-speed and server-accuracy in a PR; the nightly has
    server-accuracy (GSM8K) and one-sided server-speed (main against the cached
    monokernel-off reference), and the weekly run runs every benchmark on and off.
    The nightly and weekly start with the sgl-amd-mono baked into the SGLang image."""
    main = run != "pr"
    if model == "common":
        # the same in every run; the CPU job (cpu-tests.yml) is a PR's first look
        baked = ["image-baked-mono-unit-tests"] if main else []
        return [*baked, "unit-tests", "kernel-tests"]
    checks = [
        *(["image-baked-mono-server-startup"] if main else []),
        "server-startup",
        "server-tests",
        "kernel-tests",
        "kernel-speed",
    ]
    if accuracy or main:
        checks.append("server-accuracy")
    if speed or main:
        checks.append("server-speed")
    return checks


# Paths whose change triggers the canary gate (or every model with `run-ci-all`).
SHARED_PATHS = ("sgl_amd_mono/common/", "sgl_amd_mono/__init__.py", "pyproject.toml")

# Representative models gated on SHARED_PATHS or >MAX_PACKAGES_MEASURED refactors
# (instead of fanning out to all PR models on four MI355X nodes): both checkpoints
# are cached on every CI node, together covering TP4 + TP8, MLA + SWA/global GQA
# + DSpark verify, and 14/15 modules under common/ (including common/sglang_types.py;
# common/code_addr.py is muse_spark-only).
CANARY_MODELS = ("deepseek_v41", "ergo")

# A PR whose code changes in more model packages (sgl_amd_mono/<pkg>/) than this (a refactor or an
# API move across packages) runs them as a shared-code change does: server-speed,
# no server-accuracy, whose benchmarks on every model would hold the two GPU
# runners for most of a day. A maintainer can dispatch the PR test with `models`
# to run server-accuracy on a PR.
MAX_PACKAGES_MEASURED = 3

# The fixed-length speed test (InferenceX's): random prompts of 8k +/- 20% tokens
# in, 1k +/- 20% out, 10 prompts a concurrency slot.
ISL, OSL, RANGE_RATIO, PROMPTS_PER_SLOT = 8192, 1024, 0.8, 10

# Accuracy, sgl-eval benchmarks, each scored with the monokernels on and off on
# the same build and server recipe. GSM8K (all 1319 questions) gates: the two runs
# are compared question by question (exact McNemar test), and a significant loss
# with the monokernels on fails. The others have too few questions to gate on;
# a score more than ``warn`` below the off run's is a warning. A PR and the nightly
# run GSM8K (a PR GPQA too with the `run-ci-extra` label), and the weekly run
# (Saturdays) runs all of them. AIME26 x4 is the costliest (~23K tokens an answer).
EVALS = {
    # max tokens: room for a thinking model's whole answer. Repeats are explicit:
    # sgl-eval's own defaults are 8 for GPQA and 16 for AIME.
    "gsm8k": {"args": ["--max-tokens", "16384", "--n-repeats", "1"], "gate": True},
    "gpqa": {"args": ["--max-tokens", "65536", "--n-repeats", "1"], "warn": 0.05},
    "aime26": {
        "args": ["--max-tokens", "65536", "--n-repeats", "4"],
        "warn": 0.03,
    },
    # vision models only
    "mmmu_pro": {"args": ["--max-tokens", "8192", "--n-repeats", "1"], "warn": 0.03},
}
PR_EVALS = ["gsm8k"]
# Added to a PR run by the `run-ci-extra` label: GSM8K's short answers cannot show
# a loss at long context, GPQA's long ones can. It gates like GSM8K (paired against
# the monokernel-off reference) in a PR run; the nightly does not run it.
EXTRA_EVALS = ["gpqa"]
# The nightly holds each on score to the model's fixed ``baseline`` ({benchmark:
# minimum score}): below it fails for GSM8K and warns for the rest. A benchmark
# without one is compared with the monokernel-off reference (the latest weekly
# run's off result), or, when the reference lacks it, with an off side the
# nightly runs itself. Each weekly report
# suggests baselines (the off score less the benchmark's margin,
# ``BASELINE_MARGIN``) to copy into the model's entry.
BASELINE_MARGIN = {"gsm8k": 0.015, "gpqa": 0.05, "aime26": 0.03, "mmmu_pro": 0.03}
TEXT_EVALS = ["gsm8k", "gpqa", "aime26"]


def evals_for(model: dict, run: str, extra: bool = False):
    """The benchmarks server-accuracy runs for ``model``: GSM8K in a PR (GPQA too
    with ``extra``, the run-ci-extra label) and in the nightly, all of them in the
    weekly run."""
    names = model.get("evals", [])
    if run == "weekly":
        return names
    extra = extra and run == "pr"
    return [e for e in PR_EVALS + (EXTRA_EVALS if extra else []) if e in names]


def eval_args(model: dict, name: str):
    """The sgl-eval arguments of benchmark ``name`` for ``model``: the
    benchmark's own, then the model's ``eval_args`` for it."""
    return EVALS[name]["args"] + model.get("eval_args", {}).get(name, [])


# One-sided significance level of the GSM8K test.
ALPHA = 0.05

# The speed gate, base side (the PR's merge-base) to PR. Every PR fails on a loss of
# more than ITL_LOSS in median ITL (if TPOT shares it) or PERF_LOSS in median TPOT at a
# gate (covered) concurrency; at the other measured concurrencies such a loss warns. A
# [Perf] or [Feat] PR's gain is shown, not judged: its author gives the speedup, measured
# where it applies. Median ITL (a token's share of the step that brought it) is the
# steadier: on PRs that did not touch the model it moved by 1.9% at most (222
# comparisons, 2026-11-24 to 12-24). TPOT also shows the acceptance length and the
# other requests' prefills, and varies with them by up to ~3.5%, and by 13% for
# Qwen3.8-Flash-Next at one request (`tpot_loss`).
ITL_LOSS = 0.03
PERF_LOSS = 0.05
GAIN_TYPES = ("Perf", "Feat")
# PR title types that run 2-sided server-speed by default (others opt in with
# the `run-ci-perf` label or workflow_dispatch `speed=true`).
SPEED_TYPES = ("Perf",)

MODELS = {
    "ergo": {
        "name": "Amazon Ergo",
        "packages": ["ergo"],
        "archs": ["ErgoForCausalLM", "DSparkDraftModel"],
        "tp": 8,
        "paths": {
            "ERGO_MODEL_PATH": "Amazon-FMR/Ergo",
            "ERGO_DRAFT_MODEL_PATH": "Amazon-FMR/Ergo-dspark",
        },
        "recipe": ("ergo_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_ergo_kernels.py",
            "test/kernels/test_ergo_swa_draft_kernels.py",
            "test/kernels/test_ergo_global_attn_kernels.py",
        ],
        "e2e_tests": ["test/e2e/test_ergo_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/ergo/check_layer.py --widths 7 14 --bench 32 --front --rope --kv 1"
        ],
        "evals": TEXT_EVALS,
        "concurrency": [1, 2, 3],
        "gate_concurrency": [1, 2],
    },
    "deepseek_v41": {
        "name": "DeepSeek-V4.1-Flash",
        # Phase 1 of the nightly
        "nightly": True,
        # set from the first weekly report
        "baseline": {},
        "packages": ["deepseek_v41"],
        "archs": ["DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"],
        "tp": 4,
        "paths": {"DEEPSEEK_V41_FLASH_MODEL_PATH": "deepseek-ai/DeepSeek-V4.1-Flash"},
        "recipe": ("deepseek_v41_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_deepseek_v41_kernels.py",
            "test/kernels/test_deepseek_v41_k2i.py",
            "test/kernels/test_deepseek_v41_persistent_kernels.py",
        ],
        "e2e_tests": ["test/e2e/test_deepseek_v41_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 4 test/kernels/deepseek_v41/time_layer.py --widths 6,12"
        ],
        "evals": TEXT_EVALS,
        # DSpark verify steps of 6 rows a request: 8 requests fill the 48-row width
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8],
    },
    "deepseek_v4": {
        "name": "DeepSeek-V4-Pro",
        # Deprecated on InferenceX (DeepSeek-V4.1-Flash replaced it): not in the PR
        # test, nor in the nightly. A dispatch with models=deepseek_v4 still runs it.
        "pr": False,
        "packages": ["deepseek_v4"],
        "archs": ["DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"],
        "tp": 8,
        "paths": {
            "DEEPSEEK_V4_PRO_MODEL_PATH": "deepseek-ai/DeepSeek-V4-Pro",
            # the checkpoint the serving tests' servers take the DSpark draft from:
            # the target's has none (the `args` below serve no draft)
            "DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH": "deepseek-ai/DeepSeek-V4-Pro-DSpark",
        },
        # SGLang's two-pool fp8 unified KV
        "model_env": "DEEPSEEK_V4_PRO_MODEL_PATH",
        "env": {
            "SGLANG_HACK_FLASHMLA_BACKEND": "unified_kv_triton",
            "SGLANG_DSV4_UNIFIED_KV_FP8": "1",
            "AITER_BF16_FP8_MOE_BOUND": "0",
        },
        "args": [
            "--tp",
            "8",
            "--attention-backend",
            "dsv4",
            "--enable-deepseek-v4-fp4-indexer",
            "--page-size",
            "256",
            "--kv-cache-dtype",
            "fp8_e4m3",
            "--disable-shared-experts-fusion",
            "--cuda-graph-max-bs-decode",
            "8",
            "--max-running-requests",
            "16",
        ],
        "kernel_tests": [
            "test/kernels/test_deepseek_v4_compile.py",
            "test/kernels/test_deepseek_v4_kernels.py",
            "test/kernels/test_deepseek_v4_draft_kernels.py",
            "test/kernels/test_deepseek_v4_attention_kernels.py",
            "test/kernels/test_deepseek_v4_span_kernels.py",
            "test/kernels/test_deepseek_v4_cross_layer_kernels.py",
            "test/kernels/test_deepseek_v4_span_guard.py",
        ],
        # The DSpark verify steps' serving tests. The file launches its own servers,
        # one after the other, on the recipe of test/e2e/deepseek_v4_server.py (DSpark,
        # the shared expert fused; not the `args` above, which the other server
        # checks serve): the span launches, the check hook, a stalled rank at a step
        # of one request and at a step of two. That recipe hands its servers the
        # draft of DEEPSEEK_V4_PRO_DSPARK_MODEL_PATH.
        # Without the variable it names no draft checkpoint: the target's has to
        # hold the draft, as deepseek-ai/DeepSeek-V4-Pro-0813 does; where it does
        # not, SGLang refuses the first server as it reads its arguments.
        "e2e_tests": ["test/e2e/test_deepseek_v4_server.py"],
        # Healthy runs of the whole file took 30 to 43 minutes (the four servers'
        # launches and their requests); four hours leave room for four launches that
        # load the checkpoint slowly
        "server_tests_timeout": 240 * 60,
        "microbench": [],
        "evals": TEXT_EVALS,
        # decode steps of up to 8 rows
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8],
    },
    "glm53": {
        "name": "GLM-5.3",
        # Phase 1 of the nightly
        "nightly": True,
        # set from the first weekly report
        "baseline": {},
        "packages": ["glm53"],
        "archs": ["GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"],
        "tp": 8,
        "paths": {"GLM_53_MODEL_PATH": "zai-org/GLM-5.3"},
        "recipe": ("glm53_server", "ARGS"),
        "kernel_tests": ["test/kernels/test_glm53_kernels.py"],
        "e2e_tests": ["test/e2e/test_glm53_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/glm53/time_layers.py --kind model --rows 2,4,8,12,16"
        ],
        "evals": TEXT_EVALS,
        # decode steps of up to 16 rows
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8, 16],
    },
    "glm52_mxfp4": {
        "name": "GLM-5.2 (MXFP4)",
        "packages": ["glm53"],
        "archs": ["GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"],
        "tp": 8,
        # GLM-5.3's recipe: the spec tells the checkpoints apart
        "paths": {"GLM_53_MODEL_PATH": "amd/GLM-5.2-MXFP4"},
        "recipe": ("glm53_server", "ARGS"),
        # test_glm53_kernels.py, its MXFP4 cases included, runs under glm53
        "kernel_tests": [],
        "e2e_tests": ["test/e2e/test_glm53_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/glm53/time_layers.py --kind model --rows 2,4,8,12 --mxfp4 --native-fp4"
        ],
        "evals": TEXT_EVALS,
        # decode steps of up to 8 rows
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8],
    },
    "glm53_mxfp4": {
        "name": "GLM-5.3 (MXFP4)",
        # Not in the PR test: its MXFP4 kernel cases run under glm53. A dispatch
        # with models=glm53_mxfp4 still runs it.
        "pr": False,
        "packages": ["glm53"],
        "archs": ["GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"],
        "tp": 8,
        "paths": {"GLM_53_MODEL_PATH": "amd/GLM-5.3-Quark-MXFP4-AttnFP8"},
        "recipe": ("glm53_server", "ARGS"),
        # test_glm53_kernels.py, its MXFP4 cases included, runs under glm53
        "kernel_tests": [],
        "e2e_tests": ["test/e2e/test_glm53_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/glm53/time_layers.py --kind model --rows 2,4,8,12,16 --mxfp4"
        ],
        "evals": TEXT_EVALS,
        # decode steps of up to 16 rows
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8, 16],
    },
    "glm53_mxfp4_tp2": {
        "name": "GLM-5.3 (MXFP4), TP2",
        "packages": ["glm53"],
        "archs": ["GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"],
        "tp": 2,
        "paths": {"GLM_53_MODEL_PATH": "amd/GLM-5.3-Quark-MXFP4-AttnFP8"},
        "recipe": ("glm53_server", "TP2_ARGS"),
        # test_glm53_kernels.py, its TP2 cases included, runs under glm53.
        "kernel_tests": [],
        # The recipe serves without MTP; the serving test launches its own MTP4 and
        # MTP6 servers (glm53_tp2_mtp_server.py) for the verify steps of up to 12 rows
        "e2e_tests": ["test/e2e/test_glm53_tp2_mtp_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 2 test/kernels/glm53/time_layers.py --kind model --rows 4 --mxfp4"
        ],
        "evals": TEXT_EVALS,
        # decode steps of up to 4 rows (width 4 only at TP2); 8 shows the fallback
        "concurrency": [1, 2, 4, 8],
        "gate_concurrency": [1, 4],
    },
    "glm53_flash": {
        "name": "GLM-5.3-Flash",
        # the weekly run (Saturdays) only: the PR test covers every change to it
        "weekly": True,
        # set from the first weekly report
        "baseline": {},
        "packages": ["glm53_flash"],
        "archs": [
            "Glm5NextForConditionalGeneration",
            "Glm5NextForConditionalGenerationNextN",
        ],
        "tp": 4,
        "paths": {"GLM_53_FLASH_MODEL_PATH": "amd/GLM-5.3-Flash-Quark-MXFP4"},
        "recipe": ("glm53_flash_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_glm53_flash_kernels.py",
            "test/kernels/test_glm53_flash_wide_kernels.py",
        ],
        "e2e_tests": ["test/e2e/test_glm53_flash_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 4 test/kernels/glm53_flash/time_layers.py --kind model --rows 2,4,8"
        ],
        "evals": TEXT_EVALS,
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8],
    },
    "kimi_k3": {
        "name": "Kimi-K3",
        # Deprecated on InferenceX (Kimi-K3.1-Pro replaced it): not in the PR test
        # (a kimi_k3 package change runs kimi_k31), the nightly or the weekly run.
        # A dispatch with models=kimi_k3 still runs it.
        "pr": False,
        "packages": ["kimi_k3", "kimi_k31"],
        "archs": ["KimiK3ForConditionalGeneration", "DSparkDraftModel"],
        "tp": 8,
        "paths": {
            "KIMI_K3_MODEL_PATH": "moonshotai/Kimi-K3",
            "KIMI_K3_DSPARK_MODEL_PATH": "RadixArk/Kimi-K3-DSpark",
        },
        "recipe": ("kimi_k3_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_kimi_k3_kernels.py",
            "test/kernels/test_kimi_k3_k1.py",
            "test/kernels/test_kimi_k3_k1_conv.py",
            "test/kernels/test_kimi_k3_mla_pre.py",
            "test/kernels/test_kimi_k3_wide_fp8.py",
        ],
        "e2e_tests": ["test/e2e/test_kimi_k3_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/kimi_k3/time_k2.py --rows 8 --flush 1024"
        ],
        "evals": TEXT_EVALS + ["mmmu_pro"],
        # the recipe runs one request a step (DSpark verify steps of 8 rows)
        "concurrency": [1],
        "gate_concurrency": [1],
    },
    # The Quark checkpoint: the launches' FP8 attention projections, with the bf16
    # KDA state and the ReplaySSM ring (the AgentX c1 recipe). kimi_k3's entry
    # runs the kernel tests.
    "kimi_k3_quark": {
        "name": "Kimi-K3 (Quark MXFP4, FP8 attention)",
        # K1 reads the FP8 in_proj only as SGLang's merged fused_qkvg_proj
        "blocked": "needs SGLang's merged Quark FP8 KDA in_proj (sgl-project/sglang#44362)",
        # Not in the PR test: blocked, and no kernel tests of its own (kimi_k3's run
        # them), so a PR job would only re-run the unit tests.
        "pr": False,
        "packages": ["kimi_k3", "kimi_k31"],
        "archs": ["KimiK3ForConditionalGeneration", "DSparkDraftModel"],
        "tp": 8,
        "paths": {
            "KIMI_K3_QUARK_MODEL_PATH": "amd/Kimi-K3-Quark-MXFP4-AttnFP8",
            "KIMI_K3_DSPARK_MODEL_PATH": "RadixArk/Kimi-K3-DSpark",
        },
        "recipe": ("kimi_k3_quark_server", "ARGS"),
        "kernel_tests": [],
        "e2e_tests": ["test/e2e/test_kimi_k3_quark_server.py"],
        "microbench": [],
        "evals": TEXT_EVALS,
        # the recipe runs one request a step (DSpark verify steps of 8 rows)
        "concurrency": [1],
        "gate_concurrency": [1],
    },
    "kimi_k31": {
        "name": "Kimi-K3.1",
        # the weekly run (Saturdays)
        "weekly": True,
        "packages": ["kimi_k31", "kimi_k3"],
        "archs": ["KimiK31ForConditionalGeneration", "DFlash2DraftModel"],
        "tp": 8,
        "paths": {
            "KIMI_K31_MODEL_PATH": "moonshotai/Kimi-K3.1-Pro",
            "KIMI_K31_DFLASH_MODEL_PATH": "RadixArk/Kimi-K3.1-Dflash2-Preview",
        },
        "recipe": ("kimi_k31_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_kimi_k31_k1_ring.py",
            "test/kernels/test_kimi_k3_k1.py",
            "test/kernels/test_kimi_k3_kernels.py",
            "test/kernels/test_kimi_k3_mla_pre.py",
            "test/kernels/test_kimi_k3_wide_fp8.py",
        ],
        "e2e_tests": ["test/e2e/test_kimi_k31_server.py"],
        "microbench": [
            "torchrun --nproc-per-node 8 test/kernels/kimi_k31/layer_bench.py --rows 16,128",
            # DSpark's raw-prefix capture: must equal the gathered prefix bit for bit
            (
                "torchrun --nproc-per-node 8 test/kernels/kimi_k31/layer_bench.py"
                " --rows 16,128 --nvb-a 7 --nvb-m 7 --capture prefix"
            ),
            # 6 draft tokens a request, on the launch variant and weight layouts serving uses
            (
                "torchrun --nproc-per-node 8 test/kernels/kimi_k31/layer_bench.py --L 6 --rows 96,288"
                " --nvb-a 2 --write-a --nvb-m 3 --restart --front-map --up-norm"
            ),
            "torchrun --nproc-per-node 8 test/kernels/kimi_k31/dsa_post_bench.py --rows 12,24,48 --L 6 --flush 256",
        ],
        "evals": TEXT_EVALS,
        # the recipe runs one request a step (DFLASH verify steps of one request)
        "concurrency": [1],
        "gate_concurrency": [1],
    },
    "minimax_m31": {
        "name": "MiniMax-M3.1-Flash",
        # the weekly run (Saturdays): its unit and kernel tests (no MI355X launches
        # to serve yet)
        "weekly": True,
        "packages": ["minimax_m31"],
        "archs": [
            "MiniMaxM3SparseForConditionalGeneration",
            "MiniMaxM3SparseForCausalLM",
            "DSparkMiniMaxDraftModel",
        ],
        "tp": 4,
        # the launches cover MI350X only; the CI nodes are MI355X
        "gpus": ["mi350x"],
        "paths": {},
        "kernel_tests": [
            "test/kernels/test_minimax_m31_concat_gather.py",
            "test/kernels/test_minimax_m31_concat_linear.py",
            "test/kernels/test_minimax_m31_draft_block.py",
            "test/kernels/test_minimax_m31_draft_commit.py",
            "test/kernels/test_minimax_m31_draft_verify.py",
            "test/kernels/test_minimax_m31_draft_walk.py",
            "test/kernels/test_minimax_m31_experts.py",
            "test/kernels/test_minimax_m31_ffn.py",
            "test/kernels/test_minimax_m31_lm_head.py",
            "test/kernels/test_minimax_m31_mxfp8_linear.py",
            "test/kernels/test_minimax_m31_prefill_exchange.py",
            "test/kernels/test_minimax_m31_qkv_insert.py",
            "test/kernels/test_minimax_m31_residual.py",
            "test/kernels/test_minimax_m31_sparse_attention.py",
            "test/kernels/test_minimax_m31_verify_index.py",
            "test/kernels/test_minimax_m31_vocab_gather.py",
        ],
        "e2e_tests": ["test/e2e/test_minimax_m31_server.py"],
        "microbench": [],
        "evals": [],
        "concurrency": [],
        "gate_concurrency": [],
    },
    "qwen35_a17b_fp8": {
        "name": "Qwen3.5-397B-A17B (FP8)",
        # Deprecated on AgentX (replaced by Qwen3.8-Flash-Next): not in the PR test,
        # nightly, or weekly run. A dispatch with models=qwen35_a17b_fp8 still runs it.
        "pr": False,
        "packages": ["qwen35_a17b"],
        "archs": ["Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForCausalLMMTP"],
        "tp": 4,
        "paths": {"QWEN35_FP8_MODEL_PATH": "Qwen/Qwen3.5-397B-A17B-FP8"},
        # InferenceX MI355X FP8: EAGLE, 3 steps, top-1, 4 draft tokens; ARGS_CI
        # lifts its 9236-token context so the accuracy benchmarks fit
        "recipe": ("qwen35_a17b_fp8_mtp_server", "ARGS_CI"),
        "kernel_tests": ["test/kernels/test_qwen35_a17b_fp8_verify.py"],
        "e2e_tests": [
            "test/e2e/test_qwen35_a17b_fp8_server.py",
            "test/e2e/test_qwen35_a17b_fp8_mtp_server.py",
        ],
        "microbench": [],
        "evals": TEXT_EVALS,
        # GSM8K with thinking off: with it on and greedy decoding, a fifth of
        # the answers repeat one sentence until max tokens, all of them wrong
        "eval_args": {"gsm8k": ["--chat-template-kwarg", "enable_thinking=false"]},
        # EAGLE verify steps of 4 rows a request: 8 requests fill the 32-row width
        "concurrency": [1, 2, 4, 8],
        "gate_concurrency": [1, 8],
    },
    "qwen38_a95b_mxfp4": {
        "name": "Qwen3.8-2.4T-A95B (MXFP4)",
        # Not benchmarked on AgentX: not in the PR test, nightly, or weekly run. A
        # dispatch with models=qwen38_a95b_mxfp4 still runs it.
        "pr": False,
        "packages": ["qwen38_a95b_mxfp4"],
        "archs": ["Qwen3_5MoeForCausalLM", "Qwen3_5ForCausalLMMTP"],
        "tp": 8,
        "paths": {"QWEN38_A95B_MXFP4_MODEL_PATH": "amd/Qwen3.8-2.4T-A95B-Quark-MXFP4"},
        "recipe": ("qwen38_a95b_mxfp4_server", "ARGS"),
        "kernel_tests": ["test/kernels/test_qwen38_a95b_mxfp4_kernels.py"],
        "e2e_tests": ["test/e2e/test_qwen38_a95b_mxfp4_server.py"],
        "microbench": [],
        "evals": TEXT_EVALS,
        # decode steps of up to 8 rows
        "concurrency": [1, 2, 4, 8, 16],
        "gate_concurrency": [1, 8],
    },
    "qwen38_flash_next": {
        "name": "Qwen3.8-Flash-Next (MXFP4)",
        # Phase 1 of the nightly
        "nightly": True,
        # set from the first weekly report
        "baseline": {},
        # qwen4_exp: the family spec SGLang registers for its architecture
        "packages": ["qwen38_flash_next", "qwen4_exp"],
        "archs": ["Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"],
        "tp": 1,
        "paths": {
            "QWEN38_FLASH_NEXT_MODEL_PATH": "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8"
        },
        "recipe": ("qwen38_flash_next_server", "ARGS"),
        "kernel_tests": [
            "test/kernels/test_qwen38_flash_next_launches.py",
            "test/kernels/test_qwen38_flash_next_draft_head.py",
        ],
        "e2e_tests": ["test/e2e/test_qwen38_flash_next_server.py"],
        # about 1.7x a healthy run of the whole file in the CI, each server compiling
        # its launches cold
        "server_tests_timeout": 180 * 60,
        "microbench": [],
        "evals": TEXT_EVALS,
        # NEXTN verify steps of 4 rows a request, up to 8 requests
        "concurrency": [1, 2, 4, 8],
        "gate_concurrency": [1, 8],
        "tpot_loss": {1: 0.2},
    },
    "qwen4_35b_a3b": {
        "name": "Qwen4-35B-A3B (BF16)",
        # Not benchmarked on AgentX: not in the PR test, nightly, or weekly run. A
        # dispatch with models=qwen4_35b_a3b still runs it.
        "pr": False,
        "packages": ["qwen4_35b_a3b", "qwen4_exp"],
        "archs": ["Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"],
        "tp": 1,
        "paths": {"QWEN4_35B_A3B_MODEL_PATH": "Qwen/Qwen4-35B-A3B"},
        "recipe": ("qwen4_35b_a3b_mtp_server", "ARGS"),
        "kernel_tests": ["test/kernels/test_qwen4_35b_a3b_launches.py"],
        # no serving tests yet: the recipe's server runs the accuracy and speed
        # tests
        "e2e_tests": [],
        "microbench": [],
        "evals": TEXT_EVALS,
        # EAGLE verify steps of 4 rows a request, up to 6 requests; 8 runs
        # SGLang's forward
        "concurrency": [1, 2, 4, 8],
        "gate_concurrency": [1, 4],
    },
    "muse_spark": {
        "name": "Muse-Spark",
        # the weekly run (Saturdays): its unit and kernel tests until it has a
        # serving recipe
        "weekly": True,
        "packages": ["muse_spark"],
        "archs": ["MuseSparkForConditionalGeneration", "DFlash2DraftModel"],
        "tp": 8,
        # no checkpoint staged; the one recipe, the opt-in TLX implementation's
        # (test/e2e/muse_spark_tlx_server.py), is run by hand
        "paths": {},
        "kernel_tests": [
            "test/kernels/test_muse_spark_k1.py",
            "test/kernels/test_muse_spark_k2.py",
            "test/kernels/test_muse_spark_k3.py",
            "test/kernels/test_muse_spark_k3_tp8.py",
            "test/kernels/test_muse_spark_kattn.py",
            "test/kernels/test_muse_spark_layer.py",
            "test/kernels/test_muse_spark_dattn.py",
            "test/kernels/test_muse_spark_dhalf.py",
            "test/kernels/test_muse_spark_dmlp.py",
            # the TLX decode layer launch: against SGLang's ops, graph replay, fail-stop
            "test/kernels/test_muse_spark_tlx_layer.py",
            "test/kernels/test_muse_spark_tlx_fault.py",
        ],
        "e2e_tests": [],
        "microbench": [],
        "evals": [],
        "concurrency": [],
        "gate_concurrency": [],
    },
}


if __name__ == "__main__":
    import sys

    # `python3 models.py paths MODEL|all`: the checkpoints (Hugging Face repo IDs) of a
    # model, or of every active CI model (`all`), that the CI nodes can serve
    if len(sys.argv) == 3 and sys.argv[1] == "paths":
        if sys.argv[2] == "all":
            served = [
                m
                for m in MODELS.values()
                if m.get("pr", True) or m.get("nightly") or m.get("weekly")
            ]
        else:
            served = [m for k, m in MODELS.items() if k == sys.argv[2]]
        served = [m["paths"] for m in served if not m.get("blocked")]
        print(*sorted({repo for paths in served for repo in paths.values()}))
    # `python3 models.py nightly|weekly [--models a,b] [--speed]`: the
    # run's matrix, as JSON: [{model, checks}], the checks comma-separated. Without
    # --models: `common`, the models marked ``nightly`` and, in the weekly run,
    # those marked ``weekly``.
    elif sys.argv[1:2] in (["nightly"], ["weekly"]):
        import argparse
        import json

        ap = argparse.ArgumentParser()
        ap.add_argument("run")
        ap.add_argument("--models", default="")
        ap.add_argument("--speed", action="store_true")
        a = ap.parse_args()
        keys = [k.strip() for k in a.models.split(",") if k.strip()]
        unknown = [k for k in keys if k not in MODELS and k != "common"]
        if unknown:
            sys.exit(f"unknown models {unknown}; known: common, {sorted(MODELS)}")
        keys = keys or ["common"] + [
            k
            for k, m in MODELS.items()
            if m.get("nightly") or (a.run == "weekly" and m.get("weekly"))
        ]
        matrix = [
            {"model": k, "checks": ",".join(checks_for(k, a.run, a.speed))}
            for k in keys
        ]
        print(json.dumps(matrix))
    else:
        sys.exit(
            "usage: models.py paths MODEL|all | nightly|weekly [--models a,b] [--speed]"
        )
