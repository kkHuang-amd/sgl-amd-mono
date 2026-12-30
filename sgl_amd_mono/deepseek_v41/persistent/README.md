# DeepSeek-V4.1-Flash: persistent decode kernels (MI355X, TP4, DSpark)

A verify step's layer runs in one launch. Its workgroups stay resident from the first stage to the last and hand over
through tagged mailboxes, across the four GPUs too, so a step has no launch boundary inside a layer. The draft's stages,
the target's end (last combine, final norm, taps), the draft's head with its sampled block, the verify head's accept and
the step's metadata are launches of their own.

## What it serves

`serves.py` decides once, at load, from facts that are the same on every rank: gfx950, a tensor parallel size of 4,
DSpark with a block of five drafts (six rows a request), no PD disaggregation, and an SGLang that binds a monokernel's
DSpark runtime. Every other server builds the kernels of `deepseek_v41/gfx950` exactly as before.

| Step | Runs on |
|---|---|
| target verify of 1, 2, 4, 8 requests (6, 12, 24, 48 rows) | the layer kernels of `gfx950/decode` |
| ... its index layers while the context is short enough to be scored whole | the K1 / K2 launches of `gfx950/layer.py` and its schedules |
| target verify of 3, 5, 6, 7 requests | the next width's graph, filled up (`native/wp_live.py`) |
| draft of 1, 2, 4, 8 requests (5, 10, 20, 40 rows) | the layer kernels of `gfx950/decode` |
| more than 8 requests; sampling with a seed, a grammar, penalties or log probabilities | SGLang's round and forward |
| prefill | SGLang's, with a reproducible expert sum (`native/ordered_prefill.py`) |

## What a server has to set

Beside `--enable-amd-monokernel`, TP4 and DSpark, three settings of SGLang that are off by default. SGLang's MI355X TP4
recipe for this model sets them.

| Setting | Without it |
|---|---|
| `SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1`, `SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH=1` | every round is SGLang's (`DSV4.1 round: SGLang's for every step` in the log) |
| `--enable-decoder-swa-bounded-replay` | the MoE half of a short prefill stays SGLang's (`DSV4.1 prefill MoE half: REFUSED`) |

## Layout

| Path | Content |
|---|---|
| `forward.py`, `draft.py` | the target's and the draft's forward: which launch runs which layer |
| `gfx950/mono/` | device primitives, plans and host runtime (peer memory, step begin, build gate), adapted from ROCm/ATOM |
| `gfx950/decode/` | the layer kernels and their plans, adapted from ROCm/ATOM; `sgl_*` files are written for SGLang's KV records |
| `gfx950/` (rest) | the K1 / K2 launches with the schedules chosen per width |
| `native/` | binding to SGLang: weights, KV pool, page tables, the DSpark round |
| `glue/` | the step and prefill glue this path has beside `deepseek_v41/glue` |

`native/` by file: `publish` target layers 3 to 39, `initial` layers 0 and 1, `c2_live` layers 2, 8, 14, `ri_live` / `wix` /
`wx2` index layers, `draft_unit` and `dh` the draft and its head, `tl2` and `b1` the step's small launches folded, `tb_live`
and `eq_live` page tables and Engram rows of wide steps, `ctx` the draft's context KV, `round` the DSpark round, `sm` its
inputs, `fl_live` the KV failure flags. A `*_meta` file holds the kernels of the file it is named after.

## Rules it keeps

- SGLang owns the KV pool, the scheduler, sampling and acceptance. The records in the pool are SGLang's own format.
- A folded launch is taken only after it left the same bytes as the launches it replaces, on every rank, before the first
  capture (`glue.agreed`); otherwise those stay.
- Every wait has a deadline. A rank that gives up stops all ranks.
- A row's window and index records are checked where they are read. A record that fails its check raises a flag that
  reaches every rank with the step's tokens.
- The FlyDSL kernels are built at load, in a folder of the process.
