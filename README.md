# Hibana for Qwen3.8 Flash Next on one DGX Spark: speed fork, looped depth & smart router

This fork of [Hibana](https://github.com/sharar-project/hibana) (upstream `main` at `dc188cf`) combines the
single-Spark 3-bit speed stack with **Hibana-native recurrent-depth (looped) execution** and an **in-engine
Smart Loop Router (`HIBANA_LOOP_ROUTER=auto`)** — serving `T=1` (fast) and `T=2` (deep) concurrently from
one server, routing direct & tool-calling turns to `T=1` and single-turn `<think>` reasoning to `T=2`
automatically (`v3` and `v4` `delta_rms_match` sidecar support, optional LoopCD-Hidden).

- **Smart Loop Router (`HIBANA_LOOP_PASSES=2`, `HIBANA_LOOP_ROUTER=auto`):** one server exposes
  `flashnext-auto`, `flashnext-t1`, and `flashnext-t2` with isolated per-depth prefix caches and per-depth
  speculative acceptance (`T=1` fast relaxed, `T=2` exact). On 1× DGX Spark (3-bit W3 + `fp32` SSM +
  `keep=10`), greedy paired routing scores **`289/336 (86.0%)`** (`+13.3 pp` on Deep `<think>`, `p=0.0025`,
  `-25.7%` thinking tokens); at live `temp=1.0` with 49k cap + our `think_close.py` fix, **LiveCodeBench v6
  hits `37/40 (92.5%)`** (`10/10` Easy, `12/12` Medium, `15/18` Hard, `0` caps; `110/120 = 91.7%` Deep
  `<think>` composite).
- **Fast profile (`--fast`, `T=1` default when no loop adapter is configured):** 197 tok/s for one request,
  against 145 on upstream Hibana, and about 2.3–2.6× the fastest of six other Spark engines on a public
  benchmark (below). Quality on that benchmark sits inside the spread of those six engines.
- **Exact profile (`--exact`):** output distribution identical to upstream's exact. About 5% faster in English,
  slower in other languages (see [Non-English text](#non-english-text)).
- **`HIBANA_FORK=off`:** upstream Hibana's behavior, for A/B comparison.

> Measurements in this README were taken on one DGX Spark (GB10, 121 GB) with the pinned checkpoint
> `RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225`. In `--fast` the engine also loads its calibrated 3-bit copies
> (`flashnext-5c4c62a62853`).

## Credits

This branch stands on work from several authors across both the speed stack and recurrent-depth training:

- **[Jason Titus](https://github.com/jasontitus/loopedqwen-next)** created the merged recurrent-depth
  Flash-Next adapter ([`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)),
  its pre-folded MLX sidecars (`default_t2`, `v3`), the `v4` Open-Channel `delta_rms_match` design, and the
  336-item greedy scorecard used to evaluate looped Flash-Next below.
- **[Alexey (`@superalesha`)](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)** developed the
  GSPO RLVR recurrence scaffold (`v3`) and [Strata](https://github.com/alesha-pro/Strata) that Jason's
  merged adapter builds on.
- **LoopCD-Hidden** follows Apple's *Looped Contrastive Decoding* ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)).
- **[Preston Logan](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast)** made
  the speed recipe this fork is built from. It contributes:
  - patch 0004, the v1.1 speed stack (kernels, 3-bit GEMM geometry, warmup and the fused hyper-connection mix)
  - the distilled MTP draft head, with its 3-bit draft experts and 98,304-token draft vocabulary
  - patch 0005, target-guided long-context draft attention
  - patch 0006, which fixes a turn ending early when the model quotes `</think>`
- **[Peter Dedene](https://github.com/dedene/Hibana-Qwen3.8-Flash-Next-DGX-Spark)** wrote the original Hibana
  recipe, with its Docker setup, the tool-call argument fix and the first benchmarks, and Preston's work builds
  on it.
- **Hibana** itself, the engine, its 3-bit copies, `tools/h2h_pr.py` and `tools/lossy_gate.py`, is
  [sharar-project/hibana](https://github.com/sharar-project/hibana).

The recipe's patches are used under its MIT License; the notices are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

This branch's own changes are:
- Hibana-native looped Flash-Next execution (`hibana/model/flashnext/loop_plan.py` and `model.py`):
  virtual per-pass KV and GDN SSM state across `L16..31`, pre-folded MLX sidecar loader (`v3` and `v4`
  `delta_rms_match` schemas), CUDA-graph capture for looped decode/verify, and optional LoopCD-Hidden
  (`HIBANA_LOOP_CD_OMEGA`, `HIBANA_LOOP_CD_REF`)
- **Dynamic per-request smart loop router (`hibana/api/router.py`, `HIBANA_LOOP_ROUTER=auto`):** serves
  `T = 1` and `T = 2` concurrently from one engine with per-depth KV/SSM prefix-cache namespaces,
  homogeneous-depth CUDA-graph scheduling, per-depth speculative acceptance (`T=1` fast relaxed, `T=2`
  exact), model aliases (`flashnext-auto`, `flashnext-t1`, `flashnext-t2`), and per-request
  `extra_body.loop_passes` / `think_guard` overrides
- Line-start-only fence parity in `hibana/engine/think_close.py` (fixing odd-parity `</think>` lockout on
  inline prose code-fence quotes inside `<think>`)
- the `HIBANA_FORK` switch and its two groups, so that `off` reproduces upstream
- depth inheritance for batch sizes the profile doesn't name (batch 6)
- a strided expert grid and a side stream for the shared expert
- the measurements below

On upstream's head-to-head the base fork's extra kernel changes measure between neutral and +4%. The large
speed gains are Preston's, and the recurrent-depth reasoning gains are Jason's and Alexey's.

## Looped Flash-Next + Smart Loop Router

Looped Flash-Next runs the 48-layer model as **prelude (`L0..15`) -> core (`L16..31`) repeated `T` passes ->
coda (`L32..47`)**, keeping independent KV-cache and GDN recurrent-state slots for every pass of `L16..31`,
applying each pass's boundary norm/scale and pre-folded LoRA deltas, and optionally applying LoopCD-Hidden
extrapolation before `L32`. With `HIBANA_LOOP_ROUTER=auto`, a single server dynamically routes each request
to the optimal depth:

- **Direct / non-thinking (`enable_thinking=false`):** `T = 1` (fast relaxed acceptance)
- **Tool-calling & multi-turn agentic loops (`tools` or tool history present):** `T = 1` (fast relaxed acceptance)
- **Single-turn deep `<think>` reasoning (`enable_thinking=true`, no tools):** `T = 2` (exact `1:0.0` acceptance)
- **Explicit override:** pass `model: "flashnext-t1"` / `"flashnext-t2"` / `"flashnext-auto"`, or `extra_body: {"loop_passes": 1 | 2 | "auto"}`. Responses include `X-Hibana-Loop-Passes`, `X-Hibana-Route-Rule`, and `X-Hibana-Accept` headers.

All looped and router settings are documented in [docs/operations.md](docs/operations.md#settings) and [docs/api.md](docs/api.md).

### Download the sidecar and run

Download Jason's pre-folded `default_t2` MLX sidecar (~126 MB) from Hugging Face:

```bash
hf download sliderforthewin/Looped-Qwen3.8-Flash-Next \
  --include "mlx/default_t2/*" \
  --local-dir "$HIBANA_RESULTS/loop-adapters/Looped-Qwen3.8-Flash-Next"
```

Launch `flashnext` with the **Smart Loop Router (`T=1` + `T=2` on one server)** on one DGX Spark (3-bit `--fast`, full `keep=10` routed experts, FP32 GDN recurrent state, SSD cache off):

```bash
HIBANA_LOOP_PASSES=2 \
HIBANA_LOOP_ROUTER=auto \
HIBANA_LOOP_ADAPTER="$HIBANA_RESULTS/loop-adapters/Looped-Qwen3.8-Flash-Next/mlx/default_t2" \
HIBANA_MOE_KEEP=10 \
HIBANA_MOE_BUDGET=0 \
HIBANA_SSM_STATE=fp32 \
HIBANA_SSD=0 \
HIBANA_MAX_BATCH=6 \
HIBANA_LOOP_CD_OMEGA=0.0 \
HIBANA_THINK_GUARD=1 \
HIBANA_THINK_MAX_TOKENS=44000 \
HIBANA_THINK_BUDGET_FRAC=0.90 \
uv run hibana serve flashnext --fast --port 30004
```

Key settings:
- **`HIBANA_LOOP_ROUTER=auto`:** enables dynamic per-request `T=1`/`T=2` routing and exposes `flashnext-auto`, `flashnext-t1`, and `flashnext-t2` aliases on one server.
- **`HIBANA_MOE_KEEP=10` / `HIBANA_MOE_BUDGET=0`:** keeps all 10 routed experts active (avoiding `--fast`'s `keep=4` quality drop on coding/math).
- **`HIBANA_SSM_STATE=fp32` (strongly recommended):** Flash-Next's `--fast` default `int8` quantized GDN
  recurrent state drops `LiveCodeBench v6` by 25 percentage points on this hardware; switching SSM state
  to `fp32` restores full coding accuracy at negligible cost in memory or throughput.
- **`HIBANA_SSD=0`:** required while `HIBANA_LOOP_PASSES > 1` (the SSD KV tier currently targets `T = 1`
  layer layouts).
- **`HIBANA_LOOP_CD_OMEGA` / `HIBANA_LOOP_CD_REF`:** LoopCD-Hidden extrapolation weight (`0.0` disables it)
  and reference pass override (`first` anchors on pass 0; `prev` anchors on pass `T - 1`).

### Looped quality on 1× DGX Spark (3-bit W3 + FP32 SSM)

![Hibana Live Auto-Router 3-Bit Flash-Next on 1× DGX Spark vs FP8 on 1× H200 (37/40 = 92.5% LCB v6)](docs/assets/hibana_auto_router_336.png)

#### 1. Live-production Smart Router (`flashnext-auto`, `temp=1.0, top_p=0.95, top_k=20`, 49k `<think>` cap)

Single `flashnext-auto` server (`keep=10`, `fp32` SSM, `c=4`, `T=1` fast relaxed on Direct, `T=2` exact on Deep `<think>`), with our patched `think_close.py` line-start fence fix + `HIBANA_THINK_GUARD=1` (`44k / 0.90`) on LiveCodeBench v6:

| Suite (items) | Route | Score | Notes |
|---|---|---:|---|
| **LiveCodeBench v6 (`n=40`)** | `T=2` exact | **`37 / 40 (92.5%)`** | **Easy `10/10`, Medium `12/12`, Hard `15/18`**; `0` caps, `0` repetition loops (`31/40 = 77.5%` under strict `<=24k` cap; `11W/0L, p=0.00098` vs pre-fix `26/40`) |
| **AIME 2025 (`n=30`)** | `T=2` exact | **`27 / 30 (90.0%)`** | `1` cap (`49k`) |
| **GPQA Diamond (`n=50`)** | `T=2` exact | **`46 / 50 (92.0%)`** | `1` cap (`49k`) |
| **Deep `<think>` composite (`n=120`)** | `T=2` exact | **`110 / 120 (91.7%)`** | vs H200 FP8 Merged `104 / 120 (86.7%)` |
| **Direct (`n=216`)** | `T=1` fast | **`182 / 216 (84.3%)`** | HumanEval+ `151/164` + Direct52 `31/52` (`temp=1.0`) |
| **Pooled composite (`n=336`)** | `flashnext-auto` | **`292 / 336 (86.9%)`** | vs H200 FP8 Merged `287 / 336 (85.4%)` |

#### 2. Paired 3-way greedy ablation (`T=1`, `T=2`, `T=3`; pre-fix `think_close.py`, 24k cap)

All three arms ran on the same single DGX Spark (`W3`, `HIBANA_SSM_STATE=fp32`, `HIBANA_MOE_KEEP=10`, `HIBANA_MOE_BUDGET=0`, exact `1:0.0` verification acceptance, `HIBANA_THINK_GUARD=0`, `HIBANA_LOOP_CD_OMEGA=0.0`, `c=4`, `T=3` anchored with `HIBANA_LOOP_CD_REF=first`):

| Split (items) | `T=1` base | `T=2` (`default_t2`) | `T=3` (`first` ref) | `T=2` vs `T=1` |
|---|---:|---:|---:|---|
| **Deep `<think>` total (120)** | 82 (68.3%) | **98 (81.7%)** | 86 (71.7%) | **+13.3 pp** (`21W/5L`, `p=0.0025`, -25.7% tok) |
| — AIME 2025 (30) | 24 (80.0%) | **26 (86.7%)** | 23 (76.7%) | +6.7 pp |
| — GPQA Diamond (50) | 43 (86.0%) | **46 (92.0%)** | 42 (84.0%) | +6.0 pp |
| — LiveCodeBench v6 (40, pre-fix 24k) | 15 (37.5%) | **26 (65.0%)** | 21 (52.5%) | **+27.5 pp** (`p=0.0074`) |
| **Direct non-`<think>` total (216)** | **191 (88.4%)** | 174 (80.6%) | 175 (81.0%) | -7.9 pp (`3W/20L`, `p=0.0005`) |
| **Overall (336)** | 273 (81.3%) | 272 (81.0%) | 261 (77.7%) | -0.3 pp |
| **Smart router (`Direct -> T=1`, `<think> -> T=2`)** | — | **289 (86.0%)** | — | **+4.8 pp** over `T=1` alone |

On Deep `<think>`, `T=2` also significantly outperforms `T=3` on the current `default_t2` sidecar (`18W/6L`,
`p = 0.0227`, -18.1% tokens).

#### Practical takeaway

`T=2` gives a large, statistically significant boost on single-turn deep reasoning (`<think>`), while `T=1`
remains stronger on direct non-thinking queries and faster for multi-turn tool-using agent loops. Routing
direct and tool-calling traffic to `T=1` and single-turn deep `<think>` traffic to `T=2` captures both gains
from one DGX Spark server.

---

## Speed fork: what runs where

`HIBANA_FORK=on` (the default) turns on two groups of changes. The served profile decides which ones run.

| Group | `--exact` | `--fast` / `--throughput` |
|---|:-:|:-:|
| **Draft side:** distilled head + 3-bit draft experts, 98,304-token draft shortlist, guided long-context drafting (0005), depth inheritance, `</think>` fix (0006) | ✓ | ✓ |
| **Main-model arithmetic:** patch 0004's kernels and settings, expert-grid stride, shared-expert side stream, fused hyper-connection mix | — | ✓ |

Under `--exact` the draft side can change only speed. Acceptance stays exact, so the output distribution is
upstream's (verified below).

The distilled draft head is two files from Preston's Hugging Face repo, about 1.2 GB. Put them in
`$HIBANA_RESULTS/w3-checkpoints/`. Without them the fork logs a warning and drafts with the stock head.

```bash
mkdir -p "$HIBANA_RESULTS/w3-checkpoints"
hf download prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head \
  mtp-t35-overlap-body.pt mtp-t35-overlap-w3exp.pt --local-dir "$HIBANA_RESULTS/w3-checkpoints"
```

```bash
hibana serve flashnext            # fast (default)
hibana serve flashnext --exact    # exact acceptance, no lossy weight copies
HIBANA_FORK=off hibana serve flashnext --fast   # upstream behavior, for comparison
```

## Speed

### Upstream's own head-to-head (`tools/h2h_pr.py`)

Greedy, thinking off, upstream's workloads, `--max-batch 6` on both arms. Fast was measured on `16f4e57`, exact
on `57fea02`; the served code of both matches the current head.

| tok/s | 1 request | 4 requests | 6 requests |
|---|---:|---:|---:|
| upstream `--fast` | 145.3 | 288.1 | 351.0 |
| **fork `--fast`** | **197.3** | **326.2** | **387.8** |
| upstream `--exact` | 68.6 | 113.9 | 140.6 |
| **fork `--exact`** | **72.0** | **120.3** | **143.1** |

For reference, the same harness at 1 request gave:
- Preston's recipe image as shipped (v1.2.0, which also serves images and sets its own tuning): 176.6 tok/s
- upstream with patch 0004 alone: 191.7

The fork's 197.3 is within noise of the second, so its extra kernel work adds little at this batch size.

### Fortunato's public benchmark (`llm_context_benchmarks`)

[Alfonso Fortunato's comparison](https://github.com/devopsfortunato/Qwen3.8-Flash-Next-FP4-Local-DGX-Spark)
of six ways to serve Flash Next on one Spark used the method below. We followed his stated settings; where his
write-up names no version, we used the version current at his run date (marked *ours*):
- [`llm_context_benchmarks`](https://github.com/ivanfioravanti/llm_context_benchmarks) `af6d8a4` (*ours*: the last commit before his 10-20 runs)
- prose (a summary of a long passage) and code (continue the file) prompts at 0.5k, 8k, 32k and 128k tokens
- 512 output tokens, temperature 0, thinking off, cold prefill
- the mean of 2 runs at each size, then the median over the four sizes

His engines ran NVIDIA's `Qwen3.8-Flash-Next-FP4-Local` checkpoint; ours runs the RadixArk NVFP4 checkpoint with
its 3-bit copies.

| One request, tok/s | Fork `--fast` | Fork `--exact` | Best of his six engines |
|---|---:|---:|---:|
| Decode, prose (median over sizes) | **108.5** | 51.9 | 46.7 |
| Decode, code (median over sizes) | **178.0** | 64.6 | 67.2 |
| Prefill, prose | **3,168** | 3,052 | 2,328 |
| Prefill, code | **3,261** | 3,239 | 2,366 |
| First token, cold 128K prompt | **37–40 s** | 38–41 s | 56–65 s |

Decode at each size (mean of 2 runs), 0.5k / 8k / 32k / 128k:
- `--fast`: prose 164 / 110 / 107 / 99, code 163 / 193 / 197 / 159
- `--exact`: prose 59 / 53 / 51 / 48, code 71 / 65 / 64 / 59

## Quality

### Upstream's lossy gate (`tools/lossy_gate.py --through screen`), fork on vs off, same profile

| | `--exact` pair | `--fast` pair |
|---|---|---|
| Output distribution (KL, top-token agreement vs a self-noise floor) | within floor in all 6 domains; agreement 99.2% (floor 96.1%) | within floor in all 6 domains; agreement 99.3% (floor 97.5%) |
| Task battery (GSM8K 300, HumanEval 164, MGSM 264), paired | −0.5 pts [−2.2, +1.1], p 0.62 | +0.7 pts [−1.2, +2.5], p 0.56 |
| Long-context needles (16K, 64K) | 6/6 | 6/6 |
| Decode speed, batch 1, 28 prompts | ×0.955 [0.879, 1.025] | **×1.107 [1.009, 1.200]** |

The gate's verdict words were *exact* for the fast pair, meaning no measurable change from upstream's `--fast`.
For the exact pair they were *rejected*, which here means only "no speed gain to justify a lossy change". The
exact pair has no quality loss.

### Fortunato's quality benchmarks

Settings as his write-up states them: [`tool-eval-bench`](https://github.com/SeraphimSerapis/tool-eval-bench)
2.8.1.dev13 (`42a100b`, 97 scenarios, hard mode, seed 42, two runs) and [`sixcat-eval`](https://github.com/vcruz305/sixcat-eval)
v0.8.3 (`--full`, 884 items, 4 requests at once). His write-up names no sixcat policy; we used its default,
`strict` (temperature 0, thinking off).

| | Fork `--fast` | Fork `--exact` | His six engines |
|---|---:|---:|---:|
| tool-eval-bench, two runs | 87 · 86 | 91 · 90 | 85·88 to 89·90 |
| sixcat-eval overall | 90.9 | 90.5 | 89.8–92.1 |

| sixcat by category | knowledge | math | truth | instruct | code | tools |
|---|---:|---:|---:|---:|---:|---:|
| `--fast` | 88.2 | 96.0 | 92.0 | 84.0 | 95.1 | 90.0 |
| `--exact` | 89.2 | 96.0 | 89.0 | 88.0 | 95.7 | 85.0 |

Some answers ran into sixcat's strict length caps and score as wrong: five in `--fast`'s instruct, and a few in
`--exact`'s math, instruct and code. One `--exact` multiple-choice answer hit the cap and crashed sixcat's scorer,
so 883 of 884 items scored. Counted as wrong, it leaves the overall at 90.5.

Both profiles sit inside the spread of his six engines. On tool-eval, `--exact` is at the top of it and `--fast`
is about 4 points lower in both runs. That is within this benchmark's run-to-run noise (up to 4 points between two
runs of one setup), so it may or may not be a real cost of the 3-bit weights. On sixcat the two profiles are within
half a point.

### Addendum: full MGSM, `--fast` against `--exact`

All 2,750 problems (250 in each of 11 languages), greedy, with a 768-token answer limit. Both arms ran on
`d7c0343` with the same problems, paired.

| | `--exact` | `--fast` | difference [95%] | p |
|---|---:|---:|---:|---:|
| **All 11 languages** | 86.7% | 86.2% | −0.5 pts [−1.5, +0.5] | 0.40 |
| English | 235 | 230 | | 0.27 |
| Other 10 languages | 2,149 | 2,141 | | 0.61 |

| Language | bn | de | en | es | fr | ja | ru | sw | te | th | zh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `--exact` | 215 | 220 | 235 | 228 | 213 | 213 | 226 | 211 | 192 | 221 | 210 |
| `--fast` | 206 | 220 | 230 | 221 | 218 | 210 | 223 | 204 | 202 | 214 | 223 |

The two profiles are within noise overall, in English and outside English. Chinese is the one language where
they clearly differ (p 0.002), and there `--fast` scores higher. `--exact` answers run longer (373 tokens against
343 on average), and 13 of the 15 Chinese problems that only `--fast` solved, and all 22 such Telugu problems, were
`--exact` answers cut off at the 768-token limit. So those gaps measure answer length under a tight limit rather
than reasoning. The limit cuts off more `--exact` answers overall (228 against 195; more in Telugu, Chinese and
French, fewer in Bengali), so it tilts the totals slightly toward `--fast`. A run with a higher limit would give
the cleaner comparison.

## Non-English text

The 98,304-token draft shortlist was tuned on English, so other languages draft less well and decode more slowly.
Against upstream on the gate's multilingual prompts, decode speed is ×0.73 in `--exact` and ×0.71 in `--fast`. Under
`--exact` the shortlist changes only speed, never output. Under `--fast`, the relaxed acceptance means drafts can
shift which tokens are kept, but the gate measured no quality change. For mostly non-English use, turn the
shortlist off:

```bash
HIBANA_DRAFT_VOCAB=0 hibana serve flashnext
```

## Notes

- **Not byte-reproducible across processes.** Greedy output can differ between two fresh processes at batch 4
  and above, on upstream Hibana as well. Compare quality by paired task scores, not token identity.
- **Weights are not hosted here.** The checkpoint and its 3-bit copies download through Hibana as upstream
  pins them, under the license on the RadixArk card. The distilled draft head is Preston's
  ([card](https://huggingface.co/prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head)) under the Qwen Community License 1.0.

---

*Upstream Hibana's README follows.*

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hibana-logo-dark.svg">
    <img alt="Hibana" src="docs/assets/hibana-logo.svg" width="360">
  </picture>
</p>

<p align="center"><b>Tailored to the model. Tuned to the machine. Built for agents.</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.10469">Paper</a> ·
  <a href="https://sharar-project.github.io/blog/sharar-paper/">Blog post</a>
</p>

Hibana (formerly Sharar) runs open models on your own NVIDIA GB10 (DGX Spark) and serves them through OpenAI- and
Anthropic-compatible APIs, so Claude Code, opencode, aider or any OpenAI client can use them. It brings speculative
decoding, prefix caching (with an optional SSD tier for agent sessions) and a 262K context.

## Quick start

You need one DGX Spark (or another NVIDIA GB10 machine) with DGX OS and about 135 GB of free disk for this model.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv, if you don't have it
git clone https://github.com/sharar-project/hibana && cd hibana
uv sync                                             # set up Python (about a minute)
uv run hibana serve nemotron                        # serve Nemotron 3.5 Super on http://127.0.0.1:30005
```

The first launch downloads the model and builds the GPU kernels; later launches start in under a minute. Ctrl-C
stops the server. In a second terminal:

```bash
uv run hibana chat              # chat in the terminal
uv run hibana launch claude     # Claude Code on the local model (also opencode, aider)
```

Any OpenAI client works against `http://127.0.0.1:30005/v1` and Anthropic clients against `http://127.0.0.1:30005`
([API](docs/api.md)).

## Models

Pick a model and run its command. Hibana downloads the publisher's checkpoint from Hugging Face at a pinned revision,
and for the Qwen models and Super a calibrated 3-bit copy that the default `fast` profile decodes with.

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/qwen-color.svg" width="24" height="24" alt=""> Qwen3.8-Flash-Next</h3></summary>

Qwen's 125B mixture-of-experts model, on one Spark or two.

```bash
uv run hibana serve flashnext           # http://127.0.0.1:30004
uv run hibana serve flashnext --tp 2    # on two Sparks linked by their ConnectX ports
```

- **Download:** 186 GB, the model (135 GB) and its 3-bit copy (51 GB)
- **Input:** text
- **Draft:** its own MTP head, or the DFlash2 drafter on one Spark (`HIBANA_PROPOSER=dflash2`)
- **Checkpoints:** [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4),
  [3-bit copy](https://huggingface.co/yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad)
- **More:** [Flash-Next](docs/flashnext.md), [tensor parallel](docs/tensor-parallel.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/qwen-color.svg" width="24" height="24" alt=""> Qwen3.8-27B</h3></summary>

Qwen's 27B dense model, on one Spark or two.

```bash
uv run hibana serve 27b                 # http://127.0.0.1:30001
uv run hibana serve 27b --tp 2          # on two Sparks linked by their ConnectX ports
```

- **Download:** 36 GB, the model (26 GB) and its 3-bit copy (10 GB)
- **Input:** text
- **Draft:** the DFlash2 drafter ([incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2))
- **Checkpoints:** [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4),
  [3-bit copy](https://huggingface.co/yemara/Qwen3.8-27B-NVFP4-sharar-w3)
- **More:** [operations](docs/operations.md), [tensor parallel](docs/tensor-parallel.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/nvidia-color.svg" width="24" height="24" alt=""> Nemotron 3.5 Super</h3></summary>

NVIDIA's 120B mixture-of-experts model (12B active), a Mamba-2 hybrid that also reads images, on one Spark.

```bash
uv run hibana serve nemotron            # http://127.0.0.1:30005
```

- **Download:** 124 GB, the model (75 GB) and its 3-bit copy (49 GB)
- **Input:** text and images ([images](docs/api.md#images))
- **Draft:** its own MTP head
- **Checkpoints:** [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4),
  [3-bit copy](https://huggingface.co/shadowpa0327/NVIDIA-Nemotron-3.5-Super-NVFP4-sharar-w3)
- **More:** [Nemotron](docs/nemotron.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/nvidia-color.svg" width="24" height="24" alt=""> Nemotron 3.5 Bolt</h3></summary>

NVIDIA's 74B mixture-of-experts model (9B active), packed to 24 GB, that also reads images, on one Spark.

```bash
uv run hibana serve bolt                # http://127.0.0.1:30006
```

- **Download:** 25 GB
- **Input:** text and images ([images](docs/api.md#images))
- **Draft:** NVIDIA's companion LiLiCorr checkpoint, seven tokens at a time
- **Checkpoints:** [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB),
  [LiLiCorr draft](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr)
- **More:** [Nemotron Bolt](docs/bolt.md)

</details>

<details>
<summary><h3><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/thinking-machines-dark.png"><img src="docs/assets/thinking-machines.png" height="24" alt=""></picture> Inkling 2 Mini</h3></summary>

Thinking Machines' 26B looped mixture-of-experts model (3.4B active; the middle layers run three passes a token), on
one Spark.

```bash
uv run hibana serve inkling             # http://127.0.0.1:30007
```

- **Download:** 20 GB
- **Input:** text
- **Draft:** [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), or its bundled DSpark drafter (`HIBANA_PROPOSER=dspark`)
- **Checkpoint:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **More:** [Inkling 2 Mini](docs/inkling.md)

</details>

Not sure which to pick? Side by side:

| Model | Size | Download | Sparks | Images | Command |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 125B MoE | 186 GB | 1 or 2 | | `hibana serve flashnext` |
| Qwen3.8-27B | 27B dense | 36 GB | 1 or 2 | | `hibana serve 27b` |
| Nemotron 3.5 Super | 120B MoE, 12B active | 124 GB | 1 | yes | `hibana serve nemotron` |
| Nemotron 3.5 Bolt | 74B MoE, 9B active | 25 GB | 1 | yes | `hibana serve bolt` |
| Inkling 2 Mini | 26B looped MoE, 3.4B active | 20 GB | 1 | | `hibana serve inkling` |

## Requirements

- One NVIDIA GB10 (SM 12.1, a DGX Spark; two linked by their ConnectX ports for
  [tensor parallel](docs/tensor-parallel.md)), `aarch64`, about 128 GB unified memory.
- NVIDIA driver 580 or newer and the CUDA 13 toolkit in `/usr/local/cuda` (DGX OS ships it; the GB10 kernels compile
  on first use, about 2.5 minutes once).
- [uv](https://docs.astral.sh/uv/), which installs the tested Python 3.12.
- Disk for the model (above), plus 10 GiB that the download check keeps spare
  ([operations](docs/operations.md#prerequisites)).

## Commands

| | |
|---|---|
| `hibana serve <model>` | Serve a model in the foreground (`27b`, `flashnext`, `nemotron`, `bolt`, `inkling`) |
| `hibana serve <model> --detach` | The same as a background service; `hibana stop`, `hibana logs -f` |
| `hibana serve <model> --exact` | The model's own outputs, for benchmarks (the default `fast` profile is faster and slightly lossy; also `--throughput`) |
| `hibana serve <model> --tp 2` | The Qwen models on two Sparks linked by their ConnectX ports ([tensor parallel](docs/tensor-parallel.md)) |
| `hibana status` | What is serving, with which settings |
| `hibana cache` | What is cached on the GPU and on the SSD tier (`$HIBANA_RESULTS/ssd/<target>`, up to `HIBANA_SSD_GIB`) |
| `hibana chat`, `hibana launch claude\|opencode\|aider\|show` | Use the serving model |

`hibana <command> --help` lists the options. Settings (cache and results locations, profiles, ports) are flags, then
`HIBANA_*` environment variables, then an optional `config/gb10.env` ([example](config/gb10.env.example),
[operations](docs/operations.md)).

For more details:

- [Operations](docs/operations.md): settings, serving profiles and the SSD tier
- [API](docs/api.md): endpoints, tool calls, images and constrained output
- [Tensor parallel](docs/tensor-parallel.md): serving on two Sparks
- Models: [Flash-Next](docs/flashnext.md), [Nemotron Super](docs/nemotron.md), [Nemotron Bolt](docs/bolt.md), [Inkling 2 Mini](docs/inkling.md)
- [Evaluation](docs/evaluation.md): measuring quality and speed
- [All documentation](docs/README.md) and [contributing](CONTRIBUTING.md)

## Citation

If you use Hibana for your research, please cite our [paper](https://arxiv.org/abs/2611.10469):

```bibtex
@article{emara2026hibana,
  title={Hibana: Fast Agentic Inference on Unified-Memory Devices},
  author={Emara, Yahya and Chang, Chi-Chih and Fei, Anthony and AbouElhamayed, Ahmed F. and Chen, Chong-Yan and
          Chiang, Hung-Yueh and Wu, Kai-Chiang and Abdelfattah, Mohamed S.},
  journal={arXiv preprint arXiv:2611.10469},
  year={2026}
}
```

## Acknowledgment

Hibana learned the design and reused code from the following projects:
[SGLang](https://github.com/sgl-project/sglang), [vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[Mamba](https://github.com/state-spaces/mamba), [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d),
[llama.cpp](https://github.com/ggml-org/llama.cpp), [b12x](https://pypi.org/project/b12x/) and
[DFlash](https://github.com/z-lab/dflash). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists what came from where.

## License

[Apache License 2.0](LICENSE).
