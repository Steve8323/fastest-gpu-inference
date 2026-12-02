# Llama 8B Inference Pareto Benchmark — Official Rules

This benchmark tracks the full empirical Pareto frontiers of decoding `meta-llama/Llama-3.1-8B-Instruct` on **1× NVIDIA B300** across three primary physical levers (**Concurrency**, **Perplexity / Fidelity**, and **Context Length**) plus secondary hardware frontiers (**VRAM Headroom**, **Output Entropy**, and **TTFT / Jitter**).

---

## 1. Pushing Beyond the Interpolated Frontier (🍪 Cookie Rule)

Every frontier defines two axes `(x, y)` with optimization directions `dir_x, dir_y ∈ {max, min}`, an x-axis interpolation scale `scale ∈ {linear, log2}`, and mandatory quality gates.

Let the current verified frontier anchors sorted along `u(x)` (`x` for linear curves, `log2(x)` for context-length curves) be `[(u_1, y_1), ..., (u_k, y_k)]`. A candidate submission `P = (x', y')` wins a **🍪 cookie** and qualifies for SOTA placement iff:

1. **All Quality Gates Pass:** `rep4 <= 0.13` on every frontier, plus `nuc90 >= 0.95` on perplexity/poetry/entropy frontiers.
2. **Not Dominated or Tied:** No currently active anchor `Q` is at least as good as `P` on both axes.
3. **Strictly Beats the Piecewise-Linear Interpolation (or Extends an Outer Regime):**
   - If `u(x')` lies inside `[u_1, u_k]` between adjacent anchors `(u_i, y_i)` and `(u_{i+1}, y_{i+1})`, let
     $$y_{\text{interp}}(x') = y_i + \frac{u(x') - u_i}{u_{i+1} - u_i}\,(y_{i+1} - y_i).$$
     Then `y'` must strictly beat `y_interp(x')` under `dir_y` (`y' > y_interp` when `dir_y = max`, `y' < y_interp` when `dir_y = min`). This prevents trivial intermediate operating points that fall below simple time-sharing between existing anchors from cluttering the frontier.
   - If `u(x')` extends strictly outside `[u_1, u_k]` into an unclaimed outer regime (e.g., higher concurrency past `U = 512` beating `61,212 tok/s`, clean `1u @ 128K`, or lower BF16 PPL), passing rules (1) and (2) suffices to extend the curve.

Verify locally with zero ambiguity:
```bash
python3 scripts/check_pareto.py --frontier <frontier_key> --x <x_val> --y <y_val> --rep4 <rep4> [--nuc90 <nuc90>]
```

---

## 2. Two-Stage SOTA Placement (Modeled After Modded-NanoGPT)

Just like [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), verified breakthroughs move fast without holding up the community while hardware verification queues run:

1. **`[UNVERIFIED SOTA]` (Immediate Merge):** A pull request containing readable open-source code, a raw 1× B300 JSONL run log under `benchmarks/runs/`, and a passing `check_pareto.py` output is added immediately to the `unverified` list in `benchmarks/frontiers.json` and displayed live on the leaderboard and charts with an **`UNVERIFIED SOTA`** badge.
2. **`[VERIFIED SOTA 🍪]` (Independent Reproduction):** Once independently reproduced on 1× NVIDIA B300 (same frozen prompts, wall-clock timing, and unmodified BF16 teacher scoring), the entry promotes into `active` with a **🍪 cookie**, and any previously active points strictly dominated by it move into `dominated` (preserving full history in all CSV/JSON exports).
3. **Failed / Disqualified / OOM Runs:** Diagnostic runs that hit `rep4 > 0.13`, `nuc90 < 0.95`, or GPU OOM are logged under `failed` so contributors can export and inspect the exact failure envelope alongside successful runs.

---

## 3. Official Frontiers & Mandatory Gates

| Frontier Key | Primary Lever | X-Axis (Dir, Scale) | Y-Axis (Dir) | Mandatory Gates |
| :--- | :--- | :--- | :--- | :--- |
| `concurrency` | Concurrency | Per-user `tok/s/user` (`max`, linear) | Aggregate `tok/s` (`max`) | `rep4 <= 0.13`, independent KV blocks per user |
| `fidelity_1k` | Perplexity | Unmodified BF16 PPL (`min`, linear) | Single-user `tok/s` (`max`) | `rep4 <= 0.13`, `nuc90 >= 0.95`, 1K prompts teacher-scored by BF16 |
| `fidelity_poetry` | Perplexity | Unmodified BF16 PPL (`min`, linear) | Single-user `tok/s` (`max`) | Frozen 12 unseen poems (`engine/poetry_prompts.py`), `rep4 <= 0.13`, `nuc90 >= 0.95` |
| `context_1u` | Context Length | Context `K` tokens (`max`, `log2`) | 1-user `tok/s` (`max`) | `rep4 <= 0.13`, real committed KV context |
| `context_16u` | Context Length | Context `K` tokens (`max`, `log2`) | 16-user `tok/s/user` (`max`) | `rep4 <= 0.13`, 16 independent live KV caches |
| `context_64u` | Context Length | Context `K` tokens (`max`, `log2`) | 64-user `tok/s/user` (`max`) | `rep4 <= 0.13`, 64 independent live KV caches |
| `vram_headroom` | Secondary | Peak allocated VRAM `GB` (`min`, linear) | Aggregate `tok/s` (`max`) | `rep4 <= 0.13`, exact `torch.cuda.max_memory_allocated()` |
| `entropy` | Secondary | BF16 token entropy `nats/tok` (`max`, linear) | Clean `tok/s` (`max`) | `rep4 <= 0.13`, `nuc90 >= 0.95`, logged `bf16_H_mean` |
| `ttft_jitter` | Secondary | p99 TTFT / refill stall `ms` (`min`, linear) | Steady decode `tok/s` (`max`) | `rep4 <= 0.13`, continuous batching under prompt arrivals |

---

## 4. Hardware, Model, Timing & Anti-Gaming Policy

1. **Single GPU (`1× NVIDIA B300`):** Official ledger entries run on one NVIDIA B300 (no multi-GPU tensor/pipeline parallelism).
2. **Unmodified Base Target:** Target weights must originate from `meta-llama/Llama-3.1-8B-Instruct`. Post-training quantization (NVFP4, GPTQ, FP8, INT4/sub-byte KV compression, mixed precision), custom weight packing, and custom CUDA/Triton/PTX/CuTe-DSL kernels are encouraged — their distribution shift is measured directly on the perplexity frontiers.
3. **Allowed Auxiliary Models:** Any drafter (EAGLE, DFlash, PARD, Medusa, distilled small models, in-prompt suffix matchers) is permitted provided weights are publicly downloadable or reproducibly trainable from submitted code, everything fits inside one B300, and every emitted token is verified by the 8B target.
4. **Synchronized Wall-Clock Timing:** Measure across `torch.cuda.synchronize()` before the first timed decode round and after the final committed token, excluding one-time model load and graph warmup, and including all drafting, tree construction, verification, acceptance, repetition/n-gram blocking, KV compaction, and host sync.
5. **Automatic Disqualifications:**
   - Substituting a smaller base model or bypassing 8B verification.
   - Leaking evaluation prompts (`engine/poetry_prompts.py`, `engine/poetry_1k.json`, or held-out 1K suites) into GPTQ calibration or drafter training.
   - Cross-request response memoization or silently sharing one KV cache pointer across users (every concurrent user must read its own independent KV region).
   - Loop inflation (`rep4 > 0.13`).
   - Closed-source / non-MIT-compatible kernel binaries.

---

## 5. Submission Checklist

1. Pass local tests (`python3 engine/test_lit_cpu.py`, `PYTHONPATH=serving python3 serving/test_cpu.py`).
2. Run on 1× NVIDIA B300 and commit the raw JSONL output under `benchmarks/runs/`.
3. Confirm your point beats the interpolated frontier:
   ```bash
   python3 scripts/check_pareto.py --frontier <key> --x <x> --y <y> --rep4 <rep4> [--nuc90 <nuc90>]
   ```
4. Add your entry to `unverified` in `benchmarks/frontiers.json`, run `python3 scripts/check_pareto.py --validate`, regenerate exports & charts with `python3 scripts/export_pareto.py --format all`, and open a PR using `.github/PULL_REQUEST_TEMPLATE.md`.
