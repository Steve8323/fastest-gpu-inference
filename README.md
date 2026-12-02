<div align="center">

# Llama 8B Inference Pareto Benchmark

**Full 3-lever Pareto frontiers for `meta-llama/Llama-3.1-8B-Instruct` on 1× NVIDIA B300 — Concurrency, Perplexity, and Context Length.**

[![Target Model](https://img.shields.io/badge/model-Llama--3.1--8B--Instruct-1A7F37?style=flat-square)](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
[![Hardware](https://img.shields.io/badge/GPU-1×_NVIDIA_B300_(268GB)-1F2328?style=flat-square)](#)
[![Single-User Peak](https://img.shields.io/badge/1u_peak-2,621_tok%2Fs-3FAE74?style=flat-square)](#lever-1-concurrency-1--2048-users)
[![Aggregate Peak](https://img.shields.io/badge/512u_peak-61,212_tok%2Fs-E5B85B?style=flat-square)](#lever-1-concurrency-1--2048-users)
[![Max Users](https://img.shields.io/badge/max_users-2,048_live_streams-0969DA?style=flat-square)](#lever-1-concurrency-1--2048-users)
[![License: MIT](https://img.shields.io/badge/license-MIT-57606A?style=flat-square)](LICENSE)

[**Interactive Curves & Blog Post**](https://stevehou.com/work/pareto-benchmark) · [**1× B300 Systems Write-up**](https://stevehou.com/work/fastest-inference) · [**Machine-Readable Ledger (`frontiers.json`)**](benchmarks/frontiers.json) · [**Full 3-Lever CSV Export**](benchmarks/exports/pareto_all_runs.csv) · [**Rules (`RULES.md`)**](RULES.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/pareto-3d-frontier-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/pareto-3d-frontier-light.png">
  <img alt="Llama 3.1 8B 3-Lever Pareto Surface on 1x NVIDIA B300" src="img/pareto-3d-frontier-dark.png" width="100%">
</picture>

---

## How This Benchmark Works

Single-number inference leaderboards collapse incompatible operating regimes into one scalar and reward relaxing whichever axis goes unmeasured. Every real deployment of an 8B model navigates **three primary physical levers** simultaneously:

1. **Concurrency (`U`)** — Simultaneous live streams sharing one GPU (`1` user at `2,621 tok/s` up to `512` speculative users at **`61,212 tok/s`** aggregate and **`2,048` plain users** at `28,077 tok/s`, hitting the 267.7 GB HBM OOM wall at `2,560` users).
2. **Per-Token Perplexity / Fidelity (`BF16 PPL`)** — Exact deviation from unmodified BF16 `Llama-3.1-8B-Instruct` under a hard anti-loop gate (`rep4 <= 0.13`, `nuc90 >= 0.95` on poetry/fidelity tracks), mapping every step from unmodified BF16 exact through NVFP4-GPTQ, zero-margin strict speculation, path-level rules, and aggressive margins.
3. **Context Length (`L`)** — Sustained per-user decode speed from `1K` to `128K` committed tokens across `U = 1`, `U = 16`, and `U = 64` concurrent streams (up to `1,338 tok/s` at `64K` for 1 user, `190 tok/s/u` at `128K` for 16 users, and `129 tok/s/u` at `32K` for 64 users before hitting OOM at `64u × 64K`).

### Beat the Interpolation → Earn a 🍪 Cookie + SOTA Placement

Modeled after [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), any submission that **strictly pushes beyond the piecewise-linear interpolation** of any active frontier (linear in `x` for Concurrency and Perplexity, linear in `log₂(x)` for Context Length) — or extends a curve into an unclaimed outer regime — earns a **🍪 cookie** and is placed onto the frontier:

- **Stage 1 — `[UNVERIFIED SOTA]` (immediate placement):** As soon as a PR includes inspectable source code, raw 1× B300 JSONL logs, and a passing `scripts/check_pareto.py` run showing strict gain above the interpolated envelope, it is merged into `benchmarks/frontiers.json` under `unverified` and displayed live on the leaderboard & charts as **`UNVERIFIED SOTA`**.
- **Stage 2 — `[VERIFIED SOTA 🍪]` (after reproduction):** Once independently reproduced on 1× NVIDIA B300, the entry promotes from `unverified` to `active` (`VERIFIED SOTA 🍪`), and any previously active points it strictly dominates move into the `dominated` archive so the entire historical record stays intact and exportable.
- **Failed gates & hardware walls are logged too:** Runs that hit `rep4 > 0.13` (loop inflation), `nuc90 < 0.95`, or GPU OOM are preserved under `failed` so everyone sees both what reached the frontier and exactly where approaches broke down.

```bash
# Validate ledger monotonicity & quality gates
python3 scripts/check_pareto.py --validate

# Test whether your candidate (x, y) beats the interpolated envelope (earns a cookie!)
python3 scripts/check_pareto.py --frontier concurrency --x 750 --y 36000 --rep4 0.06
python3 scripts/check_pareto.py --frontier fidelity_1k --x 1.40 --y 2400 --rep4 0.05 --nuc90 0.99
python3 scripts/check_pareto.py --frontier context_1u --x 16 --y 1650 --rep4 0.06

# Export ALL 3 dimensions (verified, unverified, dominated, failed/OOM) to CSV/JSON/JSONL/MD + Light/Dark PNGs
python3 scripts/export_pareto.py --format all
```

---

## Pending Unverified SOTA (Modded-NanoGPT Style)

| Frontier | ID | Coordinates `(x, y)` | Margin vs. Interp | Author | Status | PR / Log |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *None yet* | — | *Open for first community submission* | — | — | *Beat any interpolated curve → `UNVERIFIED SOTA` → 🍪* | [Submit PR](.github/PULL_REQUEST_TEMPLATE.md) |

---

## Lever 1: Concurrency (`1` → `2,048` Users)

**Axes:** Per-user decode speed `tok/s/user` (`max`, linear) vs. Aggregate throughput `tok/s` (`max`).  
Two kernel fixes in [`serving/fast.py`](serving/fast.py) unlocked our 1× B300 multi-user baseline beyond the original 16-user ceiling: removing a 64-entry state-copy cap in `k_featcopy` (which had frozen speculative acceptance past `U = 21`, lifting speculative throughput to **`61,212 tok/s`** at `U = 512`) and promoting KV cache strides to `int64` (eliminating `INT32_MAX` overflow past `2.09M` KV slots, scaling to **`2,048` live users** before hitting the 267.7 GB HBM OOM wall at `2,560` users).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/pareto-concurrency-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/pareto-concurrency-light.png">
  <img alt="Lever 1 Concurrency Pareto Frontier on 1x NVIDIA B300" src="img/pareto-concurrency-dark.png" width="100%">
</picture>

| Outcome | ID | Users (`U`) | Per-User (`tok/s/u`) | Aggregate (`tok/s`) | Mode / Tree | KV | VRAM | Log |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **VERIFIED SOTA 🍪** | `u1-peak` | 1 | **2,621.0** | **2,621** | Spec `M=60` | BF16 | 8.4 GB | [`engine/solo.py`](engine/solo.py) |
| **VERIFIED SOTA 🍪** | `u4-ft2` | 4 | **2,259.0** | **9,036** | Spec `M=16` (`ft2`) | BF16 | 9.0 GB | [`serving/live.py`](serving/live.py) |
| **VERIFIED SOTA 🍪** | `u8-br3` | 8 | **1,610.0** | **12,880** | Spec `M=16` | BF16 | 9.7 GB | [`serving/live.py`](serving/live.py) |
| **VERIFIED SOTA 🍪** | `u16-peak` | 16 | **1,306.0** | **20,898** | Spec `M=8` | BF16 | 11.1 GB | [`serving/live.py`](serving/live.py) |
| **VERIFIED SOTA 🍪** | `u32-spec-m8` | 32 | **903.4** | **28,908** | Spec `M=8` | BF16 | 14.0 GB | [`pareto_baseline_b300.jsonl`](benchmarks/runs/pareto_baseline_b300.jsonl) |
| **VERIFIED SOTA 🍪** | `u64-spec-m4` | 64 | **600.2** | **38,413** | Spec `M=4` + hyb | FP8 | 14.5 GB | [`pareto_baseline_b300.jsonl`](benchmarks/runs/pareto_baseline_b300.jsonl) |
| **VERIFIED SOTA 🍪** | `u128-spec-m4` | 128 | **369.1** | **47,245** | Spec `M=4` + hyb | FP8 | 20.6 GB | [`pareto_baseline_b300.jsonl`](benchmarks/runs/pareto_baseline_b300.jsonl) |
| **VERIFIED SOTA 🍪** | `u256-spec-m4` | 256 | **218.3** | **55,892** | Spec `M=4` + hyb | FP8 | 32.5 GB | [`pareto_baseline_b300_part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `u512-spec-m4` | 512 | **119.6** | **61,212** | Spec `M=4` + hyb | FP8 | 57.4 GB | [`pareto_baseline_b300_part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| *Dominated* | `u1024-spec-m2` | 1,024 | 48.5 | 49,621 | Spec `M=2` + hyb | FP8 | 106.1 GB | Saturated below `u512-spec-m4` |
| *Dominated* | `u1536-plain-fp8` | 1,536 | 18.0 | 27,697 | Plain `M=1` | FP8 | 142.5 GB | Unlocked by `int64` KV strides |
| *Dominated* | `u2048-plain-fp8` | 2,048 | 13.7 | 28,077 | Plain `M=1` | FP8 | 187.2 GB | Max live streams reached on 1× B300 |
| *OOM Wall* | `u2560-plain-fp8-oom` | 2,560 | — | — | Plain `M=1` | FP8 | *OOM* | Requested `220.2 GiB` KV on `267.7 GiB` GPU |
| *OOM Wall* | `u3072-plain-fp8-oom` | 3,072 | — | — | Plain `M=1` | FP8 | *OOM* | Requested `264.2 GiB` KV on `267.7 GiB` GPU |

---

## Lever 2: Per-Token Perplexity / Fidelity (`BF16 PPL` vs. Speed)

**Axes:** Unmodified BF16 teacher-forced perplexity (`min`, linear) vs. Single-user decode speed (`max`).  
Every run is scored by unmodified BF16 `meta-llama/Llama-3.1-8B-Instruct` and gated by **`rep4 <= 0.13`** and **`nuc90 >= 0.95`**. Unconstrained greedy loop-inflation runs (`2,446 tok/s`, `rep4 = 0.44`) are plotted in red and disqualified.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/pareto-fidelity-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/pareto-fidelity-light.png">
  <img alt="Lever 2 Perplexity vs Decode Speed Pareto Frontiers on 1x NVIDIA B300" src="img/pareto-fidelity-dark.png" width="100%">
</picture>

### 2A. 1K/1K Paired BF16 Teacher-Scored Sweep (`fidelity_1k`, 4 × 1K Prompts)

| Outcome | ID | BF16 PPL (`min`) | BF16 Top-1 Dev | Speed (`tok/s`) | `tok/r` | `rep4` | `nuc90` | Log |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **VERIFIED SOTA 🍪** | `fid-bf16-plain` | **1.226** | 0.63% | **285.0** | 1.00 | 0.012 | 1.000 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-nvfp4-plain` | **1.275** | 7.94% | **523.0** | 1.00 | 0.041 | 0.997 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-strict` | **1.310** | 8.50% | **1,879.4** | 5.75 | 0.050 | 0.999 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-m05` | **1.334** | 11.08% | **2,138.3** | 6.53 | 0.056 | 0.999 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-m10` | **1.356** | 11.52% | **2,178.8** | 6.65 | 0.043 | 0.997 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-path` | **1.508** | 14.21% | **2,414.0** | 7.36 | 0.051 | 0.993 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-m20` | **1.551** | 15.92% | **2,559.3** | 7.82 | 0.057 | 0.980 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |
| **VERIFIED SOTA 🍪** | `fid-spec-m35` | **1.757** | 19.73% | **2,794.9** | 8.53 | 0.051 | 0.960 | [`part2.jsonl`](benchmarks/runs/pareto_baseline_b300_part2.jsonl) |

### 2B. High-Entropy Clean Poetry (`fidelity_poetry`, 12 Unseen Strict Forms)

| Outcome | ID | BF16 PPL (`min`) | Speed (`tok/s`) | `rep4` | `nuc90` | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **VERIFIED SOTA 🍪** | `bf16-ng5` | **1.67** | **298.9** | 0.034 | 0.986 | Unmodified BF16 + 5-gram blocker ([`p3.jsonl`](benchmarks/runs/p3.jsonl)) |
| **VERIFIED SOTA 🍪** | `pard-strict` | **2.00** | **1,231.8** | 0.059 | 0.971 | Zero-margin exact NVFP4 (`M=48`, dominates plain NVFP4 at `610.9`) |
| **VERIFIED SOTA 🍪** | `dflash-strict` | **2.02** | **1,337.8** | 0.051 | 0.975 | Zero-margin exact NVFP4 (`M=48`) |
| **VERIFIED SOTA 🍪** | `dflash-minp` | **2.32** | **1,805.8** | 0.130 | 0.968 | Dynamic Min-p `0.08`, CTRL `rp=1.12` ([`p2.jsonl`](benchmarks/runs/p2.jsonl)) |
| **VERIFIED SOTA 🍪** | `dflash-cas64` | **2.63** | **1,815.7** | 0.091 | 0.951 | `M=64` Blackwell wave limit + `18.7 µs` Triton `ng5` |
| *Dominated* | `dflash-cas128` | 2.67 | 1,370.5 | 0.086 | 0.950 | Past Blackwell `M=64` MMA tile cliff |
| *Failed Gate* | `df128-raw-loop` | 1.80 | 2,446.0 | **0.440** | 0.983 | **DISQUALIFIED:** stanza loop inflation (`rep4 > 0.13`) |
| *Failed Gate* | `df128-typ02-lownuc` | 3.48 | 1,583.8 | 0.121 | **0.934** | **DISQUALIFIED:** below `nuc90 >= 0.95` quality floor |

---

## Lever 3: Context Length (`1K` → `128K` across `U = 1, 16, 64`)

**Axes:** Committed context length `K` tokens (`max`, `log₂` interpolation) vs. Sustained per-user decode speed (`max`).  
Combines `ftl1` (2K sliding draft attention window), FP8 (`e4m3`) committed KV cache, and Blackwell native `trtllm-gen` hybrid tree verification.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/pareto-context-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="img/pareto-context-light.png">
  <img alt="Lever 3 Context Length Frontier from 1K to 128K across 1, 16, and 64 Users" src="img/pareto-context-dark.png" width="100%">
</picture>

| Context (`L`) | `1` User (`context_1u`) | `16` Users (`context_16u`) | `64` Users (`context_64u`) | Notes |
| ---: | ---: | ---: | ---: | :--- |
| **1K** | **2,469 tok/s** (`10.7 GB`) | **1,329 /u** (`21.3k agg`, `11.1 GB`) | **600 /u** (`38.4k agg`, `14.5 GB`) | BF16 KV (`1u`/`16u`), FP8 KV (`64u`) |
| **2K** | **2,020 tok/s** | *interpolated* | *interpolated* | `ftl1` unified head |
| **4K** | **1,922 tok/s** (`9.7 GB`) | *dominated by 8K* | **438 /u** (`28.1k agg`, `28.2 GB`) | Hybrid FP8 native decode kicks in |
| **8K** | **1,455 tok/s** | **1,029 /u** (`16.5k agg`, `18.4 GB`) | *interpolated* | 8K 16u beats earlier 4K `live16` |
| **16K** | *Gate Fail (`1,558`, `rep4=0.14`)* | **657 /u** (`10.5k agg`, `27.0 GB`) | **220 /u** (`14.1k agg`, `80.0 GB`) | Clean `1u @ 16K` open for 🍪 |
| **32K** | **1,375 tok/s** (`11.6 GB`) | **555 /u** (`8.9k agg`, `44.3 GB`) | **129 /u** (`8.2k agg`, `149.0 GB`) | `64u × 32K = 2.05M` active KV tokens |
| **64K** | **1,338 tok/s** (`13.7 GB`) | **327 /u** (`5.2k agg`, `78.8 GB`) | **OOM Wall (`257.5 GiB`)** | Needs INT4 / compressed KV for `64u @ 64K` |
| **128K** | *Gate Fail (`959`, `rep4=0.16`)* | **190 /u** (`3.0k agg`, `147.8 GB`) | *OOM* | Clean `1u @ 128K` open for 🍪 |

---

## Exporting All Dimensions & Running the Baseline Sweep

Every measured run (successful SOTA, unverified SOTA, dominated, gate-failed, and OOM) across all frontiers is exported cleanly into standard formats under [`benchmarks/exports/`](benchmarks/exports/):

| Export Artifact | Path | Contents |
| :--- | :--- | :--- |
| **CSV Dataset** | [`benchmarks/exports/pareto_all_runs.csv`](benchmarks/exports/pareto_all_runs.csv) | All 83 measured runs (`users`, `context_k`, `bf16_ppl`, `per_user_tok_s`, `agg_tok_s`, `rep4`, `nuc90`, `peak_vram_gb`, `outcome`) |
| **JSONL Stream** | [`benchmarks/exports/pareto_all_runs.jsonl`](benchmarks/exports/pareto_all_runs.jsonl) | One JSON object per run for programmatic filtering & plotting |
| **Summary JSON** | [`benchmarks/exports/pareto_summary.json`](benchmarks/exports/pareto_summary.json) | Outcome counts + structured metadata + full record array |
| **Markdown Report** | [`benchmarks/exports/PARETO_REPORT.md`](benchmarks/exports/PARETO_REPORT.md) | Complete frontier-by-frontier human-readable audit tables |
| **Adaptive Charts** | [`img/pareto-*-{dark,light}.png`](img/) | High-DPI 3D + 2D figures in both GitHub Dark and GitHub Light palettes |

### Reproduce the 3-Lever Baseline on 1× NVIDIA B300 (Modal)

```bash
# Run the complete 3-lever sweep (Concurrency 1->3072, Context 1K->128K, BF16-scored Perplexity)
SOLO_TIMEOUT=900 modal run benchmarks/sweep_b300.py

# Validate & regenerate all exports + Light/Dark figures
python3 scripts/check_pareto.py --validate
python3 scripts/export_pareto.py --format all
```

---

## Repository Layout

```text
.
├── README.md                              # Adaptive Light/Dark Pareto frontiers, tables & submission guide
├── RULES.md                               # Formal interpolation dominance, cookie & UNVERIFIED->VERIFIED SOTA rules
├── benchmarks/
│   ├── frontiers.json                     # Canonical active, unverified, dominated & failed/OOM ledger
│   ├── sweep_b300.py                      # Reproducible 1x NVIDIA B300 3-lever baseline sweep (Modal)
│   ├── exports/                           # Exported CSV, JSONL, JSON & Markdown audit tables
│   └── runs/                              # Raw B300 JSONL logs (p1..p4b, pareto_baseline_b300*.jsonl)
├── scripts/
│   ├── check_pareto.py                    # Piecewise-linear / log2 interpolation checker & cookie verifier
│   ├── export_pareto.py                   # Multi-format 3-lever exporter & Light/Dark chart generator
│   ├── make_blog_charts.py                # Systems write-up charts (poetry, tile cliff, TVP)
│   └── make_inference_charts.py           # Wafer comparison & speedup ladder charts
├── engine/                                # Single-user B300 NVFP4-GPTQ + speculative tree & poetry/TVP suite
├── serving/                               # Multi-user concurrent engine (1->2,048 users, 1K->128K FP8 KV + hybrid decode)
├── demo_b300.py                           # Live side-by-side 1x B300 interactive web demo (Modal)
└── img/                                   # Adaptive Light & Dark publication figures
```

---

## License

MIT License — see [LICENSE](LICENSE).
