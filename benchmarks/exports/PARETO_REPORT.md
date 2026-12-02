# Llama 8B Inference Pareto Benchmark — Full 3-Lever Export Report

- **Model:** `meta-llama/Llama-3.1-8B-Instruct`
- **Hardware:** `1x NVIDIA B300 (267.7 GB HBM3e, 148 SMs)`
- **Total logged runs:** `83` (`verified_sota`: 51, `unverified_sota`: 0, `dominated`: 25, `failed`/`oom`: 7)

## `concurrency` — Concurrency: 1 User to 2,048+ Users (1K Context)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `u1-peak` | 1 | 1 | — | 2,621.0 | 2,621 | 0.024 | 8.4 | NVFP4-GPTQ + M=60 speculative tree (tuned 1K/1K headline) |
| VERIFIED SOTA | `u4-ft2` | 4 | 1 | — | 2,259.0 | 9,036 | — | 9.0 | Fine-tuned EAGLE-3 ft2 head, 16-node tree (dominates U=2 and U=3) |
| VERIFIED SOTA | `u8-br3` | 8 | 1 | — | 1,610.0 | 12,880 | 0.040 | 9.7 | 16-node tree, qbu=32, 1-logit margin |
| VERIFIED SOTA | `u16-peak` | 16 | 1 | — | 1,306.0 | 20,898 | 0.051 | 11.1 | 8-node tree burst serving on 1x B300 |
| VERIFIED SOTA | `u32-spec-m8` | 32 | 1 | — | 903.4 | 28,908 | 0.051 | 14.0 | 8-node tree, depth 6, tk 2 after k_featcopy U>21 fix |
| VERIFIED SOTA | `u64-spec-m4` | 64 | 1 | — | 600.2 | 38,413 | 0.051 | 14.4 | 4-node tree, FP8 KV + Blackwell native trtllm-gen hybrid decode |
| VERIFIED SOTA | `u128-spec-m4` | 128 | 1 | — | 369.1 | 47,245 | 0.048 | 20.6 | 4-node tree, FP8 KV + hybrid decode (20.6 GB VRAM) |
| VERIFIED SOTA | `u256-spec-m4` | 256 | 1 | — | 218.3 | 55,892 | 0.045 | 32.5 | 4-node tree, FP8 KV + hybrid decode (32.5 GB VRAM) |
| VERIFIED SOTA | `u512-spec-m4` | 512 | 1 | — | 119.6 | 61,212 | 0.047 | 57.4 | Peak 1x B300 aggregate throughput: 61,212 tok/s across 512 live streams (57.4 GB VRAM) |
| dominated | `u1-bf16` | 1 | 1 | — | 285.0 | 285 | — | 16.4 | Unmodified BF16 baseline |
| dominated | `u1-exact` | 1 | 1 | — | 2,024.0 | 2,024 | — | — | Zero-margin exact match (active on fidelity, dominated on concurrency) |
| dominated | `u2-spec-ftl1` | 2 | 1 | — | 2,204.5 | 4,409 | 0.124 | 8.6 | Strictly dominated by u4-ft2 |
| dominated | `u3-br3` | 3 | 1 | — | 1,963.0 | 5,889 | — | — | Strictly dominated by u4-ft2 |
| dominated | `u32-spec-m4` | 32 | 1 | — | 818.6 | 26,195 | 0.027 | 14.0 | Dominated by u32-spec-m8 |
| dominated | `u64-spec-m4-bf16` | 64 | 1 | — | 538.0 | 34,434 | 0.027 | 19.7 | Dominated by u64-spec-m4 (FP8 KV + hyb) |
| dominated | `u64-plain` | 64 | 1 | — | 255.1 | 16,325 | 0.035 | 19.8 | Plain batched decode without speculation; 2.35x slower than M=4 speculative |
| dominated | `u128-spec-m2` | 128 | 1 | — | 280.7 | 35,936 | 0.030 | 20.5 | Dominated by u128-spec-m4 |
| dominated | `u256-spec-m2` | 256 | 1 | — | 165.3 | 42,316 | 0.028 | 32.8 | Dominated by u256-spec-m4 |
| dominated | `u512-spec-m2` | 512 | 1 | — | 92.1 | 47,150 | 0.030 | 57.2 | Dominated by u512-spec-m4 |
| dominated | `u1024-spec-m2` | 1,024 | 1 | — | 48.5 | 49,621 | 0.037 | 106.1 | 1,024 live speculative streams (106 GB VRAM); dominated on agg by u512-spec-m4 |
| dominated | `u1024-plain-bf16` | 1,024 | 1 | — | 27.5 | 28,184 | 0.011 | 186.0 | 1,024 live plain streams, 186 GB VRAM |
| dominated | `u1536-plain-fp8` | 1,536 | 1 | — | 18.0 | 27,697 | 0.053 | 142.5 | Unlocked by int64 KV stride fix; 142.5 GB VRAM |
| dominated | `u2048-plain-fp8` | 2,048 | 1 | — | 13.7 | 28,076 | 0.027 | 187.2 | Max concurrent streams reached on 1x B300 (2,048 users, 187.2 GB VRAM); dominated on agg by u512-spec-m4 |
| OOM | `u2560-plain-fp8-oom` | 2,560 | 1 | — | 0.0 | 0 | — | — | CUDA OOM: requested 220.2 GiB contiguous KV on 267.7 GiB B300 |
| OOM | `u3072-plain-fp8-oom` | 3,072 | 1 | — | 0.0 | 0 | — | — | CUDA OOM: requested 264.2 GiB contiguous KV on 267.7 GiB B300 |

## `fidelity_poetry` — Perplexity vs. Decode Speed (12 Unseen Formal Poems)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `bf16-ng5` | 1 | 1 | 1.67 | 298.9 | 299 | 0.034 | — | Unmodified BF16 reference with 5-gram loop blocker |
| VERIFIED SOTA | `pard-strict` | 1 | 1 | 2.00 | 1,231.8 | 1,232 | 0.059 | — | Zero-margin exact verification against NVFP4-GPTQ (M=48) |
| VERIFIED SOTA | `dflash-strict` | 1 | 1 | 2.02 | 1,337.8 | 1,338 | 0.051 | — | Zero-margin exact verification against NVFP4-GPTQ (M=48) |
| VERIFIED SOTA | `dflash-minp` | 1 | 1 | 2.32 | 1,805.8 | 1,806 | 0.130 | — | M=32 dynamic min-p acceptance with CTRL repetition penalty 1.12 |
| VERIFIED SOTA | `dflash-cas64` | 1 | 1 | 2.63 | 1,815.7 | 1,816 | 0.091 | — | M=64 Blackwell MMA wave limit + 18.7 us Triton ng5 blocker |
| dominated | `fp4-ng5` | 1 | 1 | 2.00 | 610.9 | 611 | 0.058 | — | Plain 4-bit decode; dominated by pard-strict at identical BF16 PPL |
| dominated | `dflash-cas128` | 1 | 1 | 2.67 | 1,370.5 | 1,370 | 0.086 | — | Past Blackwell M=64 MMA wave cliff; strictly dominated |
| FAILED GATE | `df128-raw-loop` | 1 | 1 | 1.80 | 2,446.0 | 2,446 | 0.440 | — | DISQUALIFIED: stanza loop inflation drives rep4 = 0.44 > 0.13 |
| FAILED GATE | `df128-typ02-lownuc` | 1 | 1 | 3.48 | 1,583.8 | 1,584 | 0.121 | — | DISQUALIFIED: nuc90 = 0.934 < 0.95 quality floor |

## `fidelity_1k` — Perplexity vs. Decode Speed (1K/1K BF16 Teacher-Scored Sweep)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `fid-bf16-plain` | 1 | 1 | 1.23 | 285.0 | 285 | 0.012 | 16.4 | Unmodified BF16 reference (99.37% self top-1, PPL 1.226) |
| VERIFIED SOTA | `fid-nvfp4-plain` | 1 | 1 | 1.27 | 523.0 | 523 | 0.041 | 9.8 | Plain 4-bit decode (92.06% BF16 top-1 agreement) |
| VERIFIED SOTA | `fid-spec-strict` | 1 | 1 | 1.31 | 1,879.4 | 1,879 | 0.050 | 9.3 | Zero-margin exact match to NVFP4 (91.50% BF16 agreement, nuc90=0.999) |
| VERIFIED SOTA | `fid-spec-m05` | 1 | 1 | 1.33 | 2,138.3 | 2,138 | 0.056 | 8.8 | 0.5-logit margin (88.92% BF16 agreement, nuc90=0.999) |
| VERIFIED SOTA | `fid-spec-m10` | 1 | 1 | 1.36 | 2,178.8 | 2,179 | 0.043 | 8.8 | 1.0-logit margin (88.48% BF16 agreement) |
| VERIFIED SOTA | `fid-spec-path` | 1 | 1 | 1.51 | 2,414.0 | 2,414 | 0.051 | 8.8 | Cumulative path logit-gap rule (nuc90=0.993) |
| VERIFIED SOTA | `fid-spec-m20` | 1 | 1 | 1.55 | 2,559.3 | 2,559 | 0.057 | 8.8 | 2.0-logit margin (84.08% BF16 agreement, nuc90=0.980) |
| VERIFIED SOTA | `fid-spec-m35` | 1 | 1 | 1.76 | 2,794.9 | 2,795 | 0.051 | 8.8 | Aggressive 3.5-logit margin (80.27% BF16 agreement, nuc90=0.960) |

## `context_1u` — Context Length vs. Decode Speed (1 User, 1K to 128K)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `c1u-1k` | 1 | 1 | — | 2,468.7 | 2,469 | 0.024 | 10.7 | ftl1 unified head, path rule (2.0, 1.5) |
| VERIFIED SOTA | `c1u-2k` | 1 | 2 | — | 2,020.0 | 2,020 | — | — | ftl1 unified head |
| VERIFIED SOTA | `c1u-4k` | 1 | 4 | — | 1,922.0 | 1,922 | 0.059 | 9.7 | Hybrid native decode + FP8 KV + 2K sliding draft window |
| VERIFIED SOTA | `c1u-8k` | 1 | 8 | — | 1,455.0 | 1,455 | — | — | 3.6 ms/round hybrid decode (vs 5.0 ms plain Triton) |
| VERIFIED SOTA | `c1u-32k` | 1 | 32 | — | 1,375.0 | 1,375 | 0.016 | 11.6 | 4.25 ms/round hybrid decode (vs 11.9 ms plain Triton) |
| VERIFIED SOTA | `c1u-64k` | 1 | 64 | — | 1,337.9 | 1,338 | 0.051 | 13.7 | 1,338 tok/s at 64K committed context in 13.7 GB VRAM (FP8 KV + trtllm-gen) |
| dominated | `c1u-4k-sweep` | 1 | 4 | — | 1,645.3 | 1,645 | 0.059 | 9.7 | Single-prompt sweep; dominated by c1u-4k (live16) |
| dominated | `c1u-32k-sweep` | 1 | 32 | — | 1,306.7 | 1,307 | 0.016 | 11.6 | Dominated by c1u-32k and c1u-64k |
| FAILED GATE | `c1u-16k-rep4` | 1 | 16 | — | 1,557.8 | 1,558 | 0.140 | 10.5 | DISQUALIFIED: rep4 = 0.1395 > 0.13 (needs ng5 blocker) |
| FAILED GATE | `c1u-128k-rep4` | 1 | 128 | — | 959.1 | 959 | 0.164 | 18.0 | DISQUALIFIED: reached 959 tok/s at 128K (18 GB VRAM) but rep4 = 0.1644 > 0.13 |

## `context_16u` — Context Length vs. Decode Speed (16 Concurrent Users, 1K to 128K)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `c16u-1k` | 16 | 1 | — | 1,329.0 | 21,264 | 0.051 | 11.1 | 21,264 aggregate tok/s |
| VERIFIED SOTA | `c16u-8k` | 16 | 8 | — | 1,028.6 | 16,458 | 0.070 | 18.4 | 16,458 agg tok/s; dominates earlier 4K live16 run (794/u) |
| VERIFIED SOTA | `c16u-16k` | 16 | 16 | — | 657.4 | 10,519 | 0.068 | 27.0 | 10,519 agg tok/s (27.0 GB VRAM) |
| VERIFIED SOTA | `c16u-32k` | 16 | 32 | — | 554.9 | 8,878 | 0.037 | 44.3 | 8,878 agg tok/s (44.3 GB VRAM; beats prior tr16 418/u) |
| VERIFIED SOTA | `c16u-64k` | 16 | 64 | — | 327.4 | 5,239 | 0.020 | 78.8 | 5,239 agg tok/s (78.8 GB VRAM; beats prior tr16 265/u) |
| VERIFIED SOTA | `c16u-128k` | 16 | 128 | — | 189.5 | 3,033 | 0.000 | 147.8 | 16 concurrent 128K streams (2.05M active KV tokens) in 147.8 GB VRAM |
| dominated | `c16u-4k-old` | 16 | 4 | — | 794.0 | 12,704 | — | — | Dominated by c16u-8k (1,028.6/u) |
| dominated | `c16u-32k-tr16` | 16 | 32 | — | 418.0 | 6,688 | — | — | Dominated by c16u-32k (554.9/u) |
| dominated | `c16u-64k-tr16` | 16 | 64 | — | 265.0 | 4,240 | — | — | Dominated by c16u-64k (327.4/u) |

## `context_64u` — Context Length vs. Decode Speed (64 Concurrent Users, 1K to 64K OOM Wall)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `c64u-1k` | 64 | 1 | — | 600.2 | 38,413 | 0.051 | 14.4 | 38,413 agg tok/s (14.5 GB VRAM) |
| VERIFIED SOTA | `c64u-4k` | 64 | 4 | — | 438.4 | 28,060 | 0.053 | 28.2 | 28,060 agg tok/s (28.2 GB VRAM) |
| VERIFIED SOTA | `c64u-16k` | 64 | 16 | — | 220.4 | 14,106 | 0.025 | 80.0 | 14,106 agg tok/s (80.0 GB VRAM) |
| VERIFIED SOTA | `c64u-32k` | 64 | 32 | — | 128.6 | 8,230 | 0.000 | 149.0 | 64 concurrent 32K streams (2.05M KV tokens) in 149.0 GB VRAM |
| OOM | `c64u-64k-oom` | 64 | 64 | — | 0.0 | 0 | — | — | CUDA OOM: requested 257.5 GiB FP8 KV (4.1M tokens) on 267.7 GiB B300 |

## `entropy` — Speed vs. Output Entropy (Domain Hardness)

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `ent-1k-m35` | 1 | 1 | — | 2,794.9 | 2,795 | 0.051 | — | Medium-entropy 1K prose/technical prompts |
| VERIFIED SOTA | `ent-1k-path` | 1 | 1 | — | 2,414.0 | 2,414 | 0.051 | — | Medium-entropy 1K prompts with high nucleus fidelity (nuc90=0.993) |
| VERIFIED SOTA | `ent-cas64-ng5` | 1 | 1 | — | 1,815.7 | 1,816 | 0.091 | — | 12 unseen formal poems, bf16_H_mean = 1.013 nats/tok |
| VERIFIED SOTA | `ent-cas45-rp` | 1 | 1 | — | 1,595.0 | 1,595 | 0.035 | — | 12 unseen formal poems, bf16_H_mean = 1.086 nats/tok |
| dominated | `ent-minp-rp` | 1 | 1 | — | 1,805.8 | 1,806 | 0.130 | — | Dominated by ent-cas64-ng5 on both entropy and speed |
| dominated | `ent-dflash-strict` | 1 | 1 | — | 1,337.8 | 1,338 | 0.051 | — | Active on fidelity_poetry, dominated on (entropy, speed) |

## `vram_headroom` — Decode Speed vs. Peak VRAM Footprint

| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VERIFIED SOTA | `vram-u1-spec` | 1 | 1 | — | — | 2,472 | 0.024 | — | Single-user NVFP4 + ftl1 head + 1K BF16 KV |
| VERIFIED SOTA | `vram-u4-spec` | 4 | 1 | — | — | 7,802 | 0.122 | — | 4 users in 9.0 GB VRAM |
| VERIFIED SOTA | `vram-u8-spec` | 8 | 1 | — | — | 12,544 | 0.040 | — | 8 users in 9.7 GB VRAM |
| VERIFIED SOTA | `vram-u16-spec` | 16 | 1 | — | — | 20,555 | 0.051 | — | 16 users in 11.1 GB VRAM |
| VERIFIED SOTA | `vram-u32-spec` | 32 | 1 | — | — | 28,908 | 0.051 | — | 32 users in 14.0 GB VRAM |
| VERIFIED SOTA | `vram-u64-spec` | 64 | 1 | — | — | 38,413 | 0.051 | — | 64 users with FP8 KV in only 14.5 GB VRAM |
| VERIFIED SOTA | `vram-u128-spec` | 128 | 1 | — | — | 47,245 | 0.048 | — | 128 users in 20.6 GB VRAM |
| VERIFIED SOTA | `vram-u256-spec` | 256 | 1 | — | — | 55,892 | 0.045 | — | 256 users in 32.5 GB VRAM |
| VERIFIED SOTA | `vram-u512-spec` | 512 | 1 | — | — | 61,212 | 0.047 | — | 512 users hitting 61,212 tok/s in 57.4 GB VRAM |
| dominated | `vram-u1024-spec` | 1,024 | 1 | — | — | 49,621 | 0.037 | — | Dominated by vram-u512-spec |
| dominated | `vram-u2048-plain` | 2,048 | 1 | — | — | 28,076 | 0.027 | — | Dominated on VRAM vs throughput |
