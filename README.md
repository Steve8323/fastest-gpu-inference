# Fastest GPU Inference in the World

**Synthesizing a 9.3× speedup on Llama 3.1 8B — from 283 tok/s to 2,621 tok/s on a single NVIDIA B300 GPU** (2,024 tok/s strict zero-margin exact matching; 20,898 tok/s total across 16 concurrent users).

This repository open-sources the complete single-user and multi-user B300 runtime, custom Triton & FlashInfer fused kernels, GPTQ NVFP4 quantizer, DFlash / PARD-2 / EAGLE-3 parallel drafters, GPU-resident 5-gram loop blocker, Total Variation Prefix (TVP) distillation trainer, raw B300 JSONL benchmark logs, and chart scripts behind the Leaf Labs blog post **"Fastest GPU Inference in the World"** and its appendix **"Poetry, loops, and TVP"**.

![Single-User Llama 3.1 8B Decode Speed](img/speed-vs-wafer.png)

## Cumulative Speedup on 1× NVIDIA B300

| Stage | Throughput (tok/s) | Speedup vs. 1× B300 BF16 |
| :--- | ---: | ---: |
| Standard 1× B300 BF16 (1K in / 1K out) | 283 | 1.0× |
| + NVFP4-GPTQ & Fused Kernels (1K/1K) | 554 | 2.0× |
| + Parallel Draft Strict (12 unseen poems, `ng5`) | 1,338 | 4.7× |
| + `M = 64` Tree & Cascade (12 unseen poems, `ng5`) | 1,816 | 6.4× |
| + Full Exact Stack (Mixed prompts, zero margin) | 2,024 | 7.2× |
| **+ Quality-Matched Stack (1K in / 1K out)** | **2,621** | **9.3×** |
| **16 Concurrent Users (Aggregate, 1× B300)** | **20,898** | — |

![How the 9.3x Speedup Adds Up on One B300](img/speedup-ladder.png)

---

## Key Engineering Layers

1. **4× Weight Traffic Reduction via NVFP4 + GPTQ** (`engine/tb/gptq_nvfp4.py`, `serving/tb/gptq_nvfp4.py`):
   - Quantizes all 32 transformer attention and MLP projections to native Blackwell **NVFP4** (E2M1 4-bit floats in 16-element micro-blocks with E4M3 block scales + FP32 tensor scale), shrinking weights from ~16 GB to ~4 GB while keeping embeddings, RMSNorm, and LM head in BF16.
   - Uses inverse-Hessian GPTQ error propagation on calibration activations to preserve output fidelity.
2. **Zero-Overhead Execution & Fused Triton Kernels** (`engine/fast.py`, `serving/fast.py`, `engine/splitk_fp4.py`):
   - Full speculative round (drafting, tree assembly, 8B verification, acceptance, KV-cache compaction) captured in a single static **CUDA graph**.
   - **Programmatic Dependent Launch (PDL)** enabled across Blackwell Triton kernels.
   - **Host-one-round-behind pipelining** so the CPU enqueues round `t+1` asynchronously without stalling the GPU stream.
   - Fused Triton kernels for residual-add + RMSNorm + NVFP4 quantization, SwiGLU + NVFP4 quantization, RoPE + paged KV writes + tree-masked attention, 26.6 µs DFlash context-KV writes, and an 18.7 µs GPU-resident **5-gram loop blocker**.
3. **Single-Pass Parallel Drafters & Tree Verification** (`engine/solo.py`, `serving/multi.py`):
   - Implements **DFlash** (5-layer bidirectional block-diffusion drafter), **PARD-2** (16-layer Llama-3.2-1B parallel mask drafter), and **EAGLE-3** (1-layer hidden-state head + OPT-Tree calibrated branching) on the exact same B300 runtime, plus concurrent two-stream SpecInfer testing.
4. **Respecting Blackwell's 64-Row MMA Tile Cliff**:
   - Sweeping tree budget `M` from 10 to 128 shows FlashInfer's NVFP4 MMA and tree-attention kernels tile in 64-row waves. Staying at `M ≤ 64` adds only +0.23 ms (`2.10 → 2.33 ms`), whereas `M = 96/128` spills into a second wave (`+0.74–0.83 ms`, cutting net tok/s by 25%).
5. **High-Entropy Poetry Stress-Testing & TVP Distillation** (`engine/poetry_prompts.py`, `engine/tvp_train.py`):
   - Benchmarks 12 unseen formal poems (512 tokens each, teacher-scored by unmodified BF16 Llama 3.1 8B) to expose raw-greedy repetition inflation (`rep4 = 0.44–0.48`) and measure clean non-repetitive throughput (`rep4 ≤ 0.13`, up to **1,816 tok/s**).
   - Evaluates **Total Variation Prefix (TVP)** vs. matched forward KL distillation on 1B PARD-2 (+31.8% held-out TV overlap).

![Blackwell 64-Row Tile Cliff](img/b300-tile-cliff.png)
![Clean Poetry Frontier vs Raw Greedy Loop Inflation](img/poetry-pareto.png)
![TVP vs Forward KL Distillation](img/tvp-vs-kl.png)

---

## Clean Poetry Benchmark (12 Unseen Forms, 1× B300, `rep4 ≤ 0.13`)

| Config | `M` | tok/s | tok/r | ms/r | `rep4` | BF16 PPL | `nuc90` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 Plain (`ng5`) | 1 | 298.9 | 1.00 | 3.35 | 0.034 | 1.67 | 0.986 |
| NVFP4-GPTQ Plain (`ng5`) | 1 | 610.9 | 1.00 | 1.64 | 0.058 | 2.00 | 0.974 |
| PARD-2 Strict (`ng5`) | 48 | 1,231.8 | 3.26 | 2.65 | 0.059 | 2.00 | 0.971 |
| DFlash Strict (`ng5`) | 48 | 1,337.8 | 3.03 | 2.27 | 0.051 | 2.02 | 0.975 |
| PARD-2 Typical (`ng5`) | 48 | 1,674.0 | 4.45 | 2.66 | 0.091 | — | — |
| **DFlash Min-p 0.08 (`rp=1.12`)** | **32** | **1,805.8** | **4.02** | **2.23** | **0.130** | **2.32** | **0.968** |
| **DFlash Cascade 0.45 (`ng5`)** | **64** | **1,815.7** | **4.23** | **2.33** | **0.091** | **2.63** | **0.951** |
| DFlash Cascade (past tile cliff) | 128 | 1,370.5 | 4.39 | 3.20 | 0.086 | 2.67 | 0.950 |

---

## Repository Layout

```text
.
├── engine/                     # Single-user B300 runtime, drafters, poetry & TVP benchmarks
│   ├── solo.py                 # Core NVFP4-GPTQ + CUDA-graph speculative tree runtime
│   ├── fast.py                 # Custom Triton & FlashInfer fused kernels (PDL, RoPE+KV+Attn, ng5, DFlash KV)
│   ├── splitk_fp4.py           # Split-K NVFP4 GEMV/GEMM kernel
│   ├── tb/gptq_nvfp4.py        # Inverse-Hessian GPTQ NVFP4 quantizer
│   ├── run_gpu.py              # End-to-end B300 benchmark suite
│   ├── launch.py               # Modal B300 runner
│   ├── tvp_train.py            # TVP vs. forward KL distillation trainer for 1B PARD-2
│   ├── prompts.py              # Mixed & 1K/1K evaluation prompts
│   ├── poetry_prompts.py       # 12 unseen formal poems + 40-poem TVP split
│   ├── poetry_1k.json          # 1K-token literary context prompts
│   └── test_lit_cpu.py         # CPU unit tests (tree ops, acceptance rules, 5-gram blocker, TVP)
├── serving/                    # Multi-user concurrent B300 engine (1–16 users, up to 20,898 tok/s)
│   ├── solo.py                 # Batched-ready target & EAGLE-3 drafter runtime
│   ├── fast.py                 # Multi-user fused Triton & FlashInfer kernels + FP8 long-context KV cache
│   ├── multi.py                # MultiEngine & CUDA-graph Prefiller across U concurrent users
│   ├── live.py                 # LiveServer with tiered user-slot engines, prefix reuse & pipelining
│   ├── bt.py                   # Adaptive draft depth & host-1-round-behind pipelining helpers
│   ├── cotrain.py              # EAGLE-3 head co-training / fine-tuning against NVFP4-GPTQ target
│   ├── cotrain_live.py         # Live co-training harness
│   ├── ft_head.py              # Fine-tuned EAGLE-3 head loader
│   ├── run_gpu.py              # Multi-user B300 benchmark harness
│   ├── launch.py               # Modal B300 multi-user launcher
│   ├── tb/                     # GPTQ NVFP4, twobox, and KV compression helpers
│   └── test_*.py               # CPU unit tests for solo, multi-user, and head fine-tuning
├── benchmarks/
│   └── runs/                   # Raw measured B300 JSONL benchmark outputs (p1..p4b)
├── scripts/
│   ├── make_inference_charts.py # Reproduces speed-vs-wafer.png & speedup-ladder.png
│   └── make_blog_charts.py      # Reproduces b300-tile-cliff.png, poetry-pareto.png, tvp-vs-kl.png
└── img/                        # Publication figures
```

---

## Quick Start

### 1. Run CPU Unit Tests Locally
No GPU required — tests verify tree bookkeeping, acceptance rules (Cascade, Min-p, Medusa Typical, Nucleus), the 5-gram loop blocker, multi-user slot layouts, and TVP loss calculations:

```bash
pip install torch numpy
python3 engine/test_lit_cpu.py
PYTHONPATH=serving python3 serving/test_cpu.py
PYTHONPATH=serving python3 serving/test_multi.py
```

### 2. Run B300 Benchmarks on Modal
Requires [Modal](https://modal.com) with access to NVIDIA B300 GPUs and cached Llama-3.1-8B-Instruct / drafter weights in Modal volumes:

```bash
# Single-user poetry, tile-cliff, and TVP suite
cd engine
SOLO_TIMEOUT=660 modal run launch.py::main --config p1 --name p1
SOLO_TIMEOUT=900 modal run launch.py::main --config p2 --name p2
SOLO_TIMEOUT=900 modal run launch.py::main --config p3 --name p3
SOLO_TIMEOUT=900 modal run launch.py::main --config p4 --name p4

# Multi-user concurrent serving benchmarks (1–16 users)
cd ../serving
SOLO_TIMEOUT=700 modal run launch.py::main --config m1 --name m1
```

### 3. Run the Live Interactive B300 Demo
Launch the real-time side-by-side web demo (Leaf Labs 1× B300 vs. standard BF16 Llama 3.1 8B on the exact same GPU, plus Instant Chat and a 16-user concurrent burst test):

```bash
modal serve demo_b300.py
```

### 4. Regenerate Figures

```bash
python3 scripts/make_inference_charts.py
python3 scripts/make_blog_charts.py
```

---

## References

- **GPTQ**: Frantar et al., *Accurate Post-Training Quantization for Generative Pre-trained Transformers* ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323))
- **DFlash**: *Block-Diffusion Speculative Drafting* ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036))
- **PARD-2**: *Parallel Draft Model for Speculative Decoding* ([arXiv:2504.18583](https://arxiv.org/abs/2504.18583))
- **EAGLE-3**: Li et al., *Scaling up Inference Acceleration of Large Language Models by Training-Time Test* ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840))
- **OPT-Tree**: Wang et al., *Speculative Decoding with Adaptive Draft Tree Structure* ([arXiv:2406.16276](https://arxiv.org/abs/2406.16276))
- **SpecExec**: Svirschevski et al., *Massively Parallel Speculative Decoding for Interactive LLM Inference* ([arXiv:2406.02532](https://arxiv.org/abs/2406.02532))
- **SpecInfer**: Miao et al., *Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference* ([arXiv:2305.09781](https://arxiv.org/abs/2305.09781))
- **Speculative Cascades**: Narasimhan et al. ([arXiv:2405.19261](https://arxiv.org/abs/2405.19261))
- **Min-p**: Nguyen et al. ([arXiv:2407.01082](https://arxiv.org/abs/2407.01082))
- **Medusa Typical**: Cai et al. ([arXiv:2401.10774](https://arxiv.org/abs/2401.10774))
- **Total Variation Prefix (TVP)**: Baseten ([arXiv:2611.00588](https://arxiv.org/abs/2611.00588))

## License

MIT License — see [LICENSE](LICENSE).
