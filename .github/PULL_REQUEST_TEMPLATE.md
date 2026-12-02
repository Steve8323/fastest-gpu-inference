## Target Pareto Frontier(s)
**Primary Levers**
- [ ] `concurrency` — Per-user `tok/s/user` (max) vs. Aggregate `tok/s` (max), `U = 1..2,048+`
- [ ] `fidelity_1k` — BF16 PPL (min) vs. `tok/s` (max), 1K/1K teacher-scored (`rep4 <= 0.13`, `nuc90 >= 0.95`)
- [ ] `fidelity_poetry` — BF16 PPL (min) vs. `tok/s` (max), 12 unseen poems (`rep4 <= 0.13`, `nuc90 >= 0.95`)
- [ ] `context_1u` — Context length `K` (max, `log2`) vs. 1-user `tok/s` (max)
- [ ] `context_16u` — Context length `K` (max, `log2`) vs. 16-user `tok/s/user` (max)
- [ ] `context_64u` — Context length `K` (max, `log2`) vs. 64-user `tok/s/user` (max)

**Secondary Frontiers**
- [ ] `vram_headroom` — Peak VRAM `GB` (min) vs. aggregate `tok/s` (max)
- [ ] `entropy` — BF16 entropy `nats/tok` (max) vs. clean `tok/s` (max)
- [ ] `ttft_jitter` — p99 TTFT / refill stall `ms` (min) vs. steady decode `tok/s` (max)

## Placement Stage
- [ ] Initial **`[UNVERIFIED SOTA]`** placement (Modded-NanoGPT style — merged upon code + log + `check_pareto.py` pass; promoted to **`[VERIFIED SOTA 🍪]`** after independent 1× B300 reproduction)

## Summary of Innovation
Describe the kernel, quantization, KV compression, drafter, acceptance, or scheduling change and how it pushes beyond the interpolated frontier.

## Measured Coordinates (1× NVIDIA B300)

| Metric | Baseline (same container) | This PR | Delta |
| :--- | ---: | ---: | ---: |
| Frontier X (`x`) | | | |
| Frontier Y (`y`) | | | |
| Margin vs. Interpolated Curve (`+Δ`, `+%`) | — | | |
| Mean accepted tokens/round (`tok/r`) | | | |
| Round latency (`ms/r`) | | | |
| 4-gram repetition (`rep4`, must be `<= 0.13`) | | | |
| Unmodified BF16 teacher PPL | | | |
| `nuc90` | | | |
| Peak VRAM (`GB`) | | | |

## Automated Interpolation Checker Output
Paste the output of `python3 scripts/check_pareto.py --frontier <key> --x <x> --y <y> ...` and `python3 scripts/check_pareto.py --validate`:

```text
```

## Environment & Reproducibility
- **GPU:** 1× NVIDIA B300 (exact `torch.cuda.get_device_name(0)`)
- **CUDA / Driver / PyTorch / Triton / FlashInfer:**
- **Exact command to reproduce:**
- **Raw JSONL log path in `benchmarks/runs/`:**

## Verification Checklist
- [ ] Base weights are unmodified `meta-llama/Llama-3.1-8B-Instruct` (per `RULES.md`)
- [ ] No evaluation prompts were used in calibration, GPTQ, or drafter training
- [ ] Entry added to `unverified` in `benchmarks/frontiers.json`
- [ ] `python3 scripts/check_pareto.py --validate` exits `0`
- [ ] `python3 scripts/export_pareto.py --format all` ran cleanly (CSV/JSON/charts updated)
- [ ] Raw JSONL benchmark log committed under `benchmarks/runs/`
- [ ] (`fidelity_poetry`) Verbatim `sonnet_lighthouse` output pasted below
