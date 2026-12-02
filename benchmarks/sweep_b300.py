"""1x NVIDIA B300 Three-Lever Pareto Baseline Sweep on Modal.

Sweeps all three primary inference levers on unmodified meta-llama/Llama-3.1-8B-Instruct
(NVFP4-GPTQ target + ftl1 fine-tuned EAGLE-3 head + fused Blackwell kernels, plus unmodified
BF16 reference and BF16 teacher-forced scoring):

  Stage A — Concurrency (U = 1 -> 2048+ users until OOM, ~1K context)
  Stage B — Context Length (L = 1K -> 128K tokens across U = 1, 16, 64 until OOM)
  Stage C — Per-Token Fidelity / Perplexity (BF16 exact -> NVFP4 plain -> strict -> relaxed
            -> intentionally over-relaxed failure point, all teacher-scored by unmodified BF16)

Every arm (frontier, dominated, gate-failed, or OOM) is streamed to:
  benchmarks/runs/pareto_baseline_b300.jsonl

Usage:
  SOLO_TIMEOUT=900 modal run benchmarks/sweep_b300.py
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
import traceback
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
SERVING = REPO / "serving"
ENGINE = REPO / "engine"

TIMEOUT = int(os.environ.get("SOLO_TIMEOUT", "900"))
assert TIMEOUT <= 1200, "Timeout cap exceeded safety limit"

IMAGE_ID = os.environ.get("SOLO_IMAGE_ID", "im-UwoK2B0T3wUgVSgoXctqt6")
if IMAGE_ID:
    image = modal.Image.from_id(IMAGE_ID)
else:
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
        .pip_install(
            "torch>=2.7.0",
            "triton>=3.3.0",
            "flashinfer-python",
            "transformers>=4.46.0",
            "safetensors",
            "accelerate",
            "numpy",
        )
    )

for fn in ("solo.py", "fast.py", "multi.py", "live.py", "prompts.py", "splitk_fp4.py", "bt.py"):
    p = SERVING / fn
    if p.exists():
        image = image.add_local_file(p, f"/opt/solo/{fn}")
if (SERVING / "tb").exists():
    image = image.add_local_dir(SERVING / "tb", "/opt/tb")
if (ENGINE / "poetry_1k.json").exists():
    image = image.add_local_file(ENGINE / "poetry_1k.json", "/opt/solo/poetry_1k.json")

app = modal.App("llama8b-pareto-sweep-b300")
m8 = modal.Volume.from_name("llama31-sequential-model-cache")
mine = modal.Volume.from_name("solo-llama8b-20261112")


def _rep4(seq: list[int]) -> float:
    if len(seq) < 4:
        return 0.0
    grams = [tuple(seq[i : i + 4]) for i in range(len(seq) - 3)]
    return round(1.0 - len(set(grams)) / len(grams), 4)


@app.function(
    image=image,
    gpu="B300",
    cpu=8,
    memory=65536,
    timeout=TIMEOUT,
    max_containers=1,
    scaledown_window=2,
    volumes={"/m8": m8.read_only(), "/solo": mine.read_only()},
    env={
        "PYTHONPATH": "/opt/solo:/opt/tb",
        "HF_HUB_OFFLINE": "1",
        "SOLO_REUSE": "0",
        "SOLO_KV_FP8": "0",
    },
)
def run_sweep(stages: str = "A,B,C"):
    t0 = time.time()
    wanted = {s.strip().upper() for s in stages.split(",") if s.strip()}

    # Import live first so FlashInfer/Triton JIT caches point at /tmp/solo_jit
    import live
    import fast
    import multi as MU
    import solo as S
    import torch
    from prompts import CALIB, LONG_TAIL, SYS_EAGLE

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    sms = torch.cuda.get_device_properties(0).multi_processor_count

    def rec(**kw):
        kw["t"] = round(time.time() - t0, 1)
        return kw

    yield rec(
        stage="start",
        gpu=gpu_name,
        vram_total_gb=vram_total_gb,
        sms=sms,
        torch=torch.__version__,
        stages=sorted(wanted),
    )

    # Restore NVFP4-GPTQ target + ftl1 EAGLE-3 head + pre-compiled JIT kernels (without allocating KV yet)
    meta = json.load(open("/solo/live_cache_v21/meta.json"))
    t4, e4, tok = live.build(dev, "/solo/live_cache_v21", kv=False)
    for W in t4.layers:
        W["down"].make_ksplit(2)
    e4.down.make_ksplit(2)
    e4.win = live.HEAD_WIN
    fast.WFULL = live.HEAD_WFULL
    EOS = set(live.EOS)

    yield rec(
        stage="built",
        build_s=round(live.LAST_BUILD.get("total_s", 0.0), 2),
        weights_gb=round(torch.cuda.memory_allocated() / 2**30, 2),
    )

    # Build diverse ~1K-token prompts from poetry_1k.json + CALIB so streams are realistic & varied
    passages = []
    if os.path.exists("/opt/solo/poetry_1k.json"):
        raw_1k = json.load(open("/opt/solo/poetry_1k.json"))
        for item in raw_1k:
            txt = item.get("text") if isinstance(item, dict) else str(item)
            if txt:
                passages.append(txt)
    if not passages:
        passages = [c + "\n\n" + CALIB[(i + 7) % len(CALIB)] for i, c in enumerate(CALIB)]

    def enc_prompt(user_text: str, system: str = SYS_EAGLE) -> list[int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user_text.strip()}]
        return list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))

    def make_prompt_len(idx: int, target_len: int) -> list[int]:
        base_q = CALIB[idx % len(CALIB)]
        body_chunks = []
        cur_idx = idx
        while len(body_chunks) < 200:
            body_chunks.append(passages[cur_idx % len(passages)])
            cur_idx += 1
            if sum(len(c) for c in body_chunks) > target_len * 5:
                break
        filler = "\n\n".join(body_chunks)
        ids = enc_prompt(filler + "\n\nQuestion: " + base_q + LONG_TAIL)
        if len(ids) > target_len:
            # Preserve exact chat header & trailing question/assistant prompt
            head_ids = ids[:48]
            tail_ids = ids[-96:]
            mid_need = max(0, target_len - len(head_ids) - len(tail_ids))
            ids = head_ids + ids[48 : 48 + mid_need] + tail_ids
        return ids

    prompts_1k = [make_prompt_len(i, 1024) for i in range(16)]
    yield rec(stage="prompts_ready", n=len(prompts_1k), lens=[len(x) for x in prompts_1k[:8]])

    def ceil128(n: int) -> int:
        return ((n + 127) // 128) * 128

    def alloc_caches(U: int, CAP: int, M: int, DW: int, use_head: bool, kv_fp8: bool):
        t4.KV = None
        t4.KV8 = None
        e4.KV = None
        if hasattr(t4, "_hyb_ws"):
            delattr(t4, "_hyb_ws")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        scr_t = max(256, ceil128(U * M))
        S_t = scr_t + U * CAP + 1
        live._finish(t4, dev, S_t, scr_t, meta["theta"], meta["scaling"])
        t4.NMAX = S_t - scr_t - 1
        kv_dt = torch.float8_e4m3fn if kv_fp8 else S.BF16
        t4.KV = torch.zeros(2, t4.L, t4.KVH, t4.S, t4.D, dtype=kv_dt, device=dev)

        if use_head:
            scr_e = max(256, ceil128(U * DW))
            S_e = scr_e + U * CAP + 1
            live._finish(e4, dev, S_e, scr_e, meta["etheta"], None)
            e4.KV = torch.zeros(2, e4.KVH, e4.S, e4.D, dtype=S.BF16, device=dev)

    def copy_kv_block(u_src: int, u_dst: int, n_tok: int, CAP: int, use_head: bool):
        b_src = t4.SCR + u_src * CAP
        b_dst = t4.SCR + u_dst * CAP
        for off in range(0, n_tok, 8192):
            end = min(off + 8192, n_tok)
            t4.KV[:, :, :, b_dst + off : b_dst + end].copy_(t4.KV[:, :, :, b_src + off : b_src + end])
        if use_head:
            eb_src = e4.SCR + u_src * CAP
            eb_dst = e4.SCR + u_dst * CAP
            for off in range(0, n_tok, 8192):
                end = min(off + 8192, n_tok)
                e4.KV[:, :, eb_dst + off : eb_dst + end].copy_(e4.KV[:, :, eb_src + off : eb_src + end])

    def prefill_chunked(eng, u: int, ids: list[int], use_head: bool):
        """Prefill arbitrarily long prompts (up to 128K) in bounded 4096-token chunks."""
        N = len(ids)
        if N <= 4096:
            eng.prefill_user(u, ids)
            return
        chunk = 4096
        eng.prefill_user(u, ids[:chunk])
        p0 = chunk
        while p0 < N:
            p1 = min(p0 + chunk, N)
            # Suffix prefill directly using MultiEngine.prefill_user_at (handles head + target!)
            if use_head:
                eng.prefill_user_at(u, ids[:p1], p0)
            else:
                pn = fast.PF_NATIVE
                fast.PF_NATIVE = False
                try:
                    R = p1 - p0
                    tb = eng.tb_host[u]
                    x = torch.tensor(ids[p0:p1], device=dev)
                    pos = torch.arange(p0, p1, device=dev)
                    spec = (pos, None, t4.SCR, 0, False, torch.full((R,), tb, dtype=torch.long, device=dev), R, 1)
                    logits, _ = t4.fwd(
                        x, pos, slice(tb + p0, tb + p1), spec, None,
                        feats=eng.feat_layers, last=torch.tensor([R - 1], device=dev),
                    )
                    root = S.OPS.pick(logits[-1:], pos[-1:], None).reshape(1)
                    eng.st[u, 0] = p1
                    eng.st[u, 1] = root[0]
                    eng.st[u, 2] = 1
                finally:
                    fast.PF_NATIVE = pn
            p0 = p1

    @torch.no_grad()
    def bench_multi_arm(
        arm_id: str,
        lever: str,
        U: int,
        ctx_k: int,
        mode: str,  # "spec" or "plain"
        M: int = 1,
        depth: int = 0,
        tk: int = 1,
        relax: float | None = 2.0,
        lam: float | None = 1.5,
        kv_fp8: bool = False,
        hyb: bool = False,
        qbu: int = 0,
        dksp: int = 0,
        ks: int = 0,
        target_steps: int = 96,
        max_new: int = 256,
        collect_outputs: bool = False,
    ):
        use_head = mode == "spec"
        CAP = ceil128(ctx_k * 1024 + max_new + 128)
        DW = max(1, depth * tk)
        eng = None
        ksp0, qbu0 = getattr(e4, "ksp", 0), fast.QBU
        try:
            alloc_caches(U, CAP, M, DW, use_head=use_head, kv_fp8=kv_fp8)
            eng = MU.MultiEngine(
                t4, e4 if use_head else None, U,
                total=M if use_head else 1,
                depth=depth if use_head else 1,
                top_k=tk if use_head else 1,
                CAP=CAP,
                relax=relax if use_head else None,
                amax=max(12, depth + 2) if use_head else 3,
                lam=lam if use_head else None,
            )
            if hyb and use_head:
                eng.enable_hyb()

            # Warmup capture using short dummy prompt on slot 0..U-1
            warm_p = prompts_1k[0][:128]
            eng.prefill_user(0, warm_p)
            for u in range(1, U):
                copy_kv_block(0, u, len(warm_p), CAP, use_head)
                eng.st[u].copy_(eng.st[0])
                if use_head:
                    a0 = u * eng.AMAX
                    eng.accF[a0 : a0 + eng.AMAX].copy_(eng.accF[: eng.AMAX])
                    eng.accT[a0 : a0 + eng.AMAX].copy_(eng.accT[: eng.AMAX])
                    eng.dpos[a0 : a0 + eng.AMAX].copy_(eng.dpos[: eng.AMAX])
                    eb_delta = u * CAP
                    eng.wsl[a0 : a0 + eng.AMAX].copy_(eng.wsl[: eng.AMAX])
                    eng.wsl[a0] = e4.SCR + eb_delta + len(warm_p) - 1
                    eng.lastidx[u] = a0
                    eng.elim[u * tk : (u + 1) * tk].copy_(eng.elim[:tk])
                    eng.epos[:, u * tk : (u + 1) * tk].copy_(eng.epos[:, :tk])

            e4.ksp = dksp if use_head else 0
            fast.QBU = qbu
            S.KSPLIT = ks
            step_fn = eng.round if use_head else eng.plain_step
            eng.capture(mode, step_fn)
            torch.cuda.synchronize()

            # Real prefill at requested context length
            prefill_mode = "direct"
            if ctx_k == 1 and U <= 16:
                arm_prompts = [prompts_1k[u % len(prompts_1k)] for u in range(U)]
                for u in range(U):
                    eng.prefill_user(u, arm_prompts[u])
            elif ctx_k == 1:
                prefill_mode = "tiled_16_distinct_kv_blocks"
                n_src = min(U, 16)
                arm_prompts = [prompts_1k[u % n_src] for u in range(U)]
                for u in range(n_src):
                    eng.prefill_user(u, arm_prompts[u])
                for u in range(n_src, U):
                    src_u = u % n_src
                    n_tok = len(arm_prompts[src_u])
                    copy_kv_block(src_u, u, n_tok, CAP, use_head)
                    eng.st[u].copy_(eng.st[src_u])
                    if use_head:
                        a_src, a_dst = src_u * eng.AMAX, u * eng.AMAX
                        eng.accF[a_dst : a_dst + eng.AMAX].copy_(eng.accF[a_src : a_src + eng.AMAX])
                        eng.accT[a_dst : a_dst + eng.AMAX].copy_(eng.accT[a_src : a_src + eng.AMAX])
                        eng.dpos[a_dst : a_dst + eng.AMAX].copy_(eng.dpos[a_src : a_src + eng.AMAX])
                        eng.wsl[a_dst : a_dst + eng.AMAX].fill_(e4.trash)
                        eng.wsl[a_dst] = e4.SCR + u * CAP + n_tok - 1
                        eng.lastidx[u] = a_dst
                        eng.elim[u * tk : (u + 1) * tk].copy_(eng.elim[src_u * tk : (src_u + 1) * tk])
                        eng.epos[:, u * tk : (u + 1) * tk].copy_(eng.epos[:, src_u * tk : (src_u + 1) * tk])
            else:
                # Long context L >= 2K
                long_len = ctx_k * 1024
                if U == 1:
                    arm_prompts = [make_prompt_len(0, long_len)]
                    prefill_chunked(eng, 0, arm_prompts[0], use_head)
                else:
                    prefill_mode = "tiled_long_kv_blocks"
                    base_ids = make_prompt_len(0, long_len)
                    arm_prompts = [base_ids] * U
                    prefill_chunked(eng, 0, base_ids, use_head)
                    for u in range(1, U):
                        copy_kv_block(0, u, len(base_ids), CAP, use_head)
                        eng.st[u].copy_(eng.st[0])
                        if use_head:
                            a_dst = u * eng.AMAX
                            eng.accF[a_dst : a_dst + eng.AMAX].copy_(eng.accF[: eng.AMAX])
                            eng.accT[a_dst : a_dst + eng.AMAX].copy_(eng.accT[: eng.AMAX])
                            eng.dpos[a_dst : a_dst + eng.AMAX].copy_(eng.dpos[: eng.AMAX])
                            eng.wsl[a_dst : a_dst + eng.AMAX].fill_(e4.trash)
                            eng.wsl[a_dst] = e4.SCR + u * CAP + len(base_ids) - 1
                            eng.lastidx[u] = a_dst
                            eng.elim[u * tk : (u + 1) * tk].copy_(eng.elim[:tk])
                            eng.epos[:, u * tk : (u + 1) * tk].copy_(eng.epos[:, :tk])

            torch.cuda.synchronize()
            step = eng.graphs[mode]

            # Warm 3 timed steps (excluded) then measure steady-state synchronized decode
            for _ in range(3):
                step()
            torch.cuda.synchronize()

            emitted = [[] for _ in range(min(U, 8))]
            total_tokens = 0
            rounds = 0
            t_start = time.perf_counter()
            while rounds < target_steps:
                step()
                o = eng.outs.tolist()
                rounds += 1
                step_toks = 0
                for u in range(U):
                    c = o[u][0]
                    step_toks += c
                    if u < len(emitted):
                        emitted[u].extend(o[u][1 : 1 + c])
                total_tokens += step_toks
                if emitted[0] and len(emitted[0]) >= max_new:
                    break
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t_start

            agg_tok_s = total_tokens / gen_s
            per_user_tok_s = agg_tok_s / U
            ms_per_round = (gen_s / rounds) * 1e3
            tok_per_round = total_tokens / (rounds * U)
            rep4_vals = [_rep4(seq) for seq in emitted if len(seq) >= 16]
            rep4_mean = round(sum(rep4_vals) / max(1, len(rep4_vals)), 4)
            peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)

            res = rec(
                stage="arm",
                id=arm_id,
                lever=lever,
                status="ok",
                users=U,
                context_k=ctx_k,
                mode=mode,
                M=M,
                depth=depth,
                tk=tk,
                relax=relax if use_head else None,
                lam=lam if use_head else None,
                kv_dtype="fp8" if kv_fp8 else "bf16",
                hyb=hyb,
                prefill_mode=prefill_mode,
                per_user_tok_s=round(per_user_tok_s, 1),
                agg_tok_s=round(agg_tok_s, 1),
                ms_per_round=round(ms_per_round, 3),
                tok_per_round=round(tok_per_round, 3),
                rounds=rounds,
                total_tokens=total_tokens,
                rep4=rep4_mean,
                peak_vram_gb=peak_gb,
            )
            if collect_outputs:
                res["_prompt_ids"] = [arm_prompts[i] for i in range(len(emitted))]
                res["_emitted"] = emitted
            return res
        except torch.cuda.OutOfMemoryError as ex:
            peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            return rec(
                stage="arm",
                id=arm_id,
                lever=lever,
                status="oom",
                users=U,
                context_k=ctx_k,
                mode=mode,
                M=M,
                kv_dtype="fp8" if kv_fp8 else "bf16",
                peak_vram_gb=peak_gb,
                error=str(ex)[:220],
            )
        except Exception as ex:
            peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            return rec(
                stage="arm",
                id=arm_id,
                lever=lever,
                status="error",
                users=U,
                context_k=ctx_k,
                mode=mode,
                M=M,
                kv_dtype="fp8" if kv_fp8 else "bf16",
                peak_vram_gb=peak_gb,
                error=repr(ex)[:260],
                tb=traceback.format_exc()[-600:],
            )
        finally:
            e4.ksp = ksp0
            fast.QBU = qbu0
            S.KSPLIT = 0
            if eng is not None:
                del eng
            t4.KV = None
            t4.KV8 = None
            e4.KV = None
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # =========================================================================
    # STAGE A — CONCURRENCY SWEEP (U = 1 -> 3072 until VRAM OOM, ~1K context)
    # =========================================================================
    if "A" in wanted:
        conc_plan = [
            # Speculative NVFP4 + ftl1 EAGLE-3 (path rule 2.0, 1.5)
            dict(arm_id="conc_u1_spec", U=1, mode="spec", M=60, depth=10, tk=6, ks=2, target_steps=110),
            dict(arm_id="conc_u2_spec", U=2, mode="spec", M=32, depth=8, tk=4, ks=2, target_steps=100),
            dict(arm_id="conc_u4_spec", U=4, mode="spec", M=16, depth=8, tk=2, ks=2, target_steps=100),
            dict(arm_id="conc_u8_spec", U=8, mode="spec", M=16, depth=8, tk=2, qbu=32, dksp=2, target_steps=90),
            dict(arm_id="conc_u16_spec", U=16, mode="spec", M=8, depth=6, tk=2, qbu=32, dksp=0, target_steps=90),
            dict(arm_id="conc_u32_spec_m8", U=32, mode="spec", M=8, depth=6, tk=2, qbu=32, dksp=0, target_steps=80),
            dict(arm_id="conc_u32_spec_m4", U=32, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, target_steps=80),
            dict(arm_id="conc_u64_spec_m4_bf16", U=64, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, target_steps=80),
            dict(arm_id="conc_u64_spec_m4_fp8", U=64, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=80),
            dict(arm_id="conc_u64_spec_m2_fp8", U=64, mode="spec", M=2, depth=1, tk=1, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=80),
            dict(arm_id="conc_u128_spec_m4_fp8", U=128, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=70),
            dict(arm_id="conc_u128_spec_m2_fp8", U=128, mode="spec", M=2, depth=1, tk=1, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=70),
            dict(arm_id="conc_u256_spec_m2_fp8", U=256, mode="spec", M=2, depth=1, tk=1, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=60),
            dict(arm_id="conc_u512_spec_m2_fp8", U=512, mode="spec", M=2, depth=1, tk=1, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=50),
            # Plain batched NVFP4 decode (pushes concurrency all the way to HBM wall!)
            dict(arm_id="conc_u32_plain", U=32, mode="plain", M=1, target_steps=120),
            dict(arm_id="conc_u64_plain", U=64, mode="plain", M=1, target_steps=120),
            dict(arm_id="conc_u128_plain", U=128, mode="plain", M=1, target_steps=110),
            dict(arm_id="conc_u256_plain", U=256, mode="plain", M=1, target_steps=100),
            dict(arm_id="conc_u512_plain", U=512, mode="plain", M=1, target_steps=90),
            dict(arm_id="conc_u768_plain_bf16", U=768, mode="plain", M=1, kv_fp8=False, target_steps=70),
            dict(arm_id="conc_u1024_plain_bf16", U=1024, mode="plain", M=1, kv_fp8=False, target_steps=60),
            dict(arm_id="conc_u1024_plain_fp8", U=1024, mode="plain", M=1, kv_fp8=True, target_steps=60),
            dict(arm_id="conc_u1536_plain_fp8", U=1536, mode="plain", M=1, kv_fp8=True, target_steps=50),
            dict(arm_id="conc_u2048_plain_fp8", U=2048, mode="plain", M=1, kv_fp8=True, target_steps=40),
            dict(arm_id="conc_u2560_plain_fp8", U=2560, mode="plain", M=1, kv_fp8=True, target_steps=30),
            dict(arm_id="conc_u3072_plain_fp8", U=3072, mode="plain", M=1, kv_fp8=True, target_steps=20),
        ]
        for cfg_a in conc_plan:
            yield bench_multi_arm(lever="concurrency", ctx_k=1, **cfg_a)

    # =========================================================================
    # STAGE B — CONTEXT LENGTH SWEEP (1K -> 128K across U = 1, 16, 64)
    # =========================================================================
    if "B" in wanted:
        ctx_plan = [
            # 1 user: 1K -> 128K
            dict(arm_id="ctx_u1_1k", U=1, ctx_k=1, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=False, hyb=False, target_steps=90),
            dict(arm_id="ctx_u1_4k", U=1, ctx_k=4, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=True, hyb=True, target_steps=80),
            dict(arm_id="ctx_u1_16k", U=1, ctx_k=16, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=True, hyb=True, target_steps=70),
            dict(arm_id="ctx_u1_32k", U=1, ctx_k=32, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=True, hyb=True, target_steps=60),
            dict(arm_id="ctx_u1_64k", U=1, ctx_k=64, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=True, hyb=True, target_steps=50),
            dict(arm_id="ctx_u1_128k", U=1, ctx_k=128, mode="spec", M=60, depth=10, tk=6, ks=2, kv_fp8=True, hyb=True, target_steps=40),
            # 16 users: 4K -> 128K
            dict(arm_id="ctx_u16_8k", U=16, ctx_k=8, mode="spec", M=12, depth=7, tk=2, qbu=32, kv_fp8=True, hyb=True, target_steps=60),
            dict(arm_id="ctx_u16_16k", U=16, ctx_k=16, mode="spec", M=12, depth=7, tk=2, qbu=32, kv_fp8=True, hyb=True, target_steps=50),
            dict(arm_id="ctx_u16_32k", U=16, ctx_k=32, mode="spec", M=12, depth=7, tk=2, qbu=32, kv_fp8=True, hyb=True, target_steps=45),
            dict(arm_id="ctx_u16_64k", U=16, ctx_k=64, mode="spec", M=12, depth=7, tk=2, qbu=32, kv_fp8=True, hyb=True, target_steps=35),
            dict(arm_id="ctx_u16_128k", U=16, ctx_k=128, mode="spec", M=12, depth=7, tk=2, qbu=32, kv_fp8=True, hyb=True, target_steps=25),
            # 64 users: 4K -> 64K (hits physical 268 GB VRAM wall at 64u x 64K!)
            dict(arm_id="ctx_u64_4k", U=64, ctx_k=4, mode="spec", M=4, depth=3, tk=2, qbu=16, kv_fp8=True, hyb=True, target_steps=50),
            dict(arm_id="ctx_u64_16k", U=64, ctx_k=16, mode="spec", M=4, depth=3, tk=2, qbu=16, kv_fp8=True, hyb=True, target_steps=40),
            dict(arm_id="ctx_u64_32k", U=64, ctx_k=32, mode="spec", M=4, depth=3, tk=2, qbu=16, kv_fp8=True, hyb=True, target_steps=30),
            dict(arm_id="ctx_u64_64k", U=64, ctx_k=64, mode="spec", M=4, depth=3, tk=2, qbu=16, kv_fp8=True, hyb=True, target_steps=20),
        ]
        for cfg_b in ctx_plan:
            yield bench_multi_arm(lever="context", **cfg_b)

    # =========================================================================
    # STAGE D — HIGH-U SPECULATIVE EXTENSIONS (256u/512u M=4, 1024u M=2, clean 1u@128K)
    # =========================================================================
    if "D" in wanted:
        extra_plan = [
            dict(arm_id="conc_u256_spec_m4_fp8", lever="concurrency", U=256, ctx_k=1, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=60),
            dict(arm_id="conc_u512_spec_m4_fp8", lever="concurrency", U=512, ctx_k=1, mode="spec", M=4, depth=3, tk=2, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=50),
            dict(arm_id="conc_u1024_spec_m2_fp8", lever="concurrency", U=1024, ctx_k=1, mode="spec", M=2, depth=1, tk=1, qbu=16, dksp=0, kv_fp8=True, hyb=True, target_steps=40),
        ]
        for cfg_d in extra_plan:
            yield bench_multi_arm(**cfg_d)

    # =========================================================================
    # STAGE C — PERPLEXITY / FIDELITY SWEEP (U = 1, 4 x 1K prompts + BF16 teacher!)
    # =========================================================================
    if "C" in wanted:
        fid_prompts = prompts_1k[:4]
        fid_plan = [
            dict(arm_id="fid_nvfp4_plain", mode="plain", M=1, depth=0, tk=1, relax=None, lam=None),
            dict(arm_id="fid_spec_strict", mode="spec", M=60, depth=10, tk=6, ks=2, relax=None, lam=None),
            dict(arm_id="fid_spec_margin05", mode="spec", M=60, depth=10, tk=6, ks=2, relax=0.5, lam=None),
            dict(arm_id="fid_spec_margin10", mode="spec", M=60, depth=10, tk=6, ks=2, relax=1.0, lam=None),
            dict(arm_id="fid_spec_path20_15", mode="spec", M=60, depth=10, tk=6, ks=2, relax=2.0, lam=1.5),
            dict(arm_id="fid_spec_margin20", mode="spec", M=60, depth=10, tk=6, ks=2, relax=2.0, lam=None),
            dict(arm_id="fid_spec_margin35", mode="spec", M=60, depth=10, tk=6, ks=2, relax=3.5, lam=None),
        ]
        fid_results = []
        for cfg_c in fid_plan:
            use_head = cfg_c["mode"] == "spec"
            CAP = 1536
            M_c = cfg_c["M"]
            d_c = cfg_c["depth"]
            tk_c = cfg_c["tk"]
            eng = None
            ksp0, qbu0 = getattr(e4, "ksp", 0), fast.QBU
            try:
                alloc_caches(1, CAP, M_c, max(1, d_c * tk_c), use_head=use_head, kv_fp8=False)
                eng = MU.MultiEngine(
                    t4, e4 if use_head else None, 1,
                    total=M_c if use_head else 1,
                    depth=d_c if use_head else 1,
                    top_k=tk_c if use_head else 1,
                    CAP=CAP,
                    relax=cfg_c["relax"] if use_head else None,
                    amax=12 if use_head else 3,
                    lam=cfg_c["lam"] if use_head else None,
                )
                eng.prefill_user(0, fid_prompts[0][:128])
                e4.ksp = 0
                fast.QBU = 0
                S.KSPLIT = cfg_c.get("ks", 0)
                eng.capture(cfg_c["mode"], eng.round if use_head else eng.plain_step)
                step = eng.graphs[cfg_c["mode"]]
                all_emitted = []
                tot_toks = 0
                tot_rounds = 0
                tot_s = 0.0
                for p_ids in fid_prompts:
                    eng.prefill_user(0, p_ids)
                    torch.cuda.synchronize()
                    seq = []
                    t_s = time.perf_counter()
                    while len(seq) < 256:
                        step()
                        o = eng.outs[0].tolist()
                        tot_rounds += 1
                        c = o[0]
                        stopped = False
                        for tk_ in o[1 : 1 + c]:
                            seq.append(tk_)
                            if tk_ in EOS or len(seq) >= 256:
                                stopped = True
                                break
                        if stopped:
                            break
                    torch.cuda.synchronize()
                    tot_s += time.perf_counter() - t_s
                    tot_toks += len(seq)
                    all_emitted.append(seq)
                rep4_vals = [_rep4(sq) for sq in all_emitted if len(sq) >= 16]
                r_c = rec(
                    stage="arm",
                    id=cfg_c["arm_id"],
                    lever="fidelity",
                    status="ok",
                    users=1,
                    context_k=1,
                    mode=cfg_c["mode"],
                    M=M_c,
                    depth=d_c,
                    tk=tk_c,
                    relax=cfg_c["relax"] if use_head else None,
                    lam=cfg_c["lam"] if use_head else None,
                    kv_dtype="bf16",
                    per_user_tok_s=round(tot_toks / tot_s, 1),
                    agg_tok_s=round(tot_toks / tot_s, 1),
                    ms_per_round=round((tot_s / tot_rounds) * 1e3, 3),
                    tok_per_round=round(tot_toks / tot_rounds, 3),
                    rounds=tot_rounds,
                    total_tokens=tot_toks,
                    rep4=round(sum(rep4_vals) / max(1, len(rep4_vals)), 4),
                    peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    _prompt_ids=fid_prompts,
                    _emitted=all_emitted,
                )
                fid_results.append(r_c)
            except Exception as ex:
                fid_results.append(rec(stage="arm", id=cfg_c["arm_id"], lever="fidelity", status="error", users=1, context_k=1, error=repr(ex)[:260]))
            finally:
                e4.ksp = ksp0
                fast.QBU = qbu0
                S.KSPLIT = 0
                if eng is not None:
                    del eng
                t4.KV = None
                e4.KV = None
                gc.collect()
                torch.cuda.empty_cache()

        # Free NVFP4 models and load unmodified BF16 Llama-3.1-8B-Instruct for reference + exact teacher scoring
        del t4, e4
        gc.collect()
        torch.cuda.empty_cache()

        from safetensors.torch import load_file
        model_dir = "/m8/llama31-8b-instruct"
        cfg_bf = json.load(open(f"{model_dir}/config.json"))
        idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))
        sd = {}
        for f in sorted(set(idx["weight_map"].values())):
            sd.update(load_file(f"{model_dir}/{f}"))
        tb = S.Target(cfg_bf, sd, dev, "bf16", 2048, 128)
        del sd
        gc.collect()
        eb = S.Engine(tb, None, 60, 7, 10)
        eb.prefill(fid_prompts[0][:128])
        eb.capture("plain", eb.plain_step)

        bf_emitted = []
        bf_toks_tot = 0
        bf_s_tot = 0.0
        for p_ids in fid_prompts:
            eb.prefill(p_ids)
            torch.cuda.synchronize()
            seq = []
            t_s = time.perf_counter()
            for _ in range(256):
                eb.graphs["plain"]()
                tk_ = int(eb.out[1])
                seq.append(tk_)
                if tk_ in EOS:
                    break
            torch.cuda.synchronize()
            bf_s_tot += time.perf_counter() - t_s
            bf_toks_tot += len(seq)
            bf_emitted.append(seq)

        rep4_bf = [_rep4(sq) for sq in bf_emitted if len(sq) >= 16]
        fid_results.insert(
            0,
            rec(
                stage="arm",
                id="fid_bf16_plain",
                lever="fidelity",
                status="ok",
                users=1,
                context_k=1,
                mode="bf16_plain",
                M=1,
                kv_dtype="bf16",
                per_user_tok_s=round(bf_toks_tot / bf_s_tot, 1),
                agg_tok_s=round(bf_toks_tot / bf_s_tot, 1),
                ms_per_round=round((bf_s_tot / bf_toks_tot) * 1e3, 3),
                tok_per_round=1.0,
                rounds=bf_toks_tot,
                total_tokens=bf_toks_tot,
                rep4=round(sum(rep4_bf) / max(1, len(rep4_bf)), 4),
                peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                _prompt_ids=fid_prompts,
                _emitted=bf_emitted,
            ),
        )

        # Teacher-force score every fidelity arm across all 4 prompts against unmodified BF16
        with torch.no_grad():
            for r in fid_results:
                p_list = r.pop("_prompt_ids", None)
                e_list = r.pop("_emitted", None)
                if r.get("status") == "ok" and p_list and e_list:
                    sum_nll = sum_top1 = sum_H = sum_nuc = 0.0
                    n_tok_scored = 0
                    for ids_p, toks_e in zip(p_list, e_list):
                        if not toks_e:
                            continue
                        lo = len(ids_p) - 1
                        full = ids_p + toks_e
                        if len(full) >= tb.S - tb.SCR - 4:
                            continue
                        logits = eb.prefill(full)[lo:-1].float()
                        o = torch.tensor(toks_e, device=dev)
                        logp = torch.log_softmax(logits, dim=-1)
                        probs = logp.exp()
                        ar_o = torch.arange(len(o), device=dev)
                        sum_nll += float((-logp[ar_o, o]).sum())
                        sum_top1 += float((logits.argmax(-1) == o).float().sum())
                        sum_H += float((-(probs * logp).sum(-1)).sum())
                        tok_p = probs[ar_o, o]
                        above = (probs > tok_p[:, None]).float() * probs
                        sum_nuc += float((above.sum(-1) < 0.90).float().sum())
                        n_tok_scored += len(o)
                    if n_tok_scored > 0:
                        nll = sum_nll / n_tok_scored
                        top1 = sum_top1 / n_tok_scored
                        r["scored_tokens"] = n_tok_scored
                        r["bf16_nll"] = round(nll, 4)
                        r["bf16_ppl"] = round(math.exp(nll), 3)
                        r["bf16_top1"] = round(top1, 4)
                        r["bf16_dev_pct"] = round((1.0 - top1) * 100.0, 2)
                        r["nuc90"] = round(sum_nuc / n_tok_scored, 4)
                        r["bf16_H_mean"] = round(sum_H / n_tok_scored, 4)
                yield r

    yield rec(stage="done", total_s=round(time.time() - t0, 1))


@app.local_entrypoint()
def main(stages: str = "A,B,C", out: str = ""):
    out_path = Path(out) if out else (REPO / "benchmarks" / "runs" / "pareto_baseline_b300.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        for rec in run_sweep.remote_gen(stages=stages):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            brief = {k: v for k, v in rec.items() if k not in ("tb", "lens")}
            print(json.dumps(brief), flush=True)
            if "tb" in rec:
                print(rec["tb"], flush=True)
    wall = time.time() - t0
    print(f"Saved {out_path} in {wall:.1f}s (~${wall * 0.00222:.2f})")
