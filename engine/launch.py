"""Launch pure-literature Llama-3.1-8B poetry benchmark on 1x Modal B300.
All existing Modal volumes are mounted READ-ONLY; zero modification to ~/specdec or /vol.
Rate: ~$0.00222/s (B300 + 8 CPU + 48 GB RAM). Hard cap <= 1200 s (~$2.66); Pilot 1 cap = 660 s (~$1.47).
Usage:
  SOLO_TIMEOUT=660 modal run launch.py::main --config p1 --name p1
"""
import json
import os
import time
from pathlib import Path
import modal

H = Path(__file__).parent
TIMEOUT = int(os.environ.get('SOLO_TIMEOUT', 270))
assert TIMEOUT <= 1200, 'cap would exceed $2.70'
JIT_DIR = '/tmp/solo_jit'

IMAGE_ID = os.environ.get('SOLO_IMAGE_ID', '')
if IMAGE_ID:
    image = modal.Image.from_id(IMAGE_ID)
else:
    image = (
        modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu22.04', add_python='3.11')
        .pip_install(
            'torch>=2.7.0',
            'triton>=3.3.0',
            'flashinfer-python',
            'transformers>=4.46.0',
            'safetensors',
            'accelerate',
            'numpy',
        )
    )
for f in ('solo.py', 'fast.py', 'run_gpu.py', 'splitk_fp4.py', 'prompts.py', 'poetry_prompts.py', 'poetry_1k.json', 'tvp_train.py'):
    image = image.add_local_file(H / f, f'/opt/solo/{f}')
image = image.add_local_file(H / 'tb' / 'gptq_nvfp4.py', '/opt/tb/gptq_nvfp4.py')

app = modal.App('llama8b-poetry-lit-20261201')
m8 = modal.Volume.from_name('llama31-sequential-model-cache')
mine = modal.Volume.from_name('solo-llama8b-20261112')
m1 = modal.Volume.from_name('llama-draftpair-20261106')

env = {
    'FLASHINFER_WORKSPACE_BASE': f'{JIT_DIR}/flashinfer',
    'TRITON_CACHE_DIR': f'{JIT_DIR}/triton',
    'CUDA_CACHE_PATH': f'{JIT_DIR}/cuda',
    'PYTHONPATH': '/opt/solo',
    'HF_HUB_OFFLINE': '0',
}


@app.function(
    image=image, env=env, gpu='B300', cpu=8, memory=49152, timeout=TIMEOUT,
    max_containers=1, scaledown_window=2,
    volumes={'/m8': m8.read_only(), '/m1': m1.read_only(), '/vol': mine.read_only()},
)
def go(req):
    import subprocess
    import time as _t
    t0 = _t.time()
    os.makedirs('/solo', exist_ok=True)
    for nm in os.listdir('/vol'):
        if nm not in ('cache', 'cache_multi') and not os.path.lexists(f'/solo/{nm}'):
            os.symlink(f'/vol/{nm}', f'/solo/{nm}')
    tar_used = None
    for cand in ('/vol/live_cache_v21/jit.tar', '/vol/live_cache/jit.tar'):
        if os.path.exists(cand):
            os.makedirs(JIT_DIR, exist_ok=True)
            subprocess.run(['tar', '-xf', cand, '-C', JIT_DIR], check=True)
            tar_used = cand
            break
    yield dict(stage='cache_local', tar=tar_used, secs=round(_t.time() - t0, 1))
    import run_gpu
    yield from run_gpu.run(req)


import prompts as PR
import poetry_prompts as PP

A = lambda name, fmt, mode, **kw: dict(name=name, fmt=fmt, mode=mode, **kw)
# Common pure-literature runtime flags: standard Triton fusion + Baseten host-1-round-behind pipelining;
# ALL Steven proprietary tricks OFF (mq=False, KSPLIT=0, lam=None, HEAD_FT=None).
LIT = dict(efmt='nvfp4', pipe=True, srck=64, acc2=True, fuse=True, mq=False)
CAL_OPT = [0.6, 0.5, 0.15]   # OPT-Tree / Sequoia calibrated acceptance log-prob (beta, boost, step_pen)


def cfg_p1():
    """Pilot 1: broad pure-literature screen on 12 diverse high-entropy poetry prompts (max_new=512, system=None)."""
    arms = [
        # ---- Baselines ----
        A('bf16_plain', 'bf16', 'plain', pipe=True),
        A('fp4_plain', 'nvfp4g', 'plain', pipe=True),
        A('eagle_strict', 'nvfp4g', 'spec2', drafter='eagle', total=60, depth=6, tk=10, **LIT),
        A('dflash_strict', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, **LIT),
        A('pard_strict', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, **LIT),

        # ---- DFlash (z-lab, B=10, 1-pass 9-token parallel block diffusion) + Published Acceptance Rules + OPT-Tree ----
        A('dflash_typ_tight', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.09, delta=0.30), **LIT),
        A('dflash_typ_med', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
        A('dflash_cas_15', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='cascade', gamma=0.15, p_floor=0.01, min_p=0.05), **LIT),
        A('dflash_cas_25', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='cascade', gamma=0.25, p_floor=0.01, min_p=0.05), **LIT),
        A('dflash_minp_15', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='minp', alpha=0.15), **LIT),
        A('dflash_topp_75', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='topp', p=0.75, topp_k=16, min_p=0.05), **LIT),
        # Ablations on DFlash: no OPT-Tree calibration, and pure 9-token linear chain (tk=1, M=10)
        A('dflash_typ_nocal', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, tree_cal=None,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
        A('dflash_typ_chain', 'nvfp4g', 'spec2', drafter='dflash', total=10, depth=8, tk=1, tree_cal=None,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),

        # ---- PARD-2 (AMD, 1-pass 15-token parallel 1B drafter) + Published Acceptance Rules + OPT-Tree ----
        A('pard_typ_tight', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.09, delta=0.30), **LIT),
        A('pard_typ_med', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
        A('pard_cas_20', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, tree_cal=CAL_OPT,
          lit_rule=dict(kind='cascade', gamma=0.20, p_floor=0.01, min_p=0.05), **LIT),

        # ---- EAGLE-3 (yuhuili + nebius) + Published Acceptance Rules + Deep OPT-Tree ----
        A('eagle_typ_tight', 'nvfp4g', 'spec2', drafter='eagle', total=60, depth=10, tk=5, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.09, delta=0.30), **LIT),
        A('eagle_typ_med', 'nvfp4g', 'spec2', drafter='eagle', total=60, depth=12, tk=4, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
        A('eagle_typ_nocal', 'nvfp4g', 'spec2', drafter='eagle', total=60, depth=12, tk=4, tree_cal=None,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
        A('nebius_typ_med', 'nvfp4g', 'spec2', drafter='nebius', total=60, depth=12, tk=4, tree_cal=CAL_OPT,
          lit_rule=dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05), **LIT),
    ]
    return dict(
        prompts=PP.POETRY_PROMPTS,
        prompts_1k=[],
        calib=PR.CALIB[:16],
        calib_new=128,
        calib_rounds=10,
        max_new=512,
        S=4096, SCR=128, ESCR=256,
        bks={64: 128, 128: 128},
        system=None,
        gptq_tag='et_v1',
        score=True,
        arms=arms,
    )


def cfg_p2():
    """Pilot 2: HF off-the-shelf EAGLE-3 shootout (SpecForge 1.4M / RedHatAI / jialefu) + DFlash lm[1:] fast trees +
    Speculative Cascades/Min-p/Typical frontier + SpecInfer 2-stream concurrent multi-drafter ensemble + CTRL rep_pen=1.12."""
    CAS35 = dict(kind='cascade', gamma=0.35, p_floor=0.01, min_p=0.10)
    CAS45 = dict(kind='cascade', gamma=0.45, p_floor=0.01, min_p=0.08)
    CAS55 = dict(kind='cascade', gamma=0.55, p_floor=0.01, min_p=0.08)
    MINP10 = dict(kind='minp', alpha=0.10)
    MINP08 = dict(kind='minp', alpha=0.08)
    TYP = dict(kind='typical', eps=0.09, delta=0.30, min_p=0.08)
    TOPP85 = dict(kind='topp', p=0.85, topp_k=16, min_p=0.08)
    arms = [
        # ---- Baselines (with CTRL rep_pen=1.12 for honest non-repetitive reference) ----
        A('bf16_plain_rp', 'bf16', 'plain', pipe=True, rep_pen=1.12),
        A('fp4_plain_rp', 'nvfp4g', 'plain', pipe=True, rep_pen=1.12),

        # ---- Part A: Off-the-shelf HF EAGLE-3 + BF16 drafter shootout (strict exact) ----
        A('specforge_strict', 'nvfp4g', 'spec2', drafter='specforge', total=60, depth=6, tk=10, **LIT),
        A('redhat_strict', 'nvfp4g', 'spec2', drafter='redhat', total=60, depth=6, tk=10, **LIT),
        A('jialefu_strict', 'nvfp4g', 'spec2', drafter='jialefu', total=60, depth=6, tk=10, **LIT),
        A('dflash_bf16_strict', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, **dict(LIT, efmt='bf16')),
        A('pard_bf16_strict', 'nvfp4g', 'spec2', drafter='pard', total=32, depth=14, tk=4, **dict(LIT, efmt='bf16')),

        # ---- Part B: Pushing speed way over 2500 tok/s (greedy, no rep_pen) ----
        # DFlash fast trees (lm[1:] + M=32/24) across Speculative Cascades / Min-p / Top-p / Typical
        A('dflash32_cas35', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=CAS35, **LIT),
        A('dflash32_cas45', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('dflash32_cas55', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=CAS55, **LIT),
        A('dflash32_minp10', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=MINP10, **LIT),
        A('dflash32_minp08', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=MINP08, **LIT),
        A('dflash32_topp85', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=TOPP85, **LIT),
        A('dflash24_typ', 'nvfp4g', 'spec2', drafter='dflash', total=24, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=TYP, **LIT),

        # SpecForge (1.4M) + RedHatAI + jialefu EAGLE-3 with OPT-Tree
        A('sf_cas35', 'nvfp4g', 'spec2', drafter='specforge', total=48, depth=9, tk=4, tree_cal=CAL_OPT, lit_rule=CAS35, **LIT),
        A('sf_cas45', 'nvfp4g', 'spec2', drafter='specforge', total=48, depth=12, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('sf_minp10', 'nvfp4g', 'spec2', drafter='specforge', total=48, depth=10, tk=4, tree_cal=CAL_OPT, lit_rule=MINP10, **LIT),
        A('sf_typ', 'nvfp4g', 'spec2', drafter='specforge', total=48, depth=12, tk=4, tree_cal=CAL_OPT, lit_rule=TYP, **LIT),
        A('rh_cas45', 'nvfp4g', 'spec2', drafter='redhat', total=48, depth=10, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('jf_cas45', 'nvfp4g', 'spec2', drafter='jialefu', total=48, depth=10, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),

        # PARD-2 (K=16, 1-pass) fast M=32
        A('pard32_cas45', 'nvfp4g', 'spec2', drafter='pard', total=32, depth=14, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('pard32_minp08', 'nvfp4g', 'spec2', drafter='pard', total=32, depth=14, tk=4, tree_cal=CAL_OPT, lit_rule=MINP08, **LIT),

        # ---- Part C: SpecInfer 2-stream concurrent multi-drafter ensemble (Miao et al. ASPLOS 2024) ----
        A('si_df_sf_cas45', 'nvfp4g', 'spec2', drafter='dflash', drafter2='specforge', m1=24, d1=8, tk1=4, m2=37, d2=11, tk2=4,
          tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('si_df_sf_typ', 'nvfp4g', 'spec2', drafter='dflash', drafter2='specforge', m1=24, d1=8, tk1=4, m2=37, d2=11, tk2=4,
          tree_cal=CAL_OPT, lit_rule=TYP, **LIT),
        A('si_df_pard_cas45', 'nvfp4g', 'spec2', drafter='dflash', drafter2='pard', m1=24, d1=8, tk1=4, m2=37, d2=14, tk2=4,
          tree_cal=CAL_OPT, lit_rule=CAS45, **LIT),
        A('si_df_pard_typ', 'nvfp4g', 'spec2', drafter='dflash', drafter2='pard', m1=24, d1=8, tk1=4, m2=37, d2=14, tk2=4,
          tree_cal=CAL_OPT, lit_rule=TYP, **LIT),

        # ---- Part D: Honest anti-repetition check (CTRL rep_pen=1.12 -> zero stanza loops!) ----
        A('dflash32_strict_rp', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, rep_pen=1.12, **LIT),
        A('dflash32_cas45_rp', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, rep_pen=1.12, **LIT),
        A('dflash32_minp08_rp', 'nvfp4g', 'spec2', drafter='dflash', total=32, depth=8, tk=4, tree_cal=CAL_OPT, lit_rule=MINP08, rep_pen=1.12, **LIT),
        A('sf_cas45_rp', 'nvfp4g', 'spec2', drafter='specforge', total=48, depth=11, tk=4, tree_cal=CAL_OPT, lit_rule=CAS45, rep_pen=1.12, **LIT),
        A('si_df_sf_cas45_rp', 'nvfp4g', 'spec2', drafter='dflash', drafter2='specforge', m1=24, d1=8, tk1=4, m2=37, d2=11, tk2=4,
          tree_cal=CAL_OPT, lit_rule=CAS45, rep_pen=1.12, **LIT),
        A('si_df_pard_typ_rp', 'nvfp4g', 'spec2', drafter='dflash', drafter2='pard', m1=24, d1=8, tk1=4, m2=37, d2=14, tk2=4,
          tree_cal=CAL_OPT, lit_rule=TYP, rep_pen=1.12, **LIT),
    ]
    return dict(
        prompts=PP.POETRY_PROMPTS,
        prompts_1k=[],
        calib=PR.CALIB[:12],
        calib_new=128,
        calib_rounds=10,
        max_new=512,
        S=4096, SCR=128, ESCR=256,
        bks={64: 128, 128: 128},
        system=None,
        gptq_tag='et_v1',
        hf_drafters=dict(
            specforge='lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge',
            redhat='RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3',
            jialefu='jialefu/eagle3-llama-3.1-8b-instruct',
        ),
        score=True,
        arms=arms,
    )


def cfg_p3():
    """Pilot 3: Zero-training off-the-shelf literature push combining:
      - SpecExec massively parallel trees (M=64/96/128, tk=8..12, NeurIPS 2024)
      - DDTree (DFlash block-diffusion tree, Ringel & Romano 2026) + fused k_dflash_ctx + lm[1:]
      - PARD-2 (K=16, 1-pass parallel 1B) + Nebius EAGLE-3 + OPT-Tree (Wang et al. 2025)
      - SpecInfer 2-stream collective verification (M=128, Miao et al. ASPLOS 2024)
      - Published lossy verification frontier (Speculative Cascades, AdaptiveSpec/Min-p, Medusa Typical, Nucleus Top-p 0.90)
      - Exact GPU-graph no_repeat_ngram_size=5 (Paulus et al. ICLR 2018) -> zero stanza loops!
      - Both 12 poetry prompts AND 6 x 1K literary-context poetry prompts (FlashDecoding splitk=2)
      - Plus 1 clearly-labelled reference comparison arm of Steven's solo_multi stack on the same poetry prompts."""
    CAS45 = dict(kind='cascade', gamma=0.45, p_floor=0.01, min_p=0.06)
    MINP05 = dict(kind='minp', alpha=0.05)                                # Min-p paper default (Nguyen et al. 2024 / AdaptiveSpec 2026)
    MINP03 = dict(kind='minp', alpha=0.03)
    TOPP90 = dict(kind='topp', p=0.90, topp_k=32, min_p=0.04)             # Holtzman et al. ICLR 2020 nucleus default + overshoot floor
    TYP04 = dict(kind='typical', eps=0.04, delta=0.15, min_p=0.04)        # Medusa Typical (Cai et al. ICML 2024) + overshoot floor
    TYP02 = dict(kind='typical', eps=0.02, delta=0.10, min_p=0.03)
    NG = dict(no_rep_ng=5)
    arms = [
        # ---- Baselines with no_repeat_ngram_size=5 (zero stanza loops, zero unigram distortion!) ----
        A('bf16_plain_ng5', 'bf16', 'plain', pipe=True, **NG),
        A('fp4_plain_ng5', 'nvfp4g', 'plain', pipe=True, **NG),
        A('df48_strict_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=48, depth=8, tk=6, **LIT, **NG),
        A('pard48_strict_ng5', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, **LIT, **NG),

        # ---- DFlash + DDTree + SpecExec (M=64/96/128) + fused k_dflash_ctx (non-repetitive ng5) ----
        A('df64_cas45_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=64, depth=8, tk=8, lit_rule=CAS45, **LIT, **NG),
        A('df96_cas45_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=96, depth=8, tk=10, lit_rule=CAS45, **LIT, **NG),
        A('df128_cas45_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=CAS45, **LIT, **NG),
        A('df96_minp05_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=96, depth=8, tk=10, lit_rule=MINP05, **LIT, **NG),
        A('df128_minp05_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=MINP05, **LIT, **NG),
        A('df128_minp03_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=MINP03, **LIT, **NG),
        A('df128_topp90_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=TOPP90, **LIT, **NG),
        A('df128_typ04_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=TYP04, **LIT, **NG),
        A('df128_typ02_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=TYP02, **LIT, **NG),

        # ---- PARD-2 (K=16, depth=14) + SpecExec (M=96/128) + OPT-Tree (non-repetitive ng5) ----
        A('pard96_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard', total=96, depth=14, tk=10, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard128_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard128_minp03_ng5', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=MINP03, **LIT, **NG),
        A('pard128_topp90_ng5', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=TOPP90, **LIT, **NG),
        A('pard128_typ04_ng5', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=TYP04, **LIT, **NG),
        A('pard128_typ02_ng5', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=TYP02, **LIT, **NG),

        # ---- Nebius EAGLE-3 (depth=12) + SpecExec (M=96/128) + OPT-Tree (non-repetitive ng5) ----
        A('neb96_minp05_ng5', 'nvfp4g', 'spec2', drafter='nebius', total=96, depth=12, tk=8, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('neb128_minp03_ng5', 'nvfp4g', 'spec2', drafter='nebius', total=128, depth=12, tk=8, tree_cal=CAL_OPT, lit_rule=MINP03, **LIT, **NG),
        A('neb128_topp90_ng5', 'nvfp4g', 'spec2', drafter='nebius', total=128, depth=12, tk=8, tree_cal=CAL_OPT, lit_rule=TOPP90, **LIT, **NG),

        # ---- SpecInfer M=128 (DFlash 64 + PARD-2 65, Miao et al. ASPLOS 2024) ----
        A('si128_df_pard_minp05', 'nvfp4g', 'spec2', drafter='dflash', drafter2='pard', m1=64, d1=8, tk1=8, m2=65, d2=14, tk2=8,
          tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),

        # ---- Raw greedy apples-to-apples (no ng5) + 1K literary poetry (FlashDecoding splitk=2) ----
        A('df128_minp05_raw', 'nvfp4g', 'spec2', drafter='dflash', total=128, depth=8, tk=12, lit_rule=MINP05, **LIT),
        A('pard128_minp05_raw', 'nvfp4g', 'spec2', drafter='pard', total=128, depth=14, tk=12, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),
        A('df128_minp05_1k', 'nvfp4g', 'spec2', wl='1k', drafter='dflash', total=128, depth=8, tk=12, splitk=2, split_at=640, lit_rule=MINP05, **LIT, **NG),
        A('pard128_minp05_1k', 'nvfp4g', 'spec2', wl='1k', drafter='pard', total=128, depth=14, tk=12, splitk=2, split_at=640, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),

        # ---- Clearly-labelled reference comparison: Steven's solo_multi stack on the exact same 12 poetry prompts ----
        A('ref_solo_multi_ng5', 'nvfp4g', 'spec2', drafter='eagle', total=48, depth=9, tk=6, relax=1.0, dksp=4,
          efmt='nvfp4', pipe=True, srck=64, acc2=True, fuse=True, mq=True, **NG),
    ]
    return dict(
        prompts=PP.POETRY_PROMPTS,
        prompts_1k=PP.load_poetry_1k(),
        calib=PR.CALIB[:12],
        calib_new=128,
        calib_rounds=10,
        max_new=512,
        max_new_1k=512,
        S=4096, SCR=128, ESCR=256,
        bks={64: 128, 128: 128},
        system=None,
        gptq_tag='et_v1',
        score=True,
        arms=arms,
    )


def cfg_p4():
    """Pilot 4 (~3 min, ~$0.42, warm M=48/64 ONLY - zero cold JIT compiles!):
      - Controlled A/B/C of AMD PARD-2 (parallel Llama-3.2-1B, K=16) on 36 train + 4 val strictly disjoint poetry rollouts:
          1) Off-the-shelf PARD-2
          2) PARD-2 + matched forward KL divergence (72 steps, FP32 master weights, bs=4, 0.8^k decay)
          3) PARD-2 + Baseten Labs TVP-anneal (arXiv:2611.00588, beta: 0 -> 1, T=1.0 & T=0.5, 72 steps, FP32 master weights)
      - Direct comparison vs warm DFlash M=64 (2.28 ms/r) on the exact same unseen 12 test poems (ng5 + raw)."""
    CAS45 = dict(kind='cascade', gamma=0.45, p_floor=0.01, min_p=0.06)
    MINP05 = dict(kind='minp', alpha=0.05)
    TYP04 = dict(kind='typical', eps=0.04, delta=0.15, min_p=0.04)
    NG = dict(no_rep_ng=5)
    arms = [
        # ---- Off-the-shelf PARD-2 (parallel Llama-3.2-1B, K=16, M=48 warm 2.65 ms/r) ----
        A('pard_strict_ng5', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, **LIT, **NG),
        A('pard_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard_minp05_raw', 'nvfp4g', 'spec2', drafter='pard', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),

        # ---- PARD-2 + matched forward KL divergence (FP32 AdamW, 72 steps, bs=4, 0.8^k decay) ----
        A('pard_kl_strict_ng5', 'nvfp4g', 'spec2', drafter='pard_kl', total=48, depth=14, tk=6, **LIT, **NG),
        A('pard_kl_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard_kl', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard_kl_minp05_raw', 'nvfp4g', 'spec2', drafter='pard_kl', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),

        # ---- PARD-2 + Baseten Labs TVP-anneal (arXiv:2611.00588, beta: 0 -> 1, T=1.0) ----
        A('pard_tvp_strict_ng5', 'nvfp4g', 'spec2', drafter='pard_tvp', total=48, depth=14, tk=6, **LIT, **NG),
        A('pard_tvp_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard_tvp', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard_tvp_minp05_raw', 'nvfp4g', 'spec2', drafter='pard_tvp', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),

        # ---- PARD-2 + Baseten Labs TVP-anneal (T=0.5, greedy-focused) at M=48 & warm M=64 ----
        A('pard_tvpg_strict_ng5', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=48, depth=14, tk=6, **LIT, **NG),
        A('pard_tvpg_cas45_ng5', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=CAS45, **LIT, **NG),
        A('pard_tvpg_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard_tvpg_typ04_ng5', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=TYP04, **LIT, **NG),
        A('pard_tvpg_minp05_raw', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=48, depth=14, tk=6, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),
        A('pard64_tvpg_minp05_ng5', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=64, depth=14, tk=8, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT, **NG),
        A('pard64_tvpg_minp05_raw', 'nvfp4g', 'spec2', drafter='pard_tvpg', total=64, depth=14, tk=8, tree_cal=CAL_OPT, lit_rule=MINP05, **LIT),

        # ---- Warm DFlash M=64 (2.28 ms/r, zero cold JIT!) direct comparison ----
        A('df64_minp05_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=64, depth=8, tk=8, lit_rule=MINP05, **LIT, **NG),
        A('df64_typ04_ng5', 'nvfp4g', 'spec2', drafter='dflash', total=64, depth=8, tk=8, lit_rule=TYP04, **LIT, **NG),
        A('df64_minp05_raw', 'nvfp4g', 'spec2', drafter='dflash', total=64, depth=8, tk=8, lit_rule=MINP05, **LIT),
        A('df64_typ04_raw', 'nvfp4g', 'spec2', drafter='dflash', total=64, depth=8, tk=8, lit_rule=TYP04, **LIT),
    ]
    return dict(
        prompts=PP.POETRY_PROMPTS,
        prompts_1k=[],
        calib=PR.CALIB[:4],
        calib_new=64,
        calib_rounds=5,
        max_new=512,
        S=4096, SCR=128, ESCR=256,
        bks={64: 128, 128: 128},
        system=None,
        gptq_tag='et_v1',
        skip_checks=True,
        tvp_pard=dict(
            n_prompts=36,
            n_val=4,
            max_new=280,
            variants=[
                dict(name='pard_kl', mode='kl', steps=72, lr=1.5e-5, temp=1.0, K_tr=10, batch_seqs=4, seed=0),
                dict(name='pard_tvp', mode='tvp', steps=72, lr=1.5e-5, temp=1.0, K_tr=10, batch_seqs=4, seed=0),
                dict(name='pard_tvpg', mode='tvp', steps=72, lr=1.5e-5, temp=0.5, K_tr=10, batch_seqs=4, seed=0),
            ],
        ),
        score=True,
        arms=arms,
    )


CONFIGS = dict(p1=cfg_p1, p2=cfg_p2, p3=cfg_p3, p4=cfg_p4)


@app.local_entrypoint()
def main(config: str = 'p1', name: str = 'p1'):
    req = CONFIGS[config]()
    out_dir = H / 'runs'
    out_dir.mkdir(exist_ok=True)
    log_path = out_dir / f'{name}.jsonl'
    t0 = time.time()
    cap = TIMEOUT * 0.00222
    print(f'Launching {name} (config={config}, {len(req["arms"])} arms) on 1x B300 | timeout={TIMEOUT}s, hard cap=${cap:.2f}', flush=True)
    with open(log_path, 'w') as lf:
        for rec in go.remote_gen(req):
            lf.write(json.dumps(rec) + '\n')
            lf.flush()
            st = rec.get('stage')
            if st == 'arm':
                print(f"  [{rec['t']:5.1f}s] {rec['name']:20s} | {rec['tok_s']:7.1f} tok/s | {rec['tok_per_round']:5.2f} tok/r | "
                      f"{rec['ms_per_round']:5.2f} ms/r (g={rec['graph_round_ms']:.2f}) | d3={rec['distinct3']:.3f} rep4={rec['rep4']:.3f}", flush=True)
            elif st == 'score':
                print(f"  [SCORE] {rec['arm']:20s} | BF16 PPL={rec['bf16_ppl']:5.2f} (NLL={rec['bf16_nll']:.3f}) | "
                      f"top1={rec['bf16_top1']:.3f} top5={rec['bf16_top5']:.3f} nuc90={rec['bf16_nuc90']:.3f} | "
                      f"gap={rec['bf16_gap_mean']:.3f} (p95={rec['bf16_gap_p95']:.2f}) | H={rec['bf16_H_mean']:.2f}", flush=True)
            elif st in ('start', 'cache_local', 'check_lit_kernels', 'calibrated', 'gptq_loaded', 'nvfp4_ready', 'tvp_rollouts', 'tvp_trained', 'arm_error', 'check_lit_error', 'done'):
                brief = {k: v for k, v in rec.items() if k not in ('summary', 'scores', 'texts', 'per_prompt', 'fast_ops')}
                print(f"  [{st}] {json.dumps(brief)[:320]}", flush=True)
    dt = time.time() - t0
    print(f'Done in {dt:.1f}s (~${dt * 0.00222:.2f} est) -> {log_path}', flush=True)
