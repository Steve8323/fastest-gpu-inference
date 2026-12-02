"""Live 1x NVIDIA B300 Interactive Demo on Modal.

Runs REAL Llama 3.1 8B on ONE NVIDIA B300 GPU:
  - Leaf Labs NVFP4-GPTQ + CUDA Graph + PDL + Fused Triton + Fine-Tuned EAGLE-3
    (both Quality-Matched ~2,500-2,650+ tok/s AND Strict Zero-Margin Exact ~2,000 tok/s)
  - Standard Unmodified BF16 Llama 3.1 8B baseline (~283-301 tok/s) on the EXACT SAME GPU
  - 16-User Concurrent Burst mode (~16,000-20,898 tok/s aggregate on 1 GPU)

Usage:
  modal serve demo_b300.py
"""
import copy
import json
import os
import queue
import threading
import time
from pathlib import Path

import modal

H = Path(__file__).resolve().parent
SERVING = H / 'serving'

IMAGE_ID = os.environ.get('SOLO_IMAGE_ID', 'im-UwoK2B0T3wUgVSgoXctqt6')
if IMAGE_ID:
    image = modal.Image.from_id(IMAGE_ID).pip_install('fastapi==0.115.6')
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
            'fastapi==0.115.6',
        )
    )

for f in ('solo.py', 'fast.py', 'multi.py', 'live.py', 'prompts.py', 'splitk_fp4.py', 'bt.py'):
    if (SERVING / f).exists():
        image = image.add_local_file(SERVING / f, f'/opt/solo/{f}')
if (SERVING / 'tb').exists():
    image = image.add_local_dir(SERVING / 'tb', '/opt/tb')
image = image.add_local_file(H / 'demo_ui.html', '/opt/demo_ui.html')

app = modal.App('fastest-gpu-live-demo')
m8 = modal.Volume.from_name('llama31-sequential-model-cache')
mine = modal.Volume.from_name('solo-llama8b-20261112')

BURST_PROMPTS = [
    'Explain how CUDA graphs reduce kernel launch overhead in LLM decode loops.',
    'Write a concise Python implementation of Dijkstra\'s shortest path algorithm.',
    'Summarize the key differences between HBM3e and on-chip SRAM for AI inference.',
    'Write a Petrarchan sonnet about a lighthouse in a November storm.',
    'Explain speculative decoding and why verification trees multiply throughput.',
    'Write a clean Rust function implementing a lock-free ring buffer.',
    'Compare FP8, NVFP4, and BF16 numerical formats on NVIDIA Blackwell.',
    'Explain how rotary positional embeddings (RoPE) encode relative positions.',
    'Write a short essay on why single-user token speed matters for coding agents.',
    'Describe how inverse-Hessian GPTQ quantization minimizes layer output error.',
    'Explain Programmatic Dependent Launch (PDL) on Blackwell GPUs.',
    'Write a Python async generator for Server-Sent Events streaming.',
    'Compare attention memory complexity across GQA, MQA, and MHA.',
    'Write a brief history of the bicycle from 1817 to modern carbon frames.',
    'Explain why batch-1 transformer decode is memory-bandwidth bound.',
    'Write a clean C implementation of a hash table with linear probing.',
]


def _load_bf16_sd(path):
    from safetensors.torch import load_file
    idx = json.load(open(f'{path}/model.safetensors.index.json'))
    sd = {}
    for fn in sorted(set(idx['weight_map'].values())):
        sd.update(load_file(f'{path}/{fn}'))
    return sd


@app.cls(
    image=image,
    gpu='B300',
    cpu=8,
    memory=49152,
    timeout=900,
    scaledown_window=300,
    max_containers=1,
    volumes={'/m8': m8.read_only(), '/solo': mine.read_only()},
    env={'PYTHONPATH': '/opt/solo:/opt/tb', 'HF_HUB_OFFLINE': '1', 'SOLO_REUSE': '0'},
)
@modal.concurrent(max_inputs=16)
class B300Demo:
    @modal.enter()
    def boot(self):
        t0 = time.time()
        # Import live FIRST so FLASHINFER_WORKSPACE_BASE / TRITON_CACHE_DIR point at /tmp/solo_jit
        import live
        import torch
        import solo as S

        self.torch = torch
        self.S = S
        self.live = live
        self.dev = torch.device('cuda')
        self.gpu_name = torch.cuda.get_device_name(0)
        self.vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        self.lock = threading.Lock()

        # 1. Restore Leaf Labs NVFP4-GPTQ Llama 3.1 8B + fine-tuned EAGLE-3 head + JIT kernels
        t4, e4, tok = live.build(self.dev, '/solo/live_cache_v21')
        self.tok = tok

        # 2. Fast Quality-Matched LiveServer (Tier 1 single-user + Tier 16 concurrent burst)
        tiers_fast = {
            1: (60, 10, 6, dict(ks=2)),
            16: (8, 6, 2, dict(qbu=32, dksp=0)),
        }
        self.srv_fast = live.LiveServer(
            t4, e4, tok,
            tiers=tiers_fast,
            relax=1.0,
            long_at=0,
            kv8=False,
            pf_boot=1536,
        )
        self.srv_fast._pf_todo = []
        self.srv_fast._spf_todo = []

        # 3. Strict Zero-Margin Exact LiveServer (shares read-only 4-bit weights, tiny dedicated KV cache)
        t_ex = copy.copy(t4)
        e_ex = copy.copy(e4)
        ex_cap = 4096
        ex_stot = live.SCR + 2 * ex_cap + 1
        ex_estot = live.ESCR + ex_cap + 1
        meta = json.load(open('/solo/live_cache_v21/meta.json'))
        live._finish(t_ex, self.dev, ex_stot, live.SCR, meta['theta'], meta['scaling'])
        t_ex.NMAX = ex_stot - live.SCR - 1
        live._finish(e_ex, self.dev, ex_estot, live.ESCR, meta['etheta'], None)
        t_ex.KV = torch.zeros(2, t_ex.L, t_ex.KVH, t_ex.S, t_ex.D, dtype=S.BF16, device=self.dev)
        e_ex.KV = torch.zeros(2, e_ex.KVH, e_ex.S, e_ex.D, dtype=S.BF16, device=self.dev)
        t_ex.KV8 = None
        self.srv_exact = live.LiveServer(
            t_ex, e_ex, tok,
            tiers={1: (60, 10, 6, dict(ks=2))},
            CAP=ex_cap,
            region=ex_cap,
            relax=None,
            long_at=0,
            kv8=False,
            pf_boot=1536,
        )
        self.srv_exact._pf_todo = []
        self.srv_exact._spf_todo = []

        # 4. Standard Unmodified BF16 Llama 3.1 8B on the EXACT SAME GPU (~16.5 GB VRAM)
        mpath = '/m8/llama31-8b-instruct'
        cfg = json.load(open(f'{mpath}/config.json'))
        sd = _load_bf16_sd(mpath)
        tb = S.Target(cfg, sd, self.dev, 'bf16', 4096, 128)
        del sd
        self.e_bf16 = S.Engine(tb, None, 60, 7, 10)
        # Warm & capture BF16 plain step into a CUDA graph (fair fast baseline ~283-301 tok/s)
        wids = self.srv_fast._encode([dict(role='user', content='Hello!')])
        self.e_bf16.prefill(wids)
        self.e_bf16.capture('plain', self.e_bf16.plain_step)
        torch.cuda.synchronize()

        # Start LiveServer worker threads ONLY AFTER all CUDA graph captures are complete
        self._stop_fast = threading.Event()
        self._th_fast = threading.Thread(target=self.srv_fast.run, args=(self._stop_fast,), daemon=True)
        self._th_fast.start()
        self._stop_exact = threading.Event()
        self._th_exact = threading.Thread(target=self.srv_exact.run, args=(self._stop_exact,), daemon=True)
        self._th_exact.start()

        # Warm all 3 paths sequentially so the very first click hits peak speed
        for srv in (self.srv_fast, self.srv_exact):
            j = srv.submit([dict(role='user', content='Count to five.')], max_new=16)
            while True:
                k, _ = j.q.get(timeout=60)
                if k in ('done', 'error'):
                    break
        torch.cuda.synchronize()
        self.boot_s = round(time.time() - t0, 1)
        print(f'[B300Demo] Ready on {self.gpu_name} ({self.vram_gb} GB) in {self.boot_s}s', flush=True)

    def _run_leaf_stream(self, srv, prompt, max_new, arm_name='leaf'):
        """Submit to LiveServer and yield SSE events with true B300 wall-clock timing."""
        yield dict(type='start', arm=arm_name)
        job = srv.submit([dict(role='user', content=prompt)], max_new=max_new)
        t_first = None
        emitted_tokens = 0
        while True:
            k, v = job.q.get(timeout=120)
            if k == 'text':
                now = time.perf_counter()
                if t_first is None:
                    t_first = job.t_first or now
                emitted_tokens = len(job.tokens)
                dt = max(now - t_first, 1e-4)
                yield dict(
                    type='chunk',
                    arm=arm_name,
                    text=v,
                    tokens=emitted_tokens,
                    t_ms=round(dt * 1000.0, 2),
                    tok_s=round(emitted_tokens / dt, 1),
                )
            elif k == 'done':
                yield dict(
                    type='arm_done' if arm_name else 'done',
                    arm=arm_name,
                    tokens=v['tokens'],
                    decode_s=round(v['decode_s'], 4),
                    prefill_s=round(v['prefill_s'], 4),
                    tok_s=round(v['tok_s'], 1),
                    prompt_tokens=v['prompt_tokens'],
                )
                break
            elif k == 'error':
                yield dict(type='error', arm=arm_name, error=str(v))
                break

    def _run_bf16_stream(self, prompt, max_new):
        """Run standard unmodified BF16 Llama 3.1 8B on the exact same B300 GPU."""
        torch = self.torch
        e = self.e_bf16
        eos = set(self.live.EOS)
        ids = self.srv_fast._encode([dict(role='user', content=prompt)])
        if len(ids) + max_new + 16 >= e.t.NMAX:
            max_new = max(64, e.t.NMAX - len(ids) - 16)

        yield dict(type='start', arm='bf16')
        torch.cuda.synchronize()
        t_pf0 = time.perf_counter()
        with torch.no_grad():
            e.prefill(ids)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t_pf0

            step = e.graphs['plain']
            toks = []
            prev_text = ''
            t_start = time.perf_counter()
            last_emit_t = t_start

            for i in range(max_new):
                step()
                tok_id = int(e.out[1].item())
                toks.append(tok_id)
                is_eos = tok_id in eos
                now = time.perf_counter()
                # Emit every 4 tokens (~13 ms) or on finish so UI updates smoothly at 60fps without HTTP overhead
                if is_eos or i == max_new - 1 or len(toks) % 4 == 0 or (now - last_emit_t) >= 0.016:
                    full_text = self.tok.decode(toks, skip_special_tokens=True)
                    if full_text.endswith('\ufffd') and not (is_eos or i == max_new - 1):
                        continue
                    delta = full_text[len(prev_text):]
                    if delta:
                        prev_text = full_text
                        dt = max(now - t_start, 1e-4)
                        yield dict(
                            type='chunk',
                            arm='bf16',
                            text=delta,
                            tokens=len(toks),
                            t_ms=round(dt * 1000.0, 2),
                            tok_s=round(len(toks) / dt, 1),
                        )
                        last_emit_t = now
                if is_eos:
                    break

            torch.cuda.synchronize()
            decode_s = max(time.perf_counter() - t_start, 1e-4)

        yield dict(
            type='arm_done',
            arm='bf16',
            tokens=len(toks),
            decode_s=round(decode_s, 4),
            prefill_s=round(prefill_s, 4),
            tok_s=round(len(toks) / decode_s, 1),
            prompt_tokens=len(ids),
        )

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, Request
        from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

        api = FastAPI()
        html = Path('/opt/demo_ui.html').read_text()

        @api.get('/')
        def index():
            return HTMLResponse(html)

        @api.get('/api/status')
        def status():
            return JSONResponse(dict(
                gpu=self.gpu_name,
                vram_gb=self.vram_gb,
                boot_s=self.boot_s,
                status='ready',
            ))

        @api.post('/api/race')
        async def race(req: Request):
            body = await req.json()
            prompt = str(body.get('prompt', '')).strip()
            mode = body.get('mode', 'fast')
            max_new = max(32, min(1200, int(body.get('max_new', 1000))))
            srv = self.srv_exact if mode == 'exact' else self.srv_fast

            def gen():
                with self.lock:
                    for ev in self._run_leaf_stream(srv, prompt, max_new, arm_name='leaf'):
                        yield f'data: {json.dumps(ev)}\n\n'
                    for ev in self._run_bf16_stream(prompt, max_new):
                        yield f'data: {json.dumps(ev)}\n\n'

            return StreamingResponse(gen(), media_type='text/event-stream')

        @api.post('/api/chat')
        async def chat(req: Request):
            body = await req.json()
            prompt = str(body.get('prompt', '')).strip()
            mode = body.get('mode', 'fast')
            max_new = max(32, min(1200, int(body.get('max_new', 768))))
            srv = self.srv_exact if mode == 'exact' else self.srv_fast

            def gen():
                with self.lock:
                    for ev in self._run_leaf_stream(srv, prompt, max_new, arm_name='leaf'):
                        if ev['type'] == 'arm_done':
                            ev['type'] = 'done'
                        yield f'data: {json.dumps(ev)}\n\n'

            return StreamingResponse(gen(), media_type='text/event-stream')

        @api.post('/api/burst16')
        async def burst16(req: Request):
            body = await req.json()
            max_new = max(64, min(512, int(body.get('max_new', 384))))

            def gen():
                with self.lock:
                    snap0 = self.srv_fast.snapshot().get('by_active', {}).get(16, {})
                    r0, t0_tok = snap0.get('rounds', 0), snap0.get('tokens', 0)
                    s0_sec = (r0 * snap0.get('ms_per_round', 0.0) / 1000.0) if r0 else 0.0
                    t0 = time.perf_counter()
                    jobs = [
                        self.srv_fast.submit([dict(role='user', content=p)], max_new=max_new, ban_eos=True)
                        for p in BURST_PROMPTS
                    ]
                    merged_q = queue.Queue()

                    def pump(u, job):
                        while True:
                            k, v = job.q.get(timeout=120)
                            merged_q.put((u, k, v, len(job.tokens)))
                            if k in ('done', 'error'):
                                break

                    for u, j in enumerate(jobs):
                        threading.Thread(target=pump, args=(u, j), daemon=True).start()

                    done_cnt = 0
                    toks_by_u = [0] * 16
                    per_u_toks = []
                    t_first_tok = None
                    while done_cnt < 16:
                        u, k, v, cur_n = merged_q.get(timeout=120)
                        if k == 'text':
                            if t_first_tok is None:
                                t_first_tok = time.perf_counter()
                            toks_by_u[u] = cur_n
                            snap_cur = self.srv_fast.snapshot().get('by_active', {}).get(16, {})
                            live_agg = snap_cur.get('tok_s') or (sum(toks_by_u) / max(time.perf_counter() - t_first_tok, 1e-4))
                            yield f'data: {json.dumps(dict(type="u_chunk", u=u, text=v, tokens=cur_n, agg_tok_s=round(live_agg, 1)))}\n\n'
                        elif k == 'done':
                            done_cnt += 1
                            toks_by_u[u] = v['tokens']
                            per_u_toks.append(v['tok_s'])
                            yield f'data: {json.dumps(dict(type="u_done", u=u, tokens=v["tokens"], tok_s=round(v["tok_s"], 1)))}\n\n'
                        elif k == 'error':
                            done_cnt += 1
                            yield f'data: {json.dumps(dict(type="u_done", u=u, tokens=0, tok_s=0.0))}\n\n'

                    wall_s = max(time.perf_counter() - (t_first_tok or t0), 1e-4)
                    total_tokens = sum(toks_by_u)
                    snap1 = self.srv_fast.snapshot().get('by_active', {}).get(16, {})
                    r1, t1_tok = snap1.get('rounds', 0), snap1.get('tokens', 0)
                    s1_sec = (r1 * snap1.get('ms_per_round', 0.0) / 1000.0) if r1 else 0.0
                    dt16 = max(s1_sec - s0_sec, 1e-4)
                    steady_agg = ((t1_tok - t0_tok) / dt16) if (t1_tok > t0_tok) else sum(per_u_toks)
                    per_user_tok_s = steady_agg / 16.0
                    yield f'data: {json.dumps(dict(type="burst_done", total_tokens=total_tokens, wall_s=round(wall_s, 3), agg_tok_s=round(steady_agg, 1), wall_tok_s=round(total_tokens / wall_s, 1), per_user_tok_s=round(per_user_tok_s, 1)))}\n\n'

            return StreamingResponse(gen(), media_type='text/event-stream')

        return api
