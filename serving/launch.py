"""Launch one solo run on ONE Modal B300.
Hard cap = SOLO_TIMEOUT s x ($0.001972 GPU + 8 x $0.0000131 CPU + 48 x $0.00000222 RAM)/s  (+ ~1 min container start):
  420 s -> $0.92, 700 s -> $1.53, 900 s -> $1.97, 1200 s -> $2.62.
Usage (this file has several entrypoints, so name one):
  modal run launch.py::cpu                                                   # CPU only: fused bookkeeping kernels == reference ops (Triton interpreter)
  SOLO_TIMEOUT=700 modal run launch.py::main --config m1 --name m1           # one B300: 1/4/8/16 users, plain + speculative, loss metrics
  python3 show.py m1 0
  SOLO_TIMEOUT=700 modal run launch.py::main --config live1 --name live1     # one B300: live.py cache (if missing), cold build, LiveServer self-test"""
import json, os, sys, time
from pathlib import Path
import modal
H = Path(__file__).parent
TIMEOUT = int(os.environ.get('SOLO_TIMEOUT', 420))
assert TIMEOUT <= 1300, 'cap would exceed $3'
FI = os.environ.get('SOLO_FI')          # e.g. SOLO_FI=0.7.4rc2: newer FlashInfer layered over the image (own JIT cache)
IMAGE_ID = os.environ.get('SOLO_IMAGE_ID', '')
KEY = ('trt-' + IMAGE_ID if IMAGE_ID else 'trt-portable') + (f'-fi{FI}' if FI else '')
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
if FI: image = image.run_commands(f'pip install --no-deps --pre "flashinfer-python=={FI}" 2>&1 | tail -1')
for f in ('ft_head.py', 'solo.py', 'fast.py', 'run_gpu.py', 'splitk_fp4.py', 'multi.py', 'test_multi.py', 'test_cpu.py', 'prompts.py', 'live.py', 'live_test.py', 'tokcheck.py'): image = image.add_local_file(H / f, f'/opt/solo/{f}')
for f in ('gptq_nvfp4.py', 'twobox.py', 'compress.py'): image = image.add_local_file(H / 'tb' / f, f'/opt/tb/{f}')
app = modal.App('solo-multi-20261112')
m8 = modal.Volume.from_name('llama31-sequential-model-cache')
mine = modal.Volume.from_name('solo-llama8b-20261112')
m1 = modal.Volume.from_name('llama-draftpair-20261106')
# Compile caches: the shared volume is mounted READ-ONLY at /vol and /solo is a directory on the container's own disk, so this
# session cannot touch the other session's files at all. At start the shared compile cache /vol/cache/KEY is copied (mtimes kept)
# to the local /solo/cache/KEY - the same absolute path it was built under, because FlashInfer's JIT builds are keyed by path -
# and the model directories are symlinked. Kernels compiled by this session stay on the container disk and are discarded.
# (Copying the cache to /solo/cache_multi ON the volume was tried twice and aborted the container both times.)
env = {'FLASHINFER_WORKSPACE_BASE': f'/solo/cache/{KEY}/flashinfer', 'TRITON_CACHE_DIR': f'/solo/cache/{KEY}/triton',
       'CUDA_CACHE_PATH': f'/solo/cache/{KEY}/cuda', 'PYTHONPATH': '/opt/solo', 'HF_HUB_OFFLINE': '1'}


@app.function(image=image, env=env, gpu='B300', cpu=8, memory=49152, timeout=TIMEOUT, max_containers=1, scaledown_window=2,
              volumes={'/m8': m8.read_only(), '/m1': m1.read_only(), '/vol': mine.read_only()})
def go(req):
    import os, shutil, time as _t
    from concurrent.futures import ThreadPoolExecutor
    t0 = _t.time(); os.makedirs('/solo/cache', exist_ok=True)
    for nm in os.listdir('/vol'):
        if nm not in ('cache', 'cache_multi') and not os.path.lexists(f'/solo/{nm}'): os.symlink(f'/vol/{nm}', f'/solo/{nm}')
    src, dst = f'/vol/cache/{KEY}', f'/solo/cache/{KEY}'; cnt = [0]; errs = []

    def one(d):
        sub = []; dd = dst + d[len(src):]; os.makedirs(dd, exist_ok=True)
        try:
            for e in os.scandir(d):
                b = os.path.join(dd, e.name)
                if e.is_symlink(): os.symlink(os.readlink(e.path), b)
                elif e.is_dir(): sub.append(e.path)
                else: shutil.copy2(e.path, b); cnt[0] += 1
        except OSError as ex_: errs.append(repr(ex_)[:160])
        return sub
    dirs = [src] if os.path.isdir(src) else []
    with ThreadPoolExecutor(64) as ex:
        while dirs: dirs = [s_ for subs in ex.map(one, dirs) for s_ in subs]
    yield dict(stage='cache_local', files=cnt[0], errors=len(errs), first_errors=errs[:3], secs=round(_t.time() - t0, 1))
    import run_gpu
    yield from run_gpu.run(req)


@app.function(image=image, env=dict(env, HF_HUB_OFFLINE='0'), gpu='B300', cpu=8, memory=65536, timeout=TIMEOUT, max_containers=1, scaledown_window=2,
              volumes={'/m8': m8.read_only(), '/m1': m1.read_only(), '/vol': mine})
def go_w(req):
    """as go, with the shared volume mounted read-write at /vol: used only by runs that save a fine-tuned draft head to /vol/eagle3_ft/."""
    for rec in go.get_raw_f()(req):
        yield rec
        if rec.get('stage') == 'ft_done' and str(rec.get('saved', '')).startswith('/vol/'):          # commit the checkpoint now: later arms must not be able to lose it
            mine.commit(); yield dict(stage='volume_committed', after='ft_done')
    mine.commit(); yield dict(stage='volume_committed')


@app.function(image=image, env={'PYTHONPATH': '/opt/solo', 'HF_HUB_OFFLINE': '1'}, gpu='B300', cpu=8, memory=49152, timeout=TIMEOUT, max_containers=1, scaledown_window=2,
              volumes={'/m8': m8.read_only(), '/m1': m1.read_only(), '/solo': mine})
def go_live(req):
    """live.py self-test. The volume is mounted read-write at /solo as the demo app will mount it; this function writes only
    /solo/live_cache. Each phase is a fresh python process so that 'build' is measured from a cold interpreter."""
    import json, os, subprocess, time
    json.dump(req, open('/tmp/req.json', 'w'))

    def phase(mode, rf='/tmp/req.json', env=None):
        p = subprocess.Popen(['python', '-u', '/opt/solo/live_test.py', mode, rf], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd='/opt/solo',
                             env=dict(os.environ, **(env or {})))
        tail = []
        for line in p.stdout:
            if line.startswith('@@'): yield json.loads(line[2:])
            else: tail.append(line.rstrip()[:300]); tail = tail[-40:]
        rc = p.wait()
        if rc != 0: yield dict(stage='phase_failed', mode=mode, rc=rc, tb='\n'.join(tail[-30:]))
    t0 = time.time()
    if req.get('force_make') and os.path.exists('/solo/live_cache/meta.json') and not os.path.exists('/solo/live_cache_prev_20261113'):
        import shutil; tb_ = time.time(); shutil.copytree('/solo/live_cache', '/solo/live_cache_prev_20261113')     # rollback copy of the cache the site used before
        yield dict(stage='cache_backup', secs=round(time.time() - tb_, 1))
    if req.get('backup_as') and os.path.exists('/solo/live_cache/meta.json') and not os.path.exists(f"/solo/{req['backup_as']}"):
        import shutil; tb_ = time.time(); shutil.copytree('/solo/live_cache', f"/solo/{req['backup_as']}")      # rollback copy of the cache as it is now
        yield dict(stage='cache_backup', to=req['backup_as'], secs=round(time.time() - tb_, 1))
    cd = req.get('cache_dir', '/solo/live_cache'); ev = req.get('env')
    if req.get('clone_from') and cd != '/solo/live_cache':          # experiments: a copy of another cache (weights, tokenizer, kernels, meta) without rebuilding it
        import shutil; tb_ = time.time(); shutil.rmtree(cd, ignore_errors=True); shutil.copytree(req['clone_from'], cd)
        yield dict(stage='cache_cloned', src=req['clone_from'], to=cd, secs=round(time.time() - tb_, 1))
    if cd != '/solo/live_cache' and not os.path.exists(f'{cd}/jit.tar') and os.path.exists('/solo/live_cache/jit.tar'):          # an experimental cache starts from the live archive of compiled kernels
        import shutil; os.makedirs(cd, exist_ok=True); shutil.copyfile('/solo/live_cache/jit.tar', f'{cd}/jit.tar'); yield dict(stage='jit_seeded_from_live', to=cd)
    if req.get('force_make') or not os.path.exists(f'{cd}/meta.json'):
        yield from phase('make', env=ev)
        tc = time.time(); mine.commit(); yield dict(stage='cache_committed', commit_s=round(time.time() - tc, 1), t=round(time.time() - t0, 1))
    if os.path.exists(f'{cd}/meta.json'):
        if req.get('refresh'):           # recompile-free archive: add whatever the current code compiles that jit.tar lacks
            yield from phase('refresh', env=ev)
            tc = time.time(); mine.commit(); yield dict(stage='cache_committed', commit_s=round(time.time() - tc, 1), t=round(time.time() - t0, 1))
        if req.get('ctx_lens'): yield from phase('ctx', env=dict(ev or {}, SOLO_POOL=str(req.get('ctx_pool', 136))))
        if req.get('kvq'): yield from phase('kvq', env=dict(ev or {}, SOLO_POOL=str(req.get('kvq_pool', req.get('ctx_pool', 136)))))
        if req.get('pprobe'): yield from phase('pprobe', env=dict(ev or {}, SOLO_POOL=str(req.get('ctx_pool', 136))))
        if req.get('burst_sets'): yield from phase('burst', env=ev)
        if not req.get('burst_only'): yield from phase('selftest', env=ev)
        for v in req.get('variants') or []:          # A/B of other tier sets in the same container (kernels for them compile cold here)
            json.dump(dict(req, variant=v['name'], tiers=v['tiers'], bf16=False, wipe_jit=False), open('/tmp/req_v.json', 'w'))
            yield from phase('selftest', '/tmp/req_v.json', v.get('env'))
    yield dict(stage='done', t=round(time.time() - t0, 1), peak_gb=0)


@app.function(image=image, env={'PYTHONPATH': '/opt/solo', 'HF_HUB_OFFLINE': '1'}, cpu=4, memory=8192, timeout=300, max_containers=1, scaledown_window=2, volumes={'/solo': mine.read_only()})
def cputok():
    """CPU only (cap 300 s, about $0.02): LiteTok == AutoTokenizer on the cached tokenizer."""
    import subprocess
    r = subprocess.run(['python', '/opt/solo/tokcheck.py'], capture_output=True, text=True, cwd='/opt/solo')
    return r.stdout[-1500:] + r.stderr[-1500:]


@app.function(image=image, env={'PYTHONPATH': '/opt/solo', 'HF_HUB_OFFLINE': '1', 'TRITON_INTERPRET': '1', 'MULTI_KERNELS': '1', 'TRITON_CACHE_DIR': '/tmp/triton'},
              cpu=8, memory=16384, timeout=600, max_containers=1, scaledown_window=2)
def cputest(which):
    """CPU-only container (no GPU; cap 600 s x ~$0.00014/s = $0.09): the bookkeeping kernels through the Triton interpreter."""
    import subprocess
    p = subprocess.Popen(['python', '-u', f'/opt/solo/{which}'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd='/opt/solo')
    tail = []
    for line in p.stdout:
        tail.append(line.rstrip()[:400]); tail = tail[-60:]
        if 'OK' in line or 'users' in line or which.startswith('probe'): yield line.rstrip()[:400]
    if p.wait() != 0: yield 'FAILED rc=%d\n' % p.returncode + '\n'.join(tail[-40:])


from prompts import CALIB, LONG_TAIL, SYS_EAGLE

TAILS3 = (LONG_TAIL,
          '\n\nUsing the material above, write a detailed study guide of at least 700 words: list the main facts, explain each one in plain language, add '
          'worked examples or illustrations where useful, and end with five review questions and their answers.',
          '\n\nUsing the material above, write a long, engaging magazine feature article of at least 700 words for a general audience. Open with a hook, '
          'weave in the facts accurately, add context and analysis, and close with a memorable ending.')
A = lambda name, fmt, mode, **kw: dict(name=name, fmt=fmt, mode=mode, **kw)
MA = lambda name, fmt, mode, U, **kw: dict(name=name, fmt=fmt, mode=mode, U=U, **kw)
SP = lambda U, M, d, k, **kw: MA(f's{U}_{M}_{d}_{k}' + kw.pop('sfx', ''), kw.pop('fmt', 'nvfp4'), 'mspec', U, total=M, depth=d, tk=k, **kw)
MULTI = dict(workload='long1k3', max_new=1024, S=512 + 16 * 2304 + 1, CAP=2304, SCR=256, ESCR=512, bks={64: 128, 128: 128}, system=SYS_EAGLE, pipe=False, samples=300)
STACK = dict(fuse=True, acc2=True, dksp=4, mq=True, srck=64)        # the single-user engine's launch-fusion stack (solo fz7) + srck
GQ = dict(gptq=['t'], gptq_tag='et_v1')                                    # cached GPTQ FP4 codes of the target (solo et_v1)
DRAWS = (1.0, 0.8, 1.25)                                                   # target activation-range scales = independent numeric draws


def _mp1():
    m = []
    for x in DRAWS:
        m += [SP(1, 60, 6, 10, fmt=f'nvfp4@{x}', relax=1.0, jobs=4, sfx=f'_old_d{x}', q=(x == 1.0)),
              SP(1, 48, 9, 6, fmt=f'nvfp4g@{x}', relax=1.0, jobs=4, sfx=f'_new_d{x}', q=(x == 1.0), **STACK),
              SP(4, 16, 6, 4, fmt=f'nvfp4@{x}', relax=1.0, jobs=8, sfx=f'_old_d{x}', q=(x == 1.0)),
              SP(4, 16, 9, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx=f'_new_d{x}', q=(x == 1.0), **STACK),
              SP(4, 32, 9, 4, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx=f'_new_d{x}', **STACK)]
    x = 1.0
    m += [SP(1, 48, 8, 8, fmt=f'nvfp4g@{x}', relax=1.0, jobs=4, sfx='_new', **STACK),
          SP(1, 48, 9, 6, fmt=f'nvfp4g@{x}', relax=1.0, jobs=4, sfx='_gq_nostack'),
          SP(4, 24, 9, 3, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx='_new', **STACK),
          SP(4, 16, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx='_new', **STACK),
          SP(8, 16, 6, 4, fmt=f'nvfp4@{x}', relax=1.0, jobs=16, sfx='_old'), SP(8, 9, 9, 1, fmt=f'nvfp4g@{x}', relax=1.0, jobs=16, sfx='_new', **STACK),
          SP(8, 16, 9, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=16, sfx='_new', **STACK),
          SP(16, 8, 6, 2, fmt=f'nvfp4@{x}', relax=1.0, jobs=32, sfx='_old'), SP(16, 9, 9, 1, fmt=f'nvfp4g@{x}', relax=1.0, jobs=32, sfx='_new', **STACK)]
    return m


def _mp2():
    m = []
    for x in DRAWS:
        m += [SP(1, 60, 6, 10, fmt=f'nvfp4@{x}', relax=1.0, jobs=4, sfx=f'_old_d{x}'),
              SP(1, 48, 8, 8, fmt=f'nvfp4g@{x}', relax=1.0, jobs=4, sfx=f'_new_d{x}', q=(x == 1.0), **STACK),
              SP(1, 48, 9, 6, fmt=f'nvfp4g@{x}', relax=1.0, jobs=4, sfx=f'_new_d{x}', **STACK),
              SP(4, 16, 6, 4, fmt=f'nvfp4@{x}', relax=1.0, jobs=8, sfx=f'_old_d{x}'),
              SP(4, 16, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx=f'_new_d{x}', q=(x == 1.0), **STACK),
              SP(4, 16, 9, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx=f'_new_d{x}', **STACK),
              SP(4, 20, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=8, sfx=f'_new_d{x}', **STACK)]
    x = 1.0
    m += [SP(8, 16, 6, 4, fmt=f'nvfp4@{x}', relax=1.0, jobs=16, sfx='_old'), SP(8, 16, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=16, sfx='_new', **STACK),
          SP(8, 12, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=16, sfx='_new', **STACK),
          SP(16, 8, 6, 2, fmt=f'nvfp4@{x}', relax=1.0, jobs=32, sfx='_old'), SP(16, 8, 8, 2, fmt=f'nvfp4g@{x}', relax=1.0, jobs=32, sfx='_new', **STACK)]
    return m


def _br1():
    x = 1.0; K = dict(fmt=f'nvfp4g@{x}', relax=1.0, **STACK)
    m = [SP(8, 8, 8, 2, jobs=16, **K), SP(8, 16, 8, 2, jobs=16, **K), SP(16, 4, 8, 1, jobs=32, **K), SP(16, 4, 4, 2, jobs=32, **K), SP(16, 8, 8, 2, jobs=32, **K),
         SP(4, 16, 8, 2, jobs=8, sfx='_kp', kprof=True, **K), SP(8, 16, 8, 2, jobs=16, sfx='_kp', kprof=True, **K), SP(16, 8, 8, 2, jobs=32, sfx='_kp', kprof=True, **K),
         SP(16, 4, 8, 1, jobs=32, sfx='_kp', kprof=True, **K)]
    return m


def _br2():
    K = dict(fmt='nvfp4g@1.0', relax=1.0, **STACK); k = lambda **o: dict(K, **o)
    m = [SP(4, 16, 8, 2, jobs=8, q=True, **K), SP(4, 16, 8, 2, jobs=8, sfx='_q32', **k(qbu=32)), SP(4, 24, 8, 3, jobs=8, sfx='_q32', **k(qbu=32)),
         SP(4, 32, 8, 4, jobs=8, sfx='_q32', **k(qbu=32)), SP(4, 32, 8, 4, jobs=8, sfx='_q64', **k(qbu=64)),
         SP(8, 16, 8, 2, jobs=16, sfx='_q32_k4', **k(qbu=32)), SP(8, 16, 8, 2, jobs=16, sfx='_q32_k2', q=True, **k(qbu=32, dksp=2)), SP(8, 16, 8, 2, jobs=16, sfx='_q32_k1', **k(qbu=32, dksp=0)),
         SP(8, 16, 8, 2, jobs=16, sfx='_q64_k2', **k(qbu=64, dksp=2)), SP(8, 8, 8, 2, jobs=16, sfx='_q32_k2', **k(qbu=32, dksp=2)),
         SP(16, 8, 8, 2, jobs=32, sfx='_q32_k1', q=True, **k(qbu=32, dksp=0)), SP(16, 8, 8, 2, jobs=32, sfx='_q32_k2', **k(qbu=32, dksp=2)), SP(16, 8, 6, 2, jobs=32, sfx='_q32_k1', **k(qbu=32, dksp=0)),
         SP(16, 16, 8, 2, jobs=32, sfx='_q64_k1', **k(qbu=64, dksp=0)), SP(16, 4, 4, 2, jobs=32, sfx='_q16_k1', **k(qbu=16, dksp=0)),
         SP(4, 32, 8, 4, jobs=8, sfx='_pilot', pool_pilot=150, pool_batches=2, **k(qbu=32)), SP(4, 32, 8, 2, jobs=8, sfx='_pilot', pool_pilot=150, pool_batches=2, **k(qbu=32))]
    return m


def _br3():
    m = []
    for x in (1.0, 0.8):
        K = dict(fmt=f'nvfp4g@{x}', relax=1.0, **STACK); k = lambda **o: dict(K, **o); s = f'_d{x}'
        m += [SP(1, 48, 8, 8, jobs=4, sfx=s, **K), SP(1, 64, 8, 8, jobs=4, sfx=s, **K),
              SP(2, 32, 8, 4, jobs=6, sfx=s, **K), SP(2, 32, 8, 8, jobs=6, sfx=s, **K),
              SP(3, 20, 8, 4, jobs=6, sfx=s, **K),
              SP(4, 16, 8, 2, jobs=8, sfx=s, **K), SP(4, 16, 8, 4, jobs=8, sfx=s, **K), SP(4, 16, 8, 3, jobs=8, sfx=s, **K),
              SP(6, 10, 8, 4, jobs=12, sfx=s, **K), SP(6, 8, 8, 4, jobs=12, sfx=s, **K),
              SP(8, 16, 8, 2, jobs=16, sfx='_q32' + s, **k(qbu=32, dksp=2)), SP(8, 16, 8, 4, jobs=16, sfx='_q32' + s, **k(qbu=32, dksp=2)), SP(8, 8, 8, 4, jobs=16, sfx=s, **k(dksp=2)),
              SP(12, 8, 6, 4, jobs=24, sfx='_q32' + s, **k(qbu=32, dksp=0)),
              SP(16, 8, 6, 2, jobs=32, sfx='_q32' + s, **k(qbu=32, dksp=0)), SP(16, 8, 6, 4, jobs=32, sfx='_q32' + s, **k(qbu=32, dksp=0))]
    return m


def _pf1():
    K = dict(fmt='nvfp4g@1.0', relax=1.0, **STACK); k = lambda **o: dict(K, **o); m = []
    for U, M, d, t_, jobs, o in ((1, 48, 8, 8, 6, {}), (4, 16, 8, 2, 16, {}), (8, 16, 8, 2, 32, dict(qbu=32, dksp=2)), (16, 8, 6, 2, 48, dict(qbu=32, dksp=0))):
        nm = f's{U}_{M}_{d}_{t_}'
        m += [SP(U, M, d, t_, jobs=jobs, sfx='_eager', **k(**o)), SP(U, M, d, t_, jobs=jobs, sfx='_graph', pfg=True, ref=nm + '_eager', **k(**o))]
    return m


def _ks1():
    m = []
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', relax=1.0, **STACK); k = lambda **o: dict(K, **o); s = f'_d{x}'
        m += [SP(1, 48, 8, 8, jobs=8, sfx=s, **K), SP(1, 48, 8, 8, jobs=8, sfx='_ks' + s, **k(ks=2)),
              SP(4, 16, 8, 2, jobs=8, sfx=s, **K), SP(4, 16, 8, 2, jobs=8, sfx='_ks' + s, **k(ks=2))]
    K = dict(fmt='nvfp4g@1.0', relax=1.0, **STACK); k = lambda **o: dict(K, **o)
    m += [SP(16, 8, 6, 2, jobs=32, sfx='_q32', **k(qbu=32, dksp=0)), SP(16, 8, 6, 2, jobs=32, sfx='_q32_ks', **k(qbu=32, dksp=0, ks=2)),
          SP(8, 16, 8, 2, jobs=16, sfx='_q32', **k(qbu=32, dksp=2)), SP(8, 16, 8, 2, jobs=16, sfx='_q32_ks', **k(qbu=32, dksp=2, ks=2))]
    return m


def _pp2():
    T = dict(tk=6, depth=9, total=48, drafter='eagle', efmt='nvfp4', mq=True, dksp=4, fuse=True, acc2=True)
    m = [A('emu1_m1', 'a16:1', 'spec2', relax=1.0, **T), A('emu2_m0', 'a16:2', 'spec2', relax=0.0, **T), A('a16_m0', 'a16', 'spec2', relax=0.0, **T), A('a16_m1', 'a16', 'spec2', relax=1.0, **T)]
    for x in (1.0, 1.5, 2.0): m.append(A(f'emu2_m{x}', 'a16:2', 'spec2', relax=x, **T))
    m += [A('w4a4_m1.5', 'nvfp4g', 'spec2', relax=1.5, srck=64, **T)]
    return m


def _ar2():
    m = []
    for x in (1.0, 0.8, 1.25, 0.9, 1.1, 0.7):
        K = dict(fmt=f'nvfp4g@{x}', jobs=8, q=True, ks=2, **STACK); s = f'_d{x}'
        m += [SP(1, 48, 8, 8, sfx='_m1' + s, relax=1.0, **K), SP(1, 48, 8, 8, sfx='_c1.5_l1.5' + s, relax=1.5, lam=1.5, **K), SP(1, 48, 8, 8, sfx='_c1.5_l1.0' + s, relax=1.5, lam=1.0, **K),
              SP(1, 48, 8, 8, sfx='_c2_l2' + s, relax=2.0, lam=2.0, **K), SP(1, 48, 8, 8, sfx='_c2_l1.5' + s, relax=2.0, lam=1.5, **K)]
    return m


def _tr1():
    m = []
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', **STACK); P = dict(relax=2.0, lam=1.5); s = f'_d{x}'; k = lambda **o: dict(K, **o)
        m += [SP(1, 48, 8, 8, jobs=8, sfx='_p' + s, **k(ks=2, **P)), SP(1, 48, 9, 6, jobs=8, sfx='_p' + s, **k(ks=2, **P)), SP(1, 48, 10, 6, jobs=8, sfx='_p' + s, **k(ks=2, **P)),
              SP(1, 48, 10, 5, jobs=8, sfx='_p' + s, **k(ks=2, **P)), SP(1, 60, 10, 6, jobs=8, sfx='_p' + s, **k(ks=2, **P)), SP(1, 40, 10, 5, jobs=8, sfx='_p' + s, **k(ks=2, **P)),
              SP(4, 16, 8, 2, jobs=8, sfx='_m1' + s, **k(ks=2, relax=1.0)), SP(4, 16, 8, 2, jobs=8, sfx='_p' + s, **k(ks=2, **P)), SP(4, 16, 10, 2, jobs=8, sfx='_p' + s, **k(ks=2, **P)),
              SP(16, 8, 6, 2, jobs=32, sfx='_m1' + s, **k(qbu=32, dksp=0, relax=1.0)), SP(16, 8, 6, 2, jobs=32, sfx='_p' + s, **k(qbu=32, dksp=0, **P))]
    return m


def _tr2():
    m = []
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', jobs=8, ks=2, relax=2.0, lam=1.5, **STACK); s = f'_d{x}'
        m += [SP(1, 60, 10, 6, sfx=s, q=True, **K), SP(1, 64, 10, 6, sfx=s, **K), SP(1, 64, 12, 6, sfx=s, q=True, **K), SP(1, 60, 12, 6, sfx=s, **K), SP(1, 64, 12, 5, sfx=s, **K),
              SP(1, 64, 14, 5, sfx=s, **K), SP(1, 60, 10, 8, sfx=s, **K), SP(1, 72, 12, 6, sfx=s, **K), SP(1, 48, 8, 8, sfx=s, q=True, **K),
              SP(2, 32, 10, 4, jobs=8, sfx=s, **{k_: v_ for k_, v_ in K.items() if k_ != 'jobs'}), SP(2, 32, 8, 4, jobs=8, sfx=s, **{k_: v_ for k_, v_ in K.items() if k_ != 'jobs'})]
    return m


def _hd(jobs, old_tree):
    m = []
    for x in (1.0, 0.8, 1.25, 0.9):
        s = f'_d{x}'; F = dict(fmt=f'nvfp4g@{x}', jobs=jobs, q=True, **STACK)
        m += [SP(1, *old_tree, sfx='_takeover' + s, relax=1.0, **F), SP(1, 60, 10, 6, sfx='_now' + s, relax=2.0, lam=1.5, ks=2, **F)]
    return m


def _tb1():
    m = []; P = dict(relax=2.0, lam=1.5)
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', **STACK, **P); s = f'_d{x}'; k = lambda **o: dict(K, **o)
        m += [SP(3, 20, 8, 4, jobs=9, sfx=s, **k(ks=2)), SP(8, 16, 8, 2, jobs=16, sfx='_q32' + s, **k(qbu=32, dksp=2))]
    K = dict(fmt='nvfp4g@1.0', pfg=True, **STACK, **P); k = lambda **o: dict(K, **o)
    m += [SP(1, 60, 10, 6, jobs=8, sfx='_wall', **k(ks=2)), SP(2, 32, 8, 4, jobs=8, sfx='_wall', **k(ks=2)), SP(4, 16, 8, 2, jobs=16, sfx='_wall', **k(ks=2)),
          SP(8, 16, 8, 2, jobs=32, sfx='_wall', **k(qbu=32, dksp=2)), SP(16, 8, 6, 2, jobs=48, sfx='_wall', **k(qbu=32, dksp=0))]
    return m


def _py3():
    T = dict(drafter='eagle', efmt='nvfp4', srck=64, fuse=True, acc2=True, dksp=4, mq=True); m = []
    for x in (1.0, 0.8, 1.25, 0.9, 1.1, 0.7, 0.75, 0.85, 0.95, 1.05, 1.15, 0.6):
        m += [A(f'm1_d{x}', f'nvfp4g@{x}', 'spec2', tk=8, depth=8, total=48, relax=1.0, **T), A(f'path_d{x}', f'nvfp4g@{x}', 'spec2', tk=6, depth=10, total=60, relax=2.0, lam=1.5, **T)]
    return m


FT_TAILS = ('Summarize the text above in detail for someone who has not read it.',
            'List the key facts in the text above and explain why each one matters.',
            'Write a short news analysis of the events described above, with background and likely consequences.',
            'Explain the story above to a high-school student, then give three discussion questions with answers.',
            'Rewrite the text above as a clear briefing note with headings and bullet points.')


FT_LONG_TAILS = ('Summarize each document above in two or three sentences, then explain what the documents have in common.',
                 'Write a detailed briefing that covers every document above, with a heading for each.',
                 'Compare the documents above: list the main people, places and events in each, then discuss the most important one in depth.',
                 'Which of the stories above matters most, and why? Answer in detail and refer to specific facts from at least three of the documents.',
                 'Write a long, well-organised article that weaves together the events described in the documents above.',
                 'Make a timeline of the events in the documents above, then write a paragraph of analysis for each entry.')


def _ab1():          # one user, 60/10/6, the 24 headline prompts, two numeric draws of the target: head ft2 vs head ftl1
    m = []
    for x in (1.0, 0.8):
        K = dict(fmt=f'nvfp4g@{x}', **STACK, relax=2.0, lam=1.5, ks=2)
        m += [SP(1, 60, 10, 6, jobs=24, sfx=f'_ft2_d{x}', drafter='eagle_ft', **K), SP(1, 60, 10, 6, jobs=24, sfx=f'_ftl1_d{x}', drafter='eagle_x_l', **K)]
    return m


def _ftl1():          # two short-context arms on the new head, after training (the head must also be built for the training stage to run)
    K = dict(fmt='nvfp4g@1.0', **STACK, relax=2.0, lam=1.5, drafter='eagle_ft')
    return [SP(16, 8, 6, 2, jobs=32, sfx='_q32_ftl', **dict(K, qbu=32, dksp=0)), SP(1, 60, 10, 6, jobs=8, sfx='_ftl', **dict(K, ks=2))]


def _ft1():
    m = []
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', jobs=8, ks=2, relax=2.0, lam=1.5, **STACK); s = f'_d{x}'
        m += [SP(1, 60, 10, 6, sfx='_old' + s, **K), SP(1, 60, 10, 6, sfx='_ft' + s, drafter='eagle_ft', **K)]
    K = dict(fmt='nvfp4g@1.0', relax=2.0, lam=1.5, **STACK)
    m += [SP(4, 16, 8, 2, jobs=8, sfx='_old', ks=2, **K), SP(4, 16, 8, 2, jobs=8, sfx='_ft', ks=2, drafter='eagle_ft', **K)]
    return m


def _ft2():
    m = []; P = dict(relax=2.0, lam=1.5)
    for x in (1.0, 0.8, 1.25):
        K = dict(fmt=f'nvfp4g@{x}', **STACK, **P); s = f'_d{x}'; k = lambda **o: dict(K, **o)
        m += [SP(1, 60, 10, 6, jobs=8, sfx='_old' + s, **k(ks=2)), SP(1, 60, 10, 6, jobs=8, sfx='_ft' + s, drafter='eagle_ft', **k(ks=2)),
              SP(4, 16, 8, 2, jobs=8, sfx='_old' + s, **k(ks=2)), SP(4, 16, 8, 2, jobs=8, sfx='_ft' + s, drafter='eagle_ft', **k(ks=2))]
    K = dict(fmt='nvfp4g@1.0', **STACK, **P); k = lambda **o: dict(K, **o)
    m += [SP(16, 8, 6, 2, jobs=32, sfx='_q32_old', **k(qbu=32, dksp=0)), SP(16, 8, 6, 2, jobs=32, sfx='_q32_ft', drafter='eagle_ft', **k(qbu=32, dksp=0))]
    return m


def _ft3():
    m = []; P = dict(relax=2.0, lam=1.5, drafter='eagle_ft')
    for x in (1.0, 0.8):
        K = dict(fmt=f'nvfp4g@{x}', **STACK, **P); s = f'_d{x}'; k = lambda **o: dict(K, **o)
        m += [SP(1, 60, 10, 6, jobs=8, sfx=s, q=True, **k(ks=2)), SP(1, 60, 12, 5, jobs=8, sfx=s, **k(ks=2)), SP(1, 48, 12, 4, jobs=8, sfx=s, **k(ks=2)), SP(1, 60, 11, 6, jobs=8, sfx=s, **k(ks=2)),
              SP(2, 32, 8, 4, jobs=8, sfx=s, **k(ks=2)), SP(2, 32, 10, 4, jobs=8, sfx=s, **k(ks=2)), SP(2, 32, 10, 3, jobs=8, sfx=s, **k(ks=2)),
              SP(3, 20, 8, 4, jobs=9, sfx=s, **k(ks=2)), SP(3, 20, 10, 3, jobs=9, sfx=s, **k(ks=2)),
              SP(4, 16, 8, 2, jobs=8, sfx=s, q=True, **k(ks=2)), SP(4, 16, 10, 2, jobs=8, sfx=s, **k(ks=2)), SP(4, 16, 12, 2, jobs=8, sfx=s, **k(ks=2)),
              SP(8, 16, 8, 2, jobs=16, sfx='_q32' + s, **k(qbu=32, dksp=2)), SP(8, 16, 10, 2, jobs=16, sfx='_q32' + s, **k(qbu=32, dksp=2)),
              SP(16, 8, 6, 2, jobs=32, sfx='_q32' + s, q=(x == 1.0), **k(qbu=32, dksp=0)), SP(16, 8, 8, 2, jobs=32, sfx='_q32' + s, **k(qbu=32, dksp=0))]
    return m


CONFIGS = {
    # 2026-11-13: recent-window head attention: kernel check (window == unwindowed on a shifted cache) and no change on the ~1-2K benchmark
    'wn1': dict(MULTI, **GQ, arms=[], eagle_ft='ft2', marms=[SP(1, 60, 10, 6, jobs=8, fmt=f'nvfp4g@{x}', relax=2.0, lam=1.5, ks=2, drafter='eagle_ft', sfx=f'_w{w}_d{x}', dwin=w, **STACK) for x in (1.0, 0.8) for w in (0, 2048)]),
    # 2026-11-13: why do drafts fail past ~3K context? position-bucketed accuracy of the 4-bit target and of the head (engine kernels vs torch reference, windows)
    'ld1': dict(MULTI, **GQ, arms=[], long_diag=12000, marms=[SP(1, 48, 8, 8, jobs=1, fmt='nvfp4g', relax=1.0, **STACK)]),
    # 2026-11-13: tree shapes per tier with the fine-tuned head ft2 (saved checkpoint), BF16 scoring at 1 / 4 / 16 users; 2 draws
    'ft3': dict(MULTI, **GQ, arms=[], marms=_ft3(), eagle_ft='ft2'),
    # 2026-11-13 night: the head past ~2.5K tokens of context. It then sees only its newest 2,048 keys (live.HEAD_WIN) and was never trained that way: tokens per round
    # fall from 6.9 (1K) to 3.2-4.1 (4K-32K). Continue from ft2 on a mix: short prompts as before + long-context prompts (2.7K-7.3K tokens of several articles and a
    # task) trained under that window. No benchmark arms in this run (the time goes to training); the new head is measured by a live run afterwards.
    'ab1': dict(MULTI, **GQ, arms=[], marms=_ab1(), eagle_ft='ft2', eagle_extra={'l': [['ftl1', None]]}),   # is the long-context head slower for one user at 1K? paired, 24 prompts x 2 draws
    'ftl1': dict(MULTI, **GQ, S=512 + 16 * 8192 + 1, CAP=8192, arms=[], marms=_ftl1(), eagle_ft='ft2', deadline_s=TIMEOUT - 110,
                 ft=dict(tag='ftl1', init='ft2', n_short=1500, n_long=600, max_new=448, K=6, Tmax=1408, max_tok=6000, lr=1.5e-5, budget_s=520, kd=0.7, keep_best=True, tails=FT_TAILS, eval_every=120,
                         long=dict(n=400, lmin=2700, lmax=7300, max_new=640, wc=2112, win=2048, wfull=2560, bs=3, tails=FT_LONG_TAILS))),
    # 2026-11-13: second fine-tune: 2x the text, soft targets (the target's top-8 distribution), best checkpoint by held-out objective; old vs new head at 1 / 4 / 16 users
    'ft2': dict(MULTI, **GQ, arms=[], marms=_ft2(), ft=dict(tag='ft2', n_short=2800, n_long=1100, max_new=448, K=6, Tmax=1408, max_tok=6000, lr=1.5e-5, budget_s=390, kd=0.7, keep_best=True,
                                                         tails=FT_TAILS, eval_every=150)),
    # 2026-11-13: fine-tune the draft head for the 4-bit engine (ft_head.py), then old head vs new head on the benchmark prompts (not used for training)
    'ft1': dict(MULTI, **GQ, arms=[], marms=_ft1(), ft=dict(tag='ft1', n_short=1400, n_long=600, max_new=448, K=6, Tmax=1408, max_tok=6000, lr=2e-5, budget_s=330, tails=FT_TAILS, eval_every=400)),
    # 2026-11-13: 24 Python tasks, 1-logit margin (48/8/8) vs the path-level rule (60/10/6), 12 draws each; score with python3 py_eval.py py3
    'py3': dict(workload='pytasks', max_new=640, S=3072, profile=False, pipe=False, SCR=128, ESCR=256, bks={64: 128, 128: 128}, system=SYS_EAGLE, gptq=['t'], gptq_tag='et_v1', texts=True, arms=_py3()),
    # 2026-11-13 results table: 3 and 8 users under the path rule (3 draws); wall tok/s including graph-captured prompt prefills at 1/2/4/8/16 users
    'tb1': dict(MULTI, **GQ, arms=[], marms=_tb1()),
    'kp1': dict(MULTI, **GQ, arms=[], max_new=192, marms=[SP(U, M, d, k, jobs=U, sfx='_kp', relax=2.0, lam=1.5, kprof=True, **dict(STACK, qbu=32, dksp=dk)) for U, M, d, k, dk in
                                                   ((16, 8, 6, 2, 0), (16, 12, 7, 2, 0), (16, 16, 8, 2, 0), (8, 16, 8, 2, 2), (8, 24, 8, 3, 2))]),   # where does a 16-user round's time go as rows grow?
    # 2026-11-13 headline, one user, 4 draws: the engine at takeover (stack, 1-logit margin) vs now (K-split down, path-level acceptance, 60/10/6), BF16-scored
    'hd_long': dict(MULTI, **GQ, arms=[], marms=_hd(8, (48, 9, 6))),
    'hd_mix': dict({k_: v_ for k_, v_ in MULTI.items() if k_ != 'workload'}, **GQ, max_new=512, arms=[], marms=_hd(28, (48, 8, 8))),
    # 2026-11-13: larger / deeper single-user trees under the path-level rule, BF16 scoring on the candidates; 2-user depth
    'tr2': dict(MULTI, **GQ, ESCR=512, arms=[], marms=_tr2()),
    # 2026-11-13: trees under the path-level rule (deeper pays?) at 1 user; rule vs margin at 4 and 16 users; 3 draws
    'tr1': dict(MULTI, **GQ, arms=[], marms=_tr1()),
    # 2026-11-13: path-level acceptance (tokens - lam * sum of gaps, single-gap cap) vs the 1-logit margin: 6 draws, BF16 agreement / NLL of the emitted text
    'ar2': dict(MULTI, **GQ, arms=[], marms=_ar2()),
    # 2026-11-13: acceptance-rule pilot: per-node logit gaps and parents of every round's tree (1 user, margin 1 engine), 8 prompts x 150 rounds
    'ar1': dict(MULTI, **GQ, arms=[], marms=[SP(1, 48, 8, 8, jobs=8, fmt='nvfp4g@1.0', relax=1.0, pool_pilot=150, pool_batches=8, ks=2, **STACK),
                                               SP(1, 48, 9, 6, jobs=8, fmt='nvfp4g@1.0', relax=1.0, pool_pilot=150, pool_batches=8, ks=2, **STACK)]),
    # 2026-11-13: generation with the two-stage activation code (torch emulation, slow): tokens/round and BF16 agreement of the emitted text vs margin
    'pp2': dict(workload='long1k', max_new=1024, S=3072, pipe=False, SCR=128, ESCR=256, bks={64: 128, 128: 128}, system=SYS_EAGLE, gptq=['t'], gptq_tag='et_v1', score=True, arms=_pp2()),
    # 2026-11-13: is the 4-bit target's loss vs BF16 in the activations? (teacher-forced on 8 prompt documents)
    'pp1': dict(MULTI, **GQ, arms=[], prec_pilot=8, marms=[SP(1, 48, 8, 8, jobs=1, fmt='nvfp4g', relax=1.0, **STACK)]),
    # 2026-11-13: MLP `down` GEMM as one [2M] x [2N, K/2] product (solo.KSPLIT = 2): equivalence check, ms/round and tok/s, 3 draws at 1 and 4 users
    'ks1': dict(MULTI, **GQ, arms=[], marms=_ks1()),
    # 2026-11-13: prompt prefill as CUDA graphs per length bucket (multi.Prefiller) vs eager: prefill ms, wall tok/s with refills, same tokens?
    'pf1': dict(MULTI, **GQ, arms=[], marms=_pf1()),
    # 2026-11-13: wider beams (tk 4) at the same verify rows, and tiers for 2 / 3 / 6 / 12 users sized to <= 148 attention programs; 2 draws
    'br3': dict(MULTI, **GQ, arms=[], marms=_br3()),
    # 2026-11-13: attention tile per user (qbu) and head key splits (dksp) so that attention stays <= ~148 programs at 8/16 users; row-sharing pilot
    'br2': dict(MULTI, **GQ, arms=[], marms=_br2()),
    # 2026-11-13 (Fable takeover): where does a round's time go past 64 verify rows? GEMM / glue us-per-call vs rows, 64-row tiers at 8/16 users, per-kernel profiles
    'br1': dict(MULTI, **GQ, arms=[], bench_rows=[8, 32, 48, 64, 65, 96, 128, 129, 256], marms=_br1()),
    'mp2': dict(MULTI, **GQ, arms=[], marms=_mp2()),
    # port of the single-user stack: old live engine (RTN target, no stack) vs new (GPTQ target + stack), margin 1, 3 paired draws at 1 and 4 users
    'mp1': dict(MULTI, **GQ, arms=[], marms=_mp1()),
    # multi-user: U users share each round's kernel launches. 24 prompts (8 documents x 3 writing tasks), ~0.8-1.1K tokens in, <= 1,024 out.
    # NOT YET RUN (written after the workspace spend limit was hit): lossy logit-gap acceptance on top of the m1 shapes; pick the trees from m1 first.
    'm2': dict(MULTI, quality_ref='bf16_plain8', arms=[], marms=[
        MA('p1', 'nvfp4', 'mplain', 1, jobs=8), SP(1, 60, 6, 10, jobs=8, ref='p1', q=True),
        SP(4, 16, 6, 4, jobs=8, ref='s1_60_6_10', q=True), SP(4, 16, 6, 4, jobs=8, relax=0.5, sfx='_r05', ref='s4_16_6_4', q=True), SP(4, 16, 6, 4, jobs=8, relax=1.0, sfx='_r10', ref='s4_16_6_4', q=True),
        SP(8, 16, 6, 4, jobs=16, ref='s1_60_6_10', q=True), SP(8, 16, 6, 4, jobs=16, relax=0.5, sfx='_r05', ref='s8_16_6_4', q=True), SP(8, 16, 6, 4, jobs=16, relax=1.0, sfx='_r10', ref='s8_16_6_4', q=True),
        SP(16, 8, 6, 2, jobs=32, ref='s1_60_6_10', q=True), SP(16, 8, 6, 2, jobs=32, relax=0.5, sfx='_r05', ref='s16_8_6_2', q=True), SP(16, 8, 6, 2, jobs=32, relax=1.0, sfx='_r10', ref='s16_8_6_2', q=True),
        MA('bf16_plain8', 'bf16', 'mplain', 8, jobs=24)]),
    # live.py self-test (function go_live): makes /solo/live_cache if missing, then cold build + LiveServer under an arrival pattern
    'live1': dict(live=True, relax=1.0, seed_jit=f'/solo/cache/{KEY}/flashinfer', force_make=os.environ.get('SOLO_FORCE_MAKE') == '1'),
    'live3': dict(live=True, relax=1.0, bf16=False),
    'live6': dict(live=True, relax=1.0, bf16=False, force_make=True, refresh=True, prefill_check=10),   # rebuild the cache for the ported engine (GPTQ target + stack), refresh, self-test
    'burst1': dict(live=True, relax=1.0, bf16=False, burst_only=True, reps=4, burst_sets={'new_1_2_3_4_8_16': None, 'old_1_4_8_16': {'1': [48, 8, 8], '4': [16, 8, 2], '8': [16, 8, 2, {'qbu': 32, 'dksp': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}}),   # burst arrivals: tiers with and without the 2/3-user tiers
    # 2026-11-13 night: two heads. Short-context engines keep ft2; the long-context engines use ft2's cache-writing half + ftl1's q / o / MLP (run ftl1c).
    # Built in its own cache directory (the site's /solo/live_cache is not touched); second arm = ftl1 as the only head, for comparison.
    'live16': dict(live=True, relax=1.0, bf16=True, cache_dir='/solo/live_cache_next', force_make=True, refresh=True, prefill_check=4, env={'SOLO_HEAD_LONG': 'ftl1', 'SOLO_HEAD_ALT': 'ftl1'},
                   ctx_lens=[1000, 2000, 3000, 4000, 8000, 16000, 32000], ctx_users=[1, 4, 16], ctx_reps=3, ctx_new=400, ctx_pool=136, ctx_arms=[dict(name='two_heads'), dict(name='ftl1_only', head='alt')]),
    # 2026-11-13 evening: prompt reading by NVIDIA's context kernel + 64K context. In /solo/live_cache_next (a copy of the live cache); the live site is frozen.
    'live18': dict(live=True, relax=1.0, bf16=True, cache_dir='/solo/live_cache_next', clone_from='/solo/live_cache', refresh=True, prefill_check=4,
                   ctx_lens=[1000, 4000, 8000, 16000, 32000, 48000, 64000], ctx_users=[1, 4, 16], ctx_reps=2, ctx_new=400, ctx_pool=264,
                   ctx_arms=[dict(name='native_prefill', pfcheck=[3000, 8000, 32000, 64000])]),
    # FP8 target cache, real (SOLO_KV_FP8=1), in /solo/live_cache_next: quality vs the bf16 cache (teacher-forced), context sweep 1-64K at 1/4/16 users, self-test
    # dual cache: short engines bf16, long engines FP8 (SOLO_KV_FP8=1 allocates the FP8 copy). Two arms in one process: without / with the FP8 long engines.
    # bigger trees on the FP8 long-context engines (attention there reads each key once for all of a user's rows)
    # candidate build (defaults: 64K chats, native prompt reading, FP8 long-context engines, 12-node 16-user long tree) in /solo/live_cache_next; the site is frozen
    'live21': dict(live=True, relax=1.0, bf16=True, cache_dir='/solo/live_cache_next', refresh=True, prefill_check=4,
                   ctx_lens=[1000, 2000, 4000, 8000, 16000, 32000, 64000], ctx_users=[1, 4, 16], ctx_reps=3, ctx_new=400, ctx_pool=260, ctx_arms=[dict(name='candidate', tf=True)]),
    'ts1': dict(live=True, relax=1.0, burst_only=True, cache_dir='/solo/live_cache_v21', ctx_lens=[1000, 2000], ctx_users=[8, 16], ctx_reps=2, ctx_new=400, ctx_pool=64,     # short-context trees for 8 / 16 users after the qbu fix
                ctx_arms=[dict(name='base', tiers=[8, 16], tiers_long={}),
                          dict(name='u16_12x7', tiers=[8, 16], tiers_long={}, tiers_spec={'16': [12, 7, 2, {'qbu': 32, 'dksp': 0}]}, users=[16]),
                          dict(name='u16_16x8', tiers=[8, 16], tiers_long={}, tiers_spec={'16': [16, 8, 2, {'qbu': 32, 'dksp': 0}]}, users=[16]),
                          dict(name='u8_24x8', tiers=[8, 16], tiers_long={}, tiers_spec={'8': [24, 8, 3, {'qbu': 32, 'dksp': 2}]}, users=[8]),
                          dict(name='u8_32x9', tiers=[8, 16], tiers_long={}, tiers_spec={'8': [32, 9, 4, {'qbu': 32, 'dksp': 2}]}, users=[8]),
                          dict(name='base2', tiers=[8, 16], tiers_long={})]),
    'tr16': dict(live=True, relax=1.0, burst_only=True, cache_dir='/solo/live_cache_next', env={'SOLO_KV_FP8': '1'}, ctx_lens=[8000, 32000, 64000], ctx_users=[4, 16], ctx_reps=1, ctx_new=400, ctx_pool=260,
                 ctx_arms=[dict(name='base', tiers_long={'4': [16, 8, 2, {'ks': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}, tiers=[4, 16]),
                           dict(name='t16_16x8', tiers_long={'4': [32, 8, 4, {'ks': 2}], '16': [16, 8, 2, {'qbu': 32, 'dksp': 0}]}, tiers=[4, 16]),
                           dict(name='t16_12x7', tiers_long={'4': [24, 8, 3, {'ks': 2}], '16': [12, 7, 2, {'qbu': 32, 'dksp': 0}]}, tiers=[4, 16])]),
    'live20': dict(live=True, relax=1.0, bf16=True, cache_dir='/solo/live_cache_next', refresh=True, prefill_check=4, env={'SOLO_KV_FP8': '1'},
                   ctx_lens=[1000, 2000, 4000, 8000, 16000, 32000, 64000], ctx_users=[1, 4, 16], ctx_reps=2, ctx_new=400, ctx_pool=260,
                   ctx_arms=[dict(name='bf16_only', kv8=False, tf=True), dict(name='fp8_long', kv8=True, tf=True)]),
    'live19': dict(live=True, relax=1.0, bf16=True, cache_dir='/solo/live_cache_next', refresh=True, prefill_check=4, env={'SOLO_KV_FP8': '1'}, kvq=True, kvq_pool=40, kvq_lens=[4000, 16000, 32000, 60000], kvq_n=2, kvq_new=300,
                   ctx_lens=[1000, 4000, 8000, 16000, 32000, 64000], ctx_users=[1, 4, 16], ctx_reps=2, ctx_new=400, ctx_pool=264, ctx_arms=[dict(name='fp8_cache')]),
    'pp2': dict(live=True, burst_only=True, pprobe=True, cache_dir='/solo/live_cache_next', ctx_pool=120, env={'SOLO_KV_FP8': '1'}, pf_lens=[], rd=[[1, 1500], [1, 4000], [16, 1500], [16, 4000]]),   # FP8 cache: where short rounds lose time
    'pp2b': dict(live=True, burst_only=True, pprobe=True, cache_dir='/solo/live_cache_next', ctx_pool=120, pf_lens=[], rd=[[1, 1500], [1, 4000], [16, 1500], [16, 4000]]),   # same, bf16 cache
    'kvq1': dict(live=True, burst_only=True, kvq=True, cache_dir='/solo/live_cache_next', ctx_pool=120, kvq_lens=[4000, 16000, 32000, 60000], kvq_n=2, kvq_new=300),   # FP8 cache quality, emulated
    'pp1': dict(live=True, burst_only=True, pprobe=True, ctx_pool=200, env={'SOLO_CAP': '65536'}, pf_lens=[4096, 16384, 32768, 65000],
                rd=[[1, 1500], [1, 8000], [1, 30000], [16, 1500], [16, 4000], [16, 16000]]),   # where prompt reading and 16-user rounds spend their time; native context kernel
    'live17': dict(live=True, relax=1.0, bf16=True, force_make=True, backup_as='live_cache_prev_ft2_head', refresh=True, prefill_check=4),   # head ftl1 as the only head: rebuild the site's cache, refresh, self-test, BF16 agreement
    'live15': dict(live=True, relax=1.0, bf16=True, refresh=True, prefill_check=4, ctx_lens=[1000, 2000, 3000, 4000, 8000, 16000, 32000], ctx_users=[1, 4, 16], ctx_reps=3, ctx_new=400, ctx_pool=136,
                   ctx_arms=[dict(name='default')]),   # long-context engines (hybrid context scan) on by default: refresh, context sweep, self-test, BF16 agreement
    'ctx8': dict(live=True, relax=1.0, bf16=False, burst_only=True, env={'SOLO_LONG_AT': '3072'}, ctx_lens=[4000], ctx_users=[1], ctx_reps=1, ctx_new=100, ctx_pool=64,
                 ctx_arms=[dict(name='pair', tiers=[1, 16], tiers_long={'1': [60, 10, 6, {'ks': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}, check=True, pair=120, users=[1], lens=[4000])]),   # hybrid vs plain vs control on identical trees
    'ctx7': dict(live=True, relax=1.0, bf16=False, burst_only=True, env={'SOLO_LONG_AT': '3072'}, ctx_lens=[4000], ctx_users=[1], ctx_reps=1, ctx_new=200, ctx_pool=64,
                 ctx_arms=[dict(name='diag', tiers=[1, 16], tiers_long={'1': [60, 10, 6, {'ks': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}, check=True, users=[1], lens=[4000])]),   # per-row attention outputs vs a torch reference
    'ctx6': dict(live=True, relax=1.0, bf16=False, burst_only=True, env={'SOLO_LONG_AT': '3072'}, ctx_lens=[4000, 8000, 16000, 32000], ctx_users=[1, 16], ctx_reps=2, ctx_new=400, ctx_pool=136,
                 ctx_arms=[dict(name='precheck', tiers=[1], tiers_long={'1': [60, 10, 6, {'ks': 2}]}, check=True, pick=True, check_variants=[[True, True], [False, True], [False, False], [True, False]], users=[1], lens=[4000]),
                           dict(name='hyb', tiers=[1, 16], tiers_long={'1': [60, 10, 6, {'ks': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}, check=True),
                           dict(name='hyb_big16', tiers=[1, 16], tiers_long={'16': [16, 8, 2, {'qbu': 32, 'dksp': 0}]}, users=[16])]),   # which PDL choice makes the hybrid path exact; then the sweep
    'ctx5': dict(live=True, relax=1.0, bf16=False, refresh=True, burst_only=True, env={'SOLO_LONG_AT': '3072'}, ctx_lens=[1000, 4000, 8000, 16000, 32000], ctx_users=[1, 16], ctx_reps=2, ctx_new=400, ctx_pool=136, ctx_probe=True,
                 ctx_arms=[dict(name='plain', tiers=[1, 16], long_at=0, users=[1]),
                           dict(name='hyb', tiers=[1, 16], tiers_long={'1': [60, 10, 6, {'ks': 2}], '16': [8, 6, 2, {'qbu': 32, 'dksp': 0}]}, check=True),
                           dict(name='hyb_big16', tiers=[1, 16], tiers_long={'16': [16, 8, 2, {'qbu': 32, 'dksp': 0}]}, users=[16], lens=[4000, 8000, 16000, 32000])]),   # hybrid context scan (NVIDIA native decode kernel) per context class
    'ctx4': dict(live=True, relax=1.0, bf16=False, refresh=True, burst_only=True, ctx_lens=[1000, 2000, 3000, 4000, 8000, 16000, 32000], ctx_users=[1, 16], ctx_reps=3, ctx_new=400, ctx_pool=136),   # head window 2048 past 2,560 tokens of context: 1 and 16 users
    'ctx3': dict(live=True, relax=1.0, bf16=False, refresh=True, burst_only=True, ctx_lens=[1000, 2000, 4000, 8000, 16000, 32000], ctx_users=[1], ctx_new=400, ctx_pool=64, ctx_wins=[2048, 1024, 4096, 0]),   # pure recent window for the draft head
    'ctx2': dict(live=True, relax=1.0, bf16=False, burst_only=True, ctx_lens=[2000, 4000, 8000, 16000, 32000], ctx_users=[1], ctx_new=300, ctx_pool=64, ctx_wins=[0, 1024, 2048, 4096]),   # why does the draft head fail at long context? head attention window sweep
    'ctx1': dict(live=True, relax=1.0, bf16=False, refresh=True, burst_only=True, ctx_lens=[1000, 8000, 16000, 32000], ctx_users=[1, 16], ctx_new=600, ctx_pool=136),   # per-job cache blocks: refresh (long prompts), speed at 1K-32K context, 1 and 16 users
    'live14': dict(live=True, relax=1.0, bf16=True, force_make=True, backup_as='live_cache_prev_eagle3_head', refresh=True, prefill_check=4),   # fine-tuned draft head ft2 in the cache: rebuild weights, refresh, self-test, BF16 agreement
    'live13': dict(live=True, relax=1.0, bf16=False, refresh=True, prefill_check=4),   # don't-stop mode (per-job stop-token ban): refresh, self-test
    'live12': dict(live=True, relax=1.0, bf16=True, refresh=True, prefill_check=6),   # 1-user tier 60/10/6: refresh, self-test, BF16 agreement
    'live11': dict(live=True, relax=1.0, bf16=False, refresh=True, prefill_check=10),   # on-demand capture of long-prompt prefill graphs: refresh, self-test
    'live10': dict(live=True, relax=1.0, bf16=True, refresh=True, prefill_check=10, reps=4, burst_sets={'path_rule': None, 'margin_1': None}),   # path-level acceptance + lazy long-prompt prefill graphs: refresh, burst A/B vs plain margin, self-test
    'live9': dict(live=True, relax=1.0, bf16=True, refresh=True, prefill_check=10, reps=4, burst_sets={'ks2_tiers_1_4': None}),   # K-split down GEMM in tiers 1-4: refresh jit.tar, burst, self-test, BF16 agreement
    'live8': dict(live=True, relax=1.0, bf16=False, refresh=True, prefill_check=10, reps=4, burst_sets={'graph_prefill': None, 'eager_prefill': {'pf_buckets': []}}),   # graph-captured prompt prefill: refresh jit.tar, burst A/B vs eager, self-test
    'live7': dict(live=True, relax=1.0, bf16=True, refresh=True, prefill_check=10),       # 2026-11-13 tiers 1/2/3/4/8/16 with per-tier depth and attention options: refresh jit.tar, self-test, BF16 agreement
    'live4': dict(live=True, relax=1.0, bf16=False, refresh=True, prefill_check=30),      # refresh jit.tar, then 30 random-length solo prefills + self-test
    'live5': dict(live=True, relax=1.0, bf16=False, prefill_check=30, seed=11),           # fresh container, archive as is: the same checks          # self-test only (no BF16 check): cold-start timing
    # the same self-test, then the same arrival pattern with depth-9 tiers (head scratch 512 slots) for comparison
    'live2': dict(live=True, relax=1.0, variants=[dict(name='depth9', env={'SOLO_ESCR': '512'}, tiers={'1': [48, 9, 6], '4': [16, 9, 4], '8': [16, 9, 4], '16': [8, 9, 2]})]),
    'm1': dict(MULTI, quality_ref='bf16_plain8', arms=[], marms=[
        MA('p1', 'nvfp4', 'mplain', 1, jobs=8), SP(1, 48, 9, 6, jobs=24, ref='p1', q=True),
        MA('p4', 'nvfp4', 'mplain', 4, jobs=8, ref='p1'), SP(4, 16, 6, 4, jobs=8, ref='s1_48_9_6', ref2='p1', q=True), SP(4, 32, 9, 6, jobs=8, ref='s1_48_9_6', ref2='p1', q=True),
        MA('p8', 'nvfp4', 'mplain', 8, jobs=16, ref='p1'), SP(8, 16, 6, 4, jobs=16, ref='s1_48_9_6', ref2='p1', q=True), SP(8, 8, 6, 2, jobs=16, ref='s1_48_9_6', ref2='p1', q=True),
        MA('p16', 'nvfp4', 'mplain', 16, jobs=32, ref='p1'), SP(16, 8, 6, 2, jobs=32, ref='s1_48_9_6', ref2='p1', q=True), SP(16, 16, 6, 4, jobs=32, ref='s1_48_9_6', ref2='p1', q=True),
        # LOSSY: a draft token within 1 logit of the target's best is accepted
        SP(1, 48, 9, 6, jobs=8, relax=1.0, sfx='_r10', ref='s1_48_9_6', q=True), SP(4, 32, 9, 6, jobs=8, relax=1.0, sfx='_r10', ref='s1_48_9_6', q=True),
        SP(8, 16, 6, 4, jobs=16, relax=1.0, sfx='_r10', ref='s1_48_9_6', q=True), SP(16, 8, 6, 2, jobs=32, relax=1.0, sfx='_r10', ref='s1_48_9_6', q=True),
        MA('bf16_plain8', 'bf16', 'mplain', 8, jobs=8)]),
    'prof3': dict(limit=8, max_new=160, system=SYS_EAGLE, profile=True, kprof=True, gap_check=True, quality_ref='bf16_plain', samples=200, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain'),
        A('fp4_spec2_e4', 'nvfp4', 'spec2', efmt='nvfp4', ref='fp4_plain'),
        A('fp4_spec2_e4_r2', 'nvfp4', 'spec2', efmt='nvfp4', ref='fp4_plain', rpl=2),
        A('fp4_spec2_e4_r3', 'nvfp4', 'spec2', efmt='nvfp4', ref='fp4_plain', rpl=3),
        A('fp4_spec2_eb', 'nvfp4', 'spec2', ref='fp4_plain', rpl=2),
        A('bf16_spec2', 'bf16', 'spec2', ref='bf16_plain', rpl=2)]),
    'prof4': dict(limit=8, max_new=160, system=SYS_EAGLE, profile=True, kprof=True, quality_ref='bf16_plain', bench_gemm=[1, 10, 16, 32, 60], bench_backends=['cutlass'], arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_spec2_e4', 'nvfp4', 'spec2', efmt='nvfp4', ref='fp4_plain'),
        A('fp4_spec2_eb', 'nvfp4', 'spec2', ref='fp4_plain'),
        A('bf16_spec2', 'bf16', 'spec2', ref='bf16_plain')]),
    's1': dict(limit=8, max_new=160, profile=True, kprof=True, quality_ref='bf16_plain', samples=200, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_1b_t4d8', 'nvfp4', 'spec2', efmt='nvfp4', tk=4, depth=8, total=36, ref='fp4_plain'),
        A('fp4_1b_t4d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=4, depth=6, total=28, ref='fp4_plain'),
        A('fp4_1b_t4d11', 'nvfp4', 'spec2', efmt='nvfp4', tk=4, depth=11, total=48, ref='fp4_plain'),
        A('fp4_1b_t8d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='fp4_plain'),
        A('fp4_1b_t8d9', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=9, total=60, ref='fp4_plain'),
        A('fp4_1b_t2d8', 'nvfp4', 'spec2', efmt='nvfp4', tk=2, depth=8, total=18, ref='fp4_plain'),
        A('fp4_1bbf16_t4d8', 'nvfp4', 'spec2', efmt='bf16', tk=4, depth=8, total=36, ref='fp4_plain'),
        A('bf16_1b_t4d8', 'bf16', 'spec2', efmt='nvfp4', tk=4, depth=8, total=36, ref='bf16_plain')]),
    'trp': dict(limit=12, max_new=8, tr_pilot='nvfp4', tr_prompts=12, tr_rounds=40, arms=[A('fp4_1b_t8d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56)]),
    's2': dict(limit=8, max_new=160, profile=True, kprof=True, quality_ref='bf16_plain', pdl=os.environ.get('SOLO_PDL', '1') == '1', bks={64: int(os.environ.get('SOLO_BK1', '64'))}, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_1b_t8d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='fp4_plain'),
        A('fp4_1b_t4d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=4, depth=6, total=28, ref='fp4_plain'),
        A('fp4_1b_t8d4', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain'),
        A('bf16_1b_t8d6', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='bf16_plain')]),
    's3': dict(limit=8, max_new=160, profile=True, quality_ref='bf16_plain', bks={64: 128}, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_plain_nopipe', 'nvfp4', 'plain', pipe=False), A('fp4_plain_nopdl', 'nvfp4', 'plain', pdl=False), A('fp4_plain_nopdl_nopipe', 'nvfp4', 'plain', pdl=False, pipe=False),
        A('fp4_1b_t8d4', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain'),
        A('fp4_1b_t8d4_nopipe', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain', pipe=False),
        A('fp4_1b_t8d4_nopdl', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain', pdl=False),
        A('fp4_1b_t8d4_nopdl_nopipe', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain', pdl=False, pipe=False),
        A('fp4_1b_t8d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='fp4_plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_1b_t8d3', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=3, total=32, ref='fp4_plain'),
        A('bf16_1b_t8d6', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='bf16_plain')]),
    'final': dict(max_new=512, S=3072, hf_check=True, profile=True, gap_check=True, quality_ref='bf16_plain', samples=400, pipe=False, bks={64: 128}, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('bf16_1b_t8d5', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='bf16_plain')]),
    'final_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, gap_check=True, quality_ref='bf16_plain', samples=400, pipe=False, bks={64: 128}, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('bf16_1b_t8d5', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='bf16_plain')]),
    'long_bk': dict(workload='long1k', max_new=1024, S=3072, limit=4, profile=True, pipe=False, SCR=int(os.environ.get('SOLO_SCR', '256')), ESCR=256,
                    bks={64: int(os.environ.get('SOLO_BK1', '256')), 128: int(os.environ.get('SOLO_BK8', '256'))}, arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_1b_t8d4', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=4, total=40, ref='fp4_plain')]),
    'e1': dict(limit=8, max_new=160, profile=True, pipe=False, bks={64: 128}, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_eagle_t10d7', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=7, total=60, ref='fp4_plain'),
        A('fp4_eagle_t10d6', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('fp4_eagle_t8d5', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain')]),
    'fe': dict(max_new=512, S=3072, hf_check=True, profile=True, gap_check=True, quality_ref='bf16_plain', samples=300, pipe=False, bks={64: 128},
               system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_head_t10d6', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('bf16_head_t10d6', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain')]),
    'fe_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, gap_check=True, quality_ref='bf16_plain', samples=300, pipe=False, bks={64: 128},
                    system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_head_t10d6', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('bf16_head_t10d6', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain'),
        A('fp4_1b_t8d5', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain')]),
    'samp1': dict(limit=8, max_new=160, profile=True, pipe=False, bks={64: 128}, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'), A('fp4_plain_samp', 'nvfp4', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('fp4_head_greedy', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('fp4_head_samp', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('fp4_1b_samp', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('bf16_plain_samp', 'bf16', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('bf16_head_samp', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('bf16_1b_samp', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='bf16_plain_samp', samp=[0.7, 20, 0.8, 1])]),
    'sk1': dict(workload='long1k', max_new=1024, S=3072, limit=4, profile=True, pipe=False, bks={64: 128}, system=SYS_EAGLE, arms=[
        A('fp4_plain', 'nvfp4', 'plain'), A('fp4_plain_sk4', 'nvfp4', 'plain', splitk=4),
        A('fp4_head', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('fp4_head_sk4', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', splitk=4),
        A('fp4_head_sk8', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', splitk=8),
        A('fp4_head_sk4_200', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', splitk=4, split_at=200),
        A('fp4_1b_sk4', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain', splitk=4)]),
    'sk2': dict(workload='long1k', max_new=1024, S=3072, limit=4, profile=True, pipe=False, SCR=128, bks={64: 128, 128: int(os.environ.get('SOLO_BK8', '128'))}, system=SYS_EAGLE, splitk=4, arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_head_t10d6_60', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('fp4_head_t10d7_60', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=7, total=60, ref='fp4_plain'),
        A('fp4_head_t10d7_90', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=7, total=90, ref='fp4_plain'),
        A('fp4_head_t10d6_90', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=90, ref='fp4_plain'),
        A('fp4_head_t12d7_120', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=12, depth=7, total=120, ref='fp4_plain'),
        A('fp4_head_t8d5_48', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_head_t10d6_60_sk2', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', splitk=2)]),
    'kl': dict(workload='long1k', max_new=1024, S=3072, limit=1, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, system=SYS_EAGLE, splitk=2, kprof_long=True, arms=[
        A('fp4_head_t10d6_60', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60)]),
    'fin2': dict(max_new=512, S=3072, hf_check=True, profile=True, gap_check=True, quality_ref='bf16_plain', samples=300, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2,
                 system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_head', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('bf16_head', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain'),
        A('fp4_1b', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_plain_samp', 'nvfp4', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('fp4_head_samp', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('fp4_1b_samp', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('bf16_plain_samp', 'bf16', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('bf16_head_samp', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain_samp', samp=[0.7, 20, 0.8, 1])]),
    'fin2_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, gap_check=True, quality_ref='bf16_plain', samples=300, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2,
                      system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('fp4_head', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('bf16_head', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain'),
        A('fp4_1b', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('fp4_plain_samp', 'nvfp4', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('fp4_head_samp', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('fp4_1b_samp', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1])]),
    'qb1': dict(workload='long1k', max_new=1024, S=3072, limit=4, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, system=SYS_EAGLE, arms=[
        A('fp4_plain', 'nvfp4', 'plain', splitk=2),
        A('head_q16_k2', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=16, splitk=2),
        A('head_q32_k2', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=32, splitk=2),
        A('head_q64_k2', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=64, splitk=2),
        A('head_q64_k1', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=64),
        A('head_q32_k1', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=32),
        A('head_q64_k4', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain', qbl=64, splitk=4),
        A('1b_q64_k2', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain', qbl=64, splitk=2)]),
    'fin3': dict(max_new=512, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=SYS_EAGLE, arms=[
        A('fp4_plain_samp', 'nvfp4', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('fp4_head_samp', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('fp4_1b', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48),
        A('fp4_1b_samp', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('bf16_plain_samp', 'bf16', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('bf16_head_samp', 'bf16', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='bf16_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('bf16_1b_samp', 'bf16', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='bf16_plain_samp', samp=[0.7, 20, 0.8, 1])]),
    'fin3_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=SYS_EAGLE, arms=[
        A('fp4_plain_samp', 'nvfp4', 'plain', samp=[0.7, 20, 0.8, 1]),
        A('fp4_head_samp', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1]),
        A('fp4_1b_samp', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain_samp', samp=[0.7, 20, 0.8, 1])]),
    'g1': dict(max_new=512, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=SYS_EAGLE, gptq=['e', 's'], arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('head_rtn', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('head_gptq', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4g', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('1b_rtn', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=5, total=48, ref='fp4_plain'),
        A('1b_gptq', 'nvfp4', 'spec2', efmt='nvfp4g', tk=8, depth=5, total=48, ref='fp4_plain')]),
    'g2': dict(max_new=512, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=SYS_EAGLE, gptq=['e', 't'], gptq_tag='et_v1', quality_ref='bf16_plain', arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'), A('fp4g_plain', 'nvfp4g', 'plain'),
        A('head_rtn_on_rtn', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('head_gptq_on_gptq', 'nvfp4g', 'spec2', drafter='eagle', efmt='nvfp4g', tk=10, depth=6, total=60, ref='fp4g_plain'),
        A('head_rtn_on_gptq', 'nvfp4g', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4g_plain')]),
    'd1': dict(max_new=512, S=3072, limit=12, profile=True, kprof=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('head_yuhuili', 'nvfp4', 'spec2', drafter='eagle', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('head_nebius', 'nvfp4', 'spec2', drafter='nebius', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('dflash_t8_60', 'nvfp4', 'spec2', drafter='dflash', tk=8, depth=8, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('dflash_t8_32', 'nvfp4', 'spec2', drafter='dflash', tk=8, depth=8, total=32, efmt='nvfp4', ref='fp4_plain'),
        A('dflash_t4_16', 'nvfp4', 'spec2', drafter='dflash', tk=4, depth=8, total=16, efmt='nvfp4', ref='fp4_plain'),
        A('dflash_t2_10', 'nvfp4', 'spec2', drafter='dflash', tk=2, depth=8, total=10, efmt='nvfp4', ref='fp4_plain'),
        A('dflash_bf16_t8_60', 'nvfp4', 'spec2', drafter='dflash', efmt='bf16', tk=8, depth=8, total=60, ref='fp4_plain')]),
    'n1': dict(max_new=512, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('neb_t10d6_60', 'nvfp4', 'spec2', tk=10, depth=6, total=60, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d6_60_s1000', 'nvfp4', 'spec2', tk=10, depth=6, total=60, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d6_60_nosplit', 'nvfp4', 'spec2', tk=10, depth=6, total=60, splitk=0, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d7_60', 'nvfp4', 'spec2', tk=10, depth=7, total=60, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d5_60', 'nvfp4', 'spec2', tk=10, depth=5, total=60, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t8d6_48', 'nvfp4', 'spec2', tk=8, depth=6, total=48, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d6_40', 'nvfp4', 'spec2', tk=10, depth=6, total=40, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d8_60', 'nvfp4', 'spec2', tk=10, depth=8, total=60, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain')]),
    'n1_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('neb_t10d6_60', 'nvfp4', 'spec2', tk=10, depth=6, total=60, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d6_60_s1000', 'nvfp4', 'spec2', tk=10, depth=6, total=60, split_at=1000, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d7_60', 'nvfp4', 'spec2', tk=10, depth=7, total=60, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t8d6_48', 'nvfp4', 'spec2', tk=8, depth=6, total=48, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('neb_t10d6_40', 'nvfp4', 'spec2', tk=10, depth=6, total=40, drafter='nebius', efmt='nvfp4', ref='fp4_plain'),
        A('yuh_t10d6_60', 'nvfp4', 'spec2', tk=10, depth=6, total=60, drafter='eagle', efmt='nvfp4', ref='fp4_plain')]),
    'p1': dict(max_new=512, S=3072, limit=12, profile=True, kprof=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('head_yuhuili', 'nvfp4', 'spec2', drafter='eagle', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_bf16_t8d12_60', 'nvfp4', 'spec2', drafter='pard', efmt='bf16', tk=8, depth=12, total=60, ref='fp4_plain'),
        A('pard_t8d12_60', 'nvfp4', 'spec2', tk=8, depth=12, total=60, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d14_60', 'nvfp4', 'spec2', tk=8, depth=14, total=60, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d9_60', 'nvfp4', 'spec2', tk=8, depth=9, total=60, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d7_60', 'nvfp4', 'spec2', tk=8, depth=7, total=60, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d12_40', 'nvfp4', 'spec2', tk=8, depth=12, total=40, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t4d12_24', 'nvfp4', 'spec2', tk=4, depth=12, total=24, drafter='pard', efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d12_90', 'nvfp4', 'spec2', tk=8, depth=12, total=90, drafter='pard', efmt='nvfp4', ref='fp4_plain')]),
    'p2': dict(max_new=512, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, split_at=1000, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('head_yuhuili', 'nvfp4', 'spec2', drafter='eagle', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('head_nebius', 'nvfp4', 'spec2', drafter='nebius', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d12_60', 'nvfp4', 'spec2', drafter='pard', tk=8, depth=12, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d9_60', 'nvfp4', 'spec2', drafter='pard', tk=8, depth=9, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t6d14_48', 'nvfp4', 'spec2', drafter='pard', tk=6, depth=14, total=48, efmt='nvfp4', ref='fp4_plain')]),
    'p2_long': dict(workload='long1k', max_new=1024, S=3072, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, splitk=2, system=(SYS_EAGLE if os.environ.get('SOLO_SYS') == '1' else None), arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('head_yuhuili', 'nvfp4', 'spec2', drafter='eagle', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('head_nebius', 'nvfp4', 'spec2', drafter='nebius', tk=10, depth=6, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d12_60', 'nvfp4', 'spec2', drafter='pard', tk=8, depth=12, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t8d9_60', 'nvfp4', 'spec2', drafter='pard', tk=8, depth=9, total=60, efmt='nvfp4', ref='fp4_plain'),
        A('pard_t6d14_48', 'nvfp4', 'spec2', drafter='pard', tk=6, depth=14, total=48, efmt='nvfp4', ref='fp4_plain')]),
    'aw1': dict(workload='long1k', max_new=1024, S=3072, limit=4, profile=True, pipe=False, SCR=128, bks={64: 128, 128: 128}, system=SYS_EAGLE, arms=[
        A('fp4_plain', 'nvfp4', 'plain'),
        A('w4_s2', 'nvfp4', 'spec2', splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w4_s1', 'nvfp4', 'spec2', drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w8_s1', 'nvfp4', 'spec2', aw=8, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w8_s2', 'nvfp4', 'spec2', aw=8, splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w16_s1', 'nvfp4', 'spec2', aw=16, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w16_s2', 'nvfp4', 'spec2', aw=16, splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w2_s2', 'nvfp4', 'spec2', aw=2, splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w2_s4', 'nvfp4', 'spec2', aw=2, splitk=4, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w16_s1_qb32', 'nvfp4', 'spec2', aw=16, qbl=32, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w16_s2_qb32', 'nvfp4', 'spec2', aw=16, qbl=32, splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w16_s1_qb64', 'nvfp4', 'spec2', aw=16, qbl=64, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain'),
        A('w4_s2_again', 'nvfp4', 'spec2', splitk=2, drafter='eagle', efmt='nvfp4', tk=10, depth=6, total=60, ref='fp4_plain')]),
    'gemm': dict(limit=1, max_new=8, bench_gemm=[1, 4, 8, 60], bench_backends=['cutedsl_low_latency'], calib_rounds=3,
                 arms=[A('fp4_plain', 'nvfp4', 'plain'), A('fp4_1b_t8d6', 'nvfp4', 'spec2', efmt='nvfp4', tk=8, depth=6, total=56, ref='fp4_plain')]),
    'prof2': dict(limit=8, max_new=160, hf_check=True, profile=True, kprof=True, gap_check=True, quality_ref='bf16_plain', samples=200, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('bf16_spec', 'bf16', 'spec', ref='bf16_plain'), A('fp4_spec', 'nvfp4', 'spec', ref='fp4_plain'),
        A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain')]),
    'prof2sys': dict(limit=8, max_new=160, system=SYS_EAGLE, profile=True, diag_m=True, quality_ref='bf16_plain', arms=[
        A('bf16_plain', 'bf16', 'plain'),
        A('fp4_plain', 'nvfp4', 'plain'), A('fp4_spec', 'nvfp4', 'spec', ref='fp4_plain'), A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain')]),
    'prof': dict(limit=6, max_new=128, hf_check=True, profile=True, kprof=True, gap_check=True, quality_ref='bf16_plain', samples=200, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('bf16_spec', 'bf16', 'spec', ref='bf16_plain'), A('fp4_spec', 'nvfp4', 'spec', ref='fp4_plain'),
        A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain')]),
    'smoke': dict(limit=2, max_new=48, hf_check=True, profile=True, gap_check=True, quality_ref='bf16_plain', samples=200, calib_rounds=4, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('bf16_spec', 'bf16', 'spec', ref='bf16_plain'), A('fp4_spec', 'nvfp4', 'spec', ref='fp4_plain'),
        A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain')]),
    'pilot': dict(max_new=512, hf_check=True, profile=True, gap_check=True, quality_ref='bf16_plain', samples=300, arms=[
        A('bf16_plain', 'bf16', 'plain'), A('fp4_plain', 'nvfp4', 'plain'),
        A('bf16_spec', 'bf16', 'spec', ref='bf16_plain'), A('fp4_spec', 'nvfp4', 'spec', ref='fp4_plain'),
        A('fp4_spec_e4', 'nvfp4', 'spec', efmt='nvfp4', ref='fp4_plain'),
        A('fp4_spec_32_5_8', 'nvfp4', 'spec', total=32, depth=5, tk=8, ref='fp4_plain'),
        A('fp4_spec_48_6_10', 'nvfp4', 'spec', total=48, depth=6, tk=10, ref='fp4_plain'),
        A('fp4_spec_60_5_10', 'nvfp4', 'spec', total=60, depth=5, tk=10, ref='fp4_plain')]),
}


@app.local_entrypoint()
def main(config: str = 'smoke', name: str = ''):
    name = name or f'{config}_{time.strftime("%H%M%S")}'
    req = dict(CONFIGS[config]); cases = json.load(open(H.parent / 'llama_pair' / 'cases.json')); req['calib'] = CALIB
    fn = go_w if req.get('ft') else go
    if req.pop('live', False):
        fn = go_live; req['long'] = [c['text'] + LONG_TAIL for c in cases if c['group'] in ('summarization', 'rag')]; req['short'] = CALIB[:8]; req['workload'] = 'none'
    wl = req.pop('workload', 'specbench')
    if wl == 'long1k':      # ~1K tokens in, up to 1K tokens out (the workload shape Taalas quotes for its chart)
        cases = [dict(case_id='long_' + c['case_id'], group='long_1k', text=c['text'] + LONG_TAIL) for c in cases if c['group'] in ('summarization', 'rag')]
    elif wl == 'long1k3':   # the long1k documents with three writing tasks each (first 8 = long1k itself): 24 distinct ~1K-token prompts
        cases = [dict(case_id=f'long{k}_' + c['case_id'], group='long_1k', text=c['text'] + tl_) for k, tl_ in enumerate(TAILS3) for c in cases if c['group'] in ('summarization', 'rag')]
    if wl == 'pytasks':      # 24 Python function tasks with unit tests (scored locally by py_eval.py)
        import importlib.util
        sp_ = importlib.util.spec_from_file_location('pytasks', H.parent / 'twobox' / 'pytasks.py'); pm_ = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(pm_)
        cases = [dict(case_id='python_' + nm, group='python', text=q + ' Reply with the complete solution in one ```python code block.') for nm, q, _ in pm_.T]
    if fn is not go_live: req['prompts'] = cases
    out = H / 'runs' / name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / 'records.jsonl', 'w') as f:
        for rec in fn.remote_gen(req):
            f.write(json.dumps(rec) + '\n'); f.flush()
            show = {k: v for k, v in rec.items() if k not in ('rows', 'per_prompt', 'tb', 'texts', 'summary', 'first_diff', 'top', 'rounds', 'per_job_tpr', 'stats', 'lens', 'calib_lens', 'prefill_ms_by_prompt')}
            print(json.dumps(show)[:1500], flush=True)
            if 'tb' in rec: print(rec['tb'], flush=True)
    wall = time.time() - t0
    print(f'WALL {wall:.0f} s  ~${wall * (0.001972 + 8 * 0.0000131 + 48 * 0.00000222):.2f} (upper bound: includes queue/start time)')


@app.local_entrypoint()
def cpu(which: str = 'test_multi.py'):
    for line in cputest.remote_gen(which): print(line, flush=True)



@app.local_entrypoint()
def tokcheck():
    print(cputok.remote())
