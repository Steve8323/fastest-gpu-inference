"""live: the engine-side server for the try-it demo. One B300, U concurrent visitors stacked onto the same kernel launches.

  build(dev, cache_dir)      -> (target, head, tok): FP4 Llama-3.1-8B + FP4 EAGLE-3 head restored from a cache (4-bit codes,
                                activation scales, kernel flags, tokenizer, compiled-kernel archive); no BF16 model, no calibration.
  make_cache(...)            : one-time GPU job that creates that cache (runs the calibration / validation path of run_gpu).
  LiveServer(target, head, tok, tiers, CAP, relax): one multi.MultiEngine per tier (tier = user-slot count + tree), all tiers on
                                the same caches; submit() / cancel() from any thread, run() in ONE thread that owns all CUDA work.

Compiled kernels (FlashInfer JIT, Triton, CUDA): this module points the three cache variables at JIT_DIR on the container's
own disk BEFORE flashinfer / triton are imported; build() fills JIT_DIR from <cache_dir>/jit.tar. Import live before them."""
import collections, json, os, queue, shutil, subprocess, sys, threading, time, types

JIT_DIR = os.environ.get('SOLO_JIT_DIR', '/tmp/solo_jit')
CACHE_DIR = os.environ.get('SOLO_CACHE_DIR', '/solo/live_cache_v21')     # engine cache this code was validated with (run live21);
# /solo/live_cache = the previous build (live17, 32K) that the old slot runs. New builds: copy to a new versioned folder and bump this.
if 'flashinfer' not in sys.modules and 'triton' not in sys.modules:
    os.environ['FLASHINFER_WORKSPACE_BASE'] = JIT_DIR + '/flashinfer'; os.environ['TRITON_CACHE_DIR'] = JIT_DIR + '/triton'
    os.environ['CUDA_CACHE_PATH'] = JIT_DIR + '/cuda'
import torch
import solo as S
import multi as MU
from prompts import SYS_EAGLE, CALIB
LAG = os.environ.get('SOLO_LAG', '1') == '1'          # host one round behind (bt.py note 2)
BT = os.environ.get('SOLO_BT', '0') == '1'            # adaptive draft depth on the GPU (bt.py note 1); OFF: runs abt3/kvr1 measured -1.9% / +0.3%
BT_GAP = float(os.environ.get('SOLO_BT_GAP', '0'))     # 0 = lossless stop
BT_START = int(os.environ.get('SOLO_BT_START', '2'))
BT_TIERS = tuple(int(x) for x in os.environ.get('SOLO_BT_TIERS', '1').split(',') if x)          # user tiers that get adaptive depth
REUSE = os.environ.get('SOLO_REUSE', '1') == '1'       # keep finished chats' caches; a follow-up turn prefills only its new tokens
REUSE_MIN = int(os.environ.get('SOLO_REUSE_MIN', '512'))          # shortest reusable prefix (tokens)
REUSE_SUF_MAX = int(os.environ.get('SOLO_REUSE_SUF_MAX', '1024'))  # longer new parts: a normal full prefill (run kvr1: a 7.8K suffix took 285 ms vs 75 ms fresh)
KEEP_MAX = int(os.environ.get('SOLO_KEEP_MAX', '48')); HKEEP = 8192; KEEP_HEAD_GB = 2.0
SUF_BUCKETS = (16, 32, 64, 128, 192, 256, 384, 512, 768, 1024)

EOS = (128001, 128008, 128009)
SCR, ESCR, UMAX = int(os.environ.get('SOLO_SCR', 256)), int(os.environ.get('SOLO_ESCR', 256)), int(os.environ.get('SOLO_UMAX', 16))      # scratch slots (target / head), largest tier
# Per-chat context (2026-11-13): CAP = the most positions one chat can hold (prompt + history + answer). The target's cache is a POOL of
# REGION-sized blocks; each job gets one contiguous power-of-two block sized to its prompt + requested answer (REGION .. CAP), so short chats
# cost 0.55 GB and a 32K chat 4.4 GB. The head's cache is small (0.13 GB per 32K chat) and keeps one CAP-sized region per user slot.
# FP8 (e4m3, scale 1) copy of the target cache for the long-context engines: half the bytes per key, and NVIDIA's native kernels then take FP8 queries
# (decode 1.85-1.9x faster for 16 users at 4K-32K, run f8p2). Quality (run live19, real FP8 cache): next-token agreement with the bf16 cache 0.91-0.98 =
# the spread between two valid bf16 kernels; BF16 agreement unchanged. The short-context engines keep the bf16 cache: the Triton attention kernel is
# 1.5-1.7x SLOWER reading FP8 (run pp2). A chat's cache is converted when the batch changes context class (~0.13 ms per 1,000 positions).
KV_FP8 = os.environ.get('SOLO_KV_FP8', '1') == '1'          # on by default (run live20); '0' = bf16 cache only
CAP, REGION, POOL = int(os.environ.get('SOLO_CAP', 65536)), int(os.environ.get('SOLO_REGION', 4096)), int(os.environ.get('SOLO_POOL', 64))
TFMT, GPTQ_TAG = 'nvfp4g', 'et_v1'                      # target: cached GPTQ FP4 codes (solo run et_v1)
HEAD_FT = os.environ.get('SOLO_HEAD_FT', 'ftl1') or None  # draft head: the published EAGLE-3 head fine-tuned for this 4-bit engine (/solo/eagle3_ft/<tag>.pt, run ft2:
# 2026-11-13 night: HEAD_FT = 'ftl1' (run ftl1c: ft2 continued on short prompts + long-context prompts trained under the head's recent-key window; held-out
# first-guess accuracy at long context 0.657 -> 0.757, sixth level 0.413 -> 0.620). Run live16, per user, ftl1 vs ft2: 1 user 1K 2,252 vs 2,298 (2% slower),
# 2K 2,020 vs 1,722, 4K 1,922 vs 974, 8K 1,455 vs 1,077, 32K 1,375 vs 763; 16 users 1K 1,329 vs 1,337, 4K 794 vs 579, 32K 263 vs 208. Rollback: SOLO_HEAD_FT=ft2 +
# cache /solo/live_cache_prev_ft2_head.
# HEAD_LONG (tested, NOT used): a second head for the long-context engines only = the short head's fc / input norms / k and v projections (same cache) + another
# fine-tune's q projection, o projection and MLP. With ft2 + ftl1 parts it kept little of ftl1's gain (4K: 1,129 vs 1,922), so one head serves everything.
HEAD_LONG = os.environ.get('SOLO_HEAD_LONG', '') or None
HEAD_LONG_KEYS = ('q_proj', 'o_proj', 'post_attention_layernorm', 'mlp.')
HEAD_ALT = os.environ.get('SOLO_HEAD_ALT', '') or None          # experiments only: a further complete head, stored as head.alt
                                                        # 4 users 2,067 -> 2,259 tok/s each, 16 users 1,313 -> 1,418, 1 user 2,641 -> 2,669); '' = the published head
STACK = dict(fuse=True, acc2=True, dksp=4, mq=True, srck=64)   # single-user engine's launch-fusion stack (solo fz7) + in-kernel key rotation
TSTOT, ESTOT = SCR + POOL * REGION + 1, ESCR + UMAX * CAP + 1          # slots of the target cache (pool) and of the head cache
STOT = ESCR + UMAX * 4096 + 1                                          # the small cache the one-time make_cache validation runs with
# tier = user slots -> (tree nodes, depth, top-k[, options]). Depth may differ per tier: every engine keeps max depth + 2 state rows per user.
# options: qbu = attention tile (query rows) per user in tree verification, dksp = key splits of the draft head's attention. Both keep the
# attention kernels at <= ~148 programs (one per SM of a B300); past that they run ~2x slower (runs br1-br3, 2026-11-13).
# Per-user tok/s on ~1K-token prompts, 1-logit margin (br3, 2 draws): 1: 2,213  2: 2,086  3: 1,963  4: 1,835  8: 1,610  16: 1,278.
# ks = 2: the MLP `down` GEMMs run K-split (solo.KSPLIT; rounds 3.0-3.4% shorter up to 64 verify rows, no gain at 128: run ks1).
# 1 user: 60 nodes / depth 10 / top-k 6 is best under the path-level acceptance rule (runs tr1, tr2: 2,640 tok/s vs 2,522 for 48/8/8; deeper or
# larger loses: 60/12/6 2,553, 64/12/6 2,478, 72/12/6 2,209).
# The draft head attends only to the newest HEAD_WIN accepted tokens: it was trained on contexts up to ~2K tokens and its accuracy collapses when keys are
# further away (run ld1: top-1 0.58 at 1-2K positions, 0.16 at 3-4K, 0.05 past 8K with full attention; ~0.42-0.44 at every position with the window).
HEAD_WIN = int(os.environ.get('SOLO_HEAD_WIN', 2048))
HEAD_WFULL = int(os.environ.get('SOLO_HEAD_WFULL', 2560))          # up to this much context the head still reads everything (run ctx3: full attention is better at ~2K)
# Long-context class (2026-11-13): once the longest chat of the batch has `at` committed tokens, the round runs on a second engine of the same user
# tier whose tree verification lets NVIDIA's native decode kernel scan the committed context (fast.HYB) while the Triton kernel adds each row's newest
# keys and its tree ancestors. Round time, 1 user: 3.45 / 3.6 / 3.9 / 4.25 ms at 4K / 8K / 16K / 32K (plain kernel 3.9 / 5.0 / 7.3 / 11.9); 16 users:
# 4.7 / 5.8 / 8.1 / 12.7 ms (plain 4.8 / 6.7 / 10.3 / 17.7) (run ctx6). Validation (runs ctx7, ctx8b): its attention output is as close to a float32
# reference as the plain kernel's (0.3%; worst row 0.9% vs 0.6%), and on identical trees it accepts the same tokens per round as plain and as a control
# (plain kernel, other summation order): logits of two valid kernels differ by ~20% of their scale after 32 layers of 4-bit activations either way.
# `at` per tier = about where the hybrid round becomes the shorter one. The state of a chat is carried between the two engines like between tiers.
# Needs every live chat to hold at least `tree nodes` committed tokens (always true past the prompt); otherwise the round runs on the short engine.
# A 16-node tree for 16 users at long context did not pay (tokens per round 2.8-3.0 either way: the draft head limits them there).
LONG_AT = int(os.environ.get('SOLO_LONG_AT', 3072)); LONG_HYS = 256          # LONG_AT: default threshold for a tier without its own `at`; 0 = no long-context engines
TIERS_LONG = {1: (60, 10, 6, dict(ks=2, at=2560)), 2: (32, 8, 4, dict(ks=2, at=2560)), 3: (20, 8, 4, dict(ks=2, at=2560)), 4: (16, 8, 2, dict(ks=2, at=2560)),
              8: (16, 8, 2, dict(qbu=32, dksp=2, at=3072)), 16: (12, 7, 2, dict(qbu=32, dksp=0, at=4096))}          # 16 users: 12-node tree on the long engines (run tr16: 32K 361 -> 418, 64K 249 -> 265, 8K equal)
TIERS = {1: (60, 10, 6, dict(ks=2)), 2: (32, 8, 4, dict(ks=2)), 3: (20, 8, 4, dict(ks=2)), 4: (16, 8, 2, dict(ks=2)),
         8: (16, 8, 2, dict(qbu=32, dksp=2)), 16: (8, 6, 2, dict(qbu=32, dksp=0))}
# relax -> (single-token gap cap, lam): the path-level acceptance rule (solo.TorchOps.accept: tokens - lam * sum of the path's logit gaps) that
# gives the SAME emitted-text quality as that plain margin and more tokens per round. Run ar2 (6 draws, 1 user, 8 x 1K-token answers): margin 1.0
# = BF16 agreement 0.9084, BF16 NLL 0.2533, 2,416 tok/s; (2.0, 1.5) = 0.9109, 0.2531, 2,504 tok/s (+3.7% +-1.1, 6/6 draws).
ACCEPT_EQ = {1.0: (2.0, 1.5)}
# Prompt lengths prefilled once in LiveServer.__init__. Triton compiles a separate variant of a kernel for each combination of
# "integer argument is a multiple of 16" / "integer argument equals 1"; in a prompt prefill of N rows the attention kernels get
# 4N (target) and 4(N-1) (head) query rows and ceil(N/4), ceil((N-1)/4) row blocks, so there are four variants per kernel:
# (N % 4 == 0) x (ceil(N/4) % 16 == 0), the second being true only for N = 61..64 mod 64. 64, 65, 124, 125 cover all four for
# both models; the larger sizes touch the FP4 GEMM tactics and buffers used for long prompts.
WARM_LENS = (20, 64, 65, 124, 125, 250, 500, 1000, 2000, 3000)
_SKIP = {'KV', 'cs', 'dev', 'dt', 'S', 'SCR', 'trash', 'NMAX', 'arS', 'sp', 'slot_ok', 'ninf', 'z0', 'ni0', 'wqT', 'wsfT'}
_PLAIN = (torch.bfloat16, torch.float32, torch.float16, torch.int64, torch.int32, torch.uint8, torch.bool)


# ------------------------------------------------------------------------------------------------ cache: pack / restore
def _enc(v, name, T):
    if torch.is_tensor(v):
        x = v.detach().contiguous(); dt = None
        if x.dtype not in _PLAIN: dt = str(x.dtype).replace('torch.', ''); x = x.view(torch.uint8)
        T[name] = x.cpu(); return {'t': name, 'dtype': dt}
    if isinstance(v, S.Lin): return {'lin': {k: _enc(x, f'{name}.{k}', T) for k, x in vars(v).items() if k not in _SKIP}}
    if isinstance(v, dict): return {'d': {k: _enc(x, f'{name}.{k}', T) for k, x in v.items()}}
    if isinstance(v, list): return {'l': [_enc(x, f'{name}.{i}', T) for i, x in enumerate(v)]}
    if isinstance(v, tuple): return {'tu': list(v)}
    if v is None or isinstance(v, (bool, int, float, str)): return {'v': v}
    return None


def _dec(e, T):
    if 't' in e:
        x = T[e['t']]
        return x.view(getattr(torch, e['dtype'])) if e.get('dtype') else x
    if 'lin' in e:
        o = object.__new__(S.Lin)
        for k, x in e['lin'].items():
            if x is not None: setattr(o, k, _dec(x, T))
        o.key = tuple(o.key)
        if hasattr(o, 'wq'): o.wqT, o.wsfT = o.wq.T, o.wsf.T
        return o
    if 'd' in e: return {k: _dec(x, T) for k, x in e['d'].items()}
    if 'l' in e: return [_dec(x, T) for x in e['l']]
    if 'tu' in e: return tuple(e['tu'])
    return e['v']


def _pack(obj, name, T, skip=()):
    return {k: _enc(v, f'{name}.{k}', T) for k, v in vars(obj).items() if k not in _SKIP and k not in skip}


def _restore(cls, tree, T):
    o = object.__new__(cls)
    for k, e in tree.items():
        if e is not None: setattr(o, k, _dec(e, T))
    return o


def _finish(o, dev, Stot, scr, theta, scaling):
    o.dev, o.dt, o.S, o.SCR, o.trash = dev, S.BF16, Stot, scr, Stot - 1
    o.cs = S.rope_cs(o.D, theta, Stot, scaling).to(dev)
    o.init_slots()


def _copytree(src, dst, threads=64):
    """parallel copy that keeps file times and links (volume -> local disk)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(d):
        sub = []; dd = dst + d[len(src):]; os.makedirs(dd, exist_ok=True)
        try:
            for e in os.scandir(d):
                b = os.path.join(dd, e.name)
                if e.is_symlink(): os.symlink(os.readlink(e.path), b)
                elif e.is_dir(): sub.append(e.path)
                else: shutil.copy2(e.path, b)
        except OSError: pass
        return sub
    dirs = [src]
    with ThreadPoolExecutor(threads) as ex:
        while dirs: dirs = [x for subs in ex.map(one, dirs) for x in subs]


def restore_jit(cache_dir):
    """compiled-kernel archive -> JIT_DIR (once per container). Returns seconds."""
    t0 = time.time(); tar = f'{cache_dir}/jit.tar'
    if not os.path.exists(JIT_DIR + '/.ok') and os.path.exists(tar):
        os.makedirs(JIT_DIR, exist_ok=True)
        subprocess.run(['tar', '-xf', tar, '-C', JIT_DIR], check=True); open(JIT_DIR + '/.ok', 'w').close()
    return time.time() - t0


def save_jit(cache_dir):
    """JIT_DIR -> <cache_dir>/jit.tar (one file; built on the local disk first)."""
    tmp = '/tmp/solo_jit.tar'
    subprocess.run(['tar', '-cf', tmp, '-C', JIT_DIR, '--exclude=.ok', '.'], check=True)
    shutil.copyfile(tmp, f'{cache_dir}/jit.tar.part'); os.replace(f'{cache_dir}/jit.tar.part', f'{cache_dir}/jit.tar')
    n = os.path.getsize(tmp); os.remove(tmp); return n


def _set_ops(meta):
    import fast
    ops = fast.FastOps(**meta['flags'])
    for k, v in meta['ops'].items(): setattr(ops, k, v)
    S.use_ops(ops); S.FUSEQ = bool(meta['FUSEQ']); S.CAL = None; S.GRAM = None
    fast.BKS.update({int(k): v for k, v in meta['bks'].items()}); fast.PDL = True; fast.QBL = 16; fast.SPLITK = 1; fast.ATT_WARPS = 0
    eg = meta.get('engine') or {}        # launch-fusion stack of the single-user engine (absent in caches made before 2026-11-13)
    fast.SRCK = int(eg.get('srck', 0)); fast.ACC2 = bool(eg.get('acc2', False)); fast.BW = int(eg.get('bw', 4)); S.FUSE_DEFAULT = bool(eg.get('fuse', False))
    return ops


class LiteTok:
    """The tokenizer without importing transformers (that import alone took 10.9 s on a cold container): the `tokenizers`
    library plus the chat template rendered with jinja2 the way transformers renders it. Checked equal to AutoTokenizer by
    tokcheck.py. Offers what LiveServer uses: apply_chat_template, decode, encode."""

    def __init__(self, d):
        import datetime, jinja2, jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(f'{d}/tokenizer.json'); cfg = json.load(open(f'{d}/tokenizer_config.json'))
        tpl = cfg.get('chat_template')
        if tpl is None and os.path.exists(f'{d}/chat_template.jinja'): tpl = open(f'{d}/chat_template.jinja').read()
        assert isinstance(tpl, str), 'no chat template in the tokenizer directory'
        self.special = {k: (v['content'] if isinstance(v, dict) else v) for k, v in cfg.items() if k.endswith('_token') and isinstance(v, (str, dict))}

        def _raise(msg): raise jinja2.exceptions.TemplateError(msg)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters['tojson'] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals['raise_exception'] = _raise; env.globals['strftime_now'] = lambda f: datetime.datetime.now().strftime(f)
        self.tpl = env.from_string(tpl)

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, return_dict=False, **kw):
        text = self.tpl.render(messages=msgs, tools=None, documents=None, add_generation_prompt=add_generation_prompt, **self.special)
        return self.tk.encode(text, add_special_tokens=False).ids if tokenize else text

    def encode(self, text, add_special_tokens=False): return self.tk.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False): return self.tk.decode(list(ids), skip_special_tokens=skip_special_tokens)


LAST_BUILD = {}       # seconds of each stage of the last build() in this process


def alloc_kv(t, e):
    """the two KV caches (target 8.6 GB + head 0.3 GB at the default pool; zero-filled: masked keys are still multiplied, so they must be finite).
    Call once, before LiveServer(...): the captured graphs hold these addresses, so the pool cannot be freed or moved afterwards."""
    dev = t.dev
    t.KV = torch.zeros(2, t.L, t.KVH, t.S, t.D, dtype=S.BF16, device=dev); e.KV = torch.zeros(2, e.KVH, e.S, e.D, dtype=S.BF16, device=dev)
    t.KV8 = torch.zeros(2, t.L, t.KVH, t.S, t.D, dtype=torch.float8_e4m3fn, device=dev) if KV_FP8 else None          # same slots, FP8: the long-context engines' cache
    for x in (getattr(e, 'long', None), getattr(e, 'alt', None)):          # further heads share the head cache (one server uses one cache)
        if x is not None: x.KV = e.KV
    return t, e


def build(dev, cache_dir=CACHE_DIR, lite_tok=True, kv=True):
    """-> (target, head, tok). Restores the FP4 target and head from the cache; sets the fast ops. Stage times in LAST_BUILD.
    lite_tok: tok is a LiteTok (no transformers import); False, or any failure of it, gives the transformers AutoTokenizer.
    kv=False: the KV pools are NOT allocated (e.g. to snapshot the process without 8.9 GB of zeros); call alloc_kv(t, e) before LiveServer."""
    tm = LAST_BUILD; tm.clear(); t0 = time.time(); box = {}

    def _tok():           # the tokenizer (transformers import + 9 MB vocabulary) loads in parallel with the weights
        ta = time.time()
        if lite_tok:
            try: box['tok'] = LiteTok(f'{cache_dir}/tokenizer'); box['kind'] = 'lite'; box['import_s'] = 0.0; box['s'] = time.time() - ta; return
            except Exception as ex: box['lite_error'] = repr(ex)[:200]
        try:
            from transformers import AutoTokenizer
            box['import_s'] = time.time() - ta; box['tok'] = AutoTokenizer.from_pretrained(f'{cache_dir}/tokenizer'); box['kind'] = 'transformers'; box['s'] = time.time() - ta
        except Exception as ex: box['err'] = ex
    th = threading.Thread(target=_tok); th.start()
    tm['jit_untar_s'] = restore_jit(cache_dir)
    meta = json.load(open(f'{cache_dir}/meta.json'))
    t1 = time.time(); from safetensors.torch import load_file
    T = load_file(f'{cache_dir}/weights.safetensors', device=str(dev)); torch.cuda.synchronize() if dev.type == 'cuda' else None
    tm['weights_load_s'] = time.time() - t1; t1 = time.time()
    _set_ops(meta)
    t = _restore(S.Target, meta['target'], T); t.feat_layers = tuple(t.feat_layers)
    _finish(t, dev, TSTOT, SCR, meta['theta'], meta['scaling']); t.NMAX = TSTOT - SCR - 1
    t.KV = None
    e = _restore(S.Eagle, meta['head'], T); e.embed = t.embed
    eg = meta.get('engine') or {}; e.ksp = int(eg.get('dksp', 0)); e.mq_on = bool(eg.get('mq', False)) and getattr(e, 'lmq', None) is not None
    if not hasattr(e, 'lmq'): e.lmq = None
    _finish(e, dev, ESTOT, ESCR, meta['etheta'], None); e.KV = None
    for nm in ('long', 'alt'):          # e.long: the long-context head (LiveServer uses it for the long-context engines); e.alt: experiments
        if meta.get('head_' + nm):
            x = _restore(S.Eagle, meta['head_' + nm], T); x.embed = t.embed; x.ksp = e.ksp; x.mq_on = bool(eg.get('mq', False)) and getattr(x, 'lmq', None) is not None
            if not hasattr(x, 'lmq'): x.lmq = None
            _finish(x, dev, ESTOT, ESCR, meta['etheta'], None); x.KV = None; setattr(e, nm, x)
    if kv: alloc_kv(t, e)
    tm['construct_s'] = time.time() - t1; t1 = time.time(); th.join()
    if 'err' in box: raise box['err']
    tm['tokenizer_extra_wait_s'] = time.time() - t1; tm['tokenizer_thread_s'] = box['s']; tm['transformers_import_s'] = box['import_s']; tm['total_s'] = time.time() - t0; tm['tokenizer_kind'] = box['kind']
    if 'lite_error' in box: tm['lite_tok_error'] = box['lite_error']
    return t, e, box['tok']


def make_cache(cache_dir='/solo/live_cache', seed_jit=None, log=print):
    """One-time GPU job: calibrate and validate through run_gpu (the path measured in run m1), then save the FP4 codes, activation
    scales, kernel flags, tokenizer and - after compiling every tier's graphs - the compiled-kernel archive.
    seed_jit: a FlashInfer workspace to copy into JIT_DIR first (saves recompiling its kernels); read only."""
    import fast, run_gpu
    os.makedirs(cache_dir, exist_ok=True); t0 = time.time(); dev = torch.device('cuda')
    if os.path.exists(f'{cache_dir}/jit.tar'):      # keep the previous archive's kernels: the new one is a superset (an app image built from older code still boots warm)
        log(dict(stage='jit_previous_restored', secs=round(restore_jit(cache_dir), 1)))
    if seed_jit and os.path.isdir(seed_jit) and not os.path.isdir(JIT_DIR + '/flashinfer'):
        os.makedirs(JIT_DIR, exist_ok=True); _copytree(seed_jit, JIT_DIR + '/flashinfer'); log(dict(stage='jit_seeded', secs=round(time.time() - t0, 1)))
    ex = {}
    req = dict(S=STOT, SCR=SCR, ESCR=ESCR, bks={64: 128, 128: 128}, system=SYS_EAGLE, max_new=8, calib=CALIB, arms=[], _export=ex, gptq=['t'], gptq_tag=GPTQ_TAG,
               prompts=[dict(case_id='x', group='x', text=CALIB[0])], marms=[dict(name='x', fmt=TFMT, mode='mspec', U=1, total=16, depth=6, tk=4, relax=1.0, **STACK)])
    if HEAD_FT: req['eagle_ft'] = HEAD_FT
    extra = {}
    if HEAD_LONG: extra['long'] = ([[HEAD_FT, None]] if HEAD_FT else []) + [[HEAD_LONG, list(HEAD_LONG_KEYS)]]
    if HEAD_ALT: extra['alt'] = [[HEAD_ALT, None]]
    if extra: req['eagle_extra'] = extra
    seen = {}
    for r in run_gpu.run(req):
        seen[r.get('stage')] = r
        if r.get('stage') in ('calibrated', 'nvfp4_built', 'check_attn3', 'check_fast_ops', 'check_tb', 'check_multi_attn', 'marm', 'arm_error', 'eagle_ft_loaded', 'eagle_extra_loaded'):
            log({k: v for k, v in r.items() if k in ('stage', 't', 'fuseq', 'build_s', 'attn3', 'attn3_self', 'using', 'tb', 'ok', 'error', 'steady_tok_s', 'name', 'took')})
    assert seen.get('check_multi_attn', {}).get('ok') and 'marm' in seen and 'arm_error' not in seen, 'multi-user checks failed; not caching'
    t4, e4, tok, ops = ex['targets'][TFMT], ex['eagles'][('eagle', 'nvfp4')], ex['tok'], ex['ops']
    if HEAD_FT:
        assert ('eagle_ft', 'nvfp4') in ex['eagles'], f'fine-tuned head {HEAD_FT} did not load; not caching'
        e4 = ex['eagles'][('eagle_ft', 'nvfp4')]; log(dict(stage='head', tag=HEAD_FT))
    assert ex['FUSEQ'] and ops.attn3 and ops.attn3_self and ex['flags']['fused_tree'], 'a fast path failed its check; not caching'
    T = {}; cfg, ecfg = ex['cfg'], ex['ecfg']; xh = {}
    for nm in extra:
        assert ('eagle_x_' + nm, 'nvfp4') in ex['eagles'], f'head {nm} {extra[nm]} did not load; not caching'
        xh[nm] = ex['eagles'][('eagle_x_' + nm, 'nvfp4')]
    meta = dict(target=_pack(t4, 't', T), head=_pack(e4, 'e', T, skip=('embed',)), **{'head_' + nm: _pack(x, 'e_' + nm, T, skip=('embed',)) for nm, x in xh.items()}, heads_extra=extra, theta=cfg.get('rope_theta', 10000.0), scaling=cfg.get('rope_scaling'),
                etheta=ecfg.get('rope_theta', 10000.0), flags=ex['flags'], FUSEQ=True, bks={'64': 128, '128': 128},
                ops={k: bool(getattr(ops, k)) for k in ('attn3', 'attn3_self', 'draft_in', 'fused_samp', 'draft_in2', 'norm_copy', 'mq_ok', 'srck_ok', 'split_ok') if hasattr(ops, k)},
                engine=dict(srck=(STACK['srck'] if getattr(ops, 'srck_ok', False) else 0), acc2=STACK['acc2'], bw=4, fuse=bool(STACK['fuse'] and getattr(ops, 'norm_copy', False)),
                            dksp=(STACK['dksp'] if getattr(ops, 'split_ok', False) else 0), mq=bool(STACK['mq'] and getattr(ops, 'mq_ok', False) and e4.lmq is not None), target=TFMT, gptq_tag=GPTQ_TAG, head=HEAD_FT or 'eagle3'),
                torch=torch.__version__, made=time.strftime('%Y-%m-%d %H:%M:%S'))
    from safetensors.torch import save_file
    t1 = time.time(); save_file(T, '/tmp/live_weights.safetensors'); nbytes = os.path.getsize('/tmp/live_weights.safetensors')
    shutil.copyfile('/tmp/live_weights.safetensors', f'{cache_dir}/weights.safetensors.part'); os.replace(f'{cache_dir}/weights.safetensors.part', f'{cache_dir}/weights.safetensors')
    os.remove('/tmp/live_weights.safetensors'); del T
    tok.save_pretrained(f'{cache_dir}/tokenizer')
    log(dict(stage='weights_saved', gb=round(nbytes / 2**30, 2), secs=round(time.time() - t1, 1), t=round(time.time() - t0, 1)))
    # compile everything the server uses (every tier's graph, prompt prefill, tier switches) so the archive is complete
    t4.KV = None; e4.KV = None; ex.clear(); torch.cuda.empty_cache()          # the validation ran with a small cache; serve with the pooled sizes
    _finish(t4, dev, TSTOT, SCR, meta['theta'], meta['scaling']); t4.NMAX = TSTOT - SCR - 1; _finish(e4, dev, ESTOT, ESCR, meta['etheta'], None)
    for nm, x in xh.items(): x.KV = None; _finish(x, dev, ESTOT, ESCR, meta['etheta'], None); x.ksp = meta['engine']['dksp']; x.mq_on = meta['engine']['mq'] and x.lmq is not None; setattr(e4, nm, x)
    alloc_kv(t4, e4)
    S.FUSE_DEFAULT = meta['engine']['fuse']; e4.ksp = meta['engine']['dksp']; e4.mq_on = meta['engine']['mq']
    fast.SRCK = meta['engine']['srck']; fast.ACC2 = meta['engine']['acc2']; fast.BW = 4
    t1 = time.time(); srv = LiveServer(t4, e4, tok); th_stop = threading.Event(); th = threading.Thread(target=srv.run, args=(th_stop,), daemon=True); th.start()
    jobs = [srv.submit([dict(role='user', content=CALIB[i % len(CALIB)])], max_new=24 + 4 * i) for i in range(UMAX + 2)]
    for j in jobs:
        while True:
            k, v = j.q.get(timeout=300)
            if k == 'error': raise RuntimeError(v)
            if k == 'done': break
    th_stop.set(); th.join(timeout=30)
    log(dict(stage='server_compiled', capture_s={k: round(v, 1) for k, v in srv.capture_s.items()}, secs=round(time.time() - t1, 1), snapshot=srv.snapshot()))
    json.dump(meta, open(f'{cache_dir}/meta.json.part', 'w')); n = save_jit(cache_dir); os.replace(f'{cache_dir}/meta.json.part', f'{cache_dir}/meta.json')
    log(dict(stage='cache_done', jit_tar_gb=round(n / 2**30, 2), total_s=round(time.time() - t0, 1)))


# ------------------------------------------------------------------------------------------------ server
class Pool:
    """buddy allocator over the target cache: blocks of region << order positions, order 0..omax, starting at slot `base`."""

    def __init__(self, base, n_regions, region, omax):
        self.base, self.region, self.omax, self.n = base, region, omax, n_regions; self.free = {o: set() for o in range(omax + 1)}; r = 0
        while r < n_regions:                      # largest aligned blocks first
            o = omax
            while o > 0 and (r % (1 << o) or r + (1 << o) > n_regions): o -= 1
            self.free[o].add(r); r += 1 << o

    def order(self, positions):
        o = 0
        while (self.region << o) < positions and o < self.omax: o += 1
        return o

    def alloc(self, o):
        """-> first slot of a block of region << o positions, or None."""
        k = o
        while k <= self.omax and not self.free[k]: k += 1
        if k > self.omax: return None
        r = min(self.free[k]); self.free[k].discard(r)
        while k > o: k -= 1; self.free[k].add(r + (1 << k))
        return self.base + r * self.region

    def release(self, slot, o):
        r = (slot - self.base) // self.region
        while o < self.omax:
            b = r ^ (1 << o)
            if b not in self.free[o] or b + (1 << o) > self.n: break
            self.free[o].discard(b); r = min(r, b); o += 1
        self.free[o].add(r)

    def can_fit(self, o): return any(self.free[k] for k in range(o, self.omax + 1))

    def free_regions(self): return sum(len(v) << o for o, v in self.free.items())


class Job:
    def __init__(self, ids, max_new, ban=False):
        self.q = queue.Queue(); self.ids = ids; self.max_new = max_new; self.cancelled = False; self.tokens = []; self.ban = bool(ban)
        self.t_submit = time.perf_counter(); self.slot = None; self.n = len(ids); self.prefix_off = 0; self.read_off = 0
        self.t_first = None; self.t_last = None; self.prefill_s = 0.0; self.wait_s = 0.0; self.users_max = 0; self.finished = None; self.sent_done = False
        self.base = None; self.order = 0; self.cap = 0          # its block of the target cache (set when admitted)
        self.eos_tok = None; self.reuse = None                  # reuse: (prefix tokens taken from a kept chat, suffix tokens prefilled)


class LiveServer:
    """tiers: {user slots U: (tree nodes, depth, top-k[, options])}. relax: None = exact greedy acceptance, d = LOSSY
    (a draft token within d logits of the target's best is accepted). CAP: committed positions per user (prompt + answer).
    User slot u owns the same slot range in every tier, so changing tier only copies the small per-user state."""

    def __init__(self, target, head, tok, tiers=None, CAP=CAP, relax=1.0, eos=EOS, system=SYS_EAGLE, warm=None, pf_buckets=None, lam='auto', pf_boot=512, region=None, tiers_long=None, long_at=None, kv8=None):
        assert target.KV is not None and head.KV is not None, 'allocate the KV pools first (live.alloc_kv)'
        # lam 'auto': a relax listed in ACCEPT_EQ runs as its equal-quality path-level rule; lam None: plain margin; a number: that penalty
        self.relax_asked = relax
        if lam == 'auto': relax, lam = ACCEPT_EQ.get(float(relax), (relax, None)) if relax is not None else (None, None)
        self.lam = lam
        self.t, self.e, self.tok, self.CAP, self.relax, self.eos, self.system = target, head, tok, CAP, relax, set(eos), system
        self.tiers = {int(U): tuple(v) for U, v in sorted((tiers or TIERS).items()) if int(U) <= UMAX or tiers is not None}; self.Us = list(self.tiers); self.UMAX = self.Us[-1]
        self.long_at = int(LONG_AT if long_at is None else long_at); self.long = False; self.engL = {}; self.long_rounds = 0
        if tiers_long is None: tiers_long = TIERS_LONG if tiers is None else {}          # custom tiers: long-context engines only when given explicitly
        self.tiers_long = {int(U): tuple(v) for U, v in sorted(tiers_long.items()) if int(U) in self.tiers} if self.long_at else {}
        self.long_thr = {U: int((dict(v[3]) if len(v) > 3 and v[3] else {}).get('at', self.long_at)) for U, v in self.tiers_long.items()}
        self.kv8 = getattr(target, 'KV8', None) if (kv8 is None or kv8) and self.tiers_long and target.dev.type == 'cuda' else None
        if self.kv8 is not None: self.long_thr = {U: min(v, 2560) for U, v in self.long_thr.items()}          # FP8 long engines win from ~2.5K at every tier (run pp2)
        self.kvbf = target.KV
        self.depth = max(v[1] for v in list(self.tiers.values()) + list(self.tiers_long.values())); self.AM = self.depth + 2          # one per-user state shape for every tier
        self._cv = threading.Condition(); self._queue = collections.deque(); self._tok_lock = threading.Lock()
        self.slots = [None] * self.UMAX; self.dead = None; self.t_start = time.time()
        # the target cache as a pool of blocks: CAP = most positions per chat, region = smallest block; block 0 is the shared home of idle slots
        self.region = int(region or min(REGION, CAP)); omax = 0
        while (self.region << (omax + 1)) <= CAP: omax += 1
        assert head.S >= head.SCR + self.UMAX * CAP + 1, ('head cache too small for CAP', head.S, CAP)
        self.pool = Pool(target.SCR, (target.S - 1 - target.SCR) // self.region, self.region, omax); self.idle_base = self.pool.alloc(0); assert self.idle_base is not None
        self.rounds = 0; self.tokens = 0; self.by_active = {}; self.events = collections.deque(maxlen=20000); self.ev_sum = {}
        self._pending = []; self._idle = None; self._dirty = True
        self.sync = torch.cuda.synchronize if target.dev.type == 'cuda' else (lambda: None)
        cu = target.dev.type == 'cuda'
        self._hb = [torch.zeros(self.UMAX, self.AM + 1, dtype=torch.long, pin_memory=cu) for _ in range(2)]; self._k = 0; self._t_prev = 0.0; self._amk = None
        self._ev = [torch.cuda.Event() if cu else types.SimpleNamespace(record=lambda: None, synchronize=lambda: None) for _ in range(2)]
        wids = warm if warm is not None else self._encode([dict(role='user', content='Hello!')])
        self.idle_n = len(wids); self.eng = {}; self.capture_s = {}; self.pf = None; self._pf_todo = []; self.arD = torch.arange(self.depth, device=target.dev)
        import fast
        self.head_long = getattr(head, 'long', None) if self.tiers_long else None          # the long-context engines' own head (same cache); None: one head
        if self.head_long is not None:          # the window regime starts at HEAD_WFULL: switch every tier there (the hybrid scan costs <= 5% at 16 users below ~4K, the head gains more)
            assert self.head_long.KV is head.KV and self.head_long.S == head.S; self.long_thr = {U: min(v, HEAD_WFULL) if HEAD_WIN else v for U, v in self.long_thr.items()}
        head.win = HEAD_WIN; fast.WFULL = HEAD_WFULL if HEAD_WIN else 0
        if self.head_long is not None: self.head_long.win = HEAD_WIN
        ksp0, qbu0 = getattr(head, 'ksp', 0), fast.QBU
        with torch.no_grad():
            # prompt prefill as CUDA graphs per length bucket, shared by every tier (an eager prefill stalls all users ~22 ms)
            # pf_boot: only buckets up to that many tokens are captured now; the longer ones are captured one at a time while the server is idle
            # (run()), and a long prompt that arrives first is prefilled eagerly (22-60 ms, as before graphs). Keeps construction short.
            t0 = time.time(); bk = [b for b in (pf_buckets if pf_buckets is not None else MU.PBUCKETS) if b <= self.region]       # longer prompts are read eagerly (seconds of GPU work anyway)
            self.pf = MU.Prefiller(target, head, target.feat_layers, CAP, buckets=bk, ban_tokens=sorted(self.eos)[:4])
            self.pf.capture([b for b in self.pf.buckets if b <= pf_boot], tb=self.idle_base); self._pf_todo = [b for b in self.pf.buckets if b > pf_boot]
            self.capture_s['prefill'] = time.time() - t0
            ksm = max([int((v[3] or {}).get('ks', 0)) for v in self.tiers.values() if len(v) > 3] + [0])
            if ksm and target.dev.type == 'cuda':        # K-split copies of the `down` weights (codes moved, not requantized)
                t0 = time.time()
                for W in target.layers: W['down'].make_ksplit(ksm)
                head.down.make_ksplit(ksm)
                if self.head_long is not None: self.head_long.down.make_ksplit(ksm)
                self.capture_s['ksplit'] = time.time() - t0
            for long_, U, spec in [(False, U, v) for U, v in self.tiers.items()] + [(True, U, v) for U, v in self.tiers_long.items()]:
                M, d, k = spec[:3]; opt = dict(spec[3]) if len(spec) > 3 and spec[3] else {}
                hd = self.head_long if (long_ and self.head_long is not None) else head
                if long_ and self.kv8 is not None: target.KV = self.kv8          # the long engines' graphs are captured on the FP8 cache
                t0 = time.time(); eng = MU.MultiEngine(target, hd, U, M, d, k, CAP=CAP, relax=relax, amax=self.AM, lam=self.lam, tbase0=self.idle_base); eng.pf = self.pf
                for u in range(U): eng.cap_host[u] = self.region
                if BT and U in BT_TIERS:
                    import bt; bt.setup(eng, BT_START if BT_START >= 0 else d + BT_START, BT_GAP)
                eng.set_ban_tokens(sorted(self.eos))
                if long_ and target.dev.type == 'cuda' and opt.get('hyb', True): eng.enable_hyb()
                for u in range(U): eng.prefill_user(u, wids)
                hd.ksp = int(opt.get('dksp', ksp0)) if ksp0 else 0; fast.QBU = int(opt.get('qbu', 0)); S.KSPLIT = int(opt.get('ks', 0))      # kernel choices are fixed when the graph is captured
                try: eng.capture('spec', eng.round)
                finally: hd.ksp = ksp0; fast.QBU = qbu0; S.KSPLIT = 0; target.KV = self.kvbf
                if getattr(eng, 'bt_on', False): eng.bt_stat.zero_()
                self.sync(); (self.engL if long_ else self.eng)[U] = eng; self.capture_s[f'{U}L' if long_ else U] = time.time() - t0
            # first-use costs paid here instead of by the first visitor: a long prompt prefill, a state carry between tiers, a slot move
            t0 = time.time(); E0 = self.eng[self.Us[0]]; self.warm_ms = {}
            for nl in sorted({min(x, self.prompt_limit()) for x in WARM_LENS + (self.prompt_limit(),)}):
                if nl + 8 >= self.region or (self.pf.buckets and not any(b >= nl for b in self.pf.g)): continue          # must fit the idle block; no captured bucket yet: first use is eager or after the idle capture
                ta = time.perf_counter(); E0.prefill_user(0, (wids * (nl // len(wids) + 1))[:nl]); self.sync(); self.warm_ms[nl] = round(1e3 * (time.perf_counter() - ta), 1)
            E0.prefill_user(0, wids)
            for Ua, Ub in zip(self.Us[:-1], self.Us[1:]): self._carry(self.eng[Ua], 0, self.eng[Ub], 0); self._carry(self.eng[Ub], 0, self.eng[Ua], 0)
            for Ua, El in self.engL.items(): self._carry(self.eng[Ua], 0, El, 0); self._carry(El, 0, self.eng[Ua], 0)
            if self.UMAX > 1: self._move_kv(0, 1, min(8, self.idle_n))
            for En in list(self.eng.values()) + list(self.engL.values()):
                for b in range(En.U): En.set_base(b, self.idle_base, self.region)
            if self.kv8 is not None: self._kvconv(self.idle_base, self.region, True)          # the idle slots' stub exists in both caches
            self.sync(); self.capture_s['warm'] = time.time() - t0
        self.U = self.Us[0]
        self.keep = collections.OrderedDict(); self.reuse_on = REUSE; self.reuse_stats = dict(hits=0, aligned=0, misses=0, kept=0, evicted=0, tokens_reused=0, suffix_tokens=0, graph=0)
        self.spf = None; self._spf_todo = []
        if REUSE:
            self.spf = MU.SuffixPrefiller(target, head, target.feat_layers, CAP, buckets=SUF_BUCKETS, ban_tokens=sorted(self.eos)[:4]); self._spf_todo = list(self.spf.buckets)

    # ---- any thread ------------------------------------------------------------------------------
    def _encode(self, messages):
        msgs = list(messages)
        if self.system and not any(m.get('role') == 'system' for m in msgs): msgs = [dict(role='system', content=self.system)] + msgs
        with self._tok_lock:
            r = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        return list(r['input_ids'] if isinstance(r, dict) else r)

    def prompt_limit(self):
        return self.CAP - 2 * (self.AM + 2) - 8 - 32          # leaves room for at least ~32 generated tokens

    def positions_needed(self, messages=None, max_new=1024, prompt_tokens=None):
        """cache positions a job would reserve: prompt (with history) + requested answer + the engine's margin. Above CAP the job is still
        accepted when its prompt fits, and ends with finish 'capacity' when the block is full."""
        n = int(prompt_tokens) if prompt_tokens is not None else len(self._encode(messages))
        return n + int(max_new) + 2 * (self.AM + 2) + 8

    def can_fit(self, positions):
        o = self.pool.order(min(int(positions), self.CAP))
        if self.pool.can_fit(o): return True
        if not self.keep: return False
        import copy
        try:
            p = copy.deepcopy(self.pool)          # kept chats' blocks are released on demand
            for en in list(self.keep.values()): p.release(en['base'], en['order'])
            return p.can_fit(o)
        except RuntimeError: return True          # changed under us (engine thread): the job waits in the queue if it really does not fit
    def max_new_limit(self, prompt_tokens):
        """the most tokens one answer can hold after a prompt of that many tokens (the per-chat cache has CAP positions)."""
        return max(0, self.CAP - 2 * (self.AM + 2) - 8 - int(prompt_tokens))          # CAP = most positions per chat

    def submit(self, messages, max_new=1024, ban_eos=False):
        """ban_eos ("don't stop" mode): for this job only, the stop tokens are removed from the vocabulary - the draft head never proposes
        one and the model never emits one - so the answer runs to max_new (or the end of the per-chat cache, finish 'capacity')."""
        if self.dead: raise RuntimeError('engine stopped: ' + self.dead)
        ids = self._encode(messages)
        if len(ids) > self.prompt_limit(): raise ValueError(f'prompt is {len(ids)} tokens; the limit is {self.prompt_limit()}')
        job = Job(ids, int(max_new), ban=ban_eos); job.order = self.pool.order(min(self.positions_needed(prompt_tokens=len(ids), max_new=max_new), self.CAP))
        with self._cv: self._queue.append(job); self._cv.notify_all()
        return job

    def cancel(self, job):
        with self._cv: job.cancelled = True; self._cv.notify_all()

    def snapshot(self):
        act = sum(1 for j in self.slots if j is not None)
        return dict(reuse=dict(self.reuse_stats, kept_now=len(self.keep)), active=act, queued=len(self._queue), tier=self.U, long=self.long, long_rounds=self.long_rounds, long_at=self.long_at, kv8=self.kv8 is not None, rounds=self.rounds, tokens=self.tokens, uptime_s=round(time.time() - self.t_start, 1),
                    cap=self.CAP, region=self.region, pool_regions=self.pool.n, pool_free_regions=self.pool.free_regions(),
                    by_active={k: dict(rounds=v[0], tokens=v[1], tok_s=round(v[1] / v[2], 1) if v[2] else 0.0, ms_per_round=round(1e3 * v[2] / max(1, v[0]), 3)) for k, v in sorted(list(self.by_active.items()))},
                    events={k: dict(n=v[0], mean_ms=round(1e3 * v[1] / max(1, v[0]), 2), max_ms=round(1e3 * v[2], 2)) for k, v in list(self.ev_sum.items())}, dead=self.dead)

    # ---- engine thread only ------------------------------------------------------------------------
    def _event(self, kind, s, **kw):
        self.events.append(dict(kind=kind, s=s, round=self.rounds, **kw)); v = self.ev_sum.setdefault(kind, [0, 0.0, 0.0]); v[0] += 1; v[1] += s; v[2] = max(v[2], s)

    def _dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) if ids else ''

    def _emit(self, job, final):
        """incremental detokenisation: text is released only up to the last complete character."""
        toks = job.tokens
        if job.read_off < len(toks):
            prev = self._dec(toks[job.prefix_off:job.read_off]); new = self._dec(toks[job.prefix_off:])
            if final or (len(new) > len(prev) and not new.endswith('�')):
                if len(new) > len(prev): job.q.put(('text', new[len(prev):]))
                job.prefix_off = job.read_off; job.read_off = len(toks)
        if final and not job.sent_done:
            job.sent_done = True; n = len(toks); dsec = (job.t_last - job.t_first) if job.t_first is not None else 0.0
            job.q.put(('done', dict(prompt_tokens=len(job.ids), tokens=n, decode_s=dsec, prefill_s=job.prefill_s, wait_s=job.wait_s, tok_s=(n / dsec if dsec > 0 else 0.0),
                                    users_max=job.users_max, finish=job.finished, reused=(job.reuse[0] if job.reuse else 0))))

    def _flush(self):
        p, self._pending = self._pending, []
        for job, final in p: self._emit(job, final)

    def _carry(self, Eo, a, En, b):
        """per-user state of slot a in engine Eo -> slot b in engine En (same state rows AM; drafter slot values shifted)."""
        if Eo is En and a == b: return
        AM, CAPu, tk = self.AM, self.CAP, En.tk; sa, sb = slice(a * AM, (a + 1) * AM), slice(b * AM, (b + 1) * AM)
        n = Eo.st[a, 0].clone()
        En.set_base(b, Eo.tb_host[a], Eo.cap_host[a])          # the job's block of the target cache follows it (no copy)
        En.ban[b] = Eo.ban[a]; En.st[b] = Eo.st[a]; En.accT[sb] = Eo.accT[sa]; En.accF[sb] = Eo.accF[sa]; En.dpos[sb] = Eo.dpos[sa]
        w = Eo.wsl[sa]; En.wsl[sb] = torch.where(w == self.e.trash, w, w + (b - a) * CAPu)
        En.lastidx[b] = Eo.lastidx[a] + (b - a) * AM
        En.elim[b * tk:(b + 1) * tk] = n - 1; En.epos[:, b * tk:(b + 1) * tk] = (n + self.arD[:En.depth])[:, None]

    def _move_kv(self, a, b, n):
        """the head's cache has one fixed region per user slot: a job that changes slot takes its n head positions along."""
        e, C = self.e, self.CAP; ea, eb = e.SCR + a * C, e.SCR + b * C
        e.KV[:, :, eb:eb + n] = e.KV[:, :, ea:ea + n].clone()

    def _tier_for(self, need):
        return next(U for U in self.Us if U >= need)

    def _kvconv(self, base, n, to8, chunk=4096):
        """copy target-cache slots [base, base + n) bf16 -> FP8 (to8) or FP8 -> bf16, in chunks (bounded temporaries)."""
        a, b = (self.kvbf, self.kv8) if to8 else (self.kv8, self.kvbf)
        for s0 in range(int(base), int(base) + int(n), chunk):
            s1 = min(s0 + chunk, int(base) + int(n)); x = a[:, :, :, s0:s1]
            b[:, :, :, s0:s1].copy_(x.clamp(-448.0, 448.0) if to8 else x)

    def _conv_all(self, to8):
        t0 = time.perf_counter(); tot = 0
        for job in self.slots:
            if job is not None and job.base is not None:
                n = min(job.n + 2 * (self.AM + 2), job.cap); self._kvconv(job.base, n, to8); tot += n
        self.sync(); self._event('kv_conv', time.perf_counter() - t0, positions=tot, to8=to8)

    @property
    def E(self):          # the engine of the current user tier and context class
        return (self.engL if self.long else self.eng)[self.U]

    def _want_long(self, act):
        """should the next round run on the long-context engine of this tier? (longest chat past LONG_AT, every chat holds a tree's worth of keys)"""
        El = self.engL.get(self.U)
        if El is None: return False
        lo = hi = act[0][1].n
        for _, j in act: lo = min(lo, j.n); hi = max(hi, j.n)
        at = self.long_thr[self.U]; return lo >= El.total + 2 and hi >= (at - LONG_HYS if self.long else at)

    def _switch(self, Unew, moves=(), long=None):
        """carry every active user to engine Unew (of context class `long`; default: the current class); moves = {old slot: new slot}."""
        long = (self.long if long is None else bool(long)) and Unew in self.engL
        if self.kv8 is not None and long != self.long: self._conv_all(long)          # the jobs' caches follow the context class (FP8 long, bf16 short)
        t0 = time.perf_counter(); Eo, En = self.E, (self.engL if long else self.eng)[Unew]; mv = dict(moves)
        for a, job in list(enumerate(self.slots)):
            if job is None: continue
            b = mv.get(a, a)
            if b != a: self._move_kv(a, b, job.n)
            self._carry(Eo, a, En, b)
            if b != a: self.slots[b] = job; self.slots[a] = None; job.slot = b
        for b in range(Unew):          # empty slots of the new tier idle in the shared block (a stale base could point into another job's block)
            if self.slots[b] is None: En.set_base(b, self.idle_base, self.region)
        self.sync(); dt = time.perf_counter() - t0
        if mv: self._event('move', dt, n=len(mv), tier=(self.U, Unew))
        elif Unew != self.U: self._event('tier', dt, tier=(self.U, Unew))
        elif long != self.long: self._event('ctx_class', dt, long=long)
        self.U = Unew; self.long = long; self._dirty = True

    def _finalize(self, u, why):
        job = self.slots[u]; job.finished = job.finished or why
        if job.t_last is None: job.t_last = time.perf_counter()
        self.slots[u] = None; self._pending.append((job, True)); self._dirty = True
        if job.base is not None:
            if not self._retain(u, job): self.pool.release(job.base, job.order)
            job.base = None
        if u < self.U: self.E.set_base(u, self.idle_base, self.region)

    # ---- KV reuse across chat turns (Baseten deepseek-ultrafast keeps each conversation's cache between turns) -------------
    # A finished chat keeps its block of the target cache plus a copy of its head-cache tail. A later request whose tokens start
    # with that chat (prompt + answer, as the site sends the whole history back) prefills only the new tokens. Kept blocks are
    # released oldest first whenever a new chat needs room. The site re-encodes the answer from text: when its tokens differ from the
    # generated ones but decode to the same text, the generated spelling is used (Baseten's retokenization alignment).
    BACK = 2 * 16 + 4          # trailing positions re-prefilled: the head cache of the last rounds may not be written yet

    def _retain(self, u, job):
        if not self.reuse_on or job.base is None or u >= self.E.U: return False
        toks = list(job.ids) + list(job.tokens) + ([job.eos_tok] if job.finished == 'eos' and job.eos_tok is not None else [])
        n_dev = int(self.E.st[u, 0]); L = min(len(toks), n_dev); pk = L - self.BACK
        if pk < REUSE_MIN: return False
        h0 = 0 if (not HEAD_WIN or pk <= HKEEP) else pk - HKEEP; eb = self.e.SCR + u * self.CAP
        hkv = self.e.KV[:, :, eb + h0:eb + pk].clone()
        self.keep[id(job)] = dict(toks=toks[:L], plen=len(job.ids), base=job.base, order=job.order, pk=pk, h0=h0, hkv=hkv,
                                  cur8=bool(self.long and self.kv8 is not None), t=time.time())
        self.reuse_stats['kept'] += 1
        hb = lambda: sum(x['hkv'].numel() * x['hkv'].element_size() for x in self.keep.values())
        while len(self.keep) > KEEP_MAX or (len(self.keep) > 1 and hb() > KEEP_HEAD_GB * 2**30): self._evict_one()
        return True

    def _evict_one(self, skip=None):
        for k in list(self.keep):
            if k == skip: continue
            en = self.keep.pop(k); self.pool.release(en['base'], en['order']); self.reuse_stats['evicted'] += 1; return True
        return False

    def _alloc(self, order, skip=None):
        while True:
            b = self.pool.alloc(order)
            if b is not None or not self._evict_one(skip): return b

    @staticmethod
    def _lcp(a, b):
        n = min(len(a), len(b))
        if a[:n] == b[:n]: return n
        lo, hi = 0, n          # a[:lo] == b[:lo], a[:hi] != b[:hi]
        while hi - lo > 1:
            m = (lo + hi) // 2
            if a[lo:m] == b[lo:m]: lo = m
            else: hi = m
        return lo

    def _match(self, job):
        """-> (keep key, reusable prefix p0, the job's ids (possibly re-spelled with the generated tokens)) or None."""
        best = None; ids = job.ids
        for key, en in self.keep.items():
            toks = en['toks']; L = self._lcp(toks, ids); ids2 = ids
            if en['plen'] <= L < len(toks):          # same prompt, answer spelled differently: align on text
                gen = toks[en['plen']:]; eos = gen[-1] if gen and gen[-1] in self.eos else None; body = gen[:-1] if eos is not None else gen
                try: want = self.tok.decode(body, skip_special_tokens=False)
                except Exception: want = None
                if want is not None and eos is not None:
                    p = en['plen']; k = next((i for i in range(p, min(len(ids), p + 4 * len(body) + 64)) if ids[i] == eos), None)          # end of that assistant message
                    if k is not None and self.tok.decode(ids[p:k], skip_special_tokens=False) == want: ids2 = toks + ids[k + 1:]; L = len(toks)
            p0 = min(L, en['pk'], len(ids2) - 2)          # at least two new rows (the same prompt again reuses all but its end)
            if p0 < REUSE_MIN or len(ids2) - p0 > REUSE_SUF_MAX or len(ids2) - p0 > p0 or p0 < en['h0']: continue
            if best is None or p0 > best[1]: best = (key, p0, ids2)
        return best

    def _admit_reuse(self, u, job, en, p0):
        """GPU side of a reuse admission (the GPU is idle): the job's block holds the kept chat's prefix; head tail restored; suffix prefill."""
        if job.base != en['base']:          # the kept block is too small for this request: move the prefix into the new block
            for kv in ([self.kvbf] + ([self.kv8] if en['cur8'] and self.kv8 is not None else [])):
                for s0 in range(0, p0, 4096):
                    s1 = min(p0, s0 + 4096); kv[:, :, :, job.base + s0:job.base + s1].copy_(kv[:, :, :, en['base'] + s0:en['base'] + s1])
            self.pool.release(en['base'], en['order'])
        if en['cur8'] and self.kv8 is not None: self._kvconv(job.base, p0, False)          # the prompt prefill reads the bf16 cache
        eb = self.e.SCR + u * self.CAP; h0 = en['h0']
        self.e.KV[:, :, eb + h0:eb + p0] = en['hkv'][:, :, :p0 - h0]
        self.E.set_base(u, job.base, job.cap)
        g = self.E.prefill_user_at(u, job.ids, p0, ban=job.ban, spf=self.spf)
        st = self.reuse_stats; st['hits'] += 1; st['tokens_reused'] += p0; st['suffix_tokens'] += len(job.ids) - p0; st['graph'] += int(g)
        job.reuse = (p0, len(job.ids) - p0)

    def _boundary(self):
        """GPU idle: free finished / cancelled slots, admit one queued job, compact and choose the tier."""
        for u, job in enumerate(self.slots):
            if job is not None and (job.finished or job.cancelled): self._finalize(u, 'cancelled' if job.cancelled and not job.finished else job.finished)
        job = None
        with self._cv:
            for j in [x for x in self._queue if x.cancelled]:
                self._queue.remove(j); j.finished = 'cancelled'; j.t_last = j.t_first = None; self._pending.append((j, True))
            reuse = None
            if self._queue and any(s is None for s in self.slots):          # first queued job whose block fits the pool right now
                for cand in self._queue:
                    m = self._match(cand) if self.keep else None
                    if m is not None:
                        key, p0, ids2 = m; en = self.keep[key]
                        if ids2 is not cand.ids:
                            cand.ids = ids2; cand.n = len(ids2); self.reuse_stats['aligned'] += 1
                            cand.order = self.pool.order(min(self.positions_needed(prompt_tokens=len(ids2), max_new=cand.max_new), self.CAP))
                        if en['order'] >= cand.order: self.keep.pop(key); base = en['base']; cand.order = en['order']
                        else:
                            base = self._alloc(cand.order, skip=key)
                            if base is not None: self.keep.pop(key)
                        if base is not None: reuse = (en, p0)
                    else:
                        base = self._alloc(cand.order)
                        if self.keep or self.reuse_stats['kept']: self.reuse_stats['misses'] += 1
                    if base is not None:
                        job = cand; job.base = base; job.cap = self.region << job.order; self._queue.remove(cand); break
            queued = len(self._queue)
        if job is not None:
            u = self.slots.index(None); want = self._tier_for(max([u] + [v for v, j in enumerate(self.slots) if j is not None]) + 1)
            if want != self.U: self._switch(want)                     # smallest tier covering the occupied slots (up or down)
            t0 = time.perf_counter(); job.wait_s = t0 - job.t_submit
            self.E.set_base(u, job.base, job.cap)
            b = self.pf.bucket(len(job.ids)) if self.pf is not None else None
            if reuse is None and b is not None and b not in self.pf.g and b in self._pf_todo:       # first prompt of this length class: capture its prefill graph now, in the
                self._pf_todo.remove(b); self.pf.capture([b], u=u, tb=job.base); self.sync()   # slot being filled (one-off stall of about one eager prefill x 2-3)
                self._event('pf_capture', time.perf_counter() - t0, tokens=b)
            if reuse is not None: self._admit_reuse(u, job, *reuse)
            else: self.E.prefill_user(u, job.ids, ban=job.ban)          # prompt prefill always writes the bf16 cache
            if self.long and self.kv8 is not None: self._kvconv(job.base, len(job.ids), True)
            self.sync(); job.prefill_s = time.perf_counter() - t0
            self.slots[u] = job; job.slot = u; self._dirty = True; self._event('prefill', job.prefill_s, tokens=len(job.ids), active=sum(1 for j in self.slots if j is not None))
        occ = [u for u, j in enumerate(self.slots) if j is not None]
        if occ and job is None and queued == 0:
            T = self._tier_for(len(occ)); movers = [u for u in occ if u >= T]
            if movers:
                free = [u for u in range(T) if self.slots[u] is None]; self._switch(T, dict(zip(movers, free)))
            elif self._tier_for(occ[-1] + 1) != self.U: self._switch(self._tier_for(occ[-1] + 1))
        if self._dirty:
            idle = [u for u in range(self.U) if self.slots[u] is None]
            self._idle = torch.tensor(idle, device=self.t.dev) if idle else None; self._dirty = False

    @torch.no_grad()
    def run(self, stop_event):
        """the engine loop; call from ONE dedicated thread. Returns when stop_event is set."""
        return self._run_lag(stop_event) if LAG else self._run_sync(stop_event)

    @torch.no_grad()
    def _run_sync(self, stop_event):
        """the original loop: launch a round, wait for its tokens, then launch the next."""
        pc = time.perf_counter
        try:
            while not stop_event.is_set():
                if self._queue or self._dirty or any(j is not None and (j.finished or j.cancelled) for j in self.slots):
                    self._flush(); self._boundary()
                act = [(u, j) for u, j in enumerate(self.slots) if j is not None]
                if not act:
                    self._flush()
                    with self._cv:
                        if not self._queue and not stop_event.is_set(): self._cv.wait(timeout=0.25)      # no GPU work while idle
                        quiet = not self._queue
                    if quiet and self._pf_todo and not stop_event.is_set():       # idle: capture one of the remaining long-prompt prefill graphs
                        t0 = pc(); b = self._pf_todo.pop(0); self.pf.capture([b], tb=self.idle_base); self.sync(); self._event('pf_capture', pc() - t0, tokens=b)
                    continue
                if self.engL and self._want_long(act) != self.long: self._switch(self.U, long=not self.long)        # context class of this round
                E = self.E; self.long_rounds += int(self.long)
                if self._idle is not None: E.st[self._idle, 0] = self.idle_n          # empty slots of the tier re-decode a stub; never emitted
                t0 = pc(); E.graphs['spec'](); self._flush(); o = E.outs.tolist(); t1 = pc()
                na = len(act); got = 0
                for u, job in act:
                    if job.t_first is None: job.t_first = t0
                    job.users_max = max(job.users_max, na); cnt = o[u][0]; job.n += cnt
                    for tk_ in o[u][1:1 + cnt]:
                        if tk_ in self.eos: job.finished = 'eos'; job.eos_tok = tk_; break
                        job.tokens.append(tk_); got += 1
                        if len(job.tokens) >= job.max_new: job.finished = 'max_new'; break
                    if not job.finished and job.n + 2 * (self.AM + 2) + 8 > job.cap: job.finished = 'capacity'
                    if job.finished: job.t_last = t1
                    else: self._pending.append((job, False))
                self.rounds += 1; self.tokens += got
                b = self.by_active.setdefault(na, [0, 0, 0.0]); b[0] += 1; b[1] += got; b[2] += t1 - t0
            self._flush()
            with self._cv:
                left = [j for j in self.slots if j is not None] + list(self._queue); self._queue.clear(); self.slots = [None] * self.UMAX
            for j in left: j.q.put(('error', 'server stopped'))
        except Exception as ex:
            import traceback
            self.dead = repr(ex)[:300]; msg = self.dead + '\n' + traceback.format_exc()[-1500:]
            with self._cv:
                jobs = [j for j in self.slots if j is not None] + list(self._queue); self._queue.clear()
            for j in jobs: j.q.put(('error', msg))
            raise

    # ---- host one round behind (Baseten deepseek-ultrafast: the host reads step N-1 while step N runs) ------------------
    def _amask(self, E):
        if not getattr(E, 'bt_on', False): return
        key = (id(E), tuple(j is not None for j in self.slots[:E.U]))
        if key != self._amk:
            E.amask.copy_(torch.tensor([1 if j is not None else 0 for j in self.slots[:E.U]], dtype=torch.int32), non_blocking=False); self._amk = key

    def _launch(self, E, act):
        k = self._k; self._k ^= 1; t0 = time.perf_counter()
        E.graphs['spec'](); self._hb[k][:E.U].copy_(E.outs, non_blocking=True); self._ev[k].record(); E.bt_rounds = getattr(E, 'bt_rounds', 0) + 1
        return (k, act, t0, E.U)

    def _process(self, fl):
        k, act, t0, U = fl
        self._ev[k].synchronize(); t1 = time.perf_counter(); o = self._hb[k][:U].tolist()
        dt = t1 - max(t0, self._t_prev); self._t_prev = t1
        live = [(u, j) for u, j in act if not (j.finished or j.cancelled)]; na = len(act); got = 0
        for u, job in live:
            if job.t_first is None: job.t_first = t0
            job.users_max = max(job.users_max, na); cnt = o[u][0]; job.n += cnt
            for tk_ in o[u][1:1 + cnt]:
                if tk_ in self.eos: job.finished = 'eos'; job.eos_tok = tk_; break
                job.tokens.append(tk_); got += 1
                if len(job.tokens) >= job.max_new: job.finished = 'max_new'; break
            if not job.finished and job.n + 3 * (self.AM + 2) + 8 > job.cap: job.finished = 'capacity'      # one more round may already be running
            if job.finished: job.t_last = t1
            else: self._pending.append((job, False))
        self.rounds += 1; self.tokens += got
        b = self.by_active.setdefault(na, [0, 0, 0.0]); b[0] += 1; b[1] += got; b[2] += dt

    @torch.no_grad()
    def _run_lag(self, stop_event):
        pc = time.perf_counter; fl = None
        try:
            while not stop_event.is_set():
                if self._queue or self._dirty or any(j is not None and (j.finished or j.cancelled) for j in self.slots):
                    if fl is not None: self._process(fl); fl = None          # the GPU is idle from here on: boundary work may touch state
                    self._flush(); self._boundary()
                act = [(u, j) for u, j in enumerate(self.slots) if j is not None]
                if not act:
                    if fl is not None: self._process(fl); fl = None; continue
                    self._flush()
                    with self._cv:
                        if not self._queue and not stop_event.is_set(): self._cv.wait(timeout=0.25)      # no GPU work while idle
                        quiet = not self._queue
                    if quiet and self._pf_todo and not stop_event.is_set():
                        t0 = pc(); b = self._pf_todo.pop(0); self.pf.capture([b], tb=self.idle_base); self.sync(); self._event('pf_capture', pc() - t0, tokens=b)
                    elif quiet and self._spf_todo and not stop_event.is_set():          # idle: one suffix-prefill graph (KV reuse) at a time
                        t0 = pc(); b = self._spf_todo.pop(0); self.spf.capture([b], tb=self.idle_base); self.sync(); self._event('spf_capture', pc() - t0, tokens=b)
                    continue
                if self.engL and self._want_long(act) != self.long:
                    if fl is not None: self._process(fl); fl = None; continue          # decide again on drained state
                    self._switch(self.U, long=not self.long)
                E = self.E; self.long_rounds += int(self.long)
                if self._idle is not None: E.st[self._idle, 0] = self.idle_n          # empty slots of the tier re-decode a stub; never emitted
                self._amask(E)
                nf = self._launch(E, act)
                self._flush()
                if fl is not None: self._process(fl)
                fl = nf
            if fl is not None: self._process(fl); fl = None
            self._flush()
            with self._cv:
                left = [j for j in self.slots if j is not None] + list(self._queue); self._queue.clear(); self.slots = [None] * self.UMAX
            for j in left: j.q.put(('error', 'server stopped'))
        except Exception as ex:
            import traceback
            self.dead = repr(ex)[:300]; msg = self.dead + '\n' + traceback.format_exc()[-1500:]
            with self._cv:
                jobs = [j for j in self.slots if j is not None] + list(self._queue); self._queue.clear()
            for j in jobs: j.q.put(('error', msg))
            raise
