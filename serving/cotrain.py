"""Inference + training on ONE GPU (B300), inference first.

Pieces:
  green_stream(n_sms, prio)   CUDA green context confined to n SMs -> torch ExternalStream (cuda-python driver API)
  smid_probe(stream)          which SMs a kernel launched on `stream` actually ran on (Triton inline asm %smid)
  GPTTrainer                  a GPT training step (fwd + bwd + fused AdamW) captured as ONE CUDA graph; state stays on the GPU
  TrainLoop                   thread that replays training steps on a low-priority stream; pause()/resume() between steps,
                              bounded in-flight work, async checkpoints. Nothing is ever discarded: a step is atomic on the GPU,
                              an inference spike only delays the next launch.
"""
import math, os, sys, threading, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------------------------------------ green contexts
_CU = None


def _cu():
    global _CU
    if _CU is None:
        try:
            from cuda.bindings import driver as cu
        except Exception:
            from cuda import cuda as cu
        _CU = cu
    return _CU


def _sptr(s):
    try: return int(s)
    except Exception: return int(s.getPtr())


def _ok(r, what):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0: raise RuntimeError(f'{what}: {err}')
    return r[1:] if isinstance(r, tuple) and len(r) > 2 else (r[1] if isinstance(r, tuple) and len(r) == 2 else None)


_GREEN = {}


def green_stream(n_sms, prio=0, dev=0):
    """stream whose kernels may only use `n_sms` SMs (rounded up to the split granularity). Returns (ExternalStream, info).
    Two calls with the same n get two different streams on the SAME SM group only if `share` -- here every call makes a new group
    taken from the full device (groups from separate splits may overlap: the partition is per green context)."""
    cu = _cu()
    torch.cuda.init(); torch.zeros(1, device='cuda')                  # primary context current
    _ok(cu.cuInit(0), 'cuInit')
    d = _ok(cu.cuDeviceGet(dev), 'cuDeviceGet')
    res = _ok(cu.cuDeviceGetDevResource(d, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM), 'cuDeviceGetDevResource')
    total = int(res.sm.smCount)
    r = cu.cuDevSmResourceSplitByCount(1, res, 0, int(n_sms))
    if int(r[0]) != 0: raise RuntimeError(f'split: {r[0]}')
    groups, ng, rem = r[1], r[2], r[3]
    g0 = groups[0] if isinstance(groups, (list, tuple)) else groups
    desc = _ok(cu.cuDevResourceGenerateDesc([g0], 1), 'GenerateDesc')
    gctx = _ok(cu.cuGreenCtxCreate(desc, d, cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM), 'GreenCtxCreate')
    s = _ok(cu.cuGreenCtxStreamCreate(gctx, cu.CUstream_flags.CU_STREAM_NON_BLOCKING, int(prio)), 'GreenCtxStreamCreate')
    st = torch.cuda.ExternalStream(_sptr(s))
    _GREEN[id(st)] = (gctx, s)                                         # keep handles alive
    return st, dict(sms=int(g0.sm.smCount), device_sms=total, remaining=int(rem.sm.smCount), prio=prio)


def green_pair(n_train, prio_inf=-5, prio_train=0, dev=0):
    """DISJOINT split: (inference stream on the rest, training stream on n_train SMs)."""
    cu = _cu(); torch.zeros(1, device='cuda'); _ok(cu.cuInit(0), 'cuInit')
    d = _ok(cu.cuDeviceGet(dev), 'cuDeviceGet')
    res = _ok(cu.cuDeviceGetDevResource(d, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM), 'res')
    r = cu.cuDevSmResourceSplitByCount(1, res, 0, int(n_train))
    if int(r[0]) != 0: raise RuntimeError(f'split: {r[0]}')
    groups, ng, rem = r[1], r[2], r[3]
    g0 = groups[0] if isinstance(groups, (list, tuple)) else groups
    out = []
    for grp, pr in ((rem, prio_inf), (g0, prio_train)):
        desc = _ok(cu.cuDevResourceGenerateDesc([grp], 1), 'desc')
        gctx = _ok(cu.cuGreenCtxCreate(desc, d, cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM), 'gctx')
        s = _ok(cu.cuGreenCtxStreamCreate(gctx, cu.CUstream_flags.CU_STREAM_NON_BLOCKING, int(pr)), 'stream')
        st = torch.cuda.ExternalStream(_sptr(s)); _GREEN[id(st)] = (gctx, s); out.append((st, int(grp.sm.smCount)))
    return out


def prio_range():
    lo, hi = torch.cuda.Stream.priority_range() if hasattr(torch.cuda.Stream, 'priority_range') else (0, -1)
    return lo, hi


# ------------------------------------------------------------------------------------------------ SM-id probe
_SMID = None


def _smid_kernel():
    global _SMID
    if _SMID is None:
        import triton, triton.language as tl

        @triton.jit
        def k_smid(out, spin: tl.constexpr):
            pid = tl.program_id(0)
            sm = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [pid], dtype=tl.int32, is_pure=False, pack=1)
            acc = pid.to(tl.float32)
            for i in range(spin): acc = acc * 1.0000001 + 0.5
            tl.store(out + pid, sm + (acc < -1.0).to(tl.int32))
        _SMID = k_smid
    return _SMID


def smid_probe(stream=None, blocks=4096, spin=2000, graph=None):
    """set of SM ids that `blocks` blocks ran on. graph: None (eager) | 'replay' (graph captured on the primary side stream,
    replayed on `stream`) | 'capture' (captured on `stream` and replayed there)"""
    k = _smid_kernel(); out = torch.full((blocks,), -1, dtype=torch.int32, device='cuda')
    s = stream or torch.cuda.current_stream()
    if graph is None:
        with torch.cuda.stream(s): k[(blocks,)](out, spin)
    else:
        k[(blocks,)](out, spin); torch.cuda.synchronize()            # compile/warm
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=(s if graph == 'capture' else None)): k[(blocks,)](out, spin)
        out.fill_(-1); torch.cuda.synchronize()
        with torch.cuda.stream(s): g.replay()
    torch.cuda.synchronize()
    ids = out.cpu().tolist()
    return dict(distinct=len(set(ids)), min=min(ids), max=max(ids), unset=ids.count(-1))


# ------------------------------------------------------------------------------------------------ the training job
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.n1 = nn.RMSNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.RMSNorm(d); s.up = nn.Linear(d, 4 * d, bias=False); s.dn = nn.Linear(4 * d, d, bias=False)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(a)
        return x + s.dn(F.gelu(s.up(s.n2(x)), approximate='tanh'))


class GPT(nn.Module):
    def __init__(s, V, d, L, h, T):
        super().__init__()
        s.emb = nn.Embedding(V, d); s.pos = nn.Parameter(torch.zeros(T, d)); s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        s.nf = nn.RMSNorm(d); s.head = nn.Linear(d, V, bias=False)
        for p in s.parameters():
            if p.dim() == 2: nn.init.normal_(p, std=0.02)

    recompute = False

    def forward(s, idx):
        x = s.emb(idx) + s.pos[:idx.shape[1]]
        for b in s.blocks:
            if s.recompute and s.training: x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            else: x = b(x)
        return s.head(s.nf(x))


class GPTTrainer:
    """one optimizer step = one CUDA graph replay. Data: a token stream sampled on the GPU inside the graph (synthetic) or a
    static buffer the caller refills (real data). fp32 master weights, bf16 autocast, fused AdamW (capturable)."""

    def __init__(s, V=32768, d=2048, L=16, h=16, T=2048, B=4, lr=3e-4, data=None, seed=0, stream=None, accum=1, compile=False, fp8=False):
        torch.manual_seed(seed)
        s.cfg = dict(V=V, d=d, L=L, h=h, T=T, B=B, lr=lr, accum=accum); s.accum = accum; s.micro = 0; s.g_opt = None
        s.loss_fn = torch.compile(s._loss, dynamic=False) if compile else s._loss
        s.m = GPT(V, d, L, h, T).cuda(); s.fp8 = fp8
        if fp8:      # FP8 matmuls (torchao, tensorwise scales) for the block linears; embedding / LM head stay BF16
            from torchao.float8 import convert_to_float8_training, Float8LinearConfig
            convert_to_float8_training(s.m, config=Float8LinearConfig.from_recipe_name(fp8 if isinstance(fp8, str) else 'tensorwise'),
                                       module_filter_fn=lambda mod, fqn: fqn.startswith('blocks'))
        s.opt = torch.optim.AdamW(s.m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True, capturable=True)
        s.x = torch.zeros(B, T + 1, dtype=torch.long, device='cuda'); s.data = data
        s.loss = torch.zeros((), device='cuda'); s.steps = 0
        s.n_params = sum(p.numel() for p in s.m.parameters())
        n_body = s.n_params - s.m.emb.weight.numel() - s.m.pos.numel()
        s.flops_per_step = (6 * n_body + 6 * L * d * T) * B * T                 # 6N + causal attention (12*L*d*T / 2), per token
        s.tokens_per_step = B * T
        s.g = None; s._capture(stream)

    def _fill(s):
        if s.data is None: s.x.copy_(torch.randint(0, s.cfg['V'], s.x.shape, device='cuda'))
        else: s.data(s.x)

    def _step(s):
        s._fill()
        l = s.loss_fn(s.x)
        l.backward(); s.opt.step(); s.loss.copy_(l.detach())

    def _loss(s, x):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            lg = s.m(x[:, :-1])
            return F.cross_entropy(lg.float().view(-1, lg.shape[-1]), x[:, 1:].reshape(-1))

    def _micro(s):
        s._fill()
        l = s.loss_fn(s.x) / s.accum
        l.backward(); s.loss.copy_(l.detach() * s.accum)

    def _opt(s):
        s.opt.step(); s.opt.zero_grad(set_to_none=False)

    @torch.enable_grad()
    def _capture(s, stream):
        if s.accum > 1: return s._capture_acc(stream)
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                s.opt.zero_grad(set_to_none=True); s._step()
        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
        s.opt.zero_grad(set_to_none=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            s._step()
        torch.cuda.synchronize(); s.g = g

    def set_micro(s, Bm, accum):
        """micro-batch Bm sequences per step() call, optimizer every `accum` calls (same tokens per optimizer step if Bm*accum == B)."""
        T = s.cfg['T']; L = s.cfg['L']; d = s.cfg['d']
        s.g = s.g_opt = None; torch.cuda.empty_cache()
        s.x = torch.zeros(Bm, T + 1, dtype=torch.long, device='cuda'); s.accum = accum; s.micro = 0
        n_body = s.n_params - s.m.emb.weight.numel() - s.m.pos.numel()
        s.flops_per_step = (6 * n_body + 6 * L * d * T) * Bm * T; s.tokens_per_step = Bm * T

    @torch.enable_grad()
    def _capture_acc(s, stream):
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for p in s.m.parameters():
                if p.grad is None: p.grad = torch.zeros_like(p)
            for _ in range(2):
                s._micro(); s._opt()
        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream): s._micro()
        go = torch.cuda.CUDAGraph()
        with torch.cuda.graph(go, stream=stream): s._opt()
        torch.cuda.synchronize(); s.g, s.g_opt = g, go

    def step(s):
        s.g.replay(); s.micro += 1
        if s.g_opt is not None and s.micro % s.accum == 0: s.g_opt.replay()
        s.steps += 1

    def state_to_host(s, pinned=None):
        """non-blocking copy of all training state (params + optimizer) to pinned host memory on the CURRENT stream."""
        ts = [p for p in s.m.parameters()] + [v for st in s.opt.state.values() for v in st.values() if torch.is_tensor(v)]
        if pinned is None: pinned = [torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in ts]
        for h, t in zip(pinned, ts): h.copy_(t, non_blocking=True)
        return pinned


def measure_peak_bf16(n=8192, reps=20):
    a = torch.randn(n, n, device='cuda', dtype=torch.bfloat16); b = torch.randn(n, n, device='cuda', dtype=torch.bfloat16)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): a @ b
    torch.cuda.synchronize(); return 2 * n ** 3 * reps / (time.perf_counter() - t)


# ------------------------------------------------------------------------------------------------ the training thread
class TrainLoop:
    """Replays trainer steps on `stream` in a background thread.
    - priority: the stream's priority is set by whoever made it (low priority = 0 on CUDA's scale; inference uses the highest).
    - pause(): no NEW step is launched; steps already queued finish (a step is never aborted, so nothing is lost).
    - max_inflight: how many steps may be queued on the GPU ahead of completion (bounds the delay a pause takes to bite).
    - checkpoint_every: every k steps, async copy of the full state to pinned host memory on the training stream."""

    def __init__(s, trainer, stream, max_inflight=1, checkpoint_every=0):
        s.tr = trainer; s.stream = stream; s.max_inflight = max_inflight; s.ck_every = checkpoint_every
        s._stop = threading.Event(); s._run = threading.Event(); s._run.set()
        s.done = 0; s.launched = 0; s.t_busy = 0.0; s.ckpts = 0; s.th = None; s.pinned = None; s.err = None

    def _loop(s):
        try:
            evs = []
            with torch.cuda.stream(s.stream):
                while not s._stop.is_set():
                    if not s._run.is_set():
                        while evs: evs.pop(0).synchronize(); s.done += 1
                        s._run.wait(0.002); continue
                    s.tr.step(); s.launched += 1
                    e = torch.cuda.Event(); e.record(s.stream); evs.append(e)
                    if s.ck_every and s.launched % s.ck_every == 0:
                        s.pinned = s.tr.state_to_host(s.pinned); s.ckpts += 1
                    while len(evs) >= s.max_inflight + 1 or (evs and evs[0].query()):
                        evs.pop(0).synchronize(); s.done += 1
                while evs: evs.pop(0).synchronize(); s.done += 1
        except Exception as ex:
            import traceback; s.err = traceback.format_exc()[-1500:]

    def start(s):
        s.th = threading.Thread(target=s._loop, daemon=True); s.th.start(); return s

    def pause(s): s._run.clear()

    def resume(s): s._run.set()

    def stop(s):
        s._stop.set(); s._run.set(); s.th.join(); return s.done


# ------------------------------------------------------------------------------------------------ stand-in decode round (probe only)
class FakeDecode:
    """8B-shaped memory-bound round: 32 layers x (qkv, o, gate-up, down) bf16 GEMMs at M rows + small elementwise kernels,
    captured as one CUDA graph. Only used by the probe before the real engine is loaded."""

    def __init__(s, M=48, H=4096, I=14336, L=32, layers_w=None):
        s.W = [(torch.randn(H, 6144, device='cuda', dtype=torch.bfloat16) * .02, torch.randn(H, H, device='cuda', dtype=torch.bfloat16) * .02,
                torch.randn(H, 2 * I, device='cuda', dtype=torch.bfloat16) * .02, torch.randn(I, H, device='cuda', dtype=torch.bfloat16) * .02) for _ in range(L)]
        s.x = torch.randn(M, H, device='cuda', dtype=torch.bfloat16); s.I = I
        s.g = torch.cuda.CUDAGraph(); s.run(); torch.cuda.synchronize()
        with torch.cuda.graph(s.g): s.run()
        s.bytes = sum(w.numel() * 2 for ws in s.W for w in ws)

    def run(s):
        h = s.x
        for wq, wo, wgu, wd in s.W:
            a = F.rms_norm(h, (h.shape[1],)); q = a @ wq; h = h + q[:, :h.shape[1]] @ wo
            a = F.rms_norm(h, (h.shape[1],)); gu = a @ wgu; h = h + (F.silu(gu[:, :s.I]) * gu[:, s.I:]) @ wd
        s.out = h

    def round(s): s.g.replay()


# ------------------------------------------------------------------------------------------------ real text for the training job
class TokenData:
    """random training windows from a token array held on the GPU (sampled inside the CUDA graph); the last `held` share is held out."""

    def __init__(s, ids, T, held=0.05):
        ids = torch.as_tensor(ids, dtype=torch.long, device='cuda'); n = len(ids); cut = int(n * (1 - held))
        s.train, s.val, s.T = ids[:cut], ids[cut:], T
        s.ar = torch.arange(T + 1, device='cuda'); s.rows = torch.arange(64, device='cuda')
        s.ctr = torch.zeros(1, dtype=torch.long, device='cuda')       # step counter: data order is a pure function of it (no RNG)
        s.M = len(s.train) - s.T - 2

    def __call__(s, x):
        B = x.shape[0]
        h = ((s.ctr * 7919 + s.rows[:B] * 104729) % s.M) * 2654435761 % s.M
        x.copy_(s.train[h[:, None] + s.ar]); s.ctr.add_(1)

    @torch.no_grad()
    def val_loss(s, tr, n=16):
        m = tr.m; tot = 0.0; T = s.T; k = 0
        for st in torch.linspace(0, len(s.val) - T - 2, n).long().tolist():
            w = s.val[st:st + T + 1][None]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = m(w[:, :-1])
            tot += float(F.cross_entropy(lg.float().view(-1, lg.shape[-1]), w[0, 1:])); k += 1
        return tot / k


# ------------------------------------------------------------------------------------------------ co-run block for the real engine
def co_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """inference (the real spec-decode engine) with the training job beside it, per scheduling mode. Yields records."""
    lo, hi = prio_range()
    s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    P = plist[:co.get('n', 4)]; secs_tr = co.get('secs_tr', 2.5)

    def infer(stream):
        rows = []
        with torch.cuda.stream(stream):
            for p in P:
                _, info = eng.generate(p['ids'], mnew, eos, mode); rows.append(info)
        n = sum(r['n'] for r in rows); gs = sum(r['gen_s'] for r in rows); rd = sum(r['rounds'] for r in rows)
        return dict(tok_s=n / gs, ms_round=gs / rd * 1e3, tok_round=n / rd, prefill_ms=1e3 * sum(r['prefill_s'] for r in rows) / len(rows), n=n, gen_s=gs)

    import fast as _fast

    def recap_inf(stream, sms=None, fix=False):
        torch.cuda.synchronize(); S.CAP_STREAM = stream
        fi_info['ksp'] = pick_ksp(sms) if (fix and sms and co.get('attn_fix')) else 1; _fast.SPLITK = fi_info['ksp']
        if co.get('fi_patch'): fi_info.update(set_fi_sm_limit(sms if fix else None))
        try:
            with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
                eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally:
            S.CAP_STREAM = None; _fast.SPLITK = 1
        torch.cuda.synchronize()
    fi_info = {}

    def recap_tr(stream):
        torch.cuda.synchronize(); tr.g = None; torch.cuda.empty_cache(); tr._capture(stream); torch.cuda.synchronize()

    def train_alone(stream, secs):
        lp = TrainLoop(tr, stream).start(); time.sleep(0.3); d0 = lp.done; t0 = time.perf_counter(); time.sleep(secs)
        d1 = lp.done; t1 = time.perf_counter(); lp.stop(); return (d1 - d0) / (t1 - t0)

    def corun(si, st, label, base_inf, base_tr, extra=None):
        lp = TrainLoop(tr, st, max_inflight=co.get('inflight', 1)).start(); time.sleep(0.3)
        d0 = lp.done; t0 = time.perf_counter(); r = infer(si); d1 = lp.done; t1 = time.perf_counter()
        tp = time.perf_counter(); lp.pause()
        while lp.launched != lp.done and lp.err is None: time.sleep(0.0002)
        drain = 1e3 * (time.perf_counter() - tp); lp.stop()
        st_s = (d1 - d0) / (t1 - t0)
        r.update(mode=label, train_steps_s=st_s, train_tok_s=st_s * tr.tokens_per_step, train_frac=st_s / base_tr, inf_frac=r['tok_s'] / base_inf['tok_s'],
                 train_tflops=st_s * tr.flops_per_step / 1e12, train_peak_frac=st_s * tr.flops_per_step / co['peak'],
                 drain_ms=drain, err=lp.err, **(extra or {}))
        return r

    if co.get('loss_check'):
        yield from loss_check(eng, tr, co, recap_inf, infer_one=lambda st_: eng.generate(P[0]['ids'], mnew, eos, mode)[1], log=log)
    # baselines: inference alone (graph captured on the primary context, top-priority stream), training alone on the full GPU
    recap_inf(None)
    base = infer(s_hi); base2 = infer(s_hi)
    base_tr = train_alone(s_lo, secs_tr)
    yield log(stage='co_base', label=co.get('label'), cfg=tr.cfg, params_m=round(tr.n_params / 1e6, 1), inf=base, inf_repeat=base2, train_steps_s=base_tr, train_tok_s=base_tr * tr.tokens_per_step,
              train_mfu=base_tr * tr.flops_per_step / co['peak'], val_loss=co['data'].val_loss(tr) if co.get('data') else None, train_steps_total=tr.steps)
    if co.get('prio_only', True): yield log(stage='co', **corun(s_hi, s_lo, 'prio_only', base, base_tr))
    splits = [(k, False) for k in co.get('splits', [16, 32, 48, 64, 96])] + [(k, True) for k in co.get('splits_nopatch', [])]
    for nt, nopatch in splits:
        try:
            (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)
            recap_tr(st); tr_part = train_alone(st, secs_tr)
            fix_on = bool(co.get('attn_fix') or co.get('fi_patch')) and not nopatch
            tc_ = time.time(); recap_inf(si, ni, fix_on); cap_s = time.time() - tc_; inf_part = infer(si)
            r = corun(si, st, f'split{ntt}' + ('' if fix_on else '_nofix'), base, base_tr, dict(inf_sms=ni, train_sms=ntt, inf_alone_part=inf_part['tok_s'] / base['tok_s'],
                      train_alone_part=tr_part / base_tr, attn_fix=fix_on, attn_ksp=fi_info['ksp'], tok_round=inf_part['tok_round'], recapture_s=round(cap_s, 1)))
            r['label'] = co.get('label'); yield log(stage='co', **r)
            if co.get('asym', True):
                recap_inf(None)
                yield log(stage='co', **corun(s_hi, st, f'asym{ntt}', base, base_tr, dict(train_sms=ntt)))
        except Exception as ex:
            import traceback
            yield log(stage='co_error', split=nt, error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
    recap_inf(None); recap_tr(None)
    yield log(stage='co_end', inf_again=infer(s_hi), val_loss=co['data'].val_loss(tr) if co.get('data') else None, train_steps_total=tr.steps)


# ------------------------------------------------------------------------------------------------ interference diagnostics
class GraphJob:
    """a stress workload replayed like a training step (for TrainLoop): one CUDA graph captured on `stream`."""

    def __init__(s, kind, stream, n_sms=32):
        s.kind = kind; s.tokens_per_step = 1; s.flops_per_step = 0; s.steps = 0
        if kind == 'gemm':            # tensor cores flat out, operands L2-resident (3 x 8 MB): power/clock, no HBM
            s.a = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16); s.b = torch.randn_like(s.a); s.c = torch.empty_like(s.a)
            f = lambda: [torch.matmul(s.a, s.b, out=s.c) for _ in range(20)]; s.flops_per_step = 20 * 2 * 2048 ** 3
        elif kind == 'copy':          # HBM streaming + L2 eviction, no tensor cores
            s.a = torch.empty(2 * 2 ** 30 // 2, device='cuda', dtype=torch.bfloat16); s.b = torch.empty_like(s.a)
            f = lambda: [s.b.copy_(s.a) for _ in range(2)]
        elif kind == 'spin':          # occupy the SMs, touch nothing
            k = _smid_kernel(); s.o = torch.empty(4 * n_sms, dtype=torch.int32, device='cuda')
            f = lambda: k[(4 * n_sms,)](s.o, 20000)
        else: raise ValueError(kind)
        with torch.cuda.stream(stream): f()
        torch.cuda.synchronize()
        s.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.g, stream=stream): f()
        torch.cuda.synchronize()

    def step(s): s.g.replay(); s.steps += 1


class Telemetry:
    """SM clock (MHz) and board power (W) sampled every ~20 ms via NVML while active."""

    def __init__(s):
        s.ok = False
        try:
            import pynvml as N; N.nvmlInit(); s.N = N; s.h = N.nvmlDeviceGetHandleByIndex(0); s.ok = True
        except Exception as ex: s.why = repr(ex)[:200]
        s.samples = []; s._stop = threading.Event(); s.proc = None
        if not s.ok:
            import subprocess, shutil
            if shutil.which('nvidia-smi'):
                s.proc = subprocess.Popen(['nvidia-smi', '--query-gpu=clocks.sm,power.draw', '--format=csv,noheader,nounits', '-lms', '25'],
                                          stdout=subprocess.PIPE, text=True, bufsize=1)
                s._rec = False; threading.Thread(target=s._smi, daemon=True).start()

    def _smi(s):
        for line in s.proc.stdout:
            if s._rec:
                try:
                    c, p = line.strip().split(','); s.samples.append((float(c), float(p)))
                except Exception: pass

    def _loop(s):
        N = s.N
        while not s._stop.is_set():
            try: s.samples.append((N.nvmlDeviceGetClockInfo(s.h, N.NVML_CLOCK_SM), N.nvmlDeviceGetPowerUsage(s.h) / 1e3))
            except Exception: pass
            time.sleep(0.02)

    def __enter__(s):
        s.samples = []; s._stop.clear(); s._rec = True
        if s.ok: s.th = threading.Thread(target=s._loop, daemon=True); s.th.start()
        return s

    def __exit__(s, *a):
        s._stop.set(); s._rec = False
        if s.ok: s.th.join()

    def summary(s):
        if not s.samples: return dict(nvml=False, why=getattr(s, 'why', 'no samples'))
        c = sorted(x[0] for x in s.samples); p = sorted(x[1] for x in s.samples); n = len(c)
        return dict(sm_mhz_p50=c[n // 2], sm_mhz_min=c[0], power_w_p50=round(p[n // 2]), power_w_max=round(p[-1]), n=n)


def diag_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """inference on the inference partition vs the same with a stress job / the real trainer on the other SMs; telemetry on each."""
    lo, hi = prio_range(); P = plist[:co.get('n', 4)]; tel = Telemetry()

    def infer(stream):
        rows = []
        with torch.cuda.stream(stream):
            for p in P:
                _, info = eng.generate(p['ids'], mnew, eos, mode); rows.append(info)
        n = sum(r['n'] for r in rows); gs = sum(r['gen_s'] for r in rows); rd = sum(r['rounds'] for r in rows)
        return dict(tok_s=n / gs, ms_round=gs / rd * 1e3)

    def recap_inf(stream):
        torch.cuda.synchronize(); S.CAP_STREAM = stream
        try:
            with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
                eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally: S.CAP_STREAM = None
        torch.cuda.synchronize()

    for nt in co.get('diag_splits', [32]):
        (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)
        recap_inf(si)
        with tel: base = infer(si)
        yield log(stage='diag', split=ntt, job='none', **base, **tel.summary())
        jobs = [('spin', GraphJob('spin', st, ntt)), ('gemm', GraphJob('gemm', st, ntt)), ('copy', GraphJob('copy', st, ntt))]
        stress = co.get('diag_stress', True)
        if not stress: jobs = []
        for bm_, acc_ in co.get('diag_train', [[tr.cfg['B'], 1]]): jobs.append((f'train_b{bm_}x{acc_}', None))
        for name, job in jobs:
            if job is None:
                bm_, acc_ = map(int, name.split('_b')[1].split('x'))
                tr.set_micro(bm_, acc_); tr._capture(st); job = tr
            lp = TrainLoop(job, st).start(); time.sleep(0.3)
            d0 = lp.done; t0 = time.perf_counter()
            with tel: r = infer(si)
            d1 = lp.done; t1 = time.perf_counter()
            tp = time.perf_counter(); lp.pause()
            while lp.launched != lp.done and lp.err is None: time.sleep(0.0002)
            drain = 1e3 * (time.perf_counter() - tp); lp.stop()
            jr = (d1 - d0) / (t1 - t0)
            yield log(stage='diag', split=ntt, job=name, inf_frac=r['tok_s'] / base['tok_s'], job_steps_s=jr, job_tok_s=jr * job.tokens_per_step if job is tr else None,
                      drain_ms=drain, err=lp.err, **r, **tel.summary())
        del jobs; torch.cuda.empty_cache()
    tr.set_micro(tr.cfg['B'], 1); tr._capture(None); recap_inf(None)


# ------------------------------------------------------------------------------------------------ serving with a request trace
class ElasticTrainLoop:
    """Training thread whose placement can change between steps: target = (stream, graph-set name) or None (paused).
    A switch never aborts work: the new stream waits on an event after the last step launched on the old one, so steps stay
    strictly ordered and every launched step completes."""

    def __init__(s, tr, target, max_inflight=1):
        s.tr = tr; s.target = target; s.pending = None; s.max_inflight = max_inflight
        s._stop = threading.Event(); s._wake = threading.Event(); s.lock = threading.Lock()
        s.launched = 0; s.done = 0; s.by = {}; s.err = None; s.cur = None; s.last_ev = None

    def retarget(s, target):
        with s.lock: s.pending = (target,)
        s._wake.set()

    def _loop(s):
        try:
            evs = []
            while not s._stop.is_set():
                with s.lock:
                    if s.pending is not None: s.target = s.pending[0]; s.pending = None
                    tgt = s.target
                if tgt is None:
                    while evs: evs.pop(0)[0].synchronize(); s.done += 1
                    s._wake.wait(0.002); s._wake.clear(); continue
                st, gname = tgt
                if s.cur is not None and s.cur is not st and s.last_ev is not None: st.wait_event(s.last_ev)
                s.cur = st; s.tr.use(gname)
                with torch.cuda.stream(st):
                    s.tr.step(); e = torch.cuda.Event(); e.record(st)
                s.last_ev = e; s.launched += 1; evs.append((e, gname)); s.by[gname] = s.by.get(gname, 0) + 1
                while len(evs) >= s.max_inflight + 1 or (evs and evs[0][0].query()):
                    evs.pop(0)[0].synchronize(); s.done += 1
            while evs: evs.pop(0)[0].synchronize(); s.done += 1
        except Exception:
            import traceback; s.err = traceback.format_exc()[-1500:]

    def start(s):
        s.th = threading.Thread(target=s._loop, daemon=True); s.th.start(); return s

    def stop(s):
        s._stop.set(); s._wake.set(); s.th.join(); return s.done


def _gsets(tr):
    if not hasattr(tr, 'gsets'): tr.gsets = {}
    return tr.gsets


def capture_as(tr, name, stream):
    tr._capture(stream); _gsets(tr)[name] = (tr.g, tr.g_opt)


def use(tr, name):
    tr.g, tr.g_opt = _gsets(tr)[name]


GPTTrainer.use = use


def serve_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """Poisson request trace served by the single-user engine; training elastic around it. Policies:
       none        inference only (graph on all SMs) -- the inference reference
       slice       training on the full GPU while idle, paused during requests (time slicing)
       elastic<k>  training on the full GPU while idle, on k reserved SMs during requests (inference on the other SMs)"""
    import random
    lo, hi = prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    sv = co['serve']; Bm, acc = sv.get('micro', [1, 4])
    tr.set_micro(Bm, acc); tr.gsets = {}
    capture_as(tr, 'full', None)

    def recap_inf(stream):
        torch.cuda.synchronize(); S.CAP_STREAM = stream
        try:
            with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
                eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally: S.CAP_STREAM = None
        torch.cuda.synchronize()

    # dedicated training rate on the full GPU (micro-steps)
    lp = ElasticTrainLoop(tr, (s_lo, 'full')).start(); time.sleep(0.5); d0 = lp.done; t0 = time.perf_counter(); time.sleep(2.0)
    full_rate = (lp.done - d0) / (time.perf_counter() - t0); lp.stop()
    parts = {}
    for k in sv.get('elastic', [32]):
        (si, ni), (st, nt) = green_pair(k, prio_inf=hi, prio_train=lo); capture_as(tr, f'p{nt}', st); parts[nt] = (si, st)
        lp = ElasticTrainLoop(tr, (st, f'p{nt}')).start(); time.sleep(0.4); d0 = lp.done; t0 = time.perf_counter(); time.sleep(1.5)
        r_ = (lp.done - d0) / (time.perf_counter() - t0); lp.stop()
        yield log(stage='serve_part', train_sms=nt, inf_sms=ni, micro_steps_s=r_, frac_of_full=r_ / full_rate)
    yield log(stage='serve_setup', micro=[Bm, acc], tokens_per_micro=tr.tokens_per_step, full_micro_steps_s=full_rate, full_tok_s=full_rate * tr.tokens_per_step,
              val_loss=co['data'].val_loss(tr) if co.get('data') else None)

    P = plist; dur = sv.get('secs', 15.0); req_s = sv.get('req_s', 0.5)
    for load in sv.get('loads', [0.3, 0.6, 0.9]):
        rnd = random.Random(int(load * 1000)); t = 0.0; arr = []
        while True:
            t += rnd.expovariate(load / req_s)
            if t > dur: break
            arr.append(t)
        for pol in ['none', 'slice'] + [f'elastic{k}' for k in parts]:
            if pol == 'none': recap_inf(None); si = s_hi; idle_t = busy_t = None
            elif pol == 'slice': recap_inf(None); si = s_hi; idle_t = (s_lo, 'full'); busy_t = None
            else:
                nt = int(pol[7:]); si, st = parts[nt]; recap_inf(si); idle_t = (s_lo, 'full'); busy_t = (st, f'p{nt}')
            lp = ElasticTrainLoop(tr, idle_t).start() if idle_t is not None else None
            reqs = []; T0 = time.perf_counter(); i = 0
            while i < len(arr):
                now = time.perf_counter() - T0
                if now < arr[i]:
                    time.sleep(min(0.0005, arr[i] - now)); continue
                if lp: lp.retarget(busy_t)
                ts = time.perf_counter() - T0
                with torch.cuda.stream(si):
                    _, info = eng.generate(P[i % len(P)]['ids'], mnew, eos, mode)
                te = time.perf_counter() - T0
                reqs.append(dict(wait=ts - arr[i], prefill=info['prefill_s'], tok_s=info['n'] / info['gen_s'], n=info['n'], end=te))
                i += 1
                if lp and (i >= len(arr) or arr[i] > te): lp.retarget(idle_t)
            T_end = max(dur, time.perf_counter() - T0)
            while time.perf_counter() - T0 < dur: time.sleep(0.001)
            steps = by = None
            if lp:
                lp.stop(); steps = lp.done; by = dict(lp.by)
            n = len(reqs); ws = sorted(r['wait'] + r['prefill'] for r in reqs)
            yield log(stage='serve', load=load, policy=pol, requests=n, busy_frac=sum(r['n'] / r['tok_s'] + r['prefill'] for r in reqs) / T_end,
                      decode_tok_s_mean=sum(r['tok_s'] for r in reqs) / max(n, 1), ttft_ms_p50=1e3 * ws[n // 2] if n else None, ttft_ms_p90=1e3 * ws[min(n - 1, int(n * .9))] if n else None,
                      prefill_ms_mean=1e3 * sum(r['prefill'] for r in reqs) / max(n, 1), train_micro_steps=steps, by_graph=by,
                      train_frac_of_dedicated=(steps / (full_rate * T_end)) if steps is not None else None, secs=T_end, err=lp.err if lp else None)
    yield log(stage='serve_end', val_loss=co['data'].val_loss(tr) if co.get('data') else None, steps_total=tr.steps)
    tr.set_micro(tr.cfg['B'], 1); tr.gsets = {}; tr._capture(None); recap_inf(None)


# ------------------------------------------------------------------------------------------------ elastic v2: one gradient buffer per placement
@torch.enable_grad()
def build_elastic(tr, specs, Bm, accum):
    """specs: [(name, stream)]. Each placement gets its own input buffer, gradient buffers and micro-step graph (captured on its
    stream, so confined to its SMs), so micro-steps on different placements may run at the same time. One optimizer graph
    sums every placement's gradients, steps, and zeroes them; it is the only point where placements must be in order."""
    T = tr.cfg['T']; params = [p for p in tr.m.parameters()]
    tr.g = tr.g_opt = None; tr.gsets = {}; torch.cuda.empty_cache()
    tr.accum = accum; tr.tokens_per_step = Bm * T
    n_body = tr.n_params - tr.m.emb.weight.numel() - tr.m.pos.numel()
    tr.flops_per_step = (6 * n_body + 6 * tr.cfg['L'] * tr.cfg['d'] * T) * Bm * T
    sets = {}
    for name, st in specs:
        x = torch.zeros(Bm, T + 1, dtype=torch.long, device='cuda'); gr = [torch.zeros_like(p) for p in params]
        for p, g in zip(params, gr): p.grad = g
        tr.x = x
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2): tr._micro()             # warm-up (and compile on first use)
        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=st): tr._micro()
        torch.cuda.synchronize()
        for t in gr: t.zero_()
        sets[name] = dict(stream=st, g=g, x=x, grads=gr)
    g0 = sets[specs[0][0]]['grads']; others = [sets[n]['grads'] for n, _ in specs[1:]]
    for p, g in zip(params, g0): p.grad = g

    def opt_body():
        for o in others: torch._foreach_add_(g0, o)
        tr.opt.step()
        for gl in [g0] + others: torch._foreach_zero_(gl)
    side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side): opt_body()          # warm-up (grads are zero: a no-op update apart from AdamW's weight decay / step count)
    torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
    go = torch.cuda.CUDAGraph()
    with torch.cuda.graph(go, stream=specs[0][1]): opt_body()
    torch.cuda.synchronize()
    tr.esets = sets; tr.eopt = go; tr.emicro = 0
    return sets


class ElasticLoop:
    """training thread over the placements built by build_elastic. target = placement name or None (paused).
    - a switch never waits for or aborts work in flight on the old placement (it simply keeps running to completion);
    - every `accum` micro-steps the optimizer graph runs after ALL placements' launched micro-steps (event waits), and every
      placement's next micro-step waits for that optimizer step."""

    def __init__(s, tr, target, max_inflight=1, ck=None):
        s.tr = tr; s.target = target; s.pending = None; s.max_inflight = max_inflight
        s._stop = threading.Event(); s._wake = threading.Event(); s.lock = threading.Lock()
        s.launched = 0; s.done = 0; s.by = {}; s.err = None; s.opt_steps = 0
        s.ck = ck; s.ck_saved = []; s.ck_skipped = 0; s.ck_busy = threading.Event()
        s.last = {}; s.opt_ev = None; s.opt_gen = 0; s.seen = {n: 0 for n in tr.esets}; s.inflight = {n: [] for n in tr.esets}

    def retarget(s, target):
        with s.lock: s.pending = (target,)
        s._wake.set()

    def _reap(s, name, keep):
        q = s.inflight[name]
        while len(q) > keep or (q and q[0].query()):
            q.pop(0).synchronize(); s.done += 1

    def _loop(s):
        try:
            sets = s.tr.esets
            while not s._stop.is_set():
                with s.lock:
                    if s.pending is not None: s.target = s.pending[0]; s.pending = None
                    tgt = s.target
                for n in sets:
                    if n != tgt: s._reap(n, 1 << 30)
                if tgt is None:
                    for n in sets: s._reap(n, 0)
                    s._wake.wait(0.002); s._wake.clear(); continue
                st = sets[tgt]['stream']
                if s.seen[tgt] < s.opt_gen: st.wait_event(s.opt_ev); s.seen[tgt] = s.opt_gen
                with torch.cuda.stream(st):
                    sets[tgt]['g'].replay(); e = torch.cuda.Event(); e.record(st)
                s.last[tgt] = e; s.inflight[tgt].append(e); s.launched += 1; s.by[tgt] = s.by.get(tgt, 0) + 1
                s.tr.emicro += 1; s.tr.steps += 1
                if s.tr.emicro % s.tr.accum == 0:
                    for n, ev in s.last.items():
                        if n != tgt: st.wait_event(ev)
                    with torch.cuda.stream(st):
                        s.tr.eopt.replay(); oe = torch.cuda.Event(); oe.record(st)
                    s.opt_ev = oe; s.opt_gen += 1; s.seen[tgt] = s.opt_gen; s.opt_steps += 1
                    if s.ck and s.opt_steps % s.ck['every'] == 0:
                        if s.ck_busy.is_set(): s.ck_skipped += 1
                        else:
                            s.ck_busy.set()
                            with torch.cuda.stream(st): ce = s.ck['pin'].capture()
                            s.last[tgt] = ce
                            threading.Thread(target=s._write, args=(ce, s.opt_steps), daemon=True).start()
                s._reap(tgt, s.max_inflight)
            for n in sets: s._reap(n, 0)
        except Exception:
            import traceback; s.err = traceback.format_exc()[-1500:]

    def _write(s, ev, k):
        try:
            t = time.perf_counter(); s.ck['pin'].write(s.ck['path'], ev); s.ck_saved.append(dict(opt_step=k, write_s=round(time.perf_counter() - t, 2)))
        except Exception:
            import traceback; s.err = traceback.format_exc()[-1500:]
        finally: s.ck_busy.clear()

    def start(s):
        s.th = threading.Thread(target=s._loop, daemon=True); s.th.start(); return s

    def stop(s):
        s._stop.set(); s._wake.set(); s.th.join()
        while s.ck_busy.is_set(): time.sleep(0.01)
        return s.done


class PinnedCheckpoint:
    """full training state (params, AdamW state, data position, step counters).
    capture(): DEVICE-to-device snapshot on the current stream (milliseconds of HBM traffic; no host memory, no copy-engine backlog).
    write(path): the snapshot leaves the GPU through two 64 MB pinned staging buffers on a low-priority copy stream, written as raw
    bytes + a JSON index (tmp + rename), paced: `idle_mb_s` while the server is idle, `busy_mb_s` while it serves."""
    idle = None; busy_mb_s = 100.0; idle_mb_s = 400.0; CH = 64 << 20

    def __init__(s, tr):
        s.tr = tr; s.names = []; s.dev = []
        for n, p in tr.m.named_parameters():
            s.names.append(('p', n)); s.dev.append(p.detach())
            for k, v in tr.opt.state[p].items():
                if torch.is_tensor(v): s.names.append(('o', n, k)); s.dev.append(v.detach())
        if getattr(tr, 'data', None) is not None and hasattr(tr.data, 'ctr'): s.names.append(('d', 'ctr')); s.dev.append(tr.data.ctr)
        s.snap = [torch.empty_like(t) for t in s.dev]
        s.stage = [torch.empty(s.CH, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        s.cs = torch.cuda.Stream(priority=prio_range()[0]); s.bytes = sum(t.numel() * t.element_size() for t in s.dev)
        s.counters = {}

    @torch.no_grad()
    def capture(s):
        for d, t in zip(s.snap, s.dev): d.copy_(t, non_blocking=True)
        s.counters = dict(steps=s.tr.steps, micro=getattr(s.tr, 'micro', 0), emicro=getattr(s.tr, 'emicro', 0))
        e = torch.cuda.Event(); e.record(); return e

    def write(s, path, ev=None):
        import json as _j
        if ev is not None: ev.synchronize()
        idx = []; off = 0; k = 0; evs = [None, None]; pend = [None, None]
        with open(path + '.bin.tmp', 'wb', buffering=0) as f:
            def flush(slot):
                if pend[slot] is not None:
                    evs[slot].synchronize(); n = pend[slot]; t0 = time.perf_counter()
                    f.write(memoryview(s.stage[slot].numpy()[:n]))
                    rate = s.idle_mb_s if (s.idle is None or s.idle.is_set()) else s.busy_mb_s
                    time.sleep(max(0.0, n / (rate * 2**20) - (time.perf_counter() - t0))); pend[slot] = None
            for nmk, d in zip(s.names, s.snap):
                b = d.reshape(-1).view(torch.uint8) if d.numel() else d.view(torch.uint8); nb = b.numel()
                for i in range(0, nb, s.CH):
                    n = min(s.CH, nb - i); flush(k)
                    with torch.cuda.stream(s.cs):
                        s.stage[k][:n].copy_(b[i:i + n], non_blocking=True); evs[k] = torch.cuda.Event(); evs[k].record(s.cs)
                    pend[k] = n; k ^= 1
                idx.append(dict(name=list(nmk), dtype=str(d.dtype).replace('torch.', ''), shape=list(d.shape), off=off)); off += nb
            flush(k); flush(k ^ 1)
        os.replace(path + '.bin.tmp', path + '.bin')
        with open(path + '.json.tmp', 'w') as f: _j.dump(dict(index=idx, cfg=s.tr.cfg, counters=s.counters, bytes=off), f)
        os.replace(path + '.json.tmp', path + '.json')

    @staticmethod
    def load_into(tr, path):
        import json as _j
        meta = _j.load(open(path + '.json')); raw = np.memmap(path + '.bin', dtype=np.uint8, mode='r')
        nm = dict(tr.m.named_parameters()); n = 0
        for x in meta['index']:
            dt = getattr(torch, x['dtype']); cnt = int(np.prod(x['shape'])) if x['shape'] else 1; nbytes = cnt * torch.empty((), dtype=dt).element_size()
            t = torch.from_numpy(np.array(raw[x['off']:x['off'] + nbytes])).view(dt).reshape(x['shape']).cuda(); key = tuple(x['name'])
            if key[0] == 'p': nm[key[1]].data.copy_(t)
            elif key[0] == 'd': tr.data.ctr.copy_(t)
            else: tr.opt.state[nm[key[1]]][key[2]].copy_(t)
            n += 1
        for k, v in meta.get('counters', {}).items(): setattr(tr, k, v)
        return n

    def equal_to(s, tr):
        """bitwise comparison of the snapshot against another trainer's live state (on the GPU)"""
        nm = dict(tr.m.named_parameters()); bad = 0
        for key, d in zip(s.names, s.snap):
            t = nm[key[1]] if key[0] == 'p' else tr.data.ctr if key[0] == 'd' else tr.opt.state[nm[key[1]]][key[2]]
            if not torch.equal(t.detach(), d): bad += 1
        return bad


def serve2_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """as serve_block, with elastic v2 (overlapping placements) and the training-alone rate per placement."""
    import random
    lo, hi = prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    sv = co['serve']; Bm, acc = sv.get('micro', [1, 32]); ks = sv.get('elastic', [32])
    pairs = {}
    specs = [('full', s_lo)]
    for k in ks:
        (si, ni), (st, nt) = green_pair(k, prio_inf=hi, prio_train=lo); pairs[nt] = (si, ni); specs.append((f'p{nt}', st))
    tb = time.time(); build_elastic(tr, specs, Bm, acc)
    PIN = None
    if sv.get('ck_every'):
        import os; os.makedirs(sv['ck_dir'], exist_ok=True); PIN = PinnedCheckpoint(tr)
    rates = {}
    for name, _ in specs:
        lp = ElasticLoop(tr, name).start(); time.sleep(0.5); d0 = lp.done; t0 = time.perf_counter(); time.sleep(1.5)
        rates[name] = (lp.done - d0) / (time.perf_counter() - t0); lp.stop()
    full_rate = rates['full']
    yield log(stage='serve_setup', micro=[Bm, acc], compiled=co.get('trainer', {}).get('compile', False), build_s=round(time.time() - tb, 1),
              tokens_per_micro=tr.tokens_per_step, micro_steps_s=rates, full_tok_s=full_rate * tr.tokens_per_step,
              full_mfu=full_rate * tr.flops_per_step / co['peak'], val_loss=co['data'].val_loss(tr) if co.get('data') else None)

    def recap_inf(stream):
        torch.cuda.synchronize(); S.CAP_STREAM = stream
        try:
            with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
                eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally: S.CAP_STREAM = None
        torch.cuda.synchronize()

    P = plist; dur = sv.get('secs', 15.0); req_s = sv.get('req_s', 0.5)
    for load in sv.get('loads', [0.3, 0.6, 0.9]):
        rnd = random.Random(int(load * 1000)); t = 0.0; arr = []
        while True:
            t += rnd.expovariate(load / req_s)
            if t > dur: break
            arr.append(t)
        pols = ['none', 'slice'] + [f'elastic{k}' for k in pairs] + [f'qelastic{k}' for k in pairs if k in sv.get('qelastic', [])]
        for pol in pols:
            queue_aware = pol.startswith('q')
            if pol == 'none': recap_inf(None); si = s_hi; idle_t = busy_t = None
            elif pol == 'slice': recap_inf(None); si = s_hi; idle_t = 'full'; busy_t = None
            else:
                nt = int(pol.split('elastic')[1]); si = pairs[nt][0]; recap_inf(si); idle_t = 'full'; busy_t = f'p{nt}'
            ckp = dict(pin=PIN, every=sv['ck_every'], path=f"{sv['ck_dir']}/rolling.pt") if (PIN and pol != 'none') else None
            lp = ElasticLoop(tr, idle_t, ck=ckp).start() if idle_t is not None else None
            reqs = []; T0 = time.perf_counter(); i = 0
            while i < len(arr):
                now = time.perf_counter() - T0
                if now < arr[i]:
                    time.sleep(min(0.0005, arr[i] - now)); continue
                if lp:
                    waiting = i + 1 < len(arr) and arr[i + 1] <= time.perf_counter() - T0
                    lp.retarget(None if (queue_aware and waiting) else busy_t)
                ts = time.perf_counter() - T0
                with torch.cuda.stream(si):
                    _, info = eng.generate(P[i % len(P)]['ids'], mnew, eos, mode)
                te = time.perf_counter() - T0
                reqs.append(dict(wait=ts - arr[i], prefill=info['prefill_s'], tok_s=info['n'] / info['gen_s'], n=info['n'], end=te))
                i += 1
                if lp and (i >= len(arr) or arr[i] > te): lp.retarget(idle_t)
                elif lp and queue_aware: lp.retarget(None)
            while time.perf_counter() - T0 < dur: time.sleep(0.001)
            T_end = time.perf_counter() - T0
            steps = by = None
            if lp: lp.stop(); steps = lp.done; by = dict(lp.by)
            n = len(reqs); ws = sorted(r['wait'] + r['prefill'] for r in reqs)
            yield log(stage='serve', load=load, policy=pol, requests=n, busy_frac=sum(r['n'] / r['tok_s'] + r['prefill'] for r in reqs) / T_end,
                      decode_tok_s_mean=sum(r['tok_s'] for r in reqs) / max(n, 1), ttft_ms_p50=1e3 * ws[n // 2] if n else None, ttft_ms_p90=1e3 * ws[min(n - 1, int(n * .9))] if n else None,
                      prefill_ms_mean=1e3 * sum(r['prefill'] for r in reqs) / max(n, 1), train_micro_steps=steps, by_graph=by, opt_steps=lp.opt_steps if lp else None,
                      train_frac_of_dedicated=(steps / (full_rate * T_end)) if steps is not None else None, secs=T_end, err=lp.err if lp else None,
                      checkpoints=lp.ck_saved if lp else None, ck_skipped=lp.ck_skipped if lp else None)
    yield log(stage='serve_end', val_loss=co['data'].val_loss(tr) if co.get('data') else None, steps_total=tr.steps)
    if PIN:
        # restore test: snapshot -> disk -> a FRESH trainer; every tensor must match bit for bit, and so must the held-out loss
        torch.cuda.synchronize(); e = PIN.capture(); e.synchronize(); path = f"{sv['ck_dir']}/final.pt"; t = time.perf_counter(); PIN.write(path); ws = time.perf_counter() - t
        vl = co['data'].val_loss(tr)
        fresh = GPTTrainer(V=tr.cfg['V'], d=tr.cfg['d'], L=tr.cfg['L'], h=tr.cfg['h'], T=tr.cfg['T'], B=tr.cfg['B'], lr=tr.cfg['lr'], data=co.get('data'), seed=123)
        n = PinnedCheckpoint.load_into(fresh, path); bad = PIN.equal_to(fresh)
        yield log(stage='restore_check', tensors=n, mismatched=bad, gb=round(PIN.bytes / 1e9, 2), write_s=round(ws, 1), val_loss_live=vl, val_loss_restored=co['data'].val_loss(fresh), path=path)
        del fresh; torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ FlashInfer on a partition
_FI_ORIG = {}


def set_fi_sm_limit(n):
    """FlashInfer's persistent FP4 GEMM sizes its grid (max_active_clusters) and picks tactics from the WHOLE device's SM count;
    on a green partition that launches more resident clusters than fit -> a second wave. Make every FlashInfer module see `n`
    SMs (None = restore), and drop the caches that hold kernels/tactics compiled for the old count."""
    import sys, functools
    import flashinfer.utils as FUt, flashinfer.cute_dsl.utils as CU
    if not _FI_ORIG:
        _FI_ORIG['gmac'] = CU.get_max_active_clusters; _FI_ORIG['gdsc'] = FUt.get_device_sm_count; _FI_ORIG['gns'] = CU.get_num_sm
    o_mac, o_dsc, o_ns = _FI_ORIG['gmac'], _FI_ORIG['gdsc'], _FI_ORIG['gns']
    if n is None:
        new = {'get_max_active_clusters': o_mac, 'get_device_sm_count': o_dsc, 'get_num_sm': o_ns}
    else:
        @functools.cache
        def mac(cluster_size): return max(1, min(o_mac(cluster_size), int(n) // int(cluster_size)))
        new = {'get_max_active_clusters': mac, 'get_device_sm_count': lambda device=None: int(n), 'get_num_sm': lambda device=None: int(n)}
    olds = {id(o_mac), id(o_dsc), id(o_ns)} | {id(f) for f in _FI_ORIG.get('cur', {}).values()}
    patched = 0; cleared = 0
    for mn, m in list(sys.modules.items()):
        if not mn.startswith('flashinfer') or m is None: continue
        for k, f in new.items():
            if id(getattr(m, k, None)) in olds: setattr(m, k, f); patched += 1
    import flashinfer.gemm.gemm_base as GB
    kc = _FI_ORIG.setdefault('kcache', {})
    if 'orig' not in kc: kc['orig'] = GB._CUTE_DSL_MM_FP4_KERNEL_CACHE
    GB._CUTE_DSL_MM_FP4_KERNEL_CACHE = kc['orig'] if n is None else kc.setdefault(int(n), {})   # kernels compiled for n SMs live apart
    _FI_ORIG['cur'] = new
    return dict(patched=patched, cleared=cleared)


def prof_block(eng, S, step_fn, mode, warm_ids, co, log):
    """per-kernel GPU time and launch grid of ONE eager round, with the round confined to n SMs (green context)."""
    import json as _j, tempfile, os
    from torch.profiler import profile, ProfilerActivity
    lo, hi = prio_range(); res = {}
    for n in co.get('prof_sms', [148, 100, 92, 84]):
        if n >= torch.cuda.get_device_properties(0).multi_processor_count: st = torch.cuda.Stream(priority=hi); ni = n
        else: (st, ni), _ = green_pair(max(8, torch.cuda.get_device_properties(0).multi_processor_count - n), prio_inf=hi, prio_train=lo)
        with torch.cuda.stream(st):
            eng.prefill(warm_ids); step_fn(); st.synchronize()
            eng.prefill(warm_ids); st.synchronize()
            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
                for _ in range(3): step_fn()
                st.synchronize()
        fn = tempfile.mktemp(suffix='.json'); p.export_chrome_trace(fn); tr_ = _j.load(open(fn)); os.remove(fn)
        agg = {}
        for e in tr_.get('traceEvents', []):
            if e.get('cat') != 'kernel': continue
            nm = e['name'][:60]; a = e.get('args', {}); g = tuple(a.get('grid', [])); key = (nm, g)
            d = agg.setdefault(key, [0, 0.0]); d[0] += 1; d[1] += e.get('dur', 0)
        rows = sorted(([k[0], list(k[1]), v[0] / 3, v[1] / 3] for k, v in agg.items()), key=lambda r: -r[3])
        res[ni] = rows
        yield log(stage='prof', sms=ni, kernel_us=round(sum(r[3] for r in rows), 1), launches=sum(r[2] for r in rows), top=[[r[0], r[1], r[2], round(r[3], 1)] for r in rows[:40]])



def pick_ksp(n_sms, programs=96):
    """key splits for the 96-program verify attention on n_sms SMs: fewest waves x work per program (ties -> fewer splits)."""
    best = None
    for k in (1, 2, 4, 8):
        cost = -(-programs * k // n_sms) / k + 0.02 * (k > 1)        # small fixed cost for the merge kernel
        if best is None or cost < best[0] - 1e-9: best = (cost, k)
    return best[1]


def loss_check(eng, tr, co, recap_inf, infer_one, log):
    """Same start state, same data order (same RNG state), N steps three ways: (A) alone on the full GPU, (B) alone on the training
    partition, (C) on the partition while the engine decodes nonstop on the other SMs. Losses and final weights are compared bit for bit."""
    N = co.get('loss_steps', 30); nt = co.get('loss_split', 64)
    lo, hi = prio_range()
    (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)
    s_lo = torch.cuda.Stream(priority=lo)
    tr.gsets = {}; capture_as(tr, 'full', None); capture_as(tr, 'part', st)       # captures run warm-up steps: snapshot AFTER them
    recap_inf(si, ni, bool(co.get('attn_fix')))
    torch.cuda.synchronize()
    state = [p for p in tr.m.parameters()] + [v for p in tr.m.parameters() for v in tr.opt.state[p].values() if torch.is_tensor(v)] + [tr.data.ctr]
    snap = [t.detach().clone() for t in state]; rng = torch.cuda.get_rng_state()

    def restore():
        torch.cuda.synchronize()
        for t, c in zip(state, snap): t.data.copy_(c)
        torch.cuda.set_rng_state(rng); torch.cuda.synchronize()

    def train(stream, gname, out):
        tr.use(gname)
        with torch.cuda.stream(stream):
            for i in range(N): tr.step(); out[i].copy_(tr.loss)
        stream.synchronize()

    res = {}; finals = {}
    for tag, stream, gname, decode in (('A_full_alone', s_lo, 'full', False), ('B_part_alone', st, 'part', False), ('C_part_with_decode', st, 'part', True)):
        restore(); out = torch.zeros(N, device='cuda'); t0 = time.perf_counter(); dec = []
        if decode:
            th = threading.Thread(target=train, args=(stream, gname, out)); th.start()
            with torch.cuda.stream(si):
                while th.is_alive(): info = infer_one(si); dec.append(info['n'] / info['gen_s'])
            th.join()
        else:
            train(stream, gname, out)
        res[tag] = dict(secs=round(time.perf_counter() - t0, 2), losses=[round(x, 6) for x in out.cpu().tolist()], decode_tok_s=(sum(dec) / len(dec) if dec else None), decode_requests=len(dec))
        finals[tag] = ([t.detach().clone() for t in tr.m.parameters()], out.clone())
    A = finals['A_full_alone']
    cmp = {k: dict(losses_bitwise_equal=bool(torch.equal(v[1], A[1])), max_loss_diff=float((v[1] - A[1]).abs().max()),
                   weights_bitwise_equal=all(torch.equal(x, y) for x, y in zip(v[0], A[0]))) for k, v in finals.items() if k != 'A_full_alone'}
    l = res['A_full_alone']['losses']
    yield log(stage='loss_check', steps=N, train_sms=ntt, inf_sms=ni, loss_first=l[0], loss_last=l[-1], went_down=l[-1] < l[0], compare_to_A=cmp, runs=res)
    del finals, snap; torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ hardware counters per condition
def gpm_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """NVML GPM device counters (DRAM bandwidth %, tensor-pipe active %, SM busy %) in six windows: idle, inference alone (all SMs /
    its partition), training alone (its partition / all SMs), both together. Counters are device-wide; per-job shares in the co-run
    are attributed as (alone reading) x (rate kept), and their sum is checked against the measured co-run total."""
    import pynvml, gpm, fast as _fast
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    smp = gpm.GPMSampler(h, interval_seconds=0.12, managed_streaming=True)
    yield log(stage='gpm_meta', status=smp.metadata.get('status'), metrics=[m['key'] for m in smp.metrics], error=smp.metadata.get('error'))
    rows = []; stop = threading.Event()

    def sampler():
        while not stop.is_set():
            r = smp.poll()
            if r: rows.append(r)
            time.sleep(0.005)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    lo, hi = prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    nt = co.get('gpm_split', 48)
    (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)
    tr.gsets = {}; capture_as(tr, 'full', None); capture_as(tr, 'part', st)
    P = plist; secs = co.get('gpm_secs', 4.0)

    def recap_inf(stream):
        torch.cuda.synchronize(); S.CAP_STREAM = stream
        try:
            with torch.cuda.stream(stream if stream is not None else torch.cuda.current_stream()):
                eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally: S.CAP_STREAM = None
        torch.cuda.synchronize()

    def infer_for(stream, sec):
        n = 0; gs = 0.0; rd = 0; i = 0; t_end = time.perf_counter() + sec
        with torch.cuda.stream(stream):
            while time.perf_counter() < t_end:
                _, info = eng.generate(P[i % len(P)]['ids'], mnew, eos, mode); n += info['n']; gs += info['gen_s']; rd += info['rounds']; i += 1
        return dict(tok_s=n / gs, tokens=n, rounds=rd, decode_s=gs)

    def window(fn):
        torch.cuda.synchronize(); time.sleep(0.3); t0 = time.monotonic(); out = fn(); t1 = time.monotonic(); time.sleep(0.15)
        sel = [r for r in rows if r.get('sample1_host_monotonic') is not None and r.get('sample2_host_monotonic') is not None
               and r['sample1_host_monotonic'] >= t0 and r['sample2_host_monotonic'] <= t1]
        agg = {}
        for k in ('dram_bandwidth_percent', 'tensor_active_percent', 'hmma_tensor_active_percent', 'imma_tensor_active_percent', 'sm_busy_percent',
                  'warp_occupancy_percent', 'gpu_any_activity_percent', 'fp32_nontensor_active_percent', 'integer_active_percent'):
            v = [r['metrics'][k]['value'] for r in sel if k in r['metrics'] and r['metrics'][k]['usable']]
            if v: agg[k] = round(sum(v) / len(v), 2)
        return dict(out or {}, samples=len(sel), **agg)

    def train_for(stream, gname, sec):
        tr.use(gname); lp = TrainLoop(tr, stream).start(); time.sleep(0.25); d0 = lp.done; t0 = time.perf_counter(); time.sleep(sec)
        r = (lp.done - d0) / (time.perf_counter() - t0); lp.stop()
        return dict(train_steps_s=r, train_tok_s=r * tr.tokens_per_step, train_tflops=r * tr.flops_per_step / 1e12, train_frac_of_bf16_peak=r * tr.flops_per_step / co['peak'])

    res = {}
    res['idle'] = window(lambda: time.sleep(secs / 2))
    recap_inf(None); res['inf_alone_all148'] = window(lambda: infer_for(s_hi, secs))
    recap_inf(si); res[f'inf_alone_{ni}sm'] = window(lambda: infer_for(si, secs))
    res[f'train_alone_{ntt}sm'] = window(lambda: train_for(st, 'part', secs))
    res['train_alone_all148'] = window(lambda: train_for(s_lo, 'full', secs))

    def both():
        tr.use('part'); lp = TrainLoop(tr, st).start(); time.sleep(0.25); d0 = lp.done; t0 = time.perf_counter()
        r = infer_for(si, secs); d1 = lp.done; t1 = time.perf_counter(); lp.stop(); x = (d1 - d0) / (t1 - t0)
        r.update(train_steps_s=x, train_tok_s=x * tr.tokens_per_step, train_tflops=x * tr.flops_per_step / 1e12, train_frac_of_bf16_peak=x * tr.flops_per_step / co['peak'])
        return r
    res['both'] = window(both)
    stop.set(); th.join()
    try: smp.close()
    except Exception: pass
    for k, v in res.items(): yield log(stage='gpm', cond=k, **v)
    # attribution of the co-run counters to each job
    ia, ta, b = res[f'inf_alone_{ni}sm'], res[f'train_alone_{ntt}sm'], res['both']
    ki = b['tok_s'] / ia['tok_s']; kt = b['train_steps_s'] / ta['train_steps_s']; att = dict(inf_rate_kept=ki, train_rate_kept=kt)
    for m in ('dram_bandwidth_percent', 'tensor_active_percent', 'sm_busy_percent'):
        if m in ia and m in ta and m in b:
            idle = res['idle'].get(m, 0.0)
            i_ = (ia[m] - idle) * ki; t_ = (ta[m] - idle) * kt
            att[m] = dict(inference=round(i_, 2), training=round(t_, 2), sum_attributed=round(i_ + t_ + idle, 2), measured_both=b[m], idle_floor=idle,
                          unused=round(100 - b[m], 2))
    yield log(stage='gpm_attribution', inf_sms=ni, train_sms=ntt, **att)
    recap_inf(None); tr.gsets = {}; tr._capture(None)



# ------------------------------------------------------------------------------------------------ pilot: what in training hurts decode
import triton as _tr
import triton.language as _tl


@_tr.jit
def _k_copy(src, dst, n, EVICT: _tl.constexpr, BLOCK: _tl.constexpr):
    pid = _tl.program_id(0); npg = _tl.num_programs(0)
    for start in range(pid * BLOCK, n, npg * BLOCK):
        offs = start + _tl.arange(0, BLOCK); m = offs < n
        if EVICT:
            x = _tl.load(src + offs, mask=m, eviction_policy='evict_first'); _tl.store(dst + offs, x, mask=m, cache_modifier='.cs')
        else:
            x = _tl.load(src + offs, mask=m); _tl.store(dst + offs, x, mask=m)


@_tr.jit
def _k_l2read(src, out, n, ITERS, BLOCK: _tl.constexpr):
    pid = _tl.program_id(0); npg = _tl.num_programs(0); acc = _tl.zeros([BLOCK], dtype=_tl.float32)
    for it in range(ITERS):
        for start in range(pid * BLOCK, n, npg * BLOCK):
            acc += _tl.load(src + start + _tl.arange(0, BLOCK), mask=start + _tl.arange(0, BLOCK) < n).to(_tl.float32)
    _tl.store(out + pid * BLOCK + _tl.arange(0, BLOCK), acc)


class StressJob:
    """copy (normal / evict-first+streaming store, all programs or a throttled few) or an L2-resident read loop, as one CUDA graph."""

    def __init__(s, kind, stream, n_sms):
        s.tokens_per_step = 1; s.flops_per_step = 0; s.steps = 0; B = 4096
        if kind.startswith('copy'):
            n = 1 << 30; s.a = torch.empty(n, device='cuda', dtype=torch.float16); s.b = torch.empty_like(s.a)
            ev = 'evict' in kind; progs = 8 if 'thr' in kind else 4 * n_sms
            f = lambda: _k_copy[(progs,)](s.a, s.b, n, EVICT=ev, BLOCK=B, num_warps=8)
        elif kind == 'l2read':
            n = 8 << 20; s.a = torch.randn(n, device='cuda', dtype=torch.float16); s.o = torch.empty(4 * n_sms * B, device='cuda')
            f = lambda: _k_l2read[(4 * n_sms,)](s.a, s.o, n, 40, BLOCK=B, num_warps=8)
        else: raise ValueError(kind)
        with torch.cuda.stream(stream): f()
        torch.cuda.synchronize(); s.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.g, stream=stream): f()
        torch.cuda.synchronize()

    def step(s): s.g.replay(); s.steps += 1


class Gpm:
    """NVML GPM device counters sampled in a thread; window(t0, t1) averages the samples inside [t0, t1] (time.monotonic)."""

    def __init__(s):
        import pynvml, gpm
        pynvml.nvmlInit(); s.smp = gpm.GPMSampler(pynvml.nvmlDeviceGetHandleByIndex(0), interval_seconds=0.12, managed_streaming=True)
        s.rows = []; s.stop = threading.Event(); s.th = threading.Thread(target=s._loop, daemon=True); s.th.start()

    def _loop(s):
        while not s.stop.is_set():
            r = s.smp.poll()
            if r: s.rows.append(r)
            time.sleep(0.005)

    def window(s, t0, t1):
        sel = [r for r in s.rows if r.get('sample1_host_monotonic') is not None and r.get('sample2_host_monotonic') is not None
               and r['sample1_host_monotonic'] >= t0 and r['sample2_host_monotonic'] <= t1]
        out = dict(samples=len(sel))
        for k in ('dram_bandwidth_percent', 'tensor_active_percent', 'sm_busy_percent'):
            v = [r['metrics'][k]['value'] for r in sel if k in r['metrics'] and r['metrics'][k]['usable']]
            if v: out[k] = round(sum(v) / len(v), 2)
        return out

    def close(s):
        s.stop.set(); s.th.join()
        try: s.smp.close()
        except Exception: pass


def pilot_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr, log):
    """decode on the inference partition beside each side job on the training partition; decode kept, side-job rate, device counters."""
    lo, hi = prio_range(); P = plist[:co.get('n', 4)]; G = Gpm()
    nt = co.get('pilot_split', 48); (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)

    def infer():
        rows = []
        with torch.cuda.stream(si):
            for p in P:
                _, info = eng.generate(p['ids'], mnew, eos, mode); rows.append(info)
        n = sum(r['n'] for r in rows); gs = sum(r['gen_s'] for r in rows); return dict(tok_s=n / gs)

    def recap(fi):
        torch.cuda.synchronize(); S.CAP_STREAM = si; set_fi_sm_limit(ni if fi else None)
        try:
            with torch.cuda.stream(si): eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        finally: S.CAP_STREAM = None
        torch.cuda.synchronize()

    def run(job, label, base=None, extra=None):
        lp = TrainLoop(job, st).start() if job is not None else None
        time.sleep(0.3); d0 = lp.done if lp else 0; t0 = time.monotonic(); r = infer(); t1 = time.monotonic(); d1 = lp.done if lp else 0
        if lp: lp.stop()
        time.sleep(0.15); r.update(G.window(t0, t1)); rate = (d1 - d0) / (t1 - t0)
        if job is not None: r.update(job_steps_s=rate, job_tok_s=rate * job.tokens_per_step, job_tflops=rate * job.flops_per_step / 1e12)
        if base: r['inf_kept'] = r['tok_s'] / base['tok_s']
        return dict(label=label, **r, **(extra or {}))

    # GEMM grid fix: engine alone on the partition with and without partition-sized FlashInfer kernels, also at 84 SMs
    for fi in (False, True):
        recap(fi); yield log(stage='pilot', **run(None, f'inf_alone_{ni}sm_fi{int(fi)}'))
    (si84, ni84), _ = green_pair(64, prio_inf=hi, prio_train=lo)
    for fi in (False, True):
        torch.cuda.synchronize(); S.CAP_STREAM = si84; set_fi_sm_limit(ni84 if fi else None)
        with torch.cuda.stream(si84): eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
        S.CAP_STREAM = None; torch.cuda.synchronize()
        rows = []
        with torch.cuda.stream(si84):
            for p in P: rows.append(eng.generate(p['ids'], mnew, eos, mode)[1])
        yield log(stage='pilot', label=f'inf_alone_{ni84}sm_fi{int(fi)}', tok_s=sum(r['n'] for r in rows) / sum(r['gen_s'] for r in rows))
    fi_best = co.get('pilot_fi', True); recap(fi_best); base = run(None, 'base'); yield log(stage='pilot', **base)
    for kind in ('l2read', 'copy', 'copy_evict', 'copy_thr', 'copy_evict_thr'):
        try:
            j = StressJob(kind, st, ntt); yield log(stage='pilot', **run(j, kind, base)); del j; torch.cuda.empty_cache()
        except Exception as ex:
            import traceback; yield log(stage='pilot_error', kind=kind, error=repr(ex)[:300], tb=traceback.format_exc()[-1200:])
    for lab, bm, acc, rc in co.get('pilot_train', [('train_b4x1', 4, 1, False), ('train_b4x8', 4, 8, False), ('train_b4x8_recompute', 4, 8, True)]):
        try:
            tr.m.recompute = rc; tr.set_micro(bm, acc); tr._capture(st)
            yield log(stage='pilot', **run(tr, lab, base, dict(recompute=rc, micro=[bm, acc])))
        except Exception as ex:
            import traceback; yield log(stage='pilot_error', kind=lab, error=repr(ex)[:300], tb=traceback.format_exc()[-1200:])
    tr.m.recompute = False; tr.set_micro(tr.cfg['B'], 1); tr._capture(None)
    G.close(); set_fi_sm_limit(None)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.current_stream()): eng.prefill(warm_ids); eng.capture(mode, step_fn)
    torch.cuda.synchronize()



def train_variants_block(eng, S, step_fn, mode, warm_ids, plist, mnew, eos, co, tr0, log):
    """training jobs side by side: each beside decode on the training partition (decode kept, useful TFLOPS, DRAM %), plus a
    40-step loss curve from the same initialisation and data for the BF16 / FP8 pair of each width."""
    lo, hi = prio_range(); P = plist[:co.get('n', 4)]; G = Gpm(); data = co['data']
    nt = co.get('pilot_split', 48); (si, ni), (st, ntt) = green_pair(nt, prio_inf=hi, prio_train=lo)
    torch.cuda.synchronize(); S.CAP_STREAM = si; set_fi_sm_limit(ni)
    with torch.cuda.stream(si): eng.prefill(warm_ids); eng.capture(mode, step_fn); eng.generate(warm_ids, 32, eos, mode)
    S.CAP_STREAM = None; torch.cuda.synchronize()

    def infer():
        rows = []
        with torch.cuda.stream(si):
            for p in P: rows.append(eng.generate(p['ids'], mnew, eos, mode)[1])
        return sum(r['n'] for r in rows) / sum(r['gen_s'] for r in rows)
    t0 = time.monotonic(); base = infer(); bw = G.window(t0, time.monotonic())
    yield log(stage='tv_base', inf_sms=ni, tok_s=base, **bw)
    del tr0; torch.cuda.empty_cache()
    for v in co['train_variants']:
        try:
            data.ctr.zero_()
            tr = GPTTrainer(V=co['V'], data=data, seed=0, **v['trainer'])
            tr.set_micro(*v['micro']); capture_as(tr, 'full', None); capture_as(tr, 'part', st)
            # loss curve: 40 micro-steps on the full GPU from this (same-for-all) state
            tr.use('full'); out = torch.zeros(40, device='cuda')
            for i in range(40): tr.step(); out[i].copy_(tr.loss)
            losses = [round(x, 4) for x in out.cpu().tolist()]
            # alone on the partition, then beside decode
            tr.use('part'); lp = TrainLoop(tr, st).start(); time.sleep(0.3); d0 = lp.done; t0 = time.perf_counter(); time.sleep(2.0)
            alone = (lp.done - d0) / (time.perf_counter() - t0); lp.stop()
            lp = TrainLoop(tr, st).start(); time.sleep(0.3); d0 = lp.done; t0 = time.monotonic(); tok = infer(); t1 = time.monotonic()
            r = (lp.done - d0) / (t1 - t0); lp.stop(); time.sleep(0.15); w = G.window(t0, t1)
            side = (w.get('dram_bandwidth_percent', 0) - bw.get('dram_bandwidth_percent', 0))
            yield log(stage='tv', label=v['label'], inf_kept=tok / base, train_tok_s=r * tr.tokens_per_step, train_tflops=r * tr.flops_per_step / 1e12,
                      train_kept=r / alone, alone_tflops=alone * tr.flops_per_step / 1e12, side_dram_pts=round(side, 2),
                      tflops_per_dram_pt=round(r * tr.flops_per_step / 1e12 / max(side, 0.1), 1), losses_first=losses[:3], losses_last=losses[-5:],
                      loss_mean_last10=round(sum(losses[-10:]) / 10, 4), params_m=round(tr.n_params / 1e6, 1), **w)
            del tr, lp; torch.cuda.empty_cache()
        except Exception as ex:
            import traceback; yield log(stage='tv_error', label=v['label'], error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
    G.close(); set_fi_sm_limit(None)


# ------------------------------------------------------------------------------------------------ co-resident (SM-sharing) compute probe
@_tr.jit
def _k_mm_small(a, b, c, N: _tl.constexpr, K: _tl.constexpr, BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr,
                TILES: _tl.constexpr, TN: _tl.constexpr, PERSIST: _tl.constexpr, ITERS):
    """bf16 GEMM tiles (operands L2-resident). PERSIST: each program loops over tiles (grid = programs per SM x SMs); else one tile per program."""
    pid = _tl.program_id(0); npg = _tl.num_programs(0)
    rm = _tl.arange(0, BM); rn = _tl.arange(0, BN); rk = _tl.arange(0, BK)
    for it in range(ITERS):
        t0 = pid if PERSIST else pid
        step = npg if PERSIST else TILES
        for t in range(t0, TILES, step):
            tm = t // TN; tn = t % TN; acc = _tl.zeros([BM, BN], dtype=_tl.float32)
            for k in range(0, K, BK):
                av = _tl.load(a + (tm * BM + rm)[:, None] * K + (k + rk)[None, :])
                bv = _tl.load(b + (k + rk)[:, None] * N + (tn * BN + rn)[None, :])
                acc = _tl.dot(av, bv, acc)
            _tl.store(c + (tm * BM + rm)[:, None] * N + (tn * BN + rn)[None, :], acc.to(_tl.bfloat16))


class SmallMM:
    """a compute job made of small-footprint GEMM blocks spread over all SMs, replayed like a training step (one CUDA graph)."""

    def __init__(s, stream, n_sms, BM=64, BN=64, BK=32, warps=4, stages=2, per_sm=1, persist=True, size=2048, target_ms=2.0):
        s.tokens_per_step = 1; s.steps = 0
        s.a = torch.randn(size, size, device='cuda', dtype=torch.bfloat16); s.b = torch.randn_like(s.a); s.c = torch.empty_like(s.a)
        TN = size // BN; TILES = (size // BM) * TN; grid = (n_sms * per_sm,) if persist else (TILES,)
        f = lambda it: _k_mm_small[grid](s.a, s.b, s.c, size, size, BM, BN, BK, TILES, TN, persist, it, num_warps=warps, num_stages=stages)
        with torch.cuda.stream(stream): f(1)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.cuda.stream(stream): f(4)
        torch.cuda.synchronize(); per_it = (time.perf_counter() - t0) / 4
        s.iters = max(1, int(target_ms / 1e3 / per_it)); s.flops_per_step = 2 * size ** 3 * s.iters
        s.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.g, stream=stream): f(s.iters)
        torch.cuda.synchronize()
        k = _k_mm_small.cache[0] if hasattr(_k_mm_small, 'cache') else None
        s.info = dict(BM=BM, BN=BN, BK=BK, warps=warps, stages=stages, per_sm=per_sm, persist=persist, grid=grid[0], iters=s.iters, alone_ms_per_iter=round(per_it * 1e3, 3))

    def step(s): s.g.replay(); s.steps += 1
