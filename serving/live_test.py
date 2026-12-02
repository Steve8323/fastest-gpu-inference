"""GPU driver for live.py, run as a fresh process:  python live_test.py make|selftest <req.json>
Prints records as lines '@@{json}'. selftest = cold build from the cache, graph capture, then LiveServer under a realistic
arrival pattern (one user alone, +3, +12, leaving down to one), then BF16 agreement of the emitted text."""
import json, os, shutil, sys, threading, time
T0 = time.time()


def out(**kw): print('@@' + json.dumps(kw), flush=True)


def selftest(req):
    cache = req.get('cache_dir', '/solo/live_cache')
    import live
    if req.get('wipe_jit', True) and os.path.exists(f'{cache}/jit.tar'): shutil.rmtree(live.JIT_DIR, ignore_errors=True)
    import torch
    dev = torch.device('cuda'); torch.zeros(1, device=dev); t_imp = time.time() - T0
    t, e, tok = live.build(dev, cache); t_build = time.time() - T0
    out(stage='build', import_and_cuda_init_s=round(t_imp, 2), **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in live.LAST_BUILD.items()}, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    tc = time.time(); srv = live.LiveServer(t, e, tok, tiers=({int(k): tuple(v) for k, v in req['tiers'].items()} if req.get('tiers') else None), relax=req.get('relax', 1.0), **(req.get('srv_kw') or {}))
    out(stage='captured', capture_s={str(k): round(v, 2) for k, v in srv.capture_s.items()}, warm_ms=getattr(srv, 'warm_ms', None), variant=req.get('variant', 'default'), capture_total_s=round(time.time() - tc, 2), process_start_to_ready_s=round(time.time() - T0, 2),
        tiers=srv.tiers, CAP=srv.CAP, relax=srv.relax, prompt_limit=srv.prompt_limit(), gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
    done = []; lock = threading.Lock(); long, short = req['long'], req['short']

    def ask(tag, text, max_new):
        ts = time.perf_counter(); job = srv.submit([dict(role='user', content=text)], max_new=max_new); txt = ''; ttft = None
        while True:
            k, v = job.q.get(timeout=240)
            if k == 'text':
                if ttft is None: ttft = time.perf_counter() - ts
                txt += v
            elif k == 'done':
                with lock: done.append(dict(tag=tag, ttft_s=ttft, total_s=time.perf_counter() - ts, text=txt, ids=job.ids, toks=list(job.tokens), **v))
                return
            else: raise RuntimeError(v)
    if req.get('prefill_check'):          # solo requests with random prompt lengths never used in warm-up: is prefill time independent of the length?
        import random
        rng = random.Random(req.get('seed', 7)); words = 'apple river stone window garden silver market planet winter coffee yellow music bridge candle forest orange pencil rocket summer travel'.split()
        used = set(live.WARM_LENS) | {srv.prompt_limit(), srv.idle_n}; rows = []
        for i in range(int(req['prefill_check'])):
            L = rng.randint(20, 3000)
            while L in used: L = rng.randint(20, 3000)
            k = max(1, L - 18); msgs = None
            for _ in range(8):
                msgs = [dict(role='system', content='Hi'), dict(role='user', content=' '.join(rng.choice(words) for _ in range(k)))]
                n = len(srv._encode(msgs))
                if n == L: break
                k = max(1, k + (L - n))
            job = srv.submit(msgs, max_new=24)
            while True:
                kk, v = job.q.get(timeout=240)
                if kk == 'error': raise RuntimeError(v)
                if kk == 'done': break
            rows.append([v['prompt_tokens'], round(1e3 * v['prefill_s'], 1), v['tokens']]); used.add(v['prompt_tokens'])
        ms = sorted(r[1] for r in rows)
        out(stage='prefill_check', n=len(rows), min_ms=ms[0], median_ms=ms[len(ms) // 2], max_ms=ms[-1], warm_lens=sorted(live.WARM_LENS), rows=sorted(rows),
            in_warm=[r[0] for r in rows if r[0] in live.WARM_LENS])
    # 1. one user alone: two short chat prompts, two ~1K-token prompts
    for i in range(2): ask('solo_short', short[i], 512)
    for i in range(2): ask('solo_1k', long[i], 1024)
    out(stage='phase', name='solo', snapshot=srv.snapshot())
    # "don't stop" mode: stop tokens banned for this job only; a normal job alongside it still ends at its stop token
    jb = srv.submit([dict(role='user', content=short[0])], max_new=int(req.get('ban_new', 1500)), ban_eos=True); jn = srv.submit([dict(role='user', content=short[1])], max_new=1500)
    rb = rn = None
    while rb is None or rn is None:
        for j_, nm_ in ((jb, 'b'), (jn, 'n')):
            try: k, v = j_.q.get(timeout=0.05)
            except Exception: continue
            if k == 'error': raise RuntimeError(v)
            if k == 'done':
                if nm_ == 'b': rb = v
                else: rn = v
    out(stage='dont_stop', banned=dict(tokens=rb['tokens'], finish=rb['finish'], tok_s=round(rb['tok_s']), stop_tokens_emitted=sum(1 for x in jb.tokens if x in srv.eos), tail=tok.decode(jb.tokens[-40:])),
        normal=dict(tokens=rn['tokens'], finish=rn['finish'], tok_s=round(rn['tok_s'])), max_new_limit_for_130_token_prompt=srv.max_new_limit(130))
    # cancel mid-stream, and rejection of an over-long prompt
    jc = srv.submit([dict(role='user', content=long[4])], max_new=1024); kinds = []
    while True:
        k, v = jc.q.get(timeout=120); kinds.append(k)
        if k == 'text' and kinds.count('text') == 3: srv.cancel(jc)
        if k in ('done', 'error'): break
    try: srv.submit([dict(role='user', content=' '.join(long) * 12)], max_new=64); rej = 'accepted (WRONG)'
    except ValueError as ex: rej = str(ex)
    out(stage='cancel_reject', cancel_finish=(v.get('finish') if k == 'done' else v), cancelled_after_tokens=(v.get('tokens') if k == 'done' else None), reject=rej, active_after=srv.snapshot()['active'])
    # 2. three more join (4 concurrent), each sending requests back to back; 3. then twelve more (16 concurrent); 4. they leave one by one
    def user(i, plan):
        for tag, text, mx in plan: ask(tag, text, mx)
    ths = [threading.Thread(target=user, args=(i, [('four', long[i % 8], 1024), ('four_then_16', long[(i + 4) % 8], 1024)] + ([('tail', long[2], 1024)] if i == 0 else []))) for i in range(4)]
    for x in ths: x.start()
    while sum(1 for d in done if d['tag'] == 'four') < 1: time.sleep(0.005)          # first of the four finished its first request
    ths2 = [threading.Thread(target=user, args=(i, [('sixteen', long[i % 8], 1024), ('leaving', (short if i % 2 else long)[i % 8], 120 + 70 * i)])) for i in range(12)]
    for x in ths2: x.start()
    for x in ths + ths2: x.join(timeout=300)
    ask('solo_end', long[3], 1024)
    snap = srv.snapshot(); stop.set(); th.join(timeout=30)
    ev = [dict(kind=e_['kind'], ms=round(1e3 * e_['s'], 2), tier=e_.get('tier'), n=e_.get('n'), active=e_.get('active'), tokens=e_.get('tokens')) for e_ in srv.events]
    out(stage='live', variant=req.get('variant', 'default'), snapshot=snap, switches=[x for x in ev if x['kind'] != 'prefill'],
        prefill_ms_by_prompt=[[x['tokens'], x['ms'], x['active']] for x in ev if x['kind'] == 'prefill'])
    tags = {}
    for d in done: tags.setdefault(d['tag'], []).append(d)
    for tg, ds in tags.items():
        out(stage='jobs', variant=req.get('variant', 'default'), tag=tg, n=len(ds), tok_s=[round(d['tok_s']) for d in ds], tokens=[d['tokens'] for d in ds], prompt_tokens=[d['prompt_tokens'] for d in ds],
            users_max=[d['users_max'] for d in ds], finish=[d['finish'] for d in ds], ttft_ms=[round(1e3 * (d['ttft_s'] or 0)) for d in ds],
            prefill_ms=[round(1e3 * d['prefill_s'], 1) for d in ds], wait_ms=[round(1e3 * d['wait_s'], 1) for d in ds],
            text_ok=[tok.decode(d['toks'], skip_special_tokens=True, clean_up_tokenization_spaces=False) == d['text'] for d in ds], sample=ds[0]['text'][:300])
    out(stage='arm_tokens', rows=[dict(tag=d['tag'], users_max=d['users_max'], ids_len=len(d['ids']), tokens=d['toks']) for d in done])
    # BF16 agreement of the emitted text (teacher-forced BF16 model: is each emitted token BF16's top choice?)
    if req.get('bf16', True):
        import run_gpu, solo as S
        tb0 = time.time(); del srv; sd = run_gpu.load_sd(run_gpu.MODEL); cfg = json.load(open(f'{run_gpu.MODEL}/config.json'))
        tb = S.Target(cfg, sd, dev, 'bf16', 4352, 128); eb = S.Engine(tb, None, 60, 7, 10); del sd; res = {}
        with torch.no_grad():
            for tg, ds in tags.items():
                a = n = g = 0.0
                for d in ds[:3]:
                    if not d['toks'] or len(d['ids']) + len(d['toks']) > 4000: continue
                    lo = len(d['ids']) - 1; o_ = torch.tensor(d['toks'], device=dev); lb = eb.prefill(d['ids'] + d['toks'])[lo:-1].float()
                    a += float((lb.argmax(-1) == o_).sum()); g += float((lb.max(-1).values - lb.gather(1, o_[:, None])[:, 0]).sum()); n += len(d['toks'])
                if n: res[tg] = dict(positions=int(n), emitted_is_bf16_top1=round(a / n, 4), mean_bf16_logit_gap=round(g / n, 4))
        out(stage='bf16_agreement', by_tag=res, secs=round(time.time() - tb0, 1))
    out(stage='selftest_done', t=round(time.time() - T0, 1))


def refresh(req):
    """rebuild the compiled-kernel archive: restore the current one, construct the server (compiles whatever is missing), sweep
    prompt prefills over every length class and serve a few jobs through every tier, then write jit.tar back."""
    cache = req.get('cache_dir', '/solo/live_cache')
    import live, torch
    dev = torch.device('cuda'); t, e, tok = live.build(dev, cache); tc = time.time()
    srv = live.LiveServer(t, e, tok, relax=req.get('relax', 1.0), pf_boot=10**9)        # every prefill bucket now, so the archive holds all their kernels
    out(stage='refresh_server', capture_s={str(k): round(v, 2) for k, v in srv.capture_s.items()}, warm_ms=srv.warm_ms, secs=round(time.time() - tc, 1))
    E0 = srv.eng[srv.Us[0]]; base = srv._encode([dict(role='user', content='Hello!')]); slow = []; ts = time.time(); n = 0
    blk = srv.pool.alloc(srv.pool.omax); assert blk is not None; E0.set_base(0, blk, srv.CAP)          # a full-size block for the sweep
    with torch.no_grad():
        for L in list(range(20, 3001, 13)) + list(range(60, 70)) + list(range(120, 132)) + [x for x in (4100, 6000, 8192, 12000, 16384, 24000, srv.prompt_limit()) if x <= srv.prompt_limit()]:
            ta = time.perf_counter(); E0.prefill_user(0, (base * (L // len(base) + 1))[:L]); torch.cuda.synchronize(); dt = 1e3 * (time.perf_counter() - ta); n += 1
            if dt > 150: slow.append([L, round(dt)])
        pf_ = E0.pf; E0.pf = None           # the eager prefill path too (first long prompt before its bucket is captured): every kernel-variant class
        for L in live.WARM_LENS + (srv.prompt_limit(),): E0.prefill_user(0, (base * (L // len(base) + 1))[:L])
        E0.pf = pf_; E0.prefill_user(0, base)
    E0.set_base(0, srv.idle_base, srv.region); srv.pool.release(blk, srv.pool.omax); E0.prefill_user(0, base)
    out(stage='refresh_sweep', prefills=n, slow_over_150ms=slow, secs=round(time.time() - ts, 1))
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
    jobs = [srv.submit([dict(role='user', content=req['short'][i % len(req['short'])])], max_new=24 + 4 * i) for i in range(live.UMAX + 2)]
    for j in jobs:
        while True:
            k, v = j.q.get(timeout=300)
            if k == 'error': raise RuntimeError(v)
            if k == 'done': break
    stop.set(); th.join(timeout=30)
    nb = live.save_jit(cache); out(stage='refresh_done', jit_tar_gb=round(nb / 2**30, 3), t=round(time.time() - T0, 1))


def ctx(req):
    """long-context speed: per-user decode tok/s with every chat at ~L tokens of context, for 1 user and for 16 users at once (steady state =
    rounds with all of them active), plus the time to read an L-token prompt. Answers are fixed-length (stop tokens banned).
    ctx_arms: server variants (user tiers kept, long-context engines, switch threshold) measured one after another in this process."""
    cache = req.get('cache_dir', '/solo/live_cache')
    import live, torch
    dev = torch.device('cuda'); t, e, tok = live.build(dev, cache)
    if req.get('ctx_probe'):
        try: _hyb_probe(torch, t)
        except Exception as ex:
            import traceback; out(stage='hyb_probe_error', error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
    if getattr(e, 'long', None) is not None:          # do the two heads write the same cache? (fc output and the k / v columns of the qkv projection on random inputs)
        try:
            x = (torch.randn(64, e.fc.K, device=dev) * 0.5).to(torch.bfloat16); y = (torch.randn(64, e.qkv.K, device=dev) * 0.5).to(torch.bfloat16); nq = e.H * e.D
            fa, fb = e.fc.mm(e.fc.q(x)).float(), e.long.fc.mm(e.long.fc.q(x)).float(); qa, qb = e.qkv.mm(e.qkv.q(y)).float(), e.long.qkv.mm(e.long.qkv.q(y)).float()
            out(stage='head_compat', fc_max_diff=round(float((fa - fb).abs().max()), 5), kv_max_diff=round(float((qa[:, nq:] - qb[:, nq:]).abs().max()), 5), kv_mean_diff=round(float((qa[:, nq:] - qb[:, nq:]).abs().mean()), 6),
                kv_scale=round(float(qa[:, nq:].abs().mean()), 4), q_mean_diff=round(float((qa[:, :nq] - qb[:, :nq]).abs().mean()), 5), q_scale=round(float(qa[:, :nq].abs().mean()), 4))
        except Exception as ex:
            import traceback; out(stage='head_compat_error', error=repr(ex)[:300], tb=traceback.format_exc()[-1200:])
    arms = req.get('ctx_arms') or [dict(name=f'win{W}', head_win=W) for W in req.get('ctx_wins', [None])]
    for arm in arms:
        try: _ctx_one(req, live, torch, t, e, tok, arm)
        except Exception as ex:
            import traceback; out(stage='ctx_arm_error', arm=arm.get('name'), error=repr(ex)[:400], tb=traceback.format_exc()[-2500:])


def _hyb_probe(torch, t):
    """NVIDIA's native decode kernel on this engine's cache (layer 0): us per call by context for max_seq_len = n vs the server's cap, and whether a
    captured graph follows seq_lens / block_tables changed in place after capture (the engine relies on that)."""
    import math
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache as dec
    dev = t.dev; KV = t.KV[:, 0]; KVH, SL, D = KV.shape[1:]; H = t.H; NPg = (SL - 1) // 128; sync = torch.cuda.synchronize
    Kp = KV[0][:, :NPg * 128].view(KVH, NPg, 128, D).permute(1, 0, 2, 3); Vp = KV[1][:, :NPg * 128].view(KVH, NPg, 128, D).permute(1, 0, 2, 3)
    ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev); g0 = torch.Generator(device=dev); g0.manual_seed(1)
    n_fill = min(SL - 1 - t.SCR, 16 * 32768); KV[:, :, t.SCR:t.SCR + n_fill].normal_(0, 0.3, generator=g0)          # the cache is rewritten by every prompt later
    def call(q, bt, sl, mx, o, l): dec(query=q, kv_cache=(Kp, Vp), workspace_buffer=ws, block_tables=bt, seq_lens=sl, max_seq_len=mx, bmm1_scale=1.0 / math.sqrt(D), bmm2_scale=1.0,
                                       kv_layout='HND', backend='trtllm-gen', q_len_per_req=q.shape[0] // bt.shape[0], out=o, lse=l, return_lse=True, enable_pdl=True)
    def graph(f1, n=16):
        def f():
            for _ in range(n): f1()
        f(); f(); sync(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): f()
        sync(); return g
    def us(g, n=16, reps=20):
        g.replay(); sync(); t0 = time.perf_counter()
        for _ in range(reps): g.replay()
        sync(); return round((time.perf_counter() - t0) / reps / n * 1e6, 2)
    res = {}
    for U, M in ((1, 60), (16, 8), (16, 16)):
        if t.SCR + U * 32768 > SL - 1: continue
        q = (torch.randn(U * M, H, D, device=dev) * 1.5).to(torch.bfloat16); o = torch.empty(U * M, H, D, dtype=torch.bfloat16, device=dev); l = torch.empty(U * M, H, dtype=torch.float32, device=dev)
        bt = ((t.SCR + 32768 * torch.arange(U, device=dev))[:, None] // 128 + torch.arange(256, device=dev)[None, :]).int().contiguous()
        for n in (1000, 4000, 8000, 16000, 32000):
            sl = torch.full((U,), n, dtype=torch.int32, device=dev)
            for mx in (n, 32768):
                g = graph(lambda: call(q, bt, sl, mx, o, l)); res[f'U{U}_M{M}_n{n}_max{mx}'] = us(g); del g
        # does a captured graph read seq_lens / block_tables at replay time?
        sl = torch.full((U,), 1000, dtype=torch.int32, device=dev); bt2 = bt.clone(); g = graph(lambda: call(q, bt2, sl, 32768, o, l), n=1)
        sl.fill_(9000); bt2.copy_(bt.roll(1, 0) if U > 1 else bt + 64); g.replay(); sync(); og, lg = o.float().clone(), l.clone()
        call(q, bt2, sl, 32768, o, l); sync(); oe, le = o.float().clone(), l.clone()
        sl.fill_(1000); bt2.copy_(bt); call(q, bt2, sl, 32768, o, l); sync()
        res[f'U{U}_M{M}_graph_follows'] = dict(replay_vs_eager_max=round(float((og - oe).abs().max()), 5), lse_max=round(float((lg - le).abs().max()), 5),
                                               changed_vs_old_max=round(float((oe - o.float()).abs().max()), 4))
    KV[:, :, t.SCR:t.SCR + n_fill].zero_()
    out(stage='hyb_probe', us_per_call=res)


_PRC = {}


def _ctx_one(req, live, torch, t, e, tok, arm):
    name = arm.get('name'); W = arm.get('head_win')
    if W is not None: live.HEAD_WIN = int(W)          # head attention window: the newest W accepted keys (0 = everything)
    tiers = {int(U): live.TIERS[int(U)] for U in arm['tiers']} if arm.get('tiers') else None
    for k, v in (arm.get('tiers_spec') or {}).items():          # per-arm tree override for a short-context tier: {U: [nodes, depth, topk, {opts}]}
        tiers = dict(tiers or {}); tiers[int(k)] = tuple(v)
    tl = {int(k): tuple(v) for k, v in arm['tiers_long'].items()} if arm.get('tiers_long') is not None else None
    hd_ = getattr(e, arm['head']) if arm.get('head') else e
    tb0 = time.time(); srv = live.LiveServer(t, hd_, tok, relax=req.get('relax', 1.0), tiers=tiers, tiers_long=tl, long_at=arm.get('long_at'), kv8=arm.get('kv8'))
    out(stage='ctx_server', arm=name, head_win=W, cap=srv.CAP, region=srv.region, pool_regions=srv.pool.n, prompt_limit=srv.prompt_limit(), gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1),
        long_at=srv.long_at, long_thr={str(k): v for k, v in srv.long_thr.items()}, kv8=srv.kv8 is not None, two_heads=srv.head_long is not None, tiers={str(k): list(v[:3]) for k, v in srv.tiers.items()}, tiers_long={str(k): list(v[:3]) for k, v in srv.tiers_long.items()}, build_s=round(time.time() - tb0, 1),
        capture_s={str(k): round(v, 2) for k, v in srv.capture_s.items()})
    docs = [d.split('\n\nUsing the material above')[0] if 'Using the material above' in d else d for d in req['long']]; tail = req.get('ctx_tail', 'Using all of the material above, write a detailed report of at least 600 words.')
    def prompt(L, i):
        s = ''; k = 0
        while len(tok.encode(s)) < L: s += f'Document {k + 1}.\n' + docs[(i + k) % len(docs)] + '\n\n'; k += 1
        ids = tok.encode(s); s = tok.decode(ids[:max(16, L - 80)])
        return s + '\n\n' + tail
    if arm.get('pfcheck'):        # prompt reading: native context kernel vs the Triton kernel (eager prefill, same block): time, first token, last-row logits
        import fast
        E = srv.eng[srv.Us[0]]; pf_ = E.pf; E.pf = None; sync = torch.cuda.synchronize
        for L in arm['pfcheck']:
            o_ = None
            try:
                ids = srv._encode([dict(role='user', content=prompt(min(L, srv.prompt_limit() - 200), 2))]); o_ = srv.pool.order(len(ids) + 300); base = srv.pool.alloc(o_); E.set_base(0, base, srv.region << o_); r = dict(tokens=len(ids))
                for flag in ((True, False) if len(ids) <= 33000 else (True,)):
                    fast.PF_NATIVE = flag; E.prefill_user(0, ids); sync(); ts = []
                    for _ in range(2): sync(); a = time.perf_counter(); lg = E.prefill_user(0, ids); sync(); ts.append(1e3 * (time.perf_counter() - a))
                    r['native' if flag else 'triton'] = dict(ms=round(min(ts), 1), root=int(E.st[0, 1]), top5=[int(x) for x in lg[-1].float().topk(5).indices], lg=lg[-1].float().clone())
                if 'triton' in r:
                    a_, b_ = r['native'].pop('lg'), r['triton'].pop('lg'); r['last_row_logit_rel_diff'] = round(float((a_ - b_).abs().mean() / b_.abs().mean()), 4); r['same_first_token'] = r['native']['root'] == r['triton']['root']
                else: r['native'].pop('lg')
                out(stage='pfcheck', arm=name, **r)
            except Exception as ex:
                import traceback; out(stage='pfcheck_error', L=L, error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
            finally:
                fast.PF_NATIVE = True
                if o_ is not None: E.set_base(0, srv.idle_base, srv.region); srv.pool.release(base, o_); E.prefill_user(0, srv._encode([dict(role='user', content='Hello!')]))
        E.pf = pf_
    if arm.get('check'):          # hybrid tree verification == the plain kernel on identical state (one drafted tree; logits of every row)
        wid = srv._encode([dict(role='user', content='Hello!')])
        for U, El in srv.engL.items():
            if El.hyb is None: continue
            for L in ([3600, 30000] if U == 1 else [3600]):
                base = None
                try:
                    ids = srv._encode([dict(role='user', content=prompt(L, 1))])
                    if L + 200 > srv.region:
                        o_ = srv.pool.order(len(ids) + 300); base = srv.pool.alloc(o_); El.set_base(0, base, srv.region << o_)
                    else: ids = ids[:srv.region - 760]
                    for u in range(U if base is None else 1): El.prefill_user(u, ids)
                    vr = [tuple(x) for x in arm.get('check_variants', [[True, True]])]; r_ = El.hyb_check(variants=vr); out(stage='hyb_check', arm=name, users=U, context=len(ids), **r_)
                    if arm.get('pair'):
                        for u in range(U if base is None else 1): El.prefill_user(u, ids)
                        tp_ = time.time(); rp_ = El.hyb_pair(int(arm['pair'])); rp_.pop('users', None); out(stage='hyb_pair', arm=name, users=U, context=len(ids), secs=round(time.time() - tp_, 1), **rp_)
                    if arm.get('pick'):          # later arms use the first PDL choice that reproduces the plain kernel
                        import fast
                        ok_ = [v for v in vr if r_[f'early{int(v[0])}_nvpdl{int(v[1])}']['rel'] < 0.01]
                        if ok_: fast.HYB_Q_EARLY, fast.HYB_NV_PDL = bool(ok_[0][0]), bool(ok_[0][1])
                        out(stage='hyb_pick', passing=ok_, using=[fast.HYB_Q_EARLY, fast.HYB_NV_PDL])
                except Exception as ex:
                    import traceback; out(stage='hyb_check_error', users=U, context=L, error=repr(ex)[:400], tb=traceback.format_exc()[-2000:])
                finally:
                    if base is not None: El.set_base(0, srv.idle_base, srv.region); srv.pool.release(base, o_)
                    for u in range(U): El.prefill_user(u, wid)
    mx = int(req.get('ctx_new', 600)); users = arm.get('users') or req.get('ctx_users', (1, 16)); lens = [min(L, srv.prompt_limit() - mx - 64) for L in arm.get('lens') or req.get('ctx_lens', (1000, 8000, 16000, 32000))]
    reps = int(req.get('ctx_reps', 1)); tpb = time.time(); PR = _PRC
    for L in lens:
        for i in range(max(max(users), 3 * (reps - 1) + 1)):
            if (L, i) not in PR: PR[(L, i)] = prompt(L, i)          # built once per process (shared by the arms)        # all prompts built before the engine thread starts (tokenizing 32K-token prompts in 16 threads competes with it for the interpreter)
    out(stage='ctx_prompts', n=len(PR), secs=round(time.time() - tpb, 1))
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start(); time.sleep(float(req.get('ctx_idle_s', 0))); tf_jobs = []
    for L in lens:
        for U, rep_ in [(U_, r_) for U_ in users for r_ in range(reps if U_ == 1 else 1)]:
            b0 = list(srv.by_active.get(U, [0, 0, 0.0])); res = [None] * U; toks = [None] * U; ts = time.perf_counter(); lr0 = srv.long_rounds
            def one(i):
                job = srv.submit([dict(role='user', content=PR[(L, i + 3 * rep_)])], max_new=mx, ban_eos=True)
                while True:
                    kk, v = job.q.get(timeout=600)
                    if kk == 'error': raise RuntimeError(v)
                    if kk == 'done':
                        res[i] = v; toks[i] = list(job.tokens)
                        if U == 1 and L >= 2000: tf_jobs.append((L, list(job.ids), list(job.tokens)))
                        return
            ths = [threading.Thread(target=one, args=(i,)) for i in range(U)]
            for x in ths: x.start()
            for x in ths: x.join(timeout=900)
            b1 = list(srv.by_active.get(U, [0, 0, 0.0])); dr, dt_, ds = b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]
            out(stage='ctx', arm=name, head_win=W, context=L, users=U, rep=rep_, steady_rounds=dr, long_rounds=srv.long_rounds - lr0, per_user_tok_s=round(dt_ / ds / U) if ds > 0 else None, total_tok_s=round(dt_ / ds) if ds > 0 else None,
                ms_per_round=round(1e3 * ds / dr, 3) if dr else None, tok_per_round_user=round(dt_ / dr / U, 2) if dr else None,
                prompt_tokens=[v['prompt_tokens'] for v in res][:4], prefill_ms=[round(1e3 * v['prefill_s']) for v in res][:4], job_tok_s=[round(v['tok_s']) for v in res][:6],
                finish=sorted({v['finish'] for v in res}), wall_s=round(time.perf_counter() - ts, 1), pool_free=srv.pool.free_regions(), sample=tok.decode(toks[0][:60]) if toks[0] else None)
            if U == 1 or arm.get('keep_tokens'): out(stage='ctx_tokens', arm=name, context=L, users=U, rep=rep_, tokens=toks[:2])
    stop.set(); th.join(timeout=30)
    if arm.get('tf'):          # decode fidelity: teacher-force each 1-user answer through the 4-bit target on the bf16 cache; share of emitted tokens that are its top choice
        for L, ids, ans in tf_jobs:
            try:
                full = ids + ans; N = len(full); n0 = len(ids); o_ = srv.pool.order(N + 64); b_ = srv.pool.alloc(o_)
                x = torch.tensor(full, device=t.dev); pos = torch.arange(N, device=t.dev); rows = torch.arange(n0 - 1, N - 1, device=t.dev)
                lg = t.fwd(x, pos, slice(b_, b_ + N), (pos, None, t.SCR, 0, False, torch.full((N,), b_, dtype=torch.long, device=t.dev), N, 1), None, last=rows).float()
                tg = torch.tensor(ans, device=t.dev); top = lg.argmax(-1); gap = lg.max(-1).values - lg.gather(1, tg[:, None])[:, 0]
                out(stage='ctx_tf', arm=name, context=L, answer=len(ans), emitted_is_top1=round(float((top == tg).float().mean()), 4), mean_gap=round(float(gap.mean()), 4), gap_over_2=round(float((gap > 2.0).float().mean()), 4))
                srv.pool.release(b_, o_); del lg
            except Exception as ex:
                import traceback; out(stage='ctx_tf_error', L=L, error=repr(ex)[:300], tb=traceback.format_exc()[-1200:])
    out(stage='ctx_done', arm=name, head_win=W, events=srv.snapshot()['events'], slow_events=[dict(kind=e_['kind'], ms=round(1e3 * e_['s']), tokens=e_.get('tokens'), round=e_.get('round')) for e_ in srv.events if e_['s'] > 1.0 and e_['kind'] != 'prefill'][:12],
        pf_captures=[[e_.get('tokens'), round(1e3 * e_['s'])] for e_ in srv.events if e_['kind'] == 'pf_capture'], snapshot={k: v for k, v in srv.snapshot().items() if k in ('long_rounds', 'rounds', 'by_active')}, t=round(time.time() - T0, 1))
    del srv; torch.cuda.empty_cache()


def pprobe(req):
    """(1) prompt reading: per-kernel profile of an eager prefill at several lengths, and NVIDIA's native context kernel (FlashInfer
    trtllm_batch_context_with_kv_cache, paged HND cache, causal / recent window) on the same cache: time per layer + agreement with a float32
    reference on sampled rows. (2) one speculative round at 1 and 16 users and several contexts: graph time + per-kernel profile, plain kernel
    engine vs long-context (hybrid) engine."""
    import math, live, torch, run_gpu as RG
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache as ctxk
    dev = torch.device('cuda'); t, e, tok = live.build(dev, req.get('cache_dir', '/solo/live_cache')); sync = torch.cuda.synchronize
    srv = live.LiveServer(t, e, tok, relax=1.0, tiers={1: live.TIERS[1], 16: live.TIERS[16]}, tiers_long={1: live.TIERS_LONG[1], 16: live.TIERS_LONG[16]})
    out(stage='pp_server', cap=srv.CAP, pool=srv.pool.n, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    docs = [d.split('\n\nUsing the material above')[0] for d in req['long']]
    def ids_of(L, i=0):
        s = ''; k = 0
        while len(tok.encode(s)) < L + 50: s += f'Document {k + 1}.\n' + docs[(i + k) % len(docs)] + '\n\n'; k += 1
        return srv._encode([dict(role='user', content=tok.decode(tok.encode(s)[:L - 60]) + '\n\nWrite a detailed report on the documents above.')])
    def ev_ms(fn, reps=3):
        fn(); sync(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True); a.record()
        for _ in range(reps): fn()
        b.record(); sync(); return a.elapsed_time(b) / reps
    E1 = srv.eng[1]; KVH, D, H = t.KVH, t.D, t.H; G = H // KVH; SL = t.KV.shape[3]; NPg = (SL - 1) // 128
    ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
    for L in req.get('pf_lens', [4096, 16384, 32768]):
        try:
            ids = ids_of(min(L, srv.prompt_limit() - 200)); N = len(ids); o = srv.pool.order(N + 300); base = srv.pool.alloc(o); assert base is not None and base % 128 == 0
            E1.set_base(0, base, srv.region << o); tms = ev_ms(lambda: E1.prefill_user(0, ids), 2)
            kp = RG.kprof(lambda: E1.prefill_user(0, ids), reps=1, top=10)
            # native context kernel on layer 0 of the cache that prefill just filled (real keys/values), random queries
            KV0 = t.KV[:, 0]; Kp = KV0[0][:, :NPg * 128].view(KVH, NPg, 128, D).permute(1, 0, 2, 3); Vp = KV0[1][:, :NPg * 128].view(KVH, NPg, 128, D).permute(1, 0, 2, 3)
            npg = -(-N // 128); bt = (base // 128 + torch.arange(npg, device=dev)).int()[None, :].contiguous()
            q = (torch.randn(N, H, D, device=dev) * 1.5).to(torch.bfloat16); res = {}
            for nm, wl in (('causal', -1), ('win2048', 2047)):
                try:
                    sl = torch.tensor([N], dtype=torch.int32, device=dev); cq = torch.tensor([0, N], dtype=torch.int32, device=dev)
                    oo = torch.empty(N, H, D, dtype=torch.bfloat16, device=dev)
                    f = lambda: ctxk(query=q, kv_cache=(Kp, Vp), workspace_buffer=ws, block_tables=bt, seq_lens=sl, max_q_len=N, max_kv_len=N, bmm1_scale=1.0 / math.sqrt(D), bmm2_scale=1.0,
                                     batch_size=1, cum_seq_lens_q=cq, cum_seq_lens_kv=cq, window_left=wl, out=oo, kv_layout='HND', causal=True)
                    ms = ev_ms(f, 5); rows = torch.linspace(0, N - 1, 48, device=dev).long()
                    Kf = KV0[0][:, base:base + N].float(); Vf = KV0[1][:, base:base + N].float(); err = 0.0; sc_ = 0.0
                    for r0 in rows.tolist():
                        lo = max(0, r0 - wl) if wl >= 0 else 0
                        s_ = torch.einsum('kgd,knd->kgn', q[r0].float().view(KVH, G, D), Kf[:, lo:r0 + 1]) / math.sqrt(D)
                        ref = torch.einsum('kgn,knd->kgd', torch.softmax(s_, -1), Vf[:, lo:r0 + 1]).reshape(H, D)
                        err = max(err, float((oo[r0].float() - ref).abs().max() / ref.abs().max())); sc_ += float(ref.abs().mean())
                    res[nm] = dict(ms_per_layer=round(ms, 3), ms_32_layers=round(32 * ms, 1), worst_row_rel_err=round(err, 4))
                except Exception as ex: res[nm] = repr(ex)[:300]
            out(stage='pp_prefill', tokens=N, prefill_ms=round(tms, 1), kernels=kp.get('top'), kernel_ms=kp.get('kernel_ms'), native_ctx=res)
            E1.set_base(0, srv.idle_base, srv.region); srv.pool.release(base, o); E1.prefill_user(0, srv._encode([dict(role='user', content='Hello!')]))
        except Exception as ex:
            import traceback; out(stage='pp_prefill_error', L=L, error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
    torch.cuda.empty_cache()
    for U, L in req.get('rd', [(1, 1500), (1, 8000), (16, 1500), (16, 4000), (16, 16000)]):
        blocks = []
        try:
            ids = [ids_of(L, i) for i in range(min(U, 4))]; N = max(len(x) for x in ids); o = srv.pool.order(N + 600)
            for u in range(U): b_ = srv.pool.alloc(o); assert b_ is not None, 'pool full'; blocks.append(b_)
            r = dict(users=U, context=N)
            for nm, E in (('plain', srv.eng[U]), ('hybrid', srv.engL[U])):
                for u in range(U): E.set_base(u, blocks[u], srv.region << o); E.prefill_user(u, ids[u % len(ids)])
                g = E.graphs['spec']; ms = ev_ms(g, 20) if False else None
                g(); sync(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True); a.record()
                for _ in range(20): g()
                b.record(); sync(); ms = a.elapsed_time(b) / 20
                for u in range(U): E.prefill_user(u, ids[u % len(ids)])
                kp = RG.kprof(E.round, reps=2, top=12); r[nm] = dict(graph_ms=round(ms, 3), kernel_ms=kp.get('kernel_ms'), top=kp.get('top'))
                for u in range(U): E.set_base(u, srv.idle_base, srv.region)
            out(stage='pp_round', **r)
        except Exception as ex:
            import traceback; out(stage='pp_round_error', U=U, L=L, error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
        finally:
            for b_ in blocks: srv.pool.release(b_, o)
    out(stage='pp_done', t=round(time.time() - T0, 1))


def kvqprobe(req):
    """quality of an FP8 (e4m3) target cache, emulated: answers generated at several contexts with the normal bf16 cache, then each prompt+answer
    teacher-forced through the 4-bit target four ways: reference (bf16 cache, native prefill attention), noise floor (bf16 cache, the Triton
    attention kernel instead: another valid summation order), FP8 cache with scale 1, FP8 cache with per-layer scales (amax / 400 from a
    calibration prompt). Per answer token: top-1 agreement with the reference, mean KL(ref || x), NLL of the generated token."""
    import live, torch, fast
    dev = torch.device('cuda'); t, e, tok = live.build(dev, req.get('cache_dir', '/solo/live_cache')); sync = torch.cuda.synchronize
    srv = live.LiveServer(t, e, tok, relax=1.0, tiers={1: live.TIERS[1]}, tiers_long={1: live.TIERS_LONG[1]})
    docs = [d.split('\n\nUsing the material above')[0] for d in req['long']]
    def prompt(L, i):
        s = ''; k = 0
        while len(tok.encode(s)) < L: s += f'Document {k + 1}.\n' + docs[(i + k) % len(docs)] + '\n\n'; k += 1
        return tok.decode(tok.encode(s)[:max(16, L - 80)]) + '\n\nUsing all of the material above, write a detailed report of at least 600 words.'
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start(); seqs = []
    for L in req.get('kvq_lens', [4000, 16000, 32000, 60000]):
        for i in range(int(req.get('kvq_n', 2))):
            ids = srv._encode([dict(role='user', content=prompt(L, 3 * i + 1))]); job = srv.submit([dict(role='user', content=prompt(L, 3 * i + 1))], max_new=int(req.get('kvq_new', 300)), ban_eos=True)
            while True:
                k_, v_ = job.q.get(timeout=600)
                if k_ == 'error': raise RuntimeError(v_)
                if k_ == 'done': break
            seqs.append((L, ids, list(job.tokens)))
    stop.set(); th.join(timeout=30); out(stage='kvq_generated', n=len(seqs), lens=[(L, len(a), len(b)) for L, a, b in seqs])
    E = srv.eng[1]; L_ = t.L; base0 = t.KV.data_ptr(); lstride = t.KV.stride(1) * t.KV.element_size()
    KVmain = t.KV; KValt = None
    if KVmain.dtype != torch.bfloat16: KValt = torch.zeros(KVmain.shape, dtype=torch.bfloat16, device=dev)          # FP8 build: a bf16 cache for the references
    def run_tf(ids, n0, mode, native=True, cache=None):
        N = len(ids); o = srv.pool.order(N + 64); b = srv.pool.alloc(o); assert b is not None
        t.KV = cache if cache is not None else (KValt if KValt is not None else KVmain)
        try:
            fast.PF_NATIVE = native; fast.KVQ = mode
            x = torch.tensor(ids, device=dev); pos = torch.arange(N, device=dev); rows = torch.arange(n0 - 1, N - 1, device=dev)
            lg = t.fwd(x, pos, slice(b, b + N), (pos, None, t.SCR, 0, False, torch.full((N,), b, dtype=torch.long, device=dev), N, 1), None, last=rows)
            sync(); return lg.float(), b, o
        finally: fast.PF_NATIVE = True; fast.KVQ = None; t.KV = KVmain
    # per-layer scales from a 16K calibration prompt (bf16 cache)
    cal_ids = srv._encode([dict(role='user', content=prompt(16000, 7))]); _, b, o = run_tf(cal_ids, len(cal_ids) - 4, None); N = len(cal_ids); sc = []; KC = KValt if KValt is not None else KVmain
    for l in range(L_):
        ka = float(KC[0, l, :, b:b + N].float().abs().amax()); va = float(KC[1, l, :, b:b + N].float().abs().amax()); sc.append((ka / 400.0, va / 400.0))
    srv.pool.release(b, o)
    out(stage='kvq_scales', k_scale_range=[round(min(x[0] for x in sc), 5), round(max(x[0] for x in sc), 5)], v_scale_range=[round(min(x[1] for x in sc), 5), round(max(x[1] for x in sc), 5)])
    if KValt is not None:          # real FP8 cache (and FP8 queries in the native kernels) vs the bf16 cache
        modes = dict(noise_triton_attn=(None, False, None), fp8_cache_real=(None, True, KVmain))
    else:
        base0 = t.KV.data_ptr(); modes = dict(noise_triton_attn=(None, False, None), fp8_scale1=(dict(base=base0, lstride=lstride, sc=[(1.0, 1.0)] * L_), True, None),
                                               fp8_cal=(dict(base=base0, lstride=lstride, sc=sc), True, None))
    for L, ids, ans in seqs:
        full = ids + ans; n0 = len(ids); tg = torch.tensor(ans, device=dev)
        ref, b, o = run_tf(full, n0, None); srv.pool.release(b, o); pr = torch.log_softmax(ref, -1); r = dict(context=n0, answer=len(ans), ref_nll=round(float(-pr.gather(1, tg[:, None]).mean()), 4))
        for nm, (mode, nat, cache) in modes.items():
            x_, b, o = run_tf(full, n0, mode, nat, cache); srv.pool.release(b, o); px = torch.log_softmax(x_, -1)
            r[nm] = dict(top1_agree=round(float((x_.argmax(-1) == ref.argmax(-1)).float().mean()), 4), kl=round(float((pr.exp() * (pr - px)).sum(-1).mean()), 5),
                         nll=round(float(-px.gather(1, tg[:, None]).mean()), 4))
            del x_, px
        out(stage='kvq_eval', L=L, **r); del ref, pr; torch.cuda.empty_cache()
    out(stage='kvq_done', t=round(time.time() - T0, 1))


def burst(req):
    """A/B of tier sets under burst arrivals (the site's e2e pattern): k users submit ~10 ms apart, short chat prompts, answers up to
    700 tokens. Per job tok/s is what the site shows (tokens / (last token - first round)), so it includes stalls from the other
    users' prompt prefills and tier switches. Same prompts for every tier set; `reps` repetitions with different prompts."""
    cache = req.get('cache_dir', '/solo/live_cache')
    import live, torch
    dev = torch.device('cuda'); t, e, tok = live.build(dev, cache); short = req['short']
    for name, tiers in req['burst_sets'].items():
        pfb = None
        if tiers and 'pf_buckets' in tiers: pfb = tuple(tiers['pf_buckets']); tiers = tiers.get('tiers')
        tr = {int(k): tuple(v) for k, v in tiers.items()} if tiers else None
        kw_ = dict(lam=None) if name.startswith('margin') else {}
        srv = live.LiveServer(t, e, tok, tiers=tr, relax=req.get('relax', 1.0), pf_buckets=pfb, **kw_); stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
        for k in req.get('burst_users', (1, 2, 3, 4, 8)):
            rows = []
            for rep in range(-1, int(req.get('reps', 3))):          # rep -1 = warm-up, not recorded
                res = [None] * k; ts = time.perf_counter()
                def one(i):
                    time.sleep(0.010 * i); job = srv.submit([dict(role='user', content=short[(rep * 3 + i) % len(short)])], max_new=int(req.get('max_new', 700)))
                    while True:
                        kk, v = job.q.get(timeout=240)
                        if kk == 'error': raise RuntimeError(v)
                        if kk == 'done': res[i] = v; return
                ths = [threading.Thread(target=one, args=(i,)) for i in range(k)]
                for x in ths: x.start()
                for x in ths: x.join(timeout=300)
                wall = time.perf_counter() - ts
                if rep >= 0: rows.append(dict(tok_s=[round(v['tok_s']) for v in res], tokens=[v['tokens'] for v in res], wall_tok_s=round(sum(v['tokens'] for v in res) / wall), prefill_ms=[round(1e3 * v['prefill_s'], 1) for v in res]))
            flat = [x for r in rows for x in r['tok_s']]
            out(stage='burst', set=name, users=k, mean_job_tok_s=round(sum(flat) / len(flat)), min_job_tok_s=min(flat), mean_wall_tok_s=round(sum(r['wall_tok_s'] for r in rows) / len(rows)), rows=rows)
        snap = srv.snapshot(); stop.set(); th.join(timeout=30)
        out(stage='burst_set', set=name, tiers={str(k): list(v) for k, v in srv.tiers.items()}, by_active=snap['by_active'], events=snap['events'], capture_s={str(k): round(v, 2) for k, v in srv.capture_s.items()}, warm_ms=srv.warm_ms,
            prefill_buckets=list(srv.pf.g) if srv.pf is not None else [])
        del srv; torch.cuda.empty_cache()


def abt(req):
    """A/B of the Baseten-style additions on identical prompts, one process: arms differ in live.LAG (host one round behind) and
    live.BT / BT_GAP (adaptive draft depth on the GPU). Solo jobs run one at a time (their texts must match the base arm exactly when
    the drafted tree is unchanged); then k users at once. Per-job tok/s = tokens / (last token - first round), as the site shows."""
    cache = req.get('cache_dir', '/solo/live_cache_v21')
    import live, torch
    dev = torch.device('cuda'); t, e, tok = live.build(dev, cache); short = req['short']; texts = {}
    import bt, types as _ty
    for U, tk, NCP, M in ((1, 6, 384, 60), (4, 2, 64, 16), (16, 2, 64, 8), (3, 4, 192, 20)):          # kernel == reference on random states
        bad = 0
        for trial in range(200):
            g = torch.Generator(device='cpu').manual_seed(trial)
            cs = torch.where(torch.rand(U, NCP, generator=g) < 0.7, -6 * torch.rand(U, NCP, generator=g), torch.full((U, NCP), float('-inf')))
            sc = -6 * torch.rand(U * tk, generator=g); am = (torch.rand(U, generator=g) < 0.8).int(); gap = [0.0, 0.5, 1.0][trial % 3]
            fm = sc.view(U, tk).max(1).values - gap; ref = bool((((cs > fm[:, None]).sum(1) < M - 1) & (am != 0)).any())
            eng = _ty.SimpleNamespace(U=U, tk=tk, NCP=NCP, total=M, dev=dev, c_scores=cs.to(dev), amask=am.to(dev), bt_gap=gap,
                                      bt_pred=torch.zeros(4, dtype=torch.bool, device=dev), bt_stat=torch.zeros(4, dtype=torch.int32, device=dev))
            p = bt.cont_flag(eng, sc.to(dev), 1); bad += int(bool(p.item()) != ref)
        out(stage='bt_kernel_check', U=U, tk=tk, trials=200, mismatches=bad)
    def run_jobs(srv, prompts, max_new, gap_s=0.010):
        res = [None] * len(prompts)
        def one(i):
            time.sleep(gap_s * i); job = srv.submit([dict(role='user', content=prompts[i])], max_new=max_new)
            while True:
                kk, v = job.q.get(timeout=240)
                if kk == 'error': raise RuntimeError(v)
                if kk == 'done': res[i] = dict(v, toks=list(job.tokens)); return
        ths = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]; ts = time.perf_counter()
        for x in ths: x.start()
        for x in ths: x.join(timeout=300)
        return res, time.perf_counter() - ts
    for rep in range(int(req.get('reps', 2))):
        for arm in req['arms']:
            live.LAG = bool(arm.get('lag', True)); live.BT = bool(arm.get('bt', False)); live.BT_GAP = float(arm.get('gap', 0.0)); live.BT_START = int(arm.get('start', 2))
            tb = time.time(); srv = live.LiveServer(t, e, tok, relax=req.get('relax', 1.0)); cap_s = time.time() - tb
            stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
            run_jobs(srv, short[:2], 64)          # warm-up
            for E in list(srv.eng.values()) + list(srv.engL.values()):
                if getattr(E, 'bt_on', False): E.bt_stat.zero_()
            r0 = dict(arm=arm['name'], rep=rep, capture_s=round(cap_s, 2))
            solo = []
            for i, p in enumerate(short[:int(req.get('n_solo', 6))]):
                (v,), _ = run_jobs(srv, [p], int(req.get('solo_new', 600))); solo.append(v)
                key = ('solo', i); ref = texts.setdefault(key, v['toks'])
                v['same'] = v['toks'] == ref
            r0['solo_tok_s'] = [round(v['tok_s']) for v in solo]; r0['solo_mean'] = round(sum(v['tok_s'] for v in solo) / len(solo)); r0['solo_same_as_first_arm'] = [v['same'] for v in solo]
            r0['solo_tokens'] = [v['tokens'] for v in solo]
            for k in req.get('users', (4, 8, 16)):
                means, walls = [], []
                for w in range(int(req.get('waves', 2))):
                    ps = [short[(i * 3 + 1 + w) % len(short)] for i in range(k)]
                    res, wall = run_jobs(srv, ps, int(req.get('multi_new', 500)))
                    means.append(sum(v['tok_s'] for v in res) / k); walls.append(sum(v['tokens'] for v in res) / wall)
                r0[f'u{k}_mean'] = round(sum(means) / len(means)); r0[f'u{k}_wall_total'] = round(sum(walls) / len(walls))
            snap = srv.snapshot(); stop.set(); th.join(timeout=30)
            r0['by_active'] = {k: v for k, v in snap['by_active'].items() if k in ('1', '4', '8', '16')}
            lv = {}
            for U, E in srv.eng.items():
                if getattr(E, 'bt_on', False): lv[str(U)] = dict(rounds=int(getattr(E, 'bt_rounds', 0)), levels_run=[int(x) for x in E.bt_stat.tolist()], depth=E.depth, start=E.bt_start)
            r0['bt_levels'] = lv
            out(stage='abt', **r0)
            del srv; torch.cuda.empty_cache()


def kvr(req):
    """KV reuse across chat turns: 3-turn chats over documents of ~1K/4K/12K tokens, reuse off then on, same server (toggled).
    The answer text sent back is the streamed text, as the site does. Reports prefill ms per turn, reused prefix, and whether turn-2/3
    answers match the reuse-off answers token for token (they need not: the reused cache holds the answer's keys as decoding wrote
    them, a fresh prefill recomputes them)."""
    cache = req.get('cache_dir', '/solo/live_cache_v21')
    import live, torch
    dev = torch.device('cuda'); t, e, tok = live.build(dev, cache); short = req['short']; live.BT = False; live.LAG = True
    srv = live.LiveServer(t, e, tok, relax=req.get('relax', 1.0)); stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
    tw = time.time()
    while srv._spf_todo and time.time() - tw < 60: time.sleep(0.2)
    out(stage='kvr_ready', spf_buckets=sorted(srv.spf.g), wait_s=round(time.time() - tw, 1), spf_capture_s=srv.spf.capture_s)
    def ask(msgs, max_new):
        job = srv.submit(msgs, max_new=max_new); txt = []
        while True:
            k, v = job.q.get(timeout=240)
            if k == 'error': raise RuntimeError(v)
            if k == 'text': txt.append(v)
            if k == 'done': return ''.join(txt), dict(v, toks=list(job.tokens), ids=list(job.ids))
    tf = []
    # documents: the model's own answers to varied prompts (natural text), concatenated
    srv.reuse_on = False; res = [None] * 24
    def gen(i): res[i] = ask([dict(role='user', content=short[i % len(short)] + ' Answer in detail.')], 700)[0]
    ths = [threading.Thread(target=gen, args=(i,)) for i in range(24)]
    for x in ths: x.start()
    for x in ths: x.join()
    docs = {}
    for name, n in (('1k', 2), ('4k', 7), ('12k', 22)): docs[name] = '\n\n'.join(res[:n])
    qs = ['Summarize the text above in 5 bullet points.', 'Which of those points matters most, and why? Two sentences.', 'Give the whole thing a one-line title.']
    ref = {}
    for arm in ('off', 'on', 'on2'):
        srv.reuse_on = arm != 'off'
        for name, doc in docs.items():
            msgs = []; rows = []
            for ti, q in enumerate(qs):
                msgs = msgs + [dict(role='user', content=(doc + '\n\n' + q) if ti == 0 else q)]
                txt, d = ask(msgs, 300 if ti < 2 else 40); msgs = msgs + [dict(role='assistant', content=txt)]
                key = (name, ti); same = None
                if arm == 'off': ref[key] = d['toks']
                else:
                    a, b = ref[key], d['toks']; n_ = 0
                    while n_ < min(len(a), len(b)) and a[n_] == b[n_]: n_ += 1
                    same = dict(same_prefix=n_, of=len(a), identical=a == b)
                tf.append((arm, name, ti + 1, d['ids'], d['toks']))
                rows.append(dict(turn=ti + 1, prompt_tokens=d['prompt_tokens'], reused=d.get('reused', 0), prefill_ms=round(1e3 * d['prefill_s'], 1), tok_s=round(d['tok_s']), tokens=d['tokens'], vs_off=same))
            out(stage='kvr', arm=arm, doc=name, turns=rows)
    # stall test: 8 users decoding, then a 12K follow-up turn arrives; per-user tok/s of the 8 with reuse off vs on
    for arm in ('off', 'on'):
        srv.reuse_on = arm == 'on'; doc = docs['12k']
        m1 = [dict(role='user', content=doc + '\n\n' + qs[0])]; a1, _ = ask(m1, 200)
        m2 = m1 + [dict(role='assistant', content=a1), dict(role='user', content=qs[1])]
        others = [None] * 8
        def bg(i): others[i] = ask([dict(role='user', content=short[(i + 5) % len(short)])], 600)[1]
        ths = [threading.Thread(target=bg, args=(i,)) for i in range(8)]
        for x in ths: x.start()
        time.sleep(0.15); _, d2 = ask(m2, 100)
        for x in ths: x.join()
        out(stage='kvr_stall', arm=arm, followup_prefill_ms=round(1e3 * d2['prefill_s'], 1), followup_reused=d2.get('reused', 0), others_mean_tok_s=round(sum(v['tok_s'] for v in others) / 8), others_min=round(min(v['tok_s'] for v in others)))
    snap = srv.snapshot(); stop.set(); th.join(timeout=30)
    out(stage='kvr_done', reuse=snap['reuse'], events=snap['events'])
    # decode fidelity: every answer teacher-forced through the 4-bit target from a FRESH prefill of prompt + answer; share of answer tokens
    # that are its top choice (lossy 1-logit acceptance gives ~0.9). A corrupted reused cache would show up as a much lower share.
    agg = {}
    with torch.no_grad():
        for arm, name, turn, ids, ans in tf:
            if not ans: continue
            full = ids + ans; N = len(full); n0 = len(ids)
            b_ = srv.pool.base          # the server is stopped: any slots of the pool will do
            x = torch.tensor(full, device=t.dev); pos = torch.arange(N, device=t.dev); rows = torch.arange(n0 - 1, N - 1, device=t.dev)
            lg = t.fwd(x, pos, slice(b_, b_ + N), (pos, None, t.SCR, 0, False, torch.full((N,), b_, dtype=torch.long, device=t.dev), N, 1), None, last=rows).float()
            tg = torch.tensor(ans, device=t.dev); top = lg.argmax(-1); gap = lg.max(-1).values - lg.gather(1, tg[:, None])[:, 0]
            a = agg.setdefault(arm, [0, 0, 0.0]); a[0] += int((top == tg).sum()); a[1] += len(ans); a[2] += float(gap.sum())
            out(stage='kvr_tf', arm=arm, doc=name, turn=turn, answer=len(ans), emitted_is_top1=round(float((top == tg).float().mean()), 4), mean_gap=round(float(gap.mean()), 4))
            del lg
    out(stage='kvr_tf_sum', **{k: dict(tokens=v[1], emitted_is_top1=round(v[0] / v[1], 4), mean_gap=round(v[2] / v[1], 4)) for k, v in agg.items()})


if __name__ == '__main__':
    mode = sys.argv[1]; req = json.load(open(sys.argv[2]))
    if mode == 'refresh': refresh(req); sys.exit(0)
    if mode == 'burst': burst(req); sys.exit(0)
    if mode == 'abt': abt(req); sys.exit(0)
    if mode == 'kvr': kvr(req); sys.exit(0)
    if mode == 'ctx': ctx(req); sys.exit(0)
    if mode == 'pprobe': pprobe(req); sys.exit(0)
    if mode == 'kvq': kvqprobe(req); sys.exit(0)
    if mode == 'make':
        import live
        live.make_cache(req.get('cache_dir', '/solo/live_cache'), seed_jit=req.get('seed_jit'), log=lambda d: out(**d))
    else: selftest(req)
