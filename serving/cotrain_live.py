"""Training beside the LIVE engine (live.LiveServer: FP4 GPTQ target + fine-tuned EAGLE-3 head, multi-user tiers, path-rule acceptance,
long-context FP8 engines, KV reuse). Run as a fresh process:  python cotrain_live.py <req.json>   (prints '@@{json}' records)

  1. deployed reference: LiveServer on all 148 SMs, no training -> per-user speed / TTFT at 1, 4, 8, 16 concurrent chats
  2. the same server captured on a 100-SM green partition (FlashInfer FP4 kernels sized for it), training paused -> same table
  3. the same with the training job on the other 48 SMs -> same table + training throughput
  4. trace (sparse users, a 12-user spike, quiet) under the load controller: no chats -> training on all SMs; 1..U_HI chats -> 48 SMs;
     more -> paused. Async checkpoints; at the end a restore into a fresh model must match bit for bit.
live.py itself is not modified: its graphs are captured on the inference stream by a torch.cuda.graph shim, its syncs made stream-local."""
import json, os, sys, threading, time, glob
T0 = time.time()


def out(**kw): print('@@' + json.dumps(kw, default=str), flush=True)


def main(req):
    sys.setswitchinterval(0.001)
    import live                                  # sets the JIT cache env before torch / flashinfer are imported
    import torch
    import cotrain as C
    dev = torch.device('cuda'); torch.zeros(1, device=dev)
    cache = req.get('cache_dir', live.CACHE_DIR)
    t, e, tok = live.build(dev, cache)
    out(stage='build', s=round(time.time() - T0, 1), gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1), cache=cache)
    lo, hi = C.prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    LONG = req['long']; MAXN = req.get('max_new', 512)

    # ---------------------------------------------------------------- helpers
    def start(srv, stream):
        stop = threading.Event()

        def body():
            torch.cuda.set_stream(stream)
            srv.run(stop)
        th = threading.Thread(target=body, daemon=True); th.start(); return stop, th

    def ask_many(srv, n, offset=0, max_new=MAXN):
        jobs = [srv.submit([dict(role='user', content=LONG[(offset + i) % len(LONG)])], max_new=max_new) for i in range(n)]
        res = []
        for j in jobs:
            while True:
                k, v = j.q.get(timeout=300)
                if k == 'done': res.append(dict(v, ttft=(j.t_first - j.t_submit) if j.t_first else None)); break
                if k == 'error': raise RuntimeError(v)
        return res

    G = C.Gpm() if req.get('gpm') else None

    def measure(srv, U, off):
        r = []; tw = time.perf_counter(); t0 = time.monotonic(); k = 0
        while True:
            r += ask_many(srv, U, offset=off + k); k += 1
            if time.perf_counter() - tw >= req.get('min_window', 2.0) or not G: break
        wall = time.perf_counter() - tw; c = G.window(t0, time.monotonic()) if G else {}
        return r, wall, c

    def steady(srv, label, extra=None):
        rows = []
        for U in req.get('users', [1, 4, 8, 16]):
            ask_many(srv, U, offset=U)                                    # warm this tier / prompt mix once
            r, wall, cnt = measure(srv, U, U + 3)
            tps = [x['tok_s'] for x in r]; tt = sorted(x['ttft'] for x in r if x['ttft'] is not None)
            rows.append(dict(users=U, per_user_tok_s=round(sum(tps) / len(tps), 1), total_tok_s=round(sum(x['tokens'] for x in r) / wall, 1),
                             ttft_ms_p50=round(1e3 * tt[len(tt) // 2], 1), prefill_ms=round(1e3 * sum(x['prefill_s'] for x in r) / len(r), 1), **cnt))
        out(stage='steady', label=label, rows=rows, **(extra or {}))
        return rows

    nt = req.get('train_sms', 48); (si, ni), (st, ntt) = C.green_pair(nt, prio_inf=hi, prio_train=lo)
    if req.get('prof'):
        yield_prof(live, C, t, e, tok, LONG, s_hi, si, ni, req)
    # ---------------------------------------------------------------- 1. deployed reference (all SMs, no training)
    if req.get('steady', True):
        ref = live.LiveServer(t, e, tok); stop, th = start(ref, s_hi)
        base = steady(ref, 'deployed_all148_no_training'); stop.set(); th.join(); del ref; torch.cuda.synchronize()

    # ---------------------------------------------------------------- training job (built before the partition server)
    ids = []
    for f in sorted(glob.glob('/opt/co/data/*.txt')): ids += tok.encode(open(f, encoding='utf-8', errors='ignore').read(), add_special_tokens=False)
    uniq = sorted(set(ids)); rm = {x: i for i, x in enumerate(uniq)}; ids = [rm[x] for x in ids]
    tc = req['trainer']; data = C.TokenData(ids, tc.get('T', 2048))
    tr = C.GPTTrainer(V=len(uniq), data=data, **tc); peak = C.measure_peak_bf16()
    out(stage='trainer', params_m=round(tr.n_params / 1e6, 1), vocab=len(uniq), corpus_tokens=len(ids), val_loss0=data.val_loss(tr), peak_bf16_tflops=round(peak / 1e12, 1))

    # ---------------------------------------------------------------- 2. live server on the inference partition
    C.set_fi_sm_limit(ni)                                                      # FlashInfer FP4 kernels compiled for ni SMs
    G0 = torch.cuda.graph

    class _graph(G0):                                                          # every capture on the CURRENT stream (the inference partition)
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode='global'):
            if stream is None: stream = torch.cuda.current_stream(); capture_error_mode = 'thread_local'
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode)
    torch.cuda.graph = _graph
    def tiers_of(pt):
        if not pt: return {}, {}
        T_ = {int(U): (n, d, k, dict(live.TIERS[int(U)][3] or {})) for U, (n, d, k) in pt.items()}
        TL = {int(U): (n, d, k, dict(live.TIERS_LONG[int(U)][3] or {})) for U, (n, d, k) in pt.items() if int(U) in live.TIERS_LONG}
        return dict(tiers=T_, tiers_long=TL), T_
    if req.get('part_orig_too'):          # same partition, the deployed tree sizes (no training): the cost of the trees vs the partition
        with torch.cuda.stream(si):
            s0 = live.LiveServer(t, e, tok); torch.cuda.synchronize()
        st0 = threading.Event()
        def b0(): torch.cuda.set_stream(si); s0.run(st0)
        th0 = threading.Thread(target=b0, daemon=True); th0.start(); steady(s0, 'partition_deployed_trees_no_training'); st0.set(); th0.join(); del s0; torch.cuda.synchronize()
    kw, T_ = tiers_of(req.get('part_tiers'))
    with torch.cuda.stream(si):
        tcap = time.time(); srv = live.LiveServer(t, e, tok, **kw); torch.cuda.synchronize()
    out(stage='partition_server', inf_sms=ni, train_sms=ntt, build_s=round(time.time() - tcap, 1), tiers=srv.tiers, tiers_long=srv.tiers_long)
    MODE = dict(full=False)
    if req.get('full_graphs', True):
        import fast, solo as S_
        C.set_fi_sm_limit(None); torch.cuda.graph = G0; tf = time.time()
        for long_, U, spec in [(False, U, v) for U, v in srv.tiers.items()] + [(True, U, v) for U, v in srv.tiers_long.items()]:
            E = (srv.engL if long_ else srv.eng)[U]; opt = dict(spec[3]) if len(spec) > 3 and spec[3] else {}
            hd = E.e; ksp0, qbu0 = getattr(hd, 'ksp', 0), fast.QBU; pg = E.graphs['spec']
            if long_ and srv.kv8 is not None: t.KV = srv.kv8
            hd.ksp = int(opt.get('dksp', ksp0)) if ksp0 else 0; fast.QBU = int(opt.get('qbu', 0)); S_.KSPLIT = int(opt.get('ks', 0))
            try:
                with torch.cuda.stream(s_hi): E.capture('spec', E.round)          # captured on the primary context: replays on all SMs
            finally: hd.ksp = ksp0; fast.QBU = qbu0; S_.KSPLIT = 0; t.KV = srv.kvbf
            fg = E.graphs['spec']; E.graphs['spec'] = (lambda pg=pg, fg=fg: fg() if MODE['full'] else pg())
        torch.cuda.synchronize(); torch.cuda.graph = _graph; C.set_fi_sm_limit(ni)
        out(stage='full_graphs', s=round(time.time() - tf, 1))
    # training placements: all SMs (idle) / the 48-SM partition (serving); each its own gradient buffers (C.build_elastic)
    Bm, acc = req.get('micro', [1, 32]); C.build_elastic(tr, [('full', s_lo), ('part', st)], Bm, acc)
    PIN = C.PinnedCheckpoint(tr); os.makedirs(req['ck_dir'], exist_ok=True)
    rate = {}
    cnt_tr = {}
    for nm in ('full', 'part'):
        lp = C.ElasticLoop(tr, nm).start(); time.sleep(0.4); d0 = lp.done; t1 = time.perf_counter(); m0 = time.monotonic(); time.sleep(2.5)
        rate[nm] = (lp.done - d0) / (time.perf_counter() - t1); lp.stop(); cnt_tr[nm] = G.window(m0, time.monotonic()) if G else {}
    out(stage='train_alone', micro=[Bm, acc], tokens_per_micro=tr.tokens_per_step, tok_s={k: round(v * tr.tokens_per_step) for k, v in rate.items()},
        tflops={k: round(v * tr.flops_per_step / 1e12) for k, v in rate.items()}, counters=cnt_tr, peak_bf16_tflops=round(peak / 1e12))
    # from here on every sync the server makes is stream-local (it must never wait for training work)
    real_sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda device=None: torch.cuda.current_stream().synchronize()
    srv.sync = torch.cuda.synchronize
    stop, th = start(srv, si)
    if req.get('steady', True):
        part = steady(srv, 'partition_no_training')
    # ---------------------------------------------------------------- 3. training on its 48 SMs while serving
    if req.get('steady', True):
      lp = C.ElasticLoop(tr, 'part').start(); time.sleep(0.4); d0 = lp.done; t1 = time.perf_counter()
      co = steady(srv, 'partition_with_training')
      trs = (lp.done - d0) / (time.perf_counter() - t1); lp.stop()
      out(stage='co_summary', train_tok_s_during=round(trs * tr.tokens_per_step), train_tflops_during=round(trs * tr.flops_per_step / 1e12),
          train_frac_of_full_alone=round(trs / rate['full'], 3),
          per_users={r['users']: dict(vs_deployed=round(r['per_user_tok_s'] / b['per_user_tok_s'], 3), vs_partition=round(r['per_user_tok_s'] / p['per_user_tok_s'], 3))
                     for r, b, p in zip(co, base, part)})
    else:
        ask_many(srv, 1); ask_many(srv, 12, offset=1)          # warm the tiers the trace uses
    U_HI = req.get('u_hi', 4)
    if req.get('steady', True):          # the load policy at steady loads: <= U_HI users -> training on 48 SMs; more -> paused + all-SM graphs
        rows_el = []
        for U in req.get('users', [1, 4, 8, 16]):
            on = U <= U_HI; MODE['full'] = not on
            lp = C.ElasticLoop(tr, 'part' if on else None).start(); time.sleep(0.2); d0 = lp.done; t1 = time.perf_counter()
            ask_many(srv, U, offset=U); r, wall, cnt = measure(srv, U, U + 3)
            x = (lp.done - d0) / (time.perf_counter() - t1); lp.stop(); MODE['full'] = False
            tt = sorted(v['ttft'] for v in r if v['ttft'] is not None)
            rows_el.append(dict(users=U, training=('48 SMs' if on else 'paused, inference on all SMs'), per_user_tok_s=round(sum(v['tok_s'] for v in r) / len(r), 1),
                                ttft_ms_p50=round(1e3 * tt[len(tt) // 2], 1), train_tok_s=round(x * tr.tokens_per_step), **cnt))
        out(stage='steady', label='elastic_policy', rows=rows_el)

    if not req.get('trace', True):
        stop.set(); th.join(); out(stage='done', s=round(time.time() - T0, 1)); return
    # ---------------------------------------------------------------- 4. trace with the load controller
    log_ = []; loss_log = []
    ck = dict(pin=PIN, every=req.get('ck_every', 4), path=f"{req['ck_dir']}/rolling.pt")
    idle_ev = threading.Event(); idle_ev.set(); PIN.idle = idle_ev; PIN.busy_mb_s = req.get('ck_busy_mb_s', 100); PIN.idle_mb_s = req.get('ck_idle_mb_s', 400)
    lp = C.ElasticLoop(tr, 'full', ck=ck).start(); ctl_stop = threading.Event()

    def controller():
        last = None; tl = time.time()
        while not ctl_stop.is_set():
            act = sum(1 for j in srv.slots if j is not None); q = len(srv._queue)
            tgt = 'full' if act + q == 0 else ('part' if act + q <= U_HI else None)
            MODE['full'] = tgt is None
            if act + q == 0: idle_ev.set()
            else: idle_ev.clear()
            if tgt != last: lp.retarget(tgt); log_.append((round(time.perf_counter() - TT, 3), act, q, tgt)); last = tgt
            if time.time() - tl > 1.0:
                tl = time.time(); loss_log.append((round(time.perf_counter() - TT, 1), round(float(tr.loss.item()), 4)))
            time.sleep(0.005)
    TT = time.perf_counter(); cth = threading.Thread(target=controller, daemon=True); cth.start()
    plan = []; import random
    rnd = random.Random(5); tcur = 0.0
    while tcur < 12: tcur += rnd.expovariate(0.6); plan.append(tcur)         # sparse single users
    plan += [14.0 + 0.15 * i for i in range(12)]                             # spike: 12 users in ~2 s
    tcur = 24.0
    while tcur < 36: tcur += rnd.expovariate(0.4); plan.append(tcur)        # quiet tail
    results = []; lock = threading.Lock()

    def one(i, at):
        time.sleep(max(0.0, at - (time.perf_counter() - TT)))
        j = srv.submit([dict(role='user', content=LONG[i % len(LONG)])], max_new=MAXN)
        while True:
            k, v = j.q.get(timeout=300)
            if k == 'done':
                with lock: results.append(dict(at=at, tok_s=v['tok_s'], tokens=v['tokens'], ttft=(j.t_first - j.t_submit) if j.t_first else None, users_max=v['users_max']))
                return
            if k == 'error':
                with lock: results.append(dict(at=at, error=str(v)[:200])); return
    ths = [threading.Thread(target=one, args=(i, a), daemon=True) for i, a in enumerate(plan)]
    for x in ths: x.start()
    for x in ths: x.join()
    while time.perf_counter() - TT < 42: time.sleep(0.05)
    ctl_stop.set(); cth.join(); lp.stop(); stop.set(); th.join(); MODE['full'] = False
    span = time.perf_counter() - TT
    ok = [r for r in results if 'error' not in r]
    def grp(f):
        x = [r for r in ok if f(r)]; tt = sorted(r['ttft'] for r in x if r['ttft'] is not None)
        return dict(n=len(x), per_user_tok_s=round(sum(r['tok_s'] for r in x) / max(1, len(x)), 1), ttft_ms_p50=round(1e3 * tt[len(tt) // 2], 1) if tt else None,
                    ttft_ms_max=round(1e3 * tt[-1], 1) if tt else None)
    out(stage='trace', requests=len(plan), errors=len(results) - len(ok), secs=round(span, 1), sparse=grp(lambda r: r['at'] < 13), spike=grp(lambda r: 13 <= r['at'] < 20),
        quiet=grp(lambda r: r['at'] >= 20), train_micro=lp.done, by_placement=dict(lp.by), opt_steps=lp.opt_steps,
        train_tok_s_avg=round(lp.done * tr.tokens_per_step / span), train_frac_of_dedicated=round(lp.done / (rate['full'] * span), 3),
        checkpoints=lp.ck_saved, ck_skipped=lp.ck_skipped, transitions=len(log_), first_transitions=log_[:12], loss_log=loss_log, err=lp.err)

    # ---------------------------------------------------------------- never lost: final checkpoint -> fresh model, bit for bit
    torch.cuda.synchronize = real_sync; torch.cuda.graph = G0; C.set_fi_sm_limit(None); PIN.idle = None
    PIN.idle_mb_s = 1e5; torch.cuda.synchronize(); ev = PIN.capture(); path = f"{req['ck_dir']}/final.pt"; tw_ = time.perf_counter(); PIN.write(path, ev); ws_ = time.perf_counter() - tw_
    vl = data.val_loss(tr); steps = tr.steps
    fresh = C.GPTTrainer(V=len(uniq), data=data, seed=123, **dict(tc, compile=False))
    n = C.PinnedCheckpoint.load_into(fresh, path); bad = PIN.equal_to(fresh)
    out(stage='restore_check', tensors=n, mismatched=bad, gb=round(PIN.bytes / 1e9, 2), final_write_s=round(ws_, 1), val_loss_live=vl, val_loss_restored=data.val_loss(fresh), micro_steps_total=steps,
        data_position=int(data.ctr.item()))
    out(stage='done', s=round(time.time() - T0, 1))


def yield_prof(live, C, t, e, tok, LONG, s_hi, si, ni, req):
    """per-kernel GPU time and grid of eager rounds of the live engine's tiers, on all SMs and on the inference partition."""
    import torch, tempfile, fast, solo as S
    from torch.profiler import profile, ProfilerActivity
    srv0 = live.LiveServer(t, e, tok); res = {}
    for lab, stream, fi_n in (('all', s_hi, None), ('part', si, ni)):
        C.set_fi_sm_limit(fi_n)
        for U in req.get('prof_users', [1, 16]):
            E = srv0.eng[U]; opt = dict(srv0.tiers[U][3]) if len(srv0.tiers[U]) > 3 and srv0.tiers[U][3] else {}
            hd = E.e; ksp0, qbu0 = getattr(hd, 'ksp', 0), fast.QBU
            with torch.cuda.stream(stream):
                for u in range(U): E.prefill_user(u, srv0._encode([dict(role='user', content=LONG[u % len(LONG)])]))
                hd.ksp = int(opt.get('dksp', ksp0)) if ksp0 else 0; fast.QBU = int(opt.get('qbu', 0)); S.KSPLIT = int(opt.get('ks', 0))
                try:
                    st_ = E.save()
                    for _ in range(2): E.round()
                    stream.synchronize(); E.load(st_); stream.synchronize()
                    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
                        for _ in range(3): E.round()
                        stream.synchronize()
                finally:
                    hd.ksp = ksp0; fast.QBU = qbu0; S.KSPLIT = 0
            fn = tempfile.mktemp(suffix='.json'); p.export_chrome_trace(fn); tr_ = json.load(open(fn)); os.remove(fn); agg = {}
            for ev in tr_.get('traceEvents', []):
                if ev.get('cat') != 'kernel': continue
                key = (ev['name'][:70], tuple(ev.get('args', {}).get('grid', []))); d = agg.setdefault(key, [0, 0.0]); d[0] += 1; d[1] += ev.get('dur', 0)
            rows = sorted(([k[0], list(k[1]), v[0] / 3, round(v[1] / 3, 1)] for k, v in agg.items()), key=lambda r: -r[3])
            out(stage='prof', sms=lab, users=U, kernel_us=round(sum(r[3] for r in rows), 1), launches=sum(r[2] for r in rows), top=rows[:45])
    C.set_fi_sm_limit(None); del srv0; torch.cuda.synchronize()


def main_slice(req):
    """ZERO-COMPROMISE mode: the deployed server exactly as deployed (its own graphs, all SMs); training only while no chat is active,
    in short micro-steps; a submit stops training launches immediately. Same arrival trace with and without training."""
    sys.setswitchinterval(0.001)
    import live, random
    import torch
    import cotrain as C
    dev = torch.device('cuda'); torch.zeros(1, device=dev)
    t, e, tok = live.build(dev, req.get('cache_dir', live.CACHE_DIR))
    lo, hi = C.prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    LONG = req['long']; MAXN = req.get('max_new', 512)
    srv = live.LiveServer(t, e, tok); stop = threading.Event()
    G0 = torch.cuda.graph

    class _graph(G0):        # the server's lazy (idle-time) captures may run while training launches: per-thread capture checks only
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode='global'):
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode='thread_local')
    torch.cuda.graph = _graph
    srv.sync = lambda: torch.cuda.current_stream().synchronize()          # never wait for a training micro-step

    def body():
        torch.cuda.set_stream(s_hi); srv.run(stop)
    th = threading.Thread(target=body, daemon=True); th.start()
    for U in (1, 4, 8, 12, 16):         # warm every tier the trace can reach
        js = [srv.submit([dict(role='user', content=LONG[i % len(LONG)])], max_new=64) for i in range(U)]
        for j in js:
            while j.q.get(timeout=300)[0] != 'done': pass
    # training job: 512-token micro-steps on all SMs, optimizer every 128 micro-steps (64K tokens)
    ids = []
    for f in sorted(glob.glob('/opt/co/data/*.txt')): ids += tok.encode(open(f, encoding='utf-8', errors='ignore').read(), add_special_tokens=False)
    uniq = sorted(set(ids)); rm = {x: i for i, x in enumerate(uniq)}; ids = [rm[x] for x in ids]
    tc = req['trainer']; data = C.TokenData(ids, tc['T']); tr = C.GPTTrainer(V=len(uniq), data=data, **tc)
    Bm, acc = req.get('micro', [1, 128]); C.build_elastic(tr, [('full', s_lo)], Bm, acc)
    PIN = C.PinnedCheckpoint(tr); os.makedirs(req['ck_dir'], exist_ok=True)
    lp = C.ElasticLoop(tr, 'full', max_inflight=0).start(); time.sleep(0.5); d0 = lp.done; t1 = time.perf_counter(); time.sleep(2.0)
    full_rate = (lp.done - d0) / (time.perf_counter() - t1); lp.stop()
    out(stage='slice_setup', tokens_per_micro=tr.tokens_per_step, micro_ms=round(1e3 / full_rate, 2), full_tok_s=round(full_rate * tr.tokens_per_step),
        full_tflops=round(full_rate * tr.flops_per_step / 1e12), val_loss0=data.val_loss(tr), params_m=round(tr.n_params / 1e6, 1))

    # the trace: sparse single users, a 12-user spike, sparse again (same schedule and prompts for both arms)
    rnd = random.Random(11); plan = []; tcur = 0.0
    while tcur < 14: tcur += rnd.expovariate(0.5); plan.append(tcur)
    plan += [16.0 + 0.15 * i for i in range(12)]; tcur = 26.0
    while tcur < 40: tcur += rnd.expovariate(0.5); plan.append(tcur)
    DUR = 46.0
    for arm in ('deployed_no_training', 'deployed_plus_idle_training'):
        train = arm.endswith('idle_training'); lp = None
        if train:
            idle_ev = threading.Event(); idle_ev.set(); PIN.idle = idle_ev; PIN.busy_mb_s = req.get('ck_busy_mb_s', 100); PIN.idle_mb_s = req.get('ck_idle_mb_s', 400)
            lp = C.ElasticLoop(tr, 'full', max_inflight=0, ck=dict(pin=PIN, every=req.get('ck_every', 4), path=f"{req['ck_dir']}/rolling.pt")).start()
            orig_submit = srv.submit
            def submit(*a, **k):                 # a request stops training launches before it is even queued
                lp.retarget(None); idle_ev.clear(); return orig_submit(*a, **k)
            srv.submit = submit
            ctl_stop = threading.Event(); loss_log = []
            def controller():
                tl = time.time()
                while not ctl_stop.is_set():
                    busy = any(j is not None for j in srv.slots) or len(srv._queue) > 0
                    if busy and lp.target is not None: idle_ev.clear(); lp.retarget(None)
                    elif not busy and lp.target is None: idle_ev.set(); lp.retarget('full')
                    if time.time() - tl > 2.0: tl = time.time(); loss_log.append(round(float(tr.loss.item()), 3))
                    time.sleep(0.002)
            cth = threading.Thread(target=controller, daemon=True); cth.start()
        TT = time.perf_counter(); results = []; lock = threading.Lock(); d_start = lp.done if lp else 0

        def one(i, at):
            time.sleep(max(0.0, at - (time.perf_counter() - TT)))
            j = srv.submit([dict(role='user', content=LONG[i % len(LONG)])], max_new=MAXN)
            while True:
                k, v = j.q.get(timeout=300)
                if k == 'done':
                    with lock: results.append(dict(i=i, at=at, tok_s=v['tok_s'], tokens=v['tokens'], ttft=(j.t_first - j.t_submit) if j.t_first else None, users_max=v['users_max'])); return
                if k == 'error':
                    with lock: results.append(dict(i=i, at=at, error=str(v)[:200])); return
        ths = [threading.Thread(target=one, args=(i, a), daemon=True) for i, a in enumerate(plan)]
        for x in ths: x.start()
        for x in ths: x.join()
        while time.perf_counter() - TT < DUR: time.sleep(0.05)
        span = time.perf_counter() - TT
        if lp:
            ctl_stop.set(); cth.join(); lp.stop(); srv.submit = orig_submit; PIN.idle = None
        ok = sorted((r for r in results if 'error' not in r), key=lambda r: r['i'])
        def grp(f):
            x = [r for r in ok if f(r)]; tt = sorted(r['ttft'] for r in x if r['ttft'] is not None)
            return dict(n=len(x), per_user_tok_s=round(sum(r['tok_s'] for r in x) / max(1, len(x)), 1), ttft_ms_p50=round(1e3 * tt[len(tt) // 2], 1) if tt else None,
                        ttft_ms_p90=round(1e3 * tt[min(len(tt) - 1, int(0.9 * len(tt)))], 1) if tt else None, ttft_ms_max=round(1e3 * tt[-1], 1) if tt else None)
        rec = dict(stage='slice_trace', arm=arm, requests=len(plan), errors=len(results) - len(ok), secs=round(span, 1), all=grp(lambda r: True),
                   single=grp(lambda r: r['at'] < 15 or r['at'] >= 26), spike=grp(lambda r: 15 <= r['at'] < 26),
                   per_request=[[r['i'], round(r['tok_s']), round(1e3 * r['ttft'], 1) if r['ttft'] else None, r['tokens']] for r in ok])
        if lp:
            n = lp.done - d_start
            rec.update(train_micro=n, train_tok_s_avg=round(n * tr.tokens_per_step / span), train_frac_of_dedicated=round(n / (full_rate * span), 3),
                       opt_steps=lp.opt_steps, checkpoints=lp.ck_saved, ck_skipped=lp.ck_skipped, loss_log=loss_log, err=lp.err)
        out(**rec)
    stop.set(); th.join()
    # never lost: final checkpoint -> fresh model, bit for bit
    PIN.idle_mb_s = 1e5; torch.cuda.synchronize(); ev = PIN.capture(); path = f"{req['ck_dir']}/final.pt"; PIN.write(path, ev)
    vl = data.val_loss(tr); fresh = C.GPTTrainer(V=len(uniq), data=data, seed=123, **dict(tc, compile=False))
    n = C.PinnedCheckpoint.load_into(fresh, path)
    out(stage='restore_check', tensors=n, mismatched=PIN.equal_to(fresh), val_loss_live=vl, val_loss_restored=data.val_loss(fresh))
    out(stage='done', s=round(time.time() - T0, 1))


def main_batch(req):
    """BATCHED regime: 16 / 32 / 64 concurrent chats (tiers up to 64 users), deployed vs inference on a partition with training on the
    rest (several training SM counts). Per-user speed, total throughput, training throughput, NVML GPM counters."""
    sys.setswitchinterval(0.001)
    import live
    import torch
    import cotrain as C
    dev = torch.device('cuda'); torch.zeros(1, device=dev)
    t, e, tok = live.build(dev, req.get('cache_dir', live.CACHE_DIR))
    lo, hi = C.prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo)
    LONG = req['long']; MAXN = req.get('max_new', 512); G = C.Gpm()
    TI = {int(k): (v[0], v[1], v[2], dict(v[3]) if len(v) > 3 and v[3] else {}) for k, v in req['tiers'].items()}
    TL = {int(k): (v[0], v[1], v[2], dict(v[3]) if len(v) > 3 and v[3] else {}) for k, v in req['tiers_long'].items()}
    out(stage='build', gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1), umax=live.UMAX, cap=live.CAP, pool=live.POOL, tiers=TI)

    def start(srv, stream):
        stop = threading.Event()
        def body(): torch.cuda.set_stream(stream); srv.run(stop)
        th = threading.Thread(target=body, daemon=True); th.start(); return stop, th

    def ask_many(srv, n, offset=0, max_new=MAXN):
        jobs = [srv.submit([dict(role='user', content=LONG[(offset + i) % len(LONG)])], max_new=max_new) for i in range(n)]
        res = []
        for j in jobs:
            while True:
                k, v = j.q.get(timeout=600)
                if k == 'done': res.append(dict(v, ttft=(j.t_first - j.t_submit) if j.t_first else None)); break
                if k == 'error': raise RuntimeError(v)
        return res

    def table(srv, label, lp=None, tr=None):
        rows = []
        for U in req['users']:
            ask_many(srv, U, offset=U, max_new=128)                        # warm the tier
            d0 = lp.done if lp else 0; t1 = time.perf_counter(); m0 = time.monotonic(); r = []; k = 0
            while True:
                r += ask_many(srv, U, offset=U + 3 + k); k += 1
                if time.perf_counter() - t1 >= req.get('min_window', 2.0): break
            wall = time.perf_counter() - t1; cnt = G.window(m0, time.monotonic()); x = (lp.done - d0) / wall if lp else 0.0
            tt = sorted(v['ttft'] for v in r if v['ttft'] is not None)
            rows.append(dict(users=U, per_user_tok_s=round(sum(v['tok_s'] for v in r) / len(r), 1), total_tok_s=round(sum(v['tokens'] for v in r) / wall, 1),
                             ttft_ms_p50=round(1e3 * tt[len(tt) // 2], 1), users_max=max(v['users_max'] for v in r), train_tok_s=round(x * tr.tokens_per_step) if tr else 0,
                             train_tflops=round(x * tr.flops_per_step / 1e12) if tr else 0, **cnt))
        out(stage='batch', label=label, rows=rows); return rows

    srv = live.LiveServer(t, e, tok, tiers=TI, tiers_long=TL); stop, th = start(srv, s_hi)
    table(srv, 'deployed_all148'); stop.set(); th.join(); del srv; torch.cuda.synchronize(); torch.cuda.empty_cache()

    ids = []
    for f in sorted(glob.glob('/opt/co/data/*.txt')): ids += tok.encode(open(f, encoding='utf-8', errors='ignore').read(), add_special_tokens=False)
    uniq = sorted(set(ids)); rm = {x: i for i, x in enumerate(uniq)}; ids = [rm[x] for x in ids]
    tc = req['trainer']; data = C.TokenData(ids, tc.get('T', 2048)); tr = C.GPTTrainer(V=len(uniq), data=data, **tc); peak = C.measure_peak_bf16()
    C.build_elastic(tr, [('full', s_lo)], *req.get('micro', [1, 32]))
    lp = C.ElasticLoop(tr, 'full').start(); time.sleep(0.4); d0 = lp.done; t1 = time.perf_counter(); m0 = time.monotonic(); time.sleep(2.5)
    full_rate = (lp.done - d0) / (time.perf_counter() - t1); lp.stop()
    out(stage='train_alone_all148', tok_s=round(full_rate * tr.tokens_per_step), tflops=round(full_rate * tr.flops_per_step / 1e12), peak_bf16_tflops=round(peak / 1e12),
        **G.window(m0, time.monotonic()))

    G0 = torch.cuda.graph; real_sync = torch.cuda.synchronize

    class _graph(G0):
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode='global'):
            if stream is None: stream = torch.cuda.current_stream(); capture_error_mode = 'thread_local'
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode)
    for nt in req['train_sms_list']:
        try:
            (si, ni), (st, ntt) = C.green_pair(nt, prio_inf=hi, prio_train=lo)
            C.set_fi_sm_limit(ni); torch.cuda.graph = _graph
            with torch.cuda.stream(si): srv = live.LiveServer(t, e, tok, tiers=TI, tiers_long=TL); torch.cuda.synchronize()
            C.build_elastic(tr, [('part', st)], *req.get('micro', [1, 32]))
            lp = C.ElasticLoop(tr, 'part').start(); time.sleep(0.4); d0 = lp.done; t1 = time.perf_counter(); m0 = time.monotonic(); time.sleep(2.0)
            pr = (lp.done - d0) / (time.perf_counter() - t1); lp.stop()
            out(stage='train_alone_part', train_sms=ntt, tok_s=round(pr * tr.tokens_per_step), frac_of_all148=round(pr / full_rate, 3), **G.window(m0, time.monotonic()))
            torch.cuda.synchronize = lambda device=None: torch.cuda.current_stream().synchronize(); srv.sync = torch.cuda.synchronize
            stop, th = start(srv, si)
            table(srv, f'inf{ni}_no_training')
            lp = C.ElasticLoop(tr, 'part').start(); table(srv, f'inf{ni}_train{ntt}', lp, tr); lp.stop()
            stop.set(); th.join()
        except Exception:
            import traceback; out(stage='batch_error', train_sms=nt, tb=traceback.format_exc()[-2000:])
        finally:
            torch.cuda.synchronize = real_sync; torch.cuda.graph = G0; C.set_fi_sm_limit(None)
            srv = None; torch.cuda.synchronize(); torch.cuda.empty_cache()
    G.close(); out(stage='done', s=round(time.time() - T0, 1))


def main_plain(req):
    """THROUGHPUT regime: plain batched decode (the live engine's FP4 target kernels, no draft tree) at 64 / 128 / 256 users with ~1K-token
    contexts. Per user count: all SMs alone; for each training split: inference partition alone, and with training beside it. GPM counters."""
    sys.setswitchinterval(0.001)
    import live
    import torch
    import cotrain as C, multi as MU
    dev = torch.device('cuda'); torch.zeros(1, device=dev)
    t, e, tok = live.build(dev, req.get('cache_dir', live.CACHE_DIR))
    lo, hi = C.prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo); G = C.Gpm()
    P = [tok.encode(x, add_special_tokens=False)[:req.get('ctx', 1000)] for x in req['long']]
    # training job + every placement captured once
    ids = []
    for f in sorted(glob.glob('/opt/co/data/*.txt')): ids += tok.encode(open(f, encoding='utf-8', errors='ignore').read(), add_special_tokens=False)
    uniq = sorted(set(ids)); rm = {x: i for i, x in enumerate(uniq)}; ids = [rm[x] for x in ids]
    tc = req['trainer']; data = C.TokenData(ids, tc.get('T', 2048)); tr = C.GPTTrainer(V=len(uniq), data=data, **tc)
    parts = {}
    for nt in req['train_sms_list']:
        (si, ni), (st, ntt) = C.green_pair(nt, prio_inf=hi, prio_train=lo); parts[ntt] = (si, ni, st)
    C.build_elastic(tr, [('full', s_lo)] + [(f'p{k}', v[2]) for k, v in parts.items()], *req.get('micro', [1, 32]))
    rates = {}
    for nm in ['full'] + [f'p{k}' for k in parts]:
        lp = C.ElasticLoop(tr, nm).start(); time.sleep(0.4); d0 = lp.done; t1 = time.perf_counter(); m0 = time.monotonic(); time.sleep(2.0)
        rates[nm] = (lp.done - d0) / (time.perf_counter() - t1); lp.stop()
        out(stage='train_alone', placement=nm, tok_s=round(rates[nm] * tr.tokens_per_step), frac_of_all148=round(rates[nm] / rates['full'], 3), **G.window(m0, time.monotonic()))
    G0 = torch.cuda.graph

    class _graph(G0):
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode='global'):
            if stream is None: stream = torch.cuda.current_stream()
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode)

    for U in req['users']:
        try:
            E = MU.MultiEngine(t, None, U, total=1, depth=1, top_k=1)
            for u in range(U): E.prefill_user(u, P[u % len(P)])
            torch.cuda.synchronize(); st0 = E.save()

            def cond(stream, fi_n, label, place=None):
                C.set_fi_sm_limit(fi_n); torch.cuda.graph = _graph
                try:
                    with torch.cuda.stream(stream): E.load(st0); E.capture('plain', E.plain_step)
                finally: torch.cuda.graph = G0
                lp = C.ElasticLoop(tr, place).start() if place else None
                if lp: time.sleep(0.3)
                d0 = lp.done if lp else 0; steps = 0; m0 = time.monotonic(); t1 = time.perf_counter()
                with torch.cuda.stream(stream):
                    while time.perf_counter() - t1 < req.get('min_window', 2.0):
                        E.load(st0)
                        for _ in range(32): E.graphs['plain']()
                        steps += 32; stream.synchronize()
                dt = time.perf_counter() - t1; x = (lp.done - d0) / dt if lp else 0.0
                if lp: lp.stop()
                r = dict(users=U, label=label, tok_s=round(U * steps / dt), ms_per_step=round(1e3 * dt / steps, 3), train_tok_s=round(x * tr.tokens_per_step),
                         train_frac=round(x / rates['full'], 3), **G.window(m0, time.monotonic()))
                out(stage='plain', **r); return r
            base = cond(s_hi, None, 'all148_alone')
            for k, (si, ni, st) in parts.items():
                a = cond(si, ni, f'inf{ni}_alone'); b = cond(si, ni, f'inf{ni}_train{k}', f'p{k}')
                out(stage='plain_summary', users=U, train_sms=k, inf_vs_all148=round(b['tok_s'] / base['tok_s'], 3), inf_vs_partition=round(b['tok_s'] / a['tok_s'], 3),
                    train_frac=b['train_frac'], gain_per_loss=round(b['train_frac'] / max(1e-3, 1 - b['tok_s'] / base['tok_s']), 2))
            C.set_fi_sm_limit(None); del E; torch.cuda.synchronize(); torch.cuda.empty_cache()
        except Exception:
            import traceback; out(stage='plain_error', users=U, tb=traceback.format_exc()[-2000:]); C.set_fi_sm_limit(None); torch.cuda.graph = G0
    G.close(); out(stage='done', s=round(time.time() - T0, 1))


def main_cores(req):
    """Does co-residency (training-like compute on the SAME SMs, low priority, small blocks) cost inference little? Plain decode at
    1 and 256 users on all SMs, alone vs beside each small-footprint GEMM variant; the variant's TFLOPS alone and beside; GPM counters."""
    sys.setswitchinterval(0.001)
    import live
    import torch
    import cotrain as C, multi as MU
    dev = torch.device('cuda'); torch.zeros(1, device=dev)
    t, e, tok = live.build(dev, req.get('cache_dir', live.CACHE_DIR))
    lo, hi = C.prio_range(); s_hi = torch.cuda.Stream(priority=hi); s_lo = torch.cuda.Stream(priority=lo); G = C.Gpm()
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    P = [tok.encode(x, add_special_tokens=False)[:1000] for x in req['long']]
    jobs = {}
    for v in req['variants']:
        try:
            j = C.SmallMM(s_lo, nsm, **v['cfg']); jobs[v['name']] = j
            lp = C.TrainLoop(j, s_lo).start(); time.sleep(0.3); d0 = lp.done; t1 = time.perf_counter(); m0 = time.monotonic(); time.sleep(1.5)
            r = (lp.done - d0) / (time.perf_counter() - t1); lp.stop(); j.alone = r
            out(stage='job_alone', name=v['name'], tflops=round(r * j.flops_per_step / 1e12), **j.info, **G.window(m0, time.monotonic()))
        except Exception:
            import traceback; out(stage='job_error', name=v['name'], tb=traceback.format_exc()[-1500:])
    for U in req['users']:
        E = MU.MultiEngine(t, None, U, total=1, depth=1, top_k=1)
        for u in range(U): E.prefill_user(u, P[u % len(P)])
        torch.cuda.synchronize(); st0 = E.save()
        with torch.cuda.stream(s_hi): E.load(st0); E.capture('plain', E.plain_step)

        def run(job=None):
            lp = C.TrainLoop(job, s_lo).start() if job else None
            if lp: time.sleep(0.3)
            d0 = lp.done if lp else 0; steps = 0; m0 = time.monotonic(); t1 = time.perf_counter()
            with torch.cuda.stream(s_hi):
                while time.perf_counter() - t1 < 2.0:
                    E.load(st0)
                    for _ in range(32): E.graphs['plain']()
                    steps += 32; s_hi.synchronize()
            dt = time.perf_counter() - t1; x = (lp.done - d0) / dt if lp else 0.0
            if lp: lp.stop()
            return dict(tok_s=round(U * steps / dt), job_tflops=round(x * job.flops_per_step / 1e12) if job else 0,
                        job_kept=round(x / job.alone, 3) if job else None, **G.window(m0, time.monotonic()))
        base = run(); out(stage='cores', users=U, job='none', **base)
        for nm, j in jobs.items():
            r = run(j); out(stage='cores', users=U, job=nm, inf_kept=round(r['tok_s'] / base['tok_s'], 3), **r)
        del E; torch.cuda.synchronize(); torch.cuda.empty_cache()
    G.close(); out(stage='done', s=round(time.time() - T0, 1))


if __name__ == '__main__':
    try:
        rq = json.load(open(sys.argv[1]))
        {'slice': main_slice, 'batch': main_batch, 'plain': main_plain, 'cores': main_cores}.get(rq.get('mode'), main)(rq)
    except Exception:
        import traceback; out(stage='error', tb=traceback.format_exc()[-3000:]); raise
