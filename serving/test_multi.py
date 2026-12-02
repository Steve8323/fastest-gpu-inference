"""CPU checks of the multi-user engine (float32, tiny random models, reference ops; with SOLO_TEST_OPS=fused the bookkeeping
kernels run through Triton, TRITON_INTERPRET=1 on a CPU):
 M1. batched plain decoding: every job's output == single-user plain output of that prompt.
 M2. the batched tree of each user == the single-user fused-round tree for the same prompt (ids, parents, chains, depths).
 M3. batched speculative decoding with continuous refill (more jobs than user slots, mixed prompt lengths), with and without
     an oracle that makes drafts partly correct: every job's output == single-user plain output.
 M4. lossy logit-gap acceptance: gap 0 == exact output; gap d: every emitted token is within d of the target's best logit.
Run: ~/leav-draft/.venv/bin/python test_multi.py"""
import os, random, sys
import torch
import solo as S
import multi as MU
import test_cpu as T

cfg, DT, dev = T.cfg, T.DT, T.dev
QUICK = os.environ.get('MULTI_QUICK') == '1'


def build_multi(hf, esd, U, total, depth, tk, CAP=128, relax=None, drafter=True):
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    SCR = -(-max(64, U * total) // 64) * 64; ESCR = -(-max(64, U * depth * tk) // 64) * 64; Stot = max(SCR, ESCR) + U * CAP + 1
    t = S.Target(cfg, sd, dev, 'bf16', S=Stot, SCR=SCR, dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=Stot, SCR=ESCR, dt=DT) if drafter else None
    eng = MU.MultiEngine(t, e, U, total, depth, tk, CAP=CAP, relax=relax)
    if os.environ.get('MULTI_PF', '1') == '1': eng.pf = MU.Prefiller(t, e, eng.feat_layers, CAP).capture()      # bucketed (padded) prompt prefill
    return eng


def rprompt(lo=3, hi=40): return [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(lo, hi))]


def warm(eng):
    for u in range(eng.U): eng.prefill_user(u, rprompt())


def oracle(eng, refs, jobs):
    def hook(d):
        ids = d[0].clone(); par = d[1]; M = eng.total
        for u in range(eng.U):
            j = eng.cur[u]
            if j is None: continue
            ref = refs[j]; pos0 = int(eng.st[u, 0]) - len(jobs[j]); kids = {}
            for i in range(1, M): kids.setdefault(int(par[u * M + i]), []).append(i)
            cur, dp, want = 0, 0, random.randrange(0, eng.depth + 2)
            while cur in kids and dp < want and pos0 + dp + 1 < len(ref):
                tru = ref[pos0 + dp + 1]; hit = [c for c in kids[cur] if int(ids[u * M + c]) == tru]
                c = hit[0] if hit else random.choice(kids[cur]); ids[u * M + c] = tru; cur = c; dp += 1
        return (ids,) + tuple(d[1:])
    return hook


def main():
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    plain = lambda p, n: single.generate(p, n, set(), 'plain')[0]

    # M1
    for U in ((3,) if QUICK else (1, 3, 4)):
        eng = build_multi(hf, esd, U, 8, 3, 4, drafter=False); warm(eng); eng.capture('plain', eng.plain_step)
        jobs = [rprompt() for _ in range(2 * U + 1)]
        toks, info, stt = eng.serve(jobs, 30, set(), 'plain')
        for j, p in enumerate(jobs): assert toks[j] == plain(p, 30), (U, j)
        assert stt['tokens'] == 30 * len(jobs)
    print('M1. batched plain == single-user plain (1, 3, 4 users, refill): OK')

    # M2
    for U, total, depth, tk in (((3, 16, 3, 4), (2, 33, 5, 8)) if QUICK else ((1, 60, 7, 10), (3, 16, 3, 4), (4, 12, 5, 3), (5, 24, 4, 6), (2, 33, 5, 8))):
        eng = build_multi(hf, esd, U, total, depth, tk); se = T.build(hf, esd, total, depth, tk)
        ps = [rprompt(5, 30) for _ in range(U)]
        for u in range(U): eng.prefill_user(u, ps[u])
        for rnd in range(3):
            ids, par, A, pos, lim, dpt = eng.draft()
            for u in range(U):
                se.prefill(ps[u])
                for _ in range(rnd): se.round2()
                i1, p1, A1, pos1, lim1, d1 = se.draft2(); s = slice(u * total, (u + 1) * total)
                assert torch.equal(ids[s], i1) and torch.equal(par[s], p1) and torch.equal(A[s].long() - u * total, A1.long()), (U, rnd, u)
                assert torch.equal(pos[s], pos1) and torch.equal(lim[s], lim1) and torch.equal(dpt[s].long(), d1.long()), (U, rnd, u)
            eng.verify(ids, par, A, pos, lim, dpt)
        print(f'M2. batched trees == single-user trees over 3 rounds ({U} users, total {total}, depth {depth}, top_k {tk}): OK')

    # M3
    for U, total, depth, tk in (((3, 16, 3, 4), (8, 8, 4, 2)) if QUICK else ((1, 20, 3, 5), (3, 16, 3, 4), (4, 12, 5, 3), (4, 16, 6, 4), (8, 8, 4, 2))):
        eng = build_multi(hf, esd, U, total, depth, tk); warm(eng)
        for use_hook, fz in ((False, False), (True, False), (False, True), (True, True)):
            eng.fuse = fz
            jobs = [rprompt() for _ in range(2 * U + 3)]; refs = [plain(p, 50) for p in jobs]
            eng.hook = oracle(eng, [r + [0] * 40 for r in refs], jobs) if use_hook else None
            warm(eng); eng.cur = [None] * U; eng.capture('spec', eng.round)
            toks, info, stt = eng.serve(jobs, 50, set(), 'spec')
            for j in range(len(jobs)): assert toks[j] == refs[j], (U, use_hook, j, toks[j], refs[j])
        tpr = stt['tokens'] / stt['rounds'] / U
        assert tpr > 1.3, tpr
        print(f'M3. batched spec == single-user plain ({U} users, total {total}, depth {depth}, top_k {tk}; refill; plain and fused round; oracle run {tpr:.2f} tokens/round/user): OK')

    # M4
    U, total, depth, tk = 3, 16, 3, 4
    jobs = [rprompt() for _ in range(2 * U + 1)]; refs = [plain(p, 50) for p in jobs]
    chk = S.Engine(single.t, None, 16, 3, 4)
    for delta in ((0.3,) if QUICK else (0.0, 0.05, 0.3)):
        eng = build_multi(hf, esd, U, total, depth, tk, relax=delta); warm(eng); eng.cur = [None] * U
        random.seed(5); eng.hook = oracle(eng, [r + [0] * 40 for r in refs], jobs); eng.capture('spec', eng.round)
        toks, info, stt = eng.serve(jobs, 50, set(), 'spec'); worst = 0.0; nd = 0
        for j, p in enumerate(jobs):
            lg = chk.prefill(p + toks[j])[len(p) - 1:-1].float(); o = torch.tensor(toks[j])
            gap = lg.max(-1).values - lg.gather(1, o[:, None])[:, 0]; worst = max(worst, float(gap.max())); nd += int((gap > 0).sum())
        assert worst <= delta + 1e-3, (delta, worst)
        if delta == 0.0: assert all(toks[j] == refs[j] for j in range(len(jobs)))
        print(f'M4. logit-gap acceptance d={delta}: worst emitted gap {worst:.4f}, {nd} non-argmax tokens of {stt["tokens"]}, {stt["tokens"] / stt["rounds"] / U:.2f} tokens/round/user: OK')
    print('MULTI ALL OK')


class FakeTok:
    """tokens are byte pieces, some of them halves of multi-byte characters, so streamed text must wait for whole characters."""
    PIECES = [b'a', b' b', b'c ', b'\xc3', b'\xa9', b'\xe6\xbc', b'\xa2', b'\xf0\x9f', b'\x98\x80', b'z', b'\n', b'q']

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True, return_dict=False):
        return [1] + [int(x) for m in msgs if m['role'] != 'system' for x in m['content'].split()]

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return b''.join(self.PIECES[i % len(self.PIECES)] for i in ids).decode('utf-8', errors='replace')


def test_live():
    """LiveServer on the tiny models with exact acceptance: arrivals, departures, cancels, FIFO waiting, slot moves and tier
    switches; every job's tokens == its single-user plain output (cut at max_new / EOS), streamed text == full decode."""
    import threading, time
    import live as LV
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    tiers = {1: (20, 4, 5), 3: (16, 3, 4), 6: (8, 2, 2)}; CAPu = 128; SCRt, ESCRt = 64, 64; Stot = 64 + 8 * CAPu + 1      # different depths per tier: one state shape (max depth + 2 rows)
    t = S.Target(cfg, sd, dev, 'bf16', S=Stot, SCR=SCRt, dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=Stot, SCR=ESCRt, dt=DT)
    tok = FakeTok(); kinds = {}; tiers_seen = set(); n_jobs = 0; ncancel = 0
    for trial, eos in enumerate((set(), {7, 150}, set())):
        srv = LV.LiveServer(t, e, tok, tiers=tiers, CAP=CAPu, relax=None, eos=eos, warm=[1, 5, 9, 4], region=64); free0 = srv.pool.free_regions()
        refs = {}

        def mk_hook(eng):
            def hook(d):
                ids = d[0].clone(); par = d[1]; M = eng.total
                for u in range(eng.U):
                    job = srv.slots[u]
                    if job is None or id(job) not in refs: continue
                    ref = refs[id(job)]; pos0 = int(eng.st[u, 0]) - len(job.ids); kids = {}
                    for i in range(1, M): kids.setdefault(int(par[u * M + i]), []).append(i)
                    cur, dp, want = 0, 0, random.randrange(0, eng.depth + 2)
                    while cur in kids and dp < want and 0 <= pos0 and pos0 + dp + 1 < len(ref):
                        tru = ref[pos0 + dp + 1]; hit = [c for c in kids[cur] if int(ids[u * M + c]) == tru]
                        c = hit[0] if hit else random.choice(kids[cur]); ids[u * M + c] = tru; cur = c; dp += 1
                return (ids,) + tuple(d[1:])
            return hook
        if trial != 2:
            for eng in srv.eng.values(): eng.hook = mk_hook(eng)
        pool = []
        for _ in range(12): p = rprompt(3, 40); pool.append((p, single.generate(p, 70, set(), 'plain')[0]))      # references first: arrivals must be quick
        stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
        res = {}

        def sub(name, max_new, cancel_after=None):
            p, ref = pool.pop()
            job = srv.submit([dict(role='user', content=' '.join(str(x) for x in p[1:]))], max_new=max_new); assert job.ids == p
            refs[id(job)] = ref + [0] * 40; res[name] = [job, p, ref, max_new, cancel_after, '', None]
            return job

        def drain(name):
            job, p, ref, max_new, cancel_after, _, _ = res[name]; text = ''
            while True:
                k, v = job.q.get(timeout=120)
                if k == 'text': text += v
                elif k == 'done': res[name][5] = text; res[name][6] = v; return
                else: raise AssertionError(v)
        sub('solo', 30); drain('solo')                                                   # one user alone: tier 1
        assert srv.snapshot()['tier'] == 1
        sub('a', 60); time.sleep(0.05)
        sub('b', 20); sub('c', 25)                                                        # 3 users: tier 3 (b, c leave early)
        for nm, mx, ca in (('d', 50, None), ('e', 55, 3), ('f', 45, None), ('g', 40, None), ('h', 35, None)): sub(nm, mx, ca)     # 8 jobs for 6 slots: FIFO wait
        je = res['e'][0]; t_c = time.time()
        while len(je.tokens) < 3 and time.time() - t_c < 60: time.sleep(0.002)
        srv.cancel(je); jx = sub('x', 30); srv.cancel(jx)                                 # cancel one running job and one still queued
        ths = [threading.Thread(target=drain, args=(nm,)) for nm in 'abcdefghx']
        for x in ths: x.start()
        for x in ths: x.join(timeout=300)
        sub('last', 25); drain('last')                                                   # alone again
        snap = srv.snapshot(); stop.set(); th.join(timeout=20); assert not th.is_alive() and srv.dead is None, srv.dead
        for nm, (job, p, ref, max_new, cancel_after, text, st) in res.items():
            exp = ref[:max_new]
            for i, x in enumerate(exp):
                if x in eos: exp = exp[:i]; break
            assert st is not None, nm
            if st['finish'] == 'cancelled': assert job.tokens == exp[:len(job.tokens)] and len(job.tokens) < len(exp) + 1, nm
            else: assert job.tokens == exp, (trial, nm, st, job.tokens, exp)
            assert text == tok.decode(job.tokens), (nm, text, tok.decode(job.tokens))
            assert st['tokens'] == len(job.tokens) and st['prompt_tokens'] == len(p) and 1 <= st['users_max'] <= 6 or st['finish'] == 'cancelled'; n_jobs += 1
        ncancel += sum(1 for nm in 'ex' if res[nm][6]['finish'] == 'cancelled')
        assert snap['active'] == 0 and snap['queued'] == 0 and snap['tier'] == 1 and max(snap['by_active']) == 6, snap
        assert srv.pool.free_regions() == free0, (srv.pool.free_regions(), free0)          # every block returned to the pool
        for ev in srv.events: kinds[ev['kind']] = kinds.get(ev['kind'], 0) + 1; tiers_seen.update(ev.get('tier', ()))
    assert kinds.get('move', 0) >= 1 and kinds.get('tier', 0) >= 2 and tiers_seen == {1, 3, 6} and ncancel >= 2, (kinds, tiers_seen, ncancel)
    print(f'M6. LiveServer (tiers 1/3/6, exact acceptance): {n_jobs} jobs over 3 trials == single-user plain output; streamed text == full decode; {ncancel} cancels; events {kinds}: OK')


def test_ban():
    """"don't stop" mode: a job submitted with ban_eos=True never emits a stop token and runs to max_new; its tokens == single-user
    plain decoding with the stop tokens masked (exact acceptance); a normal job in the same batch still stops at its stop token."""
    import threading
    import live as LV
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    tiers = {1: (20, 4, 5), 3: (16, 3, 4)}; CAPu = 128; Stot = 64 + 4 * CAPu + 1
    t = S.Target(cfg, sd, dev, 'bf16', S=Stot, SCR=64, dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=Stot, SCR=64, dt=DT)
    # stop tokens = four tokens the plain model actually emits early, so the ban has something to do
    probe = [single.generate(rprompt(3, 30), 30, set(), 'plain')[0] for _ in range(6)]
    eos = {probe[i][3 + i] for i in range(4)}
    srv = LV.LiveServer(t, e, FakeTok(), tiers=tiers, CAP=CAPu, relax=None, eos=eos, warm=[1, 5, 9, 4], region=64)
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
    nban = nstop = 0
    for trial in range(4):
        ps = [rprompt(3, 30) for _ in range(3)]; bans = [True, False, True]; mx = [40, 40, 25]
        jobs = [srv.submit([dict(role='user', content=' '.join(str(x) for x in p[1:]))], max_new=m_, ban_eos=b_) for p, b_, m_ in zip(ps, bans, mx)]
        outs = []
        for j in jobs:
            while True:
                k, v = j.q.get(timeout=120)
                if k == 'done': outs.append(v); break
                assert k != 'error', v
        for p, b_, m_, j, o in zip(ps, bans, mx, jobs, outs):
            if b_:
                S.BANCTX = (torch.ones(1, dtype=torch.int32), 1, tuple(sorted(eos)))
                try: ref = single.generate(p, m_, set(), 'plain')[0]
                finally: S.BANCTX = None
                assert not (set(j.tokens) & eos) and len(j.tokens) == m_ and o['finish'] == 'max_new', (trial, o, j.tokens)
                assert j.tokens == ref, (trial, j.tokens, ref); nban += 1
            else:
                ref = single.generate(p, m_, set(), 'plain')[0]; exp = ref
                for i, x in enumerate(ref):
                    if x in eos: exp = ref[:i]; nstop += 1; break
                assert j.tokens == exp, (trial, j.tokens, exp)
    stop.set(); th.join(timeout=20); assert srv.dead is None, srv.dead
    assert nstop >= 1, 'no normal job hit a stop token: the test did not exercise both paths'
    print(f"M7. don't-stop mode: {nban} banned jobs ran to max_new with no stop token and == masked plain decoding; {nstop} normal jobs in the same batches stopped at a stop token: OK")


def test_pool():
    """per-job blocks of the target cache: jobs of different sizes (32 / 64 / 128 positions) in one batch, a pool too small for all of them
    at once (some wait for a block), a job that fills its block (finish 'capacity'); every job == single-user plain output, the pool ends empty."""
    import threading
    import live as LV
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    tiers = {1: (20, 4, 5), 3: (16, 3, 4), 6: (8, 2, 2)}; CAPu = 128; nreg = 9                      # 9 blocks of 32: one idle + 8 for jobs
    t = S.Target(cfg, sd, dev, 'bf16', S=64 + nreg * 32 + 1, SCR=64, dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=64 + 6 * CAPu + 1, SCR=64, dt=DT)
    srv = LV.LiveServer(t, e, FakeTok(), tiers=tiers, CAP=CAPu, relax=None, eos=set(), warm=[1, 5, 9, 4], region=32); free0 = srv.pool.free_regions(); AMx = srv.AM
    assert free0 == nreg - 1 and srv.positions_needed(prompt_tokens=10, max_new=5) == 10 + 5 + 2 * (AMx + 2) + 8
    stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start()
    plan = [(4, 3), (8, 30), (20, 70), (3, 4), (10, 200), (30, 60), (4, 4), (12, 25)]             # (prompt tokens, max_new): orders 0, 1 or 2
    jobs = []; orders = set(); waited = 0
    for npr, mx in plan:
        p = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(npr - 1)]
        j = srv.submit([dict(role='user', content=' '.join(str(x) for x in p[1:]))], max_new=mx); jobs.append((j, p, mx)); orders.add(j.order)
    for j, p, mx in jobs:
        while True:
            k, v = j.q.get(timeout=180)
            if k == 'done': break
            assert k != 'error', v
        ref = single.generate(p, min(mx, 140), set(), 'plain')[0]; waited += int(v['wait_s'] > 0.02)
        if v['finish'] == 'capacity': assert len(p) + len(j.tokens) + 2 * (AMx + 2) + 8 > CAPu - (AMx + 2) and j.tokens == ref[:len(j.tokens)], (v, len(j.tokens))
        else: assert v['finish'] == 'max_new' and j.tokens == ref[:mx], (v, j.tokens, ref[:mx])
    snap = srv.snapshot(); stop.set(); th.join(timeout=20); assert srv.dead is None, srv.dead
    assert orders == {0, 1, 2} and srv.pool.free_regions() == free0 and snap['pool_free_regions'] == free0, (orders, srv.pool.free_regions(), free0)
    assert any(v_ == 'capacity' for v_ in [x[0].finished for x in jobs]), [x[0].finished for x in jobs]
    print(f"M8. per-job cache blocks: 8 jobs of 3 block sizes through a 9-block pool ({waited} waited for a block, one filled its block) == single-user plain output; pool returned to {free0} free blocks: OK")


def test_long():
    """context classes: each tier has a second engine (another tree) used once the longest chat passes long_at tokens. Jobs cross the threshold
    while generating, in batches that also change tier; every job == single-user plain output under exact acceptance."""
    import threading
    import live as LV
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    tiers = {1: (20, 4, 5), 3: (16, 3, 4), 6: (8, 2, 2)}; tl = {1: (12, 5, 3), 3: (8, 4, 2), 6: (6, 3, 2)}; CAPu = 256; nreg = 13
    t = S.Target(cfg, sd, dev, 'bf16', S=64 + nreg * 64 + 1, SCR=64, dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=64 + 6 * CAPu + 1, SCR=64, dt=DT)
    old = LV.LONG_HYS; LV.LONG_HYS = 8
    try:
        srv = LV.LiveServer(t, e, FakeTok(), tiers=tiers, CAP=CAPu, relax=None, eos=set(), warm=[1, 5, 9, 4, 7, 3, 8, 6, 2, 5, 9, 4, 7, 3, 8], region=64, tiers_long=tl, long_at=40)
        assert set(srv.engL) == {1, 3, 6} and srv.AM == 5 + 2
        stop = threading.Event(); th = threading.Thread(target=srv.run, args=(stop,), daemon=True); th.start(); total = 0
        for plan in ([(20, 60)], [(15, 50), (30, 30), (18, 70)], [(45, 20)], [(16, 40), (17, 44), (33, 25), (20, 60), (50, 10)], [(22, 30), (16, 12)]):
            jobs = []
            for npr, mx in plan:
                p = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(npr - 1)]
                jobs.append((srv.submit([dict(role='user', content=' '.join(str(x) for x in p[1:]))], max_new=mx), p, mx))
            for j, p, mx in jobs:
                while True:
                    k, v = j.q.get(timeout=180)
                    if k == 'done': break
                    assert k != 'error', v
                ref = single.generate(p, mx, set(), 'plain')[0]; assert v['finish'] == 'max_new' and j.tokens == ref[:mx], (plan, v, j.tokens[:8], ref[:8]); total += 1
        snap = srv.snapshot(); stop.set(); th.join(timeout=20); assert srv.dead is None, srv.dead
        ev = snap['events']; assert ev.get('ctx_class', {}).get('n', 0) >= 4 and 0 < snap['long_rounds'] < snap['rounds'], (ev, snap['long_rounds'], snap['rounds'])
        print(f"M9. context classes: {total} jobs, {snap['long_rounds']} of {snap['rounds']} rounds on the long-context engines, {ev['ctx_class']['n']} class switches == single-user plain output: OK")
    finally: LV.LONG_HYS = old


def test_kernels():
    """fused bookkeeping kernels (Triton; interpreter on a CPU) == the reference ops, round by round on identical state:
    trees, acceptance, every state buffer. Oracle-corrected drafts give varied accept lengths; one case uses logit-gap acceptance."""
    import fast
    ref_ops = S.TorchOps(); fused = fast.FastOps(triton_rope=False, fi_norm=False, triton_attn=False, sort_topk=False, fused_tree=True)
    fast.FORCE_FUSED = True; fast.PDL = False; S.use_ops(ref_ops)
    hf = T.make_target(); esd = T.make_eagle_sd()
    single = T.build(hf, esd, 16, 3, 4); single.capture('plain', single.plain_step)
    BANT = tuple(int(x) for x in single.generate(rprompt(5, 20), 12, set(), 'plain')[0][2:6])        # tokens the model really emits
    names = ('st', 'st2', 'outs', 'accT', 'accF', 'c_scores', 'c_tok', 'parents', 'path', 'dst', 'dpos', 'wsl', 'lastidx', 'elim', 'epos')
    for case in ((3, 16, 3, 4, None, False), (2, 12, 4, 3, 0.3, False), (1, 20, 3, 5, None, False), (4, 6, 5, 2, None, False),
                 (3, 16, 3, 4, None, True), (2, 12, 4, 3, 0.3, True), (1, 20, 3, 5, 0.3, True), (4, 6, 5, 2, None, True),
                 (2, 12, 4, 3, 0.6, True, 0.5), (1, 20, 3, 5, 1.0, True, 2.0), (3, 16, 5, 4, 0.8, True, 6.0),       # path-level rule (lam)
                 (3, 16, 3, 4, None, True, None, BANT), (2, 12, 4, 3, 0.6, True, 0.5, BANT)):                        # stop-token ban for users 0, 2
        U, total, depth, tk, relax, fz = case[:6]; lam = case[6] if len(case) > 6 else None
        fast.ACC2 = fz; eng = build_multi(hf, esd, U, total, depth, tk, relax=relax); eng.fuse = fz; eng.lam = lam
        if len(case) > 7: eng.set_ban_tokens(case[7]); eng.ban[::2] = 1          # every other user in "don't stop" mode
        for v_ in eng.uv: v_.lam = lam
        jobs = [rprompt(5, 20) for _ in range(U)]; refs = [single.generate(p, 40, set(), 'plain')[0] + [0] * 40 for p in jobs]
        for u in range(U): eng.prefill_user(u, jobs[u])
        eng.cur = list(range(U)); hook = oracle(eng, refs, jobs); acc = []
        for rnd in range(4):
            st = eng.save(); rs = random.getstate(); res = []
            for ops in (ref_ops, fused):
                eng.load(st); random.setstate(rs); S.use_ops(ops)
                d = eng.draft(); dh = hook(d); eng.verify(*dh); res.append(([x.clone() for x in d], [x.clone() for x in eng._state()]))
            (d1, s1), (d2, s2) = res
            for k, (a, b) in enumerate(zip(d1, d2)): assert torch.equal(a.long(), b.long()), (U, rnd, 'draft output', k)
            for nm, a, b in zip(names, s1, s2):
                if a.dtype.is_floating_point:
                    fin = torch.isfinite(a); assert torch.equal(fin, torch.isfinite(b)) and torch.allclose(a[fin], b[fin], atol=2e-4), (U, rnd, nm)
                else: assert torch.equal(a, b), (U, rnd, nm, a.tolist(), b.tolist())
            acc.append(eng.outs[:, 0].tolist()); print(f'   users {U} round {rnd}: accepted {acc[-1]}', flush=True)
        print(f'M5. fused kernels == reference ops ({U} users, total {total}, depth {depth}, top_k {tk}, relax {relax}, lam {lam}, fused round + acc2 {fz}), 4 rounds: OK', flush=True)
    S.use_ops(ref_ops)
    print('KERNELS ALL OK', flush=True)


if __name__ == '__main__':
    if os.environ.get('MULTI_LIVE') == '1':
        torch.manual_seed(0); random.seed(0)
        with torch.no_grad(): test_live()
        sys.exit(0)
    if os.environ.get('MULTI_KERNELS') == '1':
        torch.manual_seed(0); random.seed(0)
        with torch.no_grad(): test_kernels()
        sys.exit(0)
    torch.manual_seed(0); random.seed(0)
    if os.environ.get('SOLO_TEST_OPS') == 'fused':
        import fast
        fast.FORCE_FUSED = True; fast.PDL = False
        S.use_ops(fast.FastOps(triton_rope=False, fi_norm=False, triton_attn=False, sort_topk=False, fused_tree=True))
        print('ops: fused tree kernels')
    with torch.no_grad(): main(); test_live(); test_ban(); test_pool(); test_long()
