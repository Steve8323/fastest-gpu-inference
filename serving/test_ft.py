"""CPU checks of ft_head.HeadFT against the engine's reference head (tiny random models, no quantization):
 F1. pass 1 (accepted rows, true target features) == Eagle.layer + head on a prompt.
 F2. passes 2..5 (tree rows on the head's own outputs) reproduce the engine's drafted chain (top-1 token of each level).
 F3. a few optimisation steps reduce the loss; export() round-trips into an Eagle that gives the same logits.
Run: ~/leav-draft/.venv/bin/python test_ft.py"""
import random, torch
import solo as S, test_cpu as T, ft_head as FT

cfg, dev = T.cfg, T.dev
torch.manual_seed(0); random.seed(0)
hf = T.make_target(); esd = T.make_eagle_sd()
ecfg = {k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}


def feats_of(eng, ids):
    t = eng.t; N = len(ids); x = torch.tensor(ids); pos = torch.arange(N)
    logits, feats = t.fwd(x, pos, slice(t.SCR, t.SCR + N), (pos, None, t.SCR), None, feats=eng.feat_layers)
    return x, pos, feats.permute(1, 0, 2).reshape(N, -1)


with torch.no_grad():
    eng = T.build(hf, esd, 5, 4, 1); e = eng.e
    m = FT.HeadFT(esd, eng.t.embed, ecfg, dev, quant=False, maxpos=256)
    worst = 0.0
    for trial in range(4):
        ids = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(6, 30))]; N = len(ids)
        x, pos, f3 = feats_of(eng, ids)
        p1 = pos[:-1].contiguous()
        out = e.layer(x[1:], e.hid(f3[:-1]), p1, slice(e.SCR, e.SCR + N - 1), (p1, None, e.SCR), None); lg = e.head(out).float()
        mine = m(x[1:][None], f3[:-1][None], 1)[0]
        d = float((mine[0][0] - lg).abs().max()); do = float((mine[1][0] - out.float()).abs().max()); worst = max(worst, d, do)
        assert d < 2e-3 and do < 2e-3, (trial, d, do)
    print(f'F1. pass 1 == engine head on accepted rows (4 prompts; worst abs difference {worst:.2e}): OK')
    ok = 0; tot = 0
    for trial in range(6):
        ids = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(6, 30))]; N = len(ids)
        eng.prefill(ids); tree, par = eng.draft(); tree = [int(v) for v in tree]          # [root, c1, c2, c3, c4] (top_k 1: a chain)
        assert [int(v) for v in par] == [0, 0, 1, 2, 3], par
        x, pos, f3 = feats_of(eng, ids)
        seq = torch.tensor(ids + tree); R = N + 3                                           # rows p = 0..N+2
        tok_in = seq[1:R + 1][None]; f = torch.zeros(1, R, f3.shape[1]); f[0, :N] = f3
        res = m(tok_in, f, 4)
        for j in range(4):
            idx = int(res[j][0][0, N - 1 + j].argmax()); tk_ = idx + int(e.d2t[idx]); tot += 1; ok += int(tk_ == tree[1 + j])
            assert tk_ == tree[1 + j], (trial, j, tk_, tree)
    print(f'F2. passes 1..4 reproduce the engine\'s drafted chain ({ok}/{tot} tokens over 6 prompts): OK')

# F3: training mechanics + export
torch.manual_seed(1)
eng = T.build(hf, esd, 5, 4, 1)
seqs = []
with torch.no_grad():
    for _ in range(24):
        ids = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(20, 60))]
        x, pos, f3 = feats_of(eng, ids); seqs.append(dict(ids=x, f3=f3, n0=5))
m = FT.HeadFT(esd, eng.t.embed, ecfg, dev, quant=True, gx=dict(fc=40.0, qkv=40.0, o=40.0, gu=40.0, down=40.0, lm=40.0), maxpos=256)
t2d = FT.t2d_map(esd['d2t'], cfg['vocab_size'])
for sq in seqs:        # synthetic soft targets: the label plus 3 other tokens
    g = len(sq['ids']) - sq['n0']; ti = torch.randint(3, cfg['vocab_size'], (g + 1, 4)); ti[:g, 0] = sq['ids'][sq['n0']:]; sq['ti'] = ti; sq['tv'] = torch.tensor([3.0, 1.0, 0.5, 0.0]).repeat(g + 1, 1)
hist = FT.train(m, seqs, t2d, dev, K=3, Tmax=64, max_tok=200, lr=2e-3, budget_s=30.0, max_steps=40, kd=0.7, keep_best=True, eval_every=10)
b, a = hist['val_before'], hist['val_after']
print('   val NLL by pass before', b['nll'], 'after', a['nll'], 'steps', hist['steps'])
m2 = FT.HeadFT(esd, eng.t.embed, ecfg, dev, quant=True, gx=m.gx, maxpos=256)
tr = [s for s in seqs]
with torch.no_grad():
    bt = FT.batches(tr, 200, 64, False); e0 = FT.evaluate(m2, tr, bt, 64, t2d, 3, dev); e1 = FT.evaluate(m, tr, bt, 64, t2d, 3, dev)
assert all(x1 < x0 for x0, x1 in zip(e0['nll'], e1['nll'])), (e0, e1)
new = m.export(esd)
with torch.no_grad():
    eng2 = T.build(hf, new, 5, 4, 1); m3 = FT.HeadFT(new, eng2.t.embed, ecfg, dev, quant=False, maxpos=256); m.quant = False
    x, pos, f3 = seqs[0]['ids'], None, seqs[0]['f3']
    d = float((m(x[1:][None], f3[:-1][None], 2)[1][0] - m3(x[1:][None], f3[:-1][None], 2)[1][0]).abs().max())
    assert d < 1e-4, d
print(f'F3. training lowers the NLL on its own data at every pass ({e0["nll"]} -> {e1["nll"]}); export round-trips (diff {d:.1e}): OK')
print('FT ALL OK')

# F4: the long-sequence path (context rows = keys only, recent-key window) == the full forward on the same rows; mixed short/long training runs
torch.manual_seed(2)
with torch.no_grad():
    m = FT.HeadFT(esd, eng.t.embed, ecfg, dev, quant=True, gx=dict(fc=40.0, qkv=40.0, o=40.0, gu=40.0, down=40.0, lm=40.0), maxpos=256); worst = 0.0
    for B, T, q0, win, K in ((2, 40, 22, 16, 4), (1, 50, 30, 0, 3), (3, 36, 9, 12, 5)):
        tok = torch.randint(3, cfg['vocab_size'], (B, T)); f3 = torch.randn(B, T, seqs[0]['f3'].shape[1]) * 0.5
        full = m(tok, f3, K, None, win=win); ctx = m(tok, f3, K, None, win=win, q0=q0)
        for j in range(K):          # pass j is valid from row q0 + j - 1 on (earlier rows would need a parent below q0)
            a, b = full[j][0][:, q0 + j:], ctx[j][0][:, j:]; d = float((a - b).abs().max()); worst = max(worst, d); assert d < 2e-3, (B, T, q0, win, j, d)
        mask = torch.zeros(B, T, dtype=torch.bool); mask[:, q0 + K:] = True
        r1 = m(tok, f3, K, [mask] * K, win=win); r2 = m(tok, f3, K, [mask[:, q0:]] * K, win=win, q0=q0)
        for j in range(K): assert float((r1[j][0] - r2[j][0]).abs().max()) < 2e-3
print(f'F4. long-sequence path == full forward on its rows (3 shapes, with and without the key window; worst abs difference {worst:.2e}): OK')
torch.manual_seed(3); WC = 24; lseqs = []
with torch.no_grad():
    for _ in range(10):
        ids = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(40, 60))]; n0 = random.randrange(WC + 2, len(ids) - 8)
        x, pos, f3 = feats_of(eng, ids); lo = n0 - WC; g = len(ids) - n0
        ti = torch.randint(3, cfg['vocab_size'], (g + 1, 4)); ti[:g, 0] = x[n0:]
        lseqs.append(dict(ids=x[lo:].clone(), f3=f3[lo:].clone(), n0=WC, ti=ti, tv=torch.tensor([3.0, 1.0, 0.5, 0.0]).repeat(g + 1, 1), long=True))
m = FT.HeadFT(esd, eng.t.embed, ecfg, dev, quant=True, gx=dict(fc=40.0, qkv=40.0, o=40.0, gu=40.0, down=40.0, lm=40.0), maxpos=256)
hist = FT.train(m, seqs + lseqs, t2d, dev, K=3, Tmax=64, max_tok=200, lr=2e-3, budget_s=40.0, max_steps=40, kd=0.7, keep_best=True, eval_every=10, long=dict(win=16, bs=3))
vb, va = hist['val_before'], hist['val_after']
assert hist['steps_long'] > 0 and 'long' in va and va['obj_sum'] < vb['obj_sum'], (hist['steps_long'], vb, va)
print(f"F5. mixed short + long-context training: {hist['steps']} steps ({hist['steps_long']} long), held-out objective {vb['obj_sum']} -> {va['obj_sum']} (long part {vb['long']['obj']} -> {va['long']['obj']}): OK")
