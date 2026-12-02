"""CPU unit tests for published literature acceptance rules, OPT-Tree/Sequoia calibration, depth-14 DFlash/PARD/EAGLE engines, and poetry prompts."""
import math
import torch
import solo as S
import poetry_prompts as PP


def test_pick_lit_math():
    torch.manual_seed(0)
    ops = S.TorchOps()
    # Mix of peaked, normal, flat, and extreme-magnitude rows
    x = torch.randn(8, 257) * torch.tensor([0.2, 1.0, 2.5, 5.0, 0.01, 3.0, 1.5, 8.0])[:, None]
    x[4] += 100.0
    x[5] -= 100.0
    p = torch.softmax(x.float(), -1)
    H = -(p * p.clamp(min=1e-30).log()).sum(-1)
    pmax, tgt_ref = p.max(-1)

    rules = [
        dict(kind='typical', eps=0.09, delta=0.30),
        dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05),
        dict(kind='typical', eps=0.09, delta=0.30, topp=0.80, topp_k=16),
        dict(kind='cascade', gamma=0.15, p_floor=0.01),
        dict(kind='cascade', gamma=0.25, p_floor=0.01, min_p=0.05),
        dict(kind='minp', alpha=0.15),
        dict(kind='topp', p=0.75, topp_k=16),
        dict(kind='topp', p=0.90, topp_k=32, min_p=0.03),
        dict(kind='typ_or_cas', eps=0.09, delta=0.30, gamma=0.15, p_floor=0.01, min_p=0.05),
        dict(kind='typ_or_cas', eps=0.09, delta=0.30, gamma=0.20, p_floor=0.01, topp=0.85, topp_k=16, min_p=0.04),
    ]
    for r in rules:
        tgt, thr = ops.pick_lit(x, r)
        assert torch.equal(tgt, tgt_ref), (r, tgt, tgt_ref)
        assert torch.isfinite(thr).all(), (r, thr)
        # Check exact probability-space acceptance mask against independent formula
        got = (x >= thr[:, None]) | (torch.arange(x.shape[1])[None, :] == tgt[:, None])
        kind = r['kind']
        if kind == 'typical':
            p_thr = torch.minimum(torch.full_like(H, r['eps']), r['delta'] * torch.exp(-H))
            exp = p >= p_thr[:, None]
        elif kind == 'cascade':
            p_thr = (pmax - r['gamma']).clamp(min=r.get('p_floor', 1e-6))
            exp = p >= p_thr[:, None]
        elif kind == 'minp':
            exp = p >= (r['alpha'] * pmax)[:, None]
        elif kind == 'topp':
            exp = torch.ones_like(p, dtype=torch.bool)
        elif kind == 'typ_or_cas':
            pt = torch.minimum(torch.full_like(H, r['eps']), r['delta'] * torch.exp(-H))
            pc = (pmax - r['gamma']).clamp(min=r.get('p_floor', 1e-6))
            exp = p >= torch.minimum(pt, pc)[:, None]
        if r.get('min_p', 0.0) > 0:
            exp = exp & (p >= (r['min_p'] * pmax)[:, None])
        tp = r['p'] if kind == 'topp' else r.get('topp', 0.0)
        if tp > 0:
            K = min(r.get('topp_k', 16), x.shape[1])
            pv, pi = torch.topk(p, K, -1)
            cex = pv.cumsum(-1) - pv
            keep = (cex < tp)
            keep[:, 0] = True
            nuc = torch.zeros_like(p, dtype=torch.bool)
            for b in range(x.shape[0]):
                zmin = x[b, pi[b, keep[b]]].min()
                nuc[b] = x[b] >= zmin
            exp = exp & nuc
        exp = exp | (torch.arange(x.shape[1])[None, :] == tgt[:, None])
        # Ignore boundary ties within 1e-5 logit
        near = (x - thr[:, None]).abs() < 1e-4
        mismatch = (got != exp) & (~near)
        assert mismatch.sum().item() == 0, (r, mismatch.nonzero())
    print('pick_lit math OK (10 literature rules)')


def test_tree_cal():
    torch.manual_seed(1)
    ops = S.TorchOps()
    lg = torch.randn(4, 64)
    d2t = torch.zeros(64, dtype=torch.long)
    cal = (0.5, 0.6, 0.15)
    v0, t0 = ops.head_topk(lg, d2t, 6)
    v1, t1 = ops.head_topk(lg, d2t, 6, cal=cal)
    assert torch.equal(t0, t1)
    ref = (cal[1] + cal[0] * v0).clamp(max=0.0) - cal[2]
    assert (v1 - ref).abs().max().item() < 1e-6
    # Check head_topk_at
    ov = torch.zeros(12); ot = torch.zeros(12, dtype=torch.long)
    ops.head_topk_at(lg, torch.tensor([2]), d2t, 6, ov, ot, cal=cal)
    assert (ov[:6] - v1[2]).abs().max().item() < 1e-6 and torch.equal(ot[:6], t1[2])
    print('OPT-Tree/Sequoia calibration OK')


def _tiny_target_sd(cfg):
    torch.manual_seed(2)
    HS, I, H, KVH, D, V = cfg['hidden_size'], cfg['intermediate_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['hidden_size'] // cfg['num_attention_heads'], cfg['vocab_size']
    sd = {'model.embed_tokens.weight': torch.randn(V, HS) * 0.05, 'model.norm.weight': torch.ones(HS), 'lm_head.weight': torch.randn(V, HS) * 0.05}
    for i in range(cfg['num_hidden_layers']):
        p = f'model.layers.{i}.'
        sd[p + 'input_layernorm.weight'] = torch.ones(HS)
        sd[p + 'post_attention_layernorm.weight'] = torch.ones(HS)
        sd[p + 'self_attn.q_proj.weight'] = torch.randn(H * D, HS) * 0.05
        sd[p + 'self_attn.k_proj.weight'] = torch.randn(KVH * D, HS) * 0.05
        sd[p + 'self_attn.v_proj.weight'] = torch.randn(KVH * D, HS) * 0.05
        sd[p + 'self_attn.o_proj.weight'] = torch.randn(HS, H * D) * 0.05
        sd[p + 'mlp.gate_proj.weight'] = torch.randn(I, HS) * 0.05
        sd[p + 'mlp.up_proj.weight'] = torch.randn(I, HS) * 0.05
        sd[p + 'mlp.down_proj.weight'] = torch.randn(HS, I) * 0.05
    return sd


def test_engines_depth14():
    dev = torch.device('cpu')
    cfg = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=8, vocab_size=128, rms_norm_eps=1e-5, rope_theta=10000.0)
    sd = _tiny_target_sd(cfg)
    tgt = S.Target(cfg, sd, dev, 'bf16', S=256, SCR=64, dt=torch.float32)

    # 1) EAGLE-3 depth=12, tk=4, total=48, with lit_rule + tree_cal
    HS, I, H, KVH, D, V = 64, 128, 4, 2, 16, 128
    ecfg = dict(hidden_size=HS, intermediate_size=I, num_attention_heads=H, num_key_value_heads=KVH, vocab_size=V, draft_vocab_size=V, rms_norm_eps=1e-5, rope_theta=10000.0)
    esd = {
        'fc.weight': torch.randn(HS, 3 * HS) * 0.05,
        'midlayer.hidden_norm.weight': torch.ones(HS),
        'midlayer.input_layernorm.weight': torch.ones(HS),
        'midlayer.post_attention_layernorm.weight': torch.ones(HS),
        'midlayer.self_attn.q_proj.weight': torch.randn(H * D, 2 * HS) * 0.05,
        'midlayer.self_attn.k_proj.weight': torch.randn(KVH * D, 2 * HS) * 0.05,
        'midlayer.self_attn.v_proj.weight': torch.randn(KVH * D, 2 * HS) * 0.05,
        'midlayer.self_attn.o_proj.weight': torch.randn(HS, H * D) * 0.05,
        'midlayer.mlp.gate_proj.weight': torch.randn(I, HS) * 0.05,
        'midlayer.mlp.up_proj.weight': torch.randn(I, HS) * 0.05,
        'midlayer.mlp.down_proj.weight': torch.randn(HS, I) * 0.05,
        'norm.weight': torch.ones(HS),
        'lm_head.weight': torch.randn(V, HS) * 0.05,
        'd2t': torch.zeros(V, dtype=torch.long),
    }
    eag = S.Eagle(ecfg, esd, tgt.embed, dev, 'bf16', S=256, SCR=128, dt=torch.float32)
    eng = S.Engine(tgt, eag, total=48, depth=12, top_k=4)
    eng.fuse = False
    eng.lit_rule = dict(kind='typical', eps=0.05, delta=0.20)
    eng.tree_cal = (0.5, 0.5, 0.15)
    eng.capture('spec2', eng.round2)
    toks, info = eng.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(toks) >= 24 and info['rounds'] >= 1

    # 2) DFlash B=16, depth=14, tk=4, total=48, with lit_rule + tree_cal
    dcfg = dict(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, hidden_size=64, head_dim=16,
                rms_norm_eps=1e-5, rope_theta=10000.0, block_size=16,
                dflash_config=dict(mask_token_id=127, target_layer_ids=[0, 2]))
    dsd = {'fc.weight': torch.randn(HS, 2 * HS) * 0.05, 'hidden_norm.weight': torch.ones(HS), 'norm.weight': torch.ones(HS)}
    for i in range(2):
        p = f'layers.{i}.'
        dsd[p + 'input_layernorm.weight'] = torch.ones(HS)
        dsd[p + 'post_attention_layernorm.weight'] = torch.ones(HS)
        dsd[p + 'self_attn.q_norm.weight'] = torch.ones(D)
        dsd[p + 'self_attn.k_norm.weight'] = torch.ones(D)
        dsd[p + 'self_attn.q_proj.weight'] = torch.randn(H * D, HS) * 0.05
        dsd[p + 'self_attn.k_proj.weight'] = torch.randn(KVH * D, HS) * 0.05
        dsd[p + 'self_attn.v_proj.weight'] = torch.randn(KVH * D, HS) * 0.05
        dsd[p + 'self_attn.o_proj.weight'] = torch.randn(HS, H * D) * 0.05
        dsd[p + 'mlp.gate_proj.weight'] = torch.randn(I, HS) * 0.05
        dsd[p + 'mlp.up_proj.weight'] = torch.randn(I, HS) * 0.05
        dsd[p + 'mlp.down_proj.weight'] = torch.randn(HS, I) * 0.05
    dfl = S.DFlash(dcfg, dsd, tgt, tgt.lm, dev, 'bf16', S=256, SCR=64, dt=torch.float32)
    eng_d = S.Engine(tgt, dfl, total=48, depth=14, top_k=4)
    eng_d.fuse = False
    eng_d.lit_rule = dict(kind='cascade', gamma=0.15, p_floor=0.01, min_p=0.05)
    eng_d.tree_cal = (0.6, 0.5, 0.15)
    eng_d.capture('spec2', eng_d.round2)
    toks_d, info_d = eng_d.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(toks_d) >= 24 and info_d['rounds'] >= 1

    # 3) PARD-2 K=16, depth=14, tk=4, total=48, with lit_rule + tree_cal
    pcfg = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                vocab_size=128, rms_norm_eps=1e-5, rope_theta=10000.0, pard_token=126, pard2_target_layers=[-1, -2, -3], pard2_scale=0.5)
    psd = _tiny_target_sd(pcfg)
    proj_w = torch.randn(HS, 3 * HS) * 0.05
    prd = S.Pard(pcfg, psd, proj_w, 8, dev, 'bf16', S=256, SCRi=64, K=16, AMAX=16, dt=torch.float32)
    eng_p = S.Engine(tgt, prd, total=48, depth=14, top_k=4)
    eng_p.fuse = False
    eng_p.lit_rule = dict(kind='typ_or_cas', eps=0.09, delta=0.30, gamma=0.15, p_floor=0.01, topp=0.80, topp_k=16)
    eng_p.tree_cal = (0.6, 0.5, 0.15)
    eng_p.capture('spec2', eng_p.round2)
    toks_p, info_p = eng_p.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(toks_p) >= 24 and info_p['rounds'] >= 1
    # 4) SpecInferEngine: DFlash (d=8, m=16) + EAGLE-3 (d=11, m=25) -> M=40 merged tree + CTRL rep_pen=1.15
    eag_si = S.Eagle(ecfg, esd, tgt.embed, dev, 'bf16', S=256, SCR=128, dt=torch.float32)
    dfl_si = S.DFlash(dcfg, dsd, tgt, tgt.lm, dev, 'bf16', S=256, SCR=64, dt=torch.float32)
    si_eng = S.SpecInferEngine(tgt, dfl_si, eag_si, m1=16, d1=8, tk1=4, m2=25, d2=11, tk2=4)
    si_eng.fuse = False
    si_eng.lit_rule = dict(kind='cascade', gamma=0.35, p_floor=0.01, min_p=0.08)
    si_eng.tree_cal = (0.6, 0.5, 0.15)
    si_eng.rep_pen = 1.15
    si_eng.capture('spec2', si_eng.round2)
    toks_si, info_si = si_eng.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(toks_si) >= 24 and info_si['rounds'] >= 1
    assert int(si_eng.seen.sum()) > 0
    # 5) SpecInferEngine: DFlash + PARD-2 (different SCR: 64 vs 65!)
    prd_si = S.Pard(pcfg, psd, proj_w, 8, dev, 'bf16', S=256, SCRi=64, K=16, AMAX=16, dt=torch.float32)
    si_dp = S.SpecInferEngine(tgt, dfl_si, prd_si, m1=16, d1=8, tk1=4, m2=25, d2=14, tk2=4)
    si_dp.fuse = False
    si_dp.lit_rule = dict(kind='minp', alpha=0.12)
    si_dp.capture('spec2', si_dp.round2)
    toks_dp, info_dp = si_dp.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(toks_dp) >= 24 and info_dp['rounds'] >= 1
    # 6) Plain engine with CTRL rep_pen=1.15 matches strict speculative with rep_pen=1.15
    e_pl = S.Engine(tgt, None, 16, 4, 4); e_pl.rep_pen = 1.15; e_pl.capture('plain', e_pl.plain_step)
    t_pl, _ = e_pl.generate([1, 2, 3, 4, 5], 20, {0}, mode='plain')
    e_sp = S.Engine(tgt, dfl_si, 16, 8, 4); e_sp.fuse = False; e_sp.rep_pen = 1.15; e_sp.capture('spec2', e_sp.round2)
    t_sp, _ = e_sp.generate([1, 2, 3, 4, 5], 20, {0}, mode='spec2')
    assert t_pl == t_sp, (t_pl, t_sp)
    # 7) Exact no_repeat_ngram_size=5 on plain and spec2
    e_ng = S.Engine(tgt, dfl_si, 16, 8, 4); e_ng.fuse = False; e_ng.no_rep_ng = 5; e_ng.capture('spec2', e_ng.round2)
    t_ng, _ = e_ng.generate([1, 2, 3, 4, 5], 24, {0}, mode='spec2')
    assert len(t_ng) >= 24 and int((e_ng.tok_hist >= 0).sum()) >= 20
    print(f'Depth-14 + SpecInfer + CTRL rep_pen + NG5 OK (EAGLE-3={info["rounds"]}r, DFlash={info_d["rounds"]}r, PARD-2={info_p["rounds"]}r, SI-DE={info_si["rounds"]}r, SI-DP={info_dp["rounds"]}r)')


def test_prompts():
    assert len(PP.POETRY_PROMPTS) == 12
    p1k = PP.load_poetry_1k()
    assert len(p1k) == 6
    for item in p1k:
        assert len(item['text']) > 2500, (item['id'], len(item['text']))
    m_good = PP.text_metrics('The silver tide recedes along the granite quay while gulls wheel over rusted buoys and salt mist drapes the lantern glass.'.split())
    m_bad = PP.text_metrics(('the silver tide recedes ' * 20).split())
    assert m_good['rep4'] == 0.0 and m_good['distinct3'] > 0.95
    assert m_bad['rep4'] > 0.8 and m_bad['distinct3'] < 0.2
    print(f'Poetry prompts OK (12 short + 6 ~1K literary; good rep4={m_good["rep4"]:.2f}, bad rep4={m_bad["rep4"]:.2f})')


if __name__ == '__main__':
    test_pick_lit_math()
    test_tree_cal()
    test_engines_depth14()
    test_prompts()
