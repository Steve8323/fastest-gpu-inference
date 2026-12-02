"""CPU checks (float32, tiny random models):
 1. Target plain decoding == HuggingFace LlamaForCausalLM greedy generate.
 2. draft() tree (tokens, ancestor mask, depths) == the official EAGLE-3 code (cnets.Model.topK_genrate), first round and
    later rounds (official stable_kv path).
 3. Speculative decoding == plain decoding, token for token, with drafts made partly correct by an oracle hook
    (random weights never guess right on their own), across many accept lengths.
Run: ~/leav-draft/.venv/bin/python test_cpu.py <path to EAGLE repo eagle/model files>"""
import sys, random
import torch
import solo as S

EAGLE_SRC = sys.argv[1] if len(sys.argv) > 1 else None
torch.manual_seed(0); random.seed(0)
DT = torch.float32; dev = torch.device('cpu')
cfg = dict(num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, hidden_size=64, intermediate_size=128,
           vocab_size=320, rms_norm_eps=1e-5, rope_theta=500000.0,
           rope_scaling=dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=16))
DV = 96           # draft vocabulary


def make_target():
    from transformers import LlamaConfig, LlamaForCausalLM
    c = LlamaConfig(**cfg, max_position_embeddings=512, tie_word_embeddings=False, attention_dropout=0.0, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    m = LlamaForCausalLM(c).eval().float()
    for p in m.parameters(): torch.nn.init.normal_(p, std=0.08) if p.dim() > 1 else torch.nn.init.normal_(p, mean=1.0, std=0.05)
    return m


def make_eagle_sd():
    H, I = cfg['hidden_size'], cfg['intermediate_size']; KD = H // cfg['num_attention_heads'] * cfg['num_key_value_heads']
    r = lambda *s: torch.randn(*s) * 0.08
    n = lambda: 1.0 + torch.randn(H) * 0.05
    d2t = torch.sort(torch.randperm(cfg['vocab_size'])[:DV]).values - torch.arange(DV)
    return {'fc.weight': r(H, 3 * H), 'norm.weight': n(), 'lm_head.weight': r(DV, H), 'd2t': d2t, 't2d': torch.zeros(cfg['vocab_size'], dtype=torch.bool),
            'midlayer.input_layernorm.weight': n(), 'midlayer.hidden_norm.weight': n(), 'midlayer.post_attention_layernorm.weight': n(),
            'midlayer.self_attn.q_proj.weight': r(H, 2 * H), 'midlayer.self_attn.k_proj.weight': r(KD, 2 * H), 'midlayer.self_attn.v_proj.weight': r(KD, 2 * H),
            'midlayer.self_attn.o_proj.weight': r(H, H), 'midlayer.mlp.gate_proj.weight': r(I, H), 'midlayer.mlp.up_proj.weight': r(I, H),
            'midlayer.mlp.down_proj.weight': r(H, I)}


def build(hf, esd, total, depth, tk, fmt='bf16'):
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    t = S.Target(cfg, sd, dev, fmt, S=256, SCR=max(64, total), dt=DT)
    e = S.Eagle({k: v for k, v in dict(cfg, rope_theta=10000.0).items() if k != 'rope_scaling'}, esd, t.embed, dev, 'bf16', S=256, SCR=max(64, depth * tk), dt=DT)
    return S.Engine(t, e, total, depth, tk)


def test_plain(hf, esd):
    eng = build(hf, esd, 16, 3, 4); eng.capture('plain', eng.plain_step)
    for trial in range(4):
        prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(3, 40))]
        ref = hf.generate(torch.tensor([prompt]), max_new_tokens=40, do_sample=False, eos_token_id=None, pad_token_id=0)[0, len(prompt):].tolist()
        got, _ = eng.generate(prompt, 40, set(), 'plain')
        assert got == ref, (trial, got, ref)
    print('1. plain == HF greedy: OK')


def test_tree(hf, esd):
    if EAGLE_SRC is None: print('2. SKIPPED (no EAGLE source path)'); return
    sys.path.insert(0, EAGLE_SRC)
    import cnets
    from configs import EConfig
    for total, depth, tk in ((60, 7, 10), (24, 4, 6), (33, 5, 8)):
        ec = EConfig(vocab_size=cfg['vocab_size'], hidden_size=cfg['hidden_size'], intermediate_size=cfg['intermediate_size'], num_hidden_layers=1,
                     num_attention_heads=cfg['num_attention_heads'], num_key_value_heads=cfg['num_key_value_heads'], rms_norm_eps=cfg['rms_norm_eps'],
                     pad_token_id=0, draft_vocab_size=DV)
        ec.rope_scaling = None; assert not hasattr(ec, 'rope_theta') or ec.rope_theta in (None, 10000, 10000.0), ec.rope_theta
        om = cnets.Model(ec, load_emb=False, total_tokens=total, depth=depth, top_k=tk).float().eval()
        missing = om.load_state_dict(esd, strict=False); assert set(missing.missing_keys) == {'embed_tokens.weight'}, missing
        om.embed_tokens.weight.data = hf.model.embed_tokens.weight.data.clone(); om.init_tree()
        eng = build(hf, esd, total, depth, tk)
        prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(21)]
        eng.prefill(prompt)
        # features of every prompt position, straight from HF hidden states (inputs of layers 2, L/2, L-3)
        hs = hf(torch.tensor([prompt]), output_hidden_states=True).hidden_states
        f3 = torch.cat([hs[i] for i in eng.t.feat_layers], -1)                      # [1, N, 3H]
        seq = prompt + [int(eng.root)]
        for rnd in range(4):
            ids, par = eng.draft()
            dt_, ri, tmask, tpos = om.topK_genrate(f3, torch.tensor([seq]), None, None)
            anc = eng.eyeM.clone(); anc[eng.arM, par] = 1.0
            for _ in range(eng.sq): anc = (anc @ anc).clamp_(max=1.0)
            assert ids.tolist() == dt_[0].tolist(), (rnd, ids.tolist(), dt_[0].tolist())
            assert torch.equal(anc, tmask[0, 0]), rnd
            assert torch.equal(anc.sum(1).long() - 1, tpos), rnd
            # commit a random root-to-node path as "accepted" in BOTH implementations (teacher forcing with arbitrary tokens)
            node = random.randrange(total); path = [node]
            while path[-1] != 0: path.append(int(par[path[-1]]))
            path = path[::-1]; a = len(path) - 1
            acc = [int(ids[i]) for i in path]; new_root = random.randrange(3, cfg['vocab_size'])
            seq2 = seq[:-1] + acc + [new_root]
            hs = hf(torch.tensor([seq2[:-1]]), output_hidden_states=True).hidden_states
            f_all = torch.cat([hs[i] for i in eng.t.feat_layers], -1)
            f3 = f_all[:, len(seq) - 1:]                                            # features of the a+1 newly committed positions
            eng.accF.zero_(); eng.accF[:a + 1] = f3[0]; eng.accT.fill_(new_root)
            for d in range(a): eng.accT[d] = acc[d + 1]
            eng.A.fill_(a + 1); eng.n.add_(a + 1); eng.root.fill_(new_root); seq = seq2
        print(f'2. tree == official EAGLE-3 (total {total}, depth {depth}, top_k {tk}): OK')


def paths(ids, par):
    """multiset of root-to-node token paths"""
    out = []
    for i in range(len(ids)):
        p = [i]
        while p[-1] != 0: p.append(int(par[p[-1]]))
        out.append(tuple(int(ids[j]) for j in p[::-1]))
    return sorted(out)


def test_tree2(hf, esd):
    """fused-round tree (score order) == reference tree (index order), as sets of token paths; same chains A/depths."""
    import os
    for total, depth, tk in (((24, 4, 6),) if os.environ.get('SOLO_QUICK') == '1' else ((60, 7, 10), (24, 4, 6), (33, 5, 8))):
        eng = build(hf, esd, total, depth, tk)
        prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(19)]
        eng.prefill(prompt)
        for rnd in range(3):
            st = eng.save(); ids, par = eng.draft(); eng.load(st)
            ids2, par2, A, pos, lim, dpt = eng.draft2()
            assert paths(ids, par) == paths(ids2, par2), rnd
            for i in range(total):
                ch = [i]
                while ch[-1] != 0: ch.append(int(par2[ch[-1]]))
                assert A[i].tolist() == (ch + [0] * eng.NAT)[:eng.NAT] and int(dpt[i]) == len(ch) - 1 and int(pos[i]) == int(eng.n) + len(ch) - 1
            eng.verify2(ids2, par2, A, pos, lim, dpt, eng.outs[0])
        print(f'2b. fused-round tree == reference tree (total {total}, depth {depth}, top_k {tk}): OK')


cfg_s = dict(cfg, num_hidden_layers=4, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)


def make_small():
    from transformers import LlamaConfig, LlamaForCausalLM
    c = LlamaConfig(**cfg_s, max_position_embeddings=512, tie_word_embeddings=True, attention_dropout=0.0, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    m = LlamaForCausalLM(c).eval().float()
    for p in m.parameters(): torch.nn.init.normal_(p, std=0.15) if p.dim() > 1 else torch.nn.init.normal_(p, mean=1.0, std=0.05)
    return m


def build_small(hf, hs, total, depth, tk):
    sd = {k: v.detach() for k, v in hf.state_dict().items()}; ssd = {k: v.detach() for k, v in hs.state_dict().items() if k != 'lm_head.weight'}
    t = S.Target(cfg, sd, dev, 'bf16', S=256, SCR=max(64, total), dt=DT)
    e = S.Small(cfg_s, ssd, dev, 'bf16', S=256, SCRi=64, dt=DT)
    return S.Engine(t, e, total, depth, tk)


def test_small(hf):
    """small-model drafter: every tree node is one of the small model's top-k next tokens after its parent's path
    (checked against HuggingFace, over several committed rounds); speculative output == plain."""
    hs = make_small()
    for total, depth, tk in ((24, 5, 4), (40, 9, 4), (48, 6, 8)):
        eng = build_small(hf, hs, total, depth, tk)
        prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(15)]
        eng.prefill(prompt); seq = list(prompt)
        for rnd in range(4):
            ids, par, A, pos, lim, dpt = eng.draft2()
            for i in range(1, total):
                ch = [i]
                while ch[-1] != 0: ch.append(int(par[ch[-1]]))
                ctx = seq + [int(ids[j]) for j in ch[::-1][:-1]]          # prompt/committed + root + ... + parent
                top = hs(torch.tensor([ctx])).logits[0, -1].topk(tk).indices.tolist()
                assert int(ids[i]) in top, (rnd, i, int(ids[i]), top)
            eng.verify2(ids, par, A, pos, lim, dpt, eng.outs[0])
            o = eng.outs[0].tolist(); seq += o[1:1 + o[0]]
        eng.capture('plain', eng.plain_step); eng.capture('spec2', eng.round2)
        state = {}; orig = eng.draft2

        def hooked():
            res = orig(); ids, par = res[0].clone(), res[1]
            ref, pos0 = state['ref'], int(eng.n) - state['N']
            kids = {}
            for i in range(1, total): kids.setdefault(int(par[i]), []).append(i)
            cur, d, want = 0, 0, random.randrange(0, depth + 2)
            while cur in kids and d < want and pos0 + d + 1 < len(ref):
                tru = ref[pos0 + d + 1]; hit = [c for c in kids[cur] if int(ids[c]) == tru]
                c = hit[0] if hit else random.choice(kids[cur]); ids[c] = tru; cur = c; d += 1
            return (ids,) + tuple(res[1:])
        for use_hook in (False, True):
            eng.draft2 = hooked if use_hook else orig; eng.capture('spec2', eng.round2); tr = tn = 0
            for trial in range(4):
                prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(3, 40))]
                ref, _ = eng.generate(prompt, 60, set(), 'plain'); state.update(ref=ref + [0] * 40, N=len(prompt))
                got, info = eng.generate(prompt, 60, set(), 'spec2'); assert got == ref, (use_hook, trial, got, ref)
                tr += info['rounds']; tn += len(got)
        print(f'4. small-model drafter (total {total}, depth {depth}, top_k {tk}): tree == HF top-k, spec2 == plain, {tn / tr:.2f} tokens/round with oracle: OK')


def test_sampling(hf, esd):
    """coupled Gumbel sampling: speculative output == plain sampled output for the same seed (both drafters); the sample
    depends on the seed and differs from greedy; empirical token frequencies of pick() match the warped distribution."""
    samp = (0.7, 20, 0.8, 1234)
    hs = make_small()
    for nm, eng in (('draft head', build(hf, esd, 40, 5, 8)), ('small model', build_small(hf, hs, 40, 5, 8))):
        eng.samp = samp; eng.capture('plain', eng.plain_step); eng.capture('spec2', eng.round2)
        state = {}; orig = eng.draft2

        def hooked():
            res = orig(); ids, par = res[0].clone(), res[1]
            ref, pos0 = state['ref'], int(eng.n) - state['N']; kids = {}
            for i in range(1, eng.total): kids.setdefault(int(par[i]), []).append(i)
            cur, d, want = 0, 0, random.randrange(0, eng.depth + 2)
            while cur in kids and d < want and pos0 + d + 1 < len(ref):
                tru = ref[pos0 + d + 1]; hit = [c for c in kids[cur] if int(ids[c]) == tru]
                c = hit[0] if hit else random.choice(kids[cur]); ids[c] = tru; cur = c; d += 1
            return (ids,) + tuple(res[1:])
        outs = []
        for use_hook in (False, True):
            eng.draft2 = hooked if use_hook else orig; eng.capture('spec2', eng.round2)
            for trial in range(3):
                prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(3, 30))]
                ref, _ = eng.generate(prompt, 50, set(), 'plain'); state.update(ref=ref + [0] * 40, N=len(prompt))
                got, _ = eng.generate(prompt, 50, set(), 'spec2'); assert got == ref, (nm, use_hook, trial, got, ref)
                outs.append((prompt, ref))
        prompt, ref = outs[0]
        eng.samp = None; eng.capture('plain', eng.plain_step); g = eng.generate(prompt, 50, set(), 'plain')[0]
        eng.samp = (0.7, 20, 0.8, 99); eng.capture('plain', eng.plain_step); o2 = eng.generate(prompt, 50, set(), 'plain')[0]
        assert g != ref and o2 != ref, 'sampling did not change the output'
        print(f'5. coupled sampling, {nm} drafter: spec2 == plain sampled output: OK')
    lg = torch.randn(1, cfg['vocab_size']) * 2; _, idx = torch.topk(lg[0], 20); p = torch.softmax(lg[0][idx] / 0.7, -1)
    c = p.cumsum(-1); p = p * ((c - p) < 0.8); p = p / p.sum()
    N = 20000; draws = S.OPS.pick(lg.expand(N, -1), torch.arange(N), (0.7, 20, 0.8, 7))
    freq = torch.stack([(draws == t).float().mean() for t in idx]); assert float((freq - p).abs().max()) < 0.015, (freq, p)
    print(f'5b. pick() frequencies match the warped distribution (max abs error {float((freq - p).abs().max()):.4f} over {N} draws): OK')


def test_dflash(hf):
    """DFlash port == the official z-lab DFlashDraftModel (tiny random weights): normed block hidden states after the first
    block and after a committed round (context crop / positions), then speculative output == plain with the DFlash tree."""
    import types, importlib
    if 'datasets' not in sys.modules:
        try: import datasets  # noqa
        except Exception:
            m = types.ModuleType('datasets'); m.load_dataset = m.Features = m.Sequence = m.Value = None; sys.modules['datasets'] = m
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
    try:
        zd = importlib.import_module('zlab.dflash'); from transformers import DynamicCache
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Config
    except Exception as ex:
        print('6. SKIPPED official DFlash comparison:', repr(ex)[:200]); zd = None
    B = 6; ids_t = [1, 3, 5]
    dcfg = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=cfg['vocab_size'],
                rms_norm_eps=1e-6, rope_theta=1000000.0, block_size=B, dflash_config={'mask_token_id': 5, 'target_layer_ids': ids_t}, num_target_layers=8)
    sd = {k: v.detach() for k, v in hf.state_dict().items()}
    if zd is not None:
        qc = Qwen3Config(**dcfg, layer_types=['full_attention'] * 3, max_position_embeddings=512, attention_dropout=0.0)
        om = zd.DFlashDraftModel(qc).eval().float()
        for p_ in om.parameters(): torch.nn.init.normal_(p_, std=0.1) if p_.dim() > 1 else torch.nn.init.normal_(p_, mean=1.0, std=0.05)
        dsd = {k: v.detach() for k, v in om.state_dict().items()}
    else:
        g_ = lambda *s_: torch.randn(*s_) * 0.1; n_ = lambda k_: 1.0 + torch.randn(k_) * 0.05
        dsd = {'fc.weight': g_(64, 192), 'hidden_norm.weight': n_(64), 'norm.weight': n_(64)}
        for i in range(3):
            p_ = f'layers.{i}.'
            dsd.update({p_ + 'input_layernorm.weight': n_(64), p_ + 'post_attention_layernorm.weight': n_(64), p_ + 'self_attn.q_norm.weight': n_(16), p_ + 'self_attn.k_norm.weight': n_(16),
                        p_ + 'self_attn.q_proj.weight': g_(64, 64), p_ + 'self_attn.k_proj.weight': g_(32, 64), p_ + 'self_attn.v_proj.weight': g_(32, 64), p_ + 'self_attn.o_proj.weight': g_(64, 64),
                        p_ + 'mlp.gate_proj.weight': g_(96, 64), p_ + 'mlp.up_proj.weight': g_(96, 64), p_ + 'mlp.down_proj.weight': g_(64, 96)})

    def mk(total, depth, tk):
        t = S.Target(cfg, sd, dev, 'bf16', S=256, SCR=64, dt=DT)
        e = S.DFlash(dcfg, dsd, t, S.Lin(t.lm.w, 'bf16', ('d', 'lm')), dev, 'bf16', S=256, SCR=64, dt=DT)
        return S.Engine(t, e, total, depth, tk)
    eng = mk(24, B - 2, 4); e = eng.e
    if zd is not None:
        prompt = [1] + [random.randrange(6, cfg['vocab_size']) for _ in range(13)]; N = len(prompt)
        eng.prefill(prompt); root = int(eng.root)
        feats = lambda seq: torch.cat([hf(torch.tensor([seq]), output_hidden_states=True).hidden_states[i + 1] for i in ids_t], -1)
        emb = hf.model.embed_tokens; past = DynamicCache()
        blk = torch.tensor([[root] + [5] * (B - 1)])
        o1 = om(target_hidden=feats(prompt), noise_embedding=emb(blk), position_ids=torch.arange(0, N + B)[None], past_key_values=past, use_cache=True, is_causal=False)[0]
        past.crop(N)
        e.ctx(eng.accF, eng.dpos, eng.wsl); e.block(eng.root, eng.n)
        mine = S.OPS.rmsnorm(e.last_h, e.norm, e.eps)
        assert torch.allclose(mine, o1, atol=2e-4), float((mine - o1).abs().max())
        # commit a = 2 arbitrary tokens after the root, new root r2 (teacher forcing in both implementations)
        acc = [root, 77, 91]; r2 = 123; seq2 = prompt + acc; a = len(acc) - 1
        f2 = feats(seq2)[0, N:]
        eng.accF.zero_(); eng.accF[:a + 1] = f2
        dd = torch.arange(eng.AMAX); pm = dd <= a
        eng.dpos.copy_(torch.where(pm, N + dd, torch.full_like(dd, N + a))); eng.wsl.copy_(torch.where(pm, e.SCR + N + dd, torch.full_like(dd, e.trash)))
        eng.n.fill_(N + a + 1); eng.root.fill_(r2)
        o2 = om(target_hidden=f2[None], noise_embedding=emb(torch.tensor([[r2] + [5] * (B - 1)])), position_ids=torch.arange(N, N + a + 1 + B)[None],
                past_key_values=past, use_cache=True, is_causal=False)[0]
        e.ctx(eng.accF, eng.dpos, eng.wsl); e.block(eng.root, eng.n)
        mine2 = S.OPS.rmsnorm(e.last_h, e.norm, e.eps)
        assert torch.allclose(mine2, o2, atol=2e-4), float((mine2 - o2).abs().max())
        print('6. DFlash block == official DFlashDraftModel (first block and after a committed round): OK')
    for total, depth, tk, samp in ((24, B - 2, 4, None), (16, 3, 5, None), (24, B - 2, 4, (0.7, 20, 0.8, 5))):
        eng = mk(total, depth, tk); eng.samp = samp
        eng.capture('plain', eng.plain_step); state = {}; orig = eng.draft3

        def hooked():
            res = orig(); ids, par = res[0].clone(), res[1]
            ref, pos0 = state['ref'], int(eng.n) - state['N']; kids = {}
            for i in range(1, eng.total): kids.setdefault(int(par[i]), []).append(i)
            cur, d, want = 0, 0, random.randrange(0, eng.depth + 2)
            while cur in kids and d < want and pos0 + d + 1 < len(ref):
                tru = ref[pos0 + d + 1]; hit = [c for c in kids[cur] if int(ids[c]) == tru]
                c = hit[0] if hit else random.choice(kids[cur]); ids[c] = tru; cur = c; d += 1
            return (ids,) + tuple(res[1:])
        tr = tn = 0
        for use_hook in (False, True):
            eng.draft3 = hooked if use_hook else orig; eng.capture('spec2', eng.round2)
            for trial in range(3):
                prompt = [1] + [random.randrange(6, cfg['vocab_size']) for _ in range(random.randrange(3, 30))]
                ref, _ = eng.generate(prompt, 50, set(), 'plain'); state.update(ref=ref + [0] * 40, N=len(prompt))
                got, info = eng.generate(prompt, 50, set(), 'spec2'); assert got == ref, (use_hook, trial, got, ref)
                if use_hook: tr += info['rounds']; tn += len(got)
        print(f'6b. DFlash tree (total {total}, depth {depth}, top_k {tk}, sampling {samp is not None}): spec2 == plain, {tn / tr:.2f} tokens/round with oracle: OK')


def test_pard(hf):
    """PARD-2 port == the reference formulation (HF model on inputs_embeds = embed + scale * proj(shifted target features),
    real tokens followed by K-1 pard tokens) for the first round and after a committed round; then spec2 == plain."""
    hs = make_small(); K = 6; scale = 0.5; tl = [-1, -3, -5]; pard_tok = 7
    pcfg = dict(cfg_s, pard2_target_layers=tl, pard2_scale=scale, pard_token=pard_tok)
    Wp = torch.randn(cfg_s['hidden_size'], 3 * cfg['hidden_size']) * 0.1
    sd = {k: v.detach() for k, v in hf.state_dict().items()}; ssd = {k: v.detach() for k, v in hs.state_dict().items() if k != 'lm_head.weight'}

    def mk(total, depth, tk):
        t = S.Target(cfg, sd, dev, 'bf16', S=256, SCR=64, dt=DT)
        e = S.Pard(pcfg, ssd, Wp, cfg['num_hidden_layers'], dev, 'bf16', 256, 64, K, depth + 2, dt=DT)
        return S.Engine(t, e, total, depth, tk)

    def ref_logits(seq):
        """seq = all real tokens up to and including the last known one; returns logits of the last K positions."""
        hsd = hf(torch.tensor([seq]), output_hidden_states=True).hidden_states
        tf = torch.cat([hsd[i] for i in tl], -1)                               # features of every position (checkpoint order)
        tf = torch.cat([tf[:, :1] * 0, tf[:, :-1]], 1)                          # token p is paired with the features of p-1
        tf = torch.cat([tf] + [tf[:, -1:]] * (K - 1), 1)
        ids = torch.tensor([seq + [pard_tok] * (K - 1)])
        emb = hs.get_input_embeddings()(ids) + (tf @ Wp.t()) * scale
        return hs(inputs_embeds=emb).logits[0, -K:]
    eng = mk(24, K - 1, 4); e = eng.e
    prompt = [1] + [random.randrange(8, cfg['vocab_size']) for _ in range(12)]
    eng.prefill(prompt); seq = prompt + [int(eng.root)]
    for rnd in range(3):
        mine = e.round_rows(eng.accT, eng.accF, eng.dpos, eng.wsl, eng.lastidx, eng.n)
        r = ref_logits(seq)
        assert torch.allclose(mine, r, atol=3e-4), (rnd, float((mine - r).abs().max()))
        res = eng.draft4(); eng.verify2(*res, eng.outs[0]); o = eng.outs[0].tolist()
        seq = seq + o[2:1 + o[0]] + [int(eng.root)]                                 # accepted drafts (after the old root) + new root
    print('7. PARD-2 pass == reference formulation over 3 rounds: OK')
    for total, depth, tk, samp in ((24, K - 1, 4, None), (16, 3, 5, None), (24, K - 1, 4, (0.7, 20, 0.8, 5))):
        eng = mk(total, depth, tk); eng.samp = samp
        eng.capture('plain', eng.plain_step); state = {}; orig = eng.draft4

        def hooked():
            res = orig(); ids, par = res[0].clone(), res[1]
            ref, pos0 = state['ref'], int(eng.n) - state['N']; kids = {}
            for i in range(1, eng.total): kids.setdefault(int(par[i]), []).append(i)
            cur, d, want = 0, 0, random.randrange(0, eng.depth + 2)
            while cur in kids and d < want and pos0 + d + 1 < len(ref):
                tru = ref[pos0 + d + 1]; hit = [c for c in kids[cur] if int(ids[c]) == tru]
                c = hit[0] if hit else random.choice(kids[cur]); ids[c] = tru; cur = c; d += 1
            return (ids,) + tuple(res[1:])
        tr = tn = 0
        for use_hook in (False, True):
            eng.draft4 = hooked if use_hook else orig; eng.capture('spec2', eng.round2)
            for trial in range(3):
                prompt = [1] + [random.randrange(8, cfg['vocab_size']) for _ in range(random.randrange(3, 30))]
                ref, _ = eng.generate(prompt, 50, set(), 'plain'); state.update(ref=ref + [0] * 40, N=len(prompt))
                got, info = eng.generate(prompt, 50, set(), 'spec2'); assert got == ref, (use_hook, trial, got, ref)
                if use_hook: tr += info['rounds']; tn += len(got)
        print(f'7b. PARD-2 tree (total {total}, depth {depth}, top_k {tk}, sampling {samp is not None}): spec2 == plain, {tn / tr:.2f} tokens/round with oracle: OK')


def test_relax(hf, esd):
    """lossy acceptance: relax = 0 is exact; with relax = x every emitted token's logit is within x of the model's best logit
    at that position given the emitted prefix (checked with the HF model), and some tokens are in fact not the argmax."""
    import os
    quick = os.environ.get('SOLO_QUICK') == '1'; NT, NG = (2, 30) if quick else (5, 60)
    for total, depth, tk in (((32, 9, 4),) if quick else ((60, 7, 10), (32, 9, 4))):
        eng = build(hf, esd, total, depth, tk); eng.capture('plain', eng.plain_step); eng.capture('spec2', eng.round2)
        nn = na = 0; worst = 0.0; rr = [0, 0]
        for trial in range(NT):
            prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(3, 40))]
            ref, _ = eng.generate(prompt, NG, set(), 'plain')
            eng.relax = 0.0; got0, i0 = eng.generate(prompt, NG, set(), 'spec2'); assert got0 == ref
            eng.relax = X = 0.5; got, i1 = eng.generate(prompt, NG, set(), 'spec2'); eng.relax = None
            lg = hf(torch.tensor([prompt + got])).logits[0, len(prompt) - 1:-1].float()
            gap = lg.max(-1).values - lg.gather(1, torch.tensor(got)[:, None])[:, 0]
            assert float(gap.max()) <= X + 2e-3, float(gap.max())
            nn += len(got); na += int((gap > 1e-6).sum()); worst = max(worst, float(gap.max())); rr[0] += i0['rounds']; rr[1] += i1['rounds']
        assert na > 0 and rr[1] < rr[0], (na, rr)
        print(f'8. lossy acceptance (total {total}, depth {depth}): relax 0 == plain; relax 0.5 -> {na}/{nn} tokens not the argmax, worst gap {worst:.4f}, rounds {rr[0]} -> {rr[1]}: OK')


def test_spec(hf, esd):
    import os
    quick = os.environ.get('SOLO_QUICK') == '1'
    for mode, total, depth, tk, rpl in ((('spec2', 20, 3, 5, 2),) if quick else (('spec', 60, 7, 10, 1), ('spec', 20, 3, 5, 1), ('spec2', 60, 7, 10, 1), ('spec2', 20, 3, 5, 2), ('spec2', 32, 5, 8, 3))):
        eng = build(hf, esd, total, depth, tk); eng.RPL = rpl
        eng.capture('plain', eng.plain_step)
        state = {}
        name = 'draft' if mode == 'spec' else 'draft2'
        orig_draft = getattr(eng, name)

        def hooked():
            res = orig_draft(); ids, par = res[0], res[1]
            # oracle: overwrite the tokens of one random root-to-leaf chain with the true continuation for a random length
            ref, pos0 = state['ref'], int(eng.n) - state['N']        # ids[0] is ref[pos0]
            kids = {}
            for i in range(1, total): kids.setdefault(int(par[i]), []).append(i)
            cur, d, want = 0, 0, random.randrange(0, depth + 2)
            ids = ids.clone()
            while cur in kids and d < want and pos0 + d + 1 < len(ref):
                ch = kids[cur]; tru = ref[pos0 + d + 1]
                hit = [c for c in ch if int(ids[c]) == tru]
                c = hit[0] if hit else random.choice(ch)
                ids[c] = tru; cur = c; d += 1
            return (ids,) + tuple(res[1:])
        setattr(eng, name, hooked)
        eng.capture(mode, eng.round if mode == 'spec' else eng.round2)
        tot_r = tot_n = 0
        for trial in range(2 if quick else 6):
            prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(random.randrange(3, 50))]
            ref, _ = eng.generate(prompt, 30 if quick else 70, set(), 'plain')
            state.update(ref=ref + [0] * 40, N=len(prompt))
            got, info = eng.generate(prompt, 30 if quick else 70, set(), mode)
            assert got == ref, (trial, got, ref)
            tot_r += info['rounds']; tot_n += len(got)
        assert tot_n / tot_r > 1.5, tot_n / tot_r
        print(f'3. {mode} == plain (total {total}, depth {depth}, top_k {tk}, rounds/launch {rpl}), {tot_n / tot_r:.2f} tokens/round: OK')
    if quick: return
    # with the real (random) drafter and no oracle: still exact
    eng = build(hf, esd, 60, 7, 10); eng.capture('plain', eng.plain_step); eng.capture('spec', eng.round); eng.capture('spec2', eng.round2)
    prompt = [1] + [random.randrange(3, cfg['vocab_size']) for _ in range(17)]
    ref = eng.generate(prompt, 30, set(), 'plain')[0]
    assert ref == eng.generate(prompt, 30, set(), 'spec')[0] and ref == eng.generate(prompt, 30, set(), 'spec2')[0]
    print('3b. spec and spec2 == plain with the unmodified drafter: OK')


if __name__ == '__main__':
    import os
    if os.environ.get('SOLO_TEST_OPS') == 'fused':          # bookkeeping kernels through Triton (TRITON_INTERPRET=1 on CPU)
        import fast
        fast.FORCE_FUSED = True; fast.PDL = False
        fast.ACC2 = os.environ.get('SOLO_ACC2') == '1'; fast.BW = int(os.environ.get('SOLO_BW', '4'))
        S.use_ops(fast.FastOps(triton_rope=False, fi_norm=False, triton_attn=False, sort_topk=False, fused_tree=True))
        print('ops: fused tree kernels')
    S.FUSE_DEFAULT = os.environ.get('SOLO_FUSE') == '1'; print('fuse:', S.FUSE_DEFAULT)
    with torch.no_grad():
        hf = make_target(); esd = make_eagle_sd()
        if os.environ.get('SOLO_TESTS') == 'relax':
            test_relax(hf, esd); print('RELAX OK'); raise SystemExit
        if os.environ.get('SOLO_TESTS') == 'fuse':            # the fused-launch paths: tree == reference tree, spec2 == plain, lossy rule
            test_tree2(hf, esd); test_spec(hf, esd); test_relax(hf, esd); print('FUSE OK'); raise SystemExit
        test_plain(hf, esd); test_relax(hf, esd); test_pard(hf); test_dflash(hf); test_sampling(hf, esd); test_small(hf); test_tree(hf, esd); test_tree2(hf, esd); test_spec(hf, esd)
    print('ALL OK')
