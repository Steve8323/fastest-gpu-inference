"""GPU benchmark runner for pure-literature Llama-3.1-8B poetry decoding on 1x NVIDIA B300."""
import copy
import json
import math
import os
import time
import traceback
import torch
import solo as S
import fast
import poetry_prompts as PP

T0 = time.time()
EOS = {128001, 128008, 128009}
MODEL, SMALL = '/m8/llama31-8b-instruct', '/m1/llama32-1b-instruct'


def log(**kw):
    kw['t'] = round(time.time() - T0, 1)
    return kw


def load_sd(path):
    from safetensors.torch import load_file
    idx_p = f'{path}/model.safetensors.index.json'
    if os.path.exists(idx_p):
        idx = json.load(open(idx_p))
        sd = {}
        for f in sorted(set(idx['weight_map'].values())):
            sd.update(load_file(f'{path}/{f}'))
        return sd
    sf = f'{path}/model.safetensors'
    if os.path.exists(sf):
        return load_file(sf)
    return torch.load(f'{path}/pytorch_model.bin', map_location='cpu')


def sync():
    torch.cuda.synchronize()


def timed(fn, reps):
    sync(); t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps


@torch.no_grad()
def run(req):
    dev = torch.device('cuda')
    yield log(stage='start', gpu=torch.cuda.get_device_name(0),
              mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
              torch=torch.__version__, sms=torch.cuda.get_device_properties(0).multi_processor_count)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    cfg = json.load(open(f'{MODEL}/config.json'))

    def enc_ids(text, sys_msg=None):
        msgs = ([{'role': 'system', 'content': sys_msg}] if sys_msg else []) + [{'role': 'user', 'content': text.strip()}]
        r = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        ids = list(r['input_ids'] if isinstance(r, dict) else r)
        assert ids[0] == 128000 and ids[1] == 128006 and ids[-5] == 128009 and ids[-4] == 128006 and ids[-2] == 128007, ids[:3] + ids[-6:]
        return ids

    sys_msg = req.get('system', None)
    prompts_short = [dict(p, ids=enc_ids(p['text'], sys_msg)) for p in req['prompts']]
    prompts_1k = [dict(p, ids=enc_ids(p['text'], sys_msg)) for p in (req.get('prompts_1k') or [])]
    calib_ids = [enc_ids(t, sys_msg) for t in req['calib']]
    max_new = int(req.get('max_new', 512))
    max_new_1k = int(req.get('max_new_1k', 512))
    Stot = int(req.get('S', 4096))
    SCR = int(req.get('SCR', 128))
    ESCR = int(req.get('ESCR', 256))
    yield log(stage='prompts', n_short=len(prompts_short), short_lens=[len(p['ids']) for p in prompts_short],
              n_1k=len(prompts_1k), long_lens=[len(p['ids']) for p in prompts_1k], system=bool(sys_msg))

    # Load requested off-the-shelf published drafters
    from safetensors.torch import load_file
    DR = {
        'eagle': ('/solo/eagle3', 'e'),
        'nebius': ('/solo/eagle3_nebius', 'n'),
        'dflash': ('/solo/dflash', 'd'),
        'pard': ('/solo/pard2', 'p'),
    }
    # Optional HF off-the-shelf checkpoints downloaded into container local /tmp/hf_drafters/
    hf_errors = {}
    for nm_, repo_ in (req.get('hf_drafters') or {}).items():
        local_d = f'/tmp/hf_{nm_}'
        try:
            if not os.path.exists(local_d):
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=repo_, local_dir=local_d, ignore_patterns=['*.md', '*.txt'])
            DR[nm_] = (local_d, f'h{nm_[:3]}')
        except Exception as ex:
            hf_errors[nm_] = repr(ex)[:240]

    used = sorted({d_ for a_ in req['arms'] if a_['mode'] != 'plain' for d_ in (a_.get('drafter'), a_.get('drafter2')) if d_ and d_ in DR})
    heads = {}; hinfo = {}; load_errors = dict(hf_errors)
    for nm_ in used:
        if nm_ == 'small':
            continue
        try:
            d_ = DR[nm_][0]
            cf_ = json.load(open(f'{d_}/config.json'))
            # Handle RedHat speculators nested transformer_layer_config
            if 'transformer_layer_config' in cf_ and 'hidden_size' not in cf_:
                tlc = dict(cf_['transformer_layer_config'])
                if 'vocab_size' not in tlc and 'vocab_size' in cf_:
                    tlc['vocab_size'] = cf_['vocab_size']
                if 'draft_vocab_size' in cf_:
                    tlc['draft_vocab_size'] = cf_['draft_vocab_size']
                if 'eagle_aux_hidden_state_layer_ids' in cf_:
                    tlc['eagle_aux_hidden_state_layer_ids'] = cf_['eagle_aux_hidden_state_layer_ids']
                cf_ = tlc
            if 'vocab_size' not in cf_:
                cf_['vocab_size'] = cfg['vocab_size']
            if nm_ == 'eagle':
                sdh = torch.load(f'{d_}/pytorch_model.bin', map_location='cpu')
            elif nm_ == 'pard':
                sdh_m = load_file(f'{d_}/model.safetensors')
                wp_ = torch.load(f'{d_}/warp_model.bin', map_location='cpu')['target_proj.weight']
                sdh = ({k: v for k, v in sdh_m.items() if k != 'lm_head.weight'}, wp_)
                hinfo[nm_] = dict(proj=list(wp_.shape), K=req.get('pard_k', 16))
            else:
                sdh = load_sd(d_)
                if nm_ == 'dflash':
                    hinfo[nm_] = dict(block_size=cf_['block_size'], layers=cf_['num_hidden_layers'])
                else:
                    # Normalize EAGLE-3 key prefixes across yuhuili, nebius, SpecForge, RedHatAI, jialefu
                    nsd = {}
                    for k, v in sdh.items():
                        nk = k
                        if nk.startswith('model.'): nk = nk[6:]
                        if nk.startswith('layers.0.'): nk = 'midlayer.' + nk[9:]
                        if nk == 'midlayer.hidden_norm.weight' or nk == 'hidden_norm.weight': nk = 'midlayer.hidden_norm.weight'
                        nsd[nk] = v
                    sdh = nsd
                    if 'd2t' in sdh:
                        d2 = sdh['d2t'].long()
                        direct = bool((d2[1:] > d2[:-1]).all()) and int(d2[-1]) >= len(d2) + 100
                        hinfo[nm_] = dict(d2t_head=d2[:6].tolist(), d2t_last=int(d2[-1]), direct=direct, n_keys=len(sdh),
                                          rope_theta=cf_.get('rope_theta', 10000.0), dv=int(sdh['lm_head.weight'].shape[0]))
                        if direct:
                            sdh['d2t'] = d2 - torch.arange(len(d2))
                    else:
                        hinfo[nm_] = dict(no_d2t=True, n_keys=len(sdh), rope_theta=cf_.get('rope_theta', 10000.0),
                                          dv=int(sdh['lm_head.weight'].shape[0]))
            heads[nm_] = (sdh, cf_)
        except Exception as ex:
            load_errors[nm_] = repr(ex)[:300]
    used = [nm_ for nm_ in used if nm_ == 'small' or nm_ in heads]

    sd = load_sd(MODEL)
    sd1 = load_file(f'{SMALL}/model.safetensors') if 'small' in used else None
    cfg1 = json.load(open(f'{SMALL}/config.json')) if 'small' in used else None
    yield log(stage='loaded', keys=len(sd), drafters=used, head_info=hinfo, load_errors=load_errors)

    fast.PDL = bool(req.get('pdl', True))
    fast.BKS.update({int(k_): v_ for k_, v_ in (req.get('bks') or {64: 128, 128: 128}).items()})
    S.use_ops(S.TorchOps())
    tb = S.Target(cfg, sd, dev, 'bf16', Stot, SCR)

    def lm_for(L0, amax, key):
        l = copy.copy(L0); l.key = key
        l.gx = ((448 * 6) / (1.25 * amax.float().to(dev))).reshape(1).float()
        l.inv_gx = (1.0 / l.gx).float()
        l.alpha = (1.0 / (l.gx * l.gs)).float().reshape(1)
        l.gxf = float(l.gx)
        return l

    targets = {'bf16': tb}
    drafters = {}

    def make_drafter(nm, fmt, calib_=None):
        if nm == 'small':
            return S.Small(cfg1, sd1, dev, fmt, Stot, ESCR, calib=calib_)
        sdh_, cf_ = heads[nm]
        if nm == 'pard':
            return S.Pard(cf_, sdh_[0], sdh_[1], cfg['num_hidden_layers'], dev, fmt, Stot, ESCR, req.get('pard_k', 16), 16, calib=calib_)
        if nm == 'dflash':
            tlm_src = targets.get('nvfp4g') or targets.get('nvfp4')
            lm_ = S.Lin(tb.lm.w, 'bf16', ('d', 'lm')) if fmt == 'bf16' else lm_for(tlm_src.lm, calib_[('d', 'lm')], ('d', 'lm'))
            return S.DFlash(cf_, sdh_, tb, lm_, dev, fmt, Stot, ESCR, calib=calib_)
        mq_ = any(a_.get('mq') and a_.get('drafter') == nm for a_ in req['arms'])
        return S.Eagle(cf_, sdh_, tb.embed, dev, fmt, Stot, ESCR, calib=calib_, name=DR[nm][1], mq=(mq_ and fmt != 'bf16'))

    for nm_ in used:
        drafters[(nm_, 'bf16')] = make_drafter(nm_, 'bf16')
    yield log(stage='bf16_built', gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))

    # ---- Step 1: FastOps & Triton kernel validation (including new literature acceptance & OPT-Tree kernels) ----
    e0 = S.Engine(tb, None, 60, 7, 10)
    a = e0.prefill(calib_ids[0]).float()
    chk = {}; flags = dict(fi_norm=False, triton_rope=False, triton_attn=False, sort_topk=True, fused_tree=False)
    for nm in ('fi_norm', 'triton_rope', 'triton_attn'):
        try:
            S.use_ops(fast.FastOps(**dict(flags, **{nm: True})))
            b = e0.prefill(calib_ids[0]).float()
            chk[nm] = dict(argmax_agree=round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 4),
                           mean_abs=round(float((a - b).abs().mean()), 5))
            flags[nm] = chk[nm]['argmax_agree'] >= 0.9 and chk[nm]['mean_abs'] < 0.15
        except Exception as ex:
            chk[nm] = dict(error=repr(ex)[:300])
    flags['fused_tree'] = flags['triton_attn']
    ops = fast.FastOps(**flags); S.use_ops(ops)

    # Validate our NEW published-literature GPU Triton kernels against exact FP32 TorchOps
    lit_chk = {}
    if not req.get('skip_checks', False):
     try:
        ref = S.TorchOps()
        torch.manual_seed(42)
        lg = (torch.randn(60, 128256, device=dev) * 2.5).to(S.BF16)
        # Make some rows peaked, some flat, some medium
        lg[:15, 17] += 8.0
        lg[15:30] *= 0.3
        test_rules = [
            ('typical', dict(kind='typical', eps=0.09, delta=0.30)),
            ('typical_minp', dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05)),
            ('cascade', dict(kind='cascade', gamma=0.15, p_floor=0.01, min_p=0.05)),
            ('minp', dict(kind='minp', alpha=0.15)),
            ('topp', dict(kind='topp', p=0.75, topp_k=16, min_p=0.05)),
            ('typ_or_cas', dict(kind='typ_or_cas', eps=0.09, delta=0.30, gamma=0.15, p_floor=0.01, topp=0.85, topp_k=16, min_p=0.04)),
        ]
        all_lit_ok = True
        for rname, rdict in test_rules:
            t1, th1 = ref.pick_lit(lg, rdict)
            t2, th2 = fast._pick_lit(lg, rdict)
            tgt_agree = float((t1 == t2).float().mean())
            thr_max = float((th1 - th2).abs().max())
            m1 = (lg.float() >= th1[:, None])
            m2 = (lg.float() >= th2[:, None])
            mask_agree = float((m1 == m2).float().mean())
            ok_ = (tgt_agree >= 0.98) and (thr_max < 1e-2) and (mask_agree >= 0.9999)
            all_lit_ok = all_lit_ok and ok_
            lit_chk[rname] = [round(tgt_agree, 4), round(thr_max, 5), round(mask_agree, 6), ok_]
        # Microbenchmark fast._pick_lit latency on 60 x 128256
        r_typ = dict(kind='typical', eps=0.05, delta=0.20, min_p=0.05)
        r_tp = dict(kind='topp', p=0.75, topp_k=16, min_p=0.05)
        fast._pick_lit(lg, r_typ); fast._pick_lit(lg, r_tp)
        lit_chk['pick_lit_typ_us'] = round(timed(lambda: fast._pick_lit(lg, r_typ), 40) * 1e6, 1)
        lit_chk['pick_lit_topp_us'] = round(timed(lambda: fast._pick_lit(lg, r_tp), 40) * 1e6, 1)
        # Validate OPT-Tree/Sequoia calibration in fast._head_topk
        z_ = torch.zeros(128256, dtype=torch.long, device=dev)
        cal_ = (0.6, 0.5, 0.15)
        v1, k1 = ref.head_topk(lg[:15], z_, 8, cal=cal_)
        v2, k2 = fast._head_topk(lg[:15], z_, 8, cal=cal_)
        cal_err = float((v1 - v2).abs().max())
        lit_chk['tree_cal_err'] = round(cal_err, 5)
        all_lit_ok = all_lit_ok and (cal_err < 1e-2)
        # Validate k_accept with THR=True for both ACC2=False and ACC2=True at depth=14 (AMAX=16)
        dummy_e = type('DummyE', (), dict(SCR=ESCR, trash=Stot - 1, uses_feats=False))()
        eng_t = S.Engine(tb, dummy_e, total=48, depth=14, top_k=6)
        eng_t.st.copy_(torch.tensor([100, 5, 1], device=dev))
        ids_ = torch.randint(0, 128256, (48,), device=dev)
        par_ = torch.zeros(48, dtype=torch.long, device=dev)
        par_[1:16] = torch.arange(0, 15, device=dev)
        par_[16:] = torch.randint(0, 15, (32,), device=dev)
        cols = [torch.arange(48, device=dev)]
        for _ in range(15): cols.append(par_[cols[-1]])
        A_ = torch.stack(cols, 1).int()
        dpt_ = (A_[:, 1:] != A_[:, :-1]).sum(1).int()
        t_ref, th_ref = ref.pick_lit(lg[:48], r_typ)
        # Make nodes 1..10 pass via thr (preferring non-argmax passing tokens so THR path is strictly exercised)
        for node in range(1, 11):
            pnode = int(par_[node])
            passing = torch.where(lg[pnode].float() >= th_ref[pnode])[0]
            non_top = passing[passing != t_ref[pnode]]
            ids_[node] = int(non_top[0] if len(non_top) > 0 else passing[0])
        out1 = torch.zeros(17, dtype=torch.long, device=dev)
        out2 = torch.zeros(17, dtype=torch.long, device=dev)
        for acc2_v in (False, True):
            fast.ACC2 = acc2_v
            ref.accept(eng_t, ids_, par_, A_, dpt_, t_ref, out1, lg=lg[:48], thr=th_ref)
            p1, st1 = eng_t.path.clone(), eng_t.st2.clone()
            fast._accept(eng_t, ids_, par_, A_, dpt_, t_ref, out2, lg=lg[:48], thr=th_ref)
            ok_a = bool(torch.equal(out1, out2)) and bool(torch.equal(p1, eng_t.path)) and bool(torch.equal(st1, eng_t.st2))
            lit_chk[f'accept_thr_acc2_{int(acc2_v)}'] = [ok_a, int(out1[0])]
            all_lit_ok = all_lit_ok and ok_a
        # Validate CTRL rep_pen GPU Triton kernels (k_tstat_chunk, k_head_chunk, k_accept) vs exact TorchOps
        seen_t = torch.zeros(128256, dtype=torch.int8, device=dev)
        seen_t[:4096] = 1
        t_rp1, th_rp1 = ref.pick_lit(lg, r_typ, seen=seen_t, rep_pen=1.15)
        t_rp2, th_rp2 = fast._pick_lit(lg, r_typ, seen=seen_t, rep_pen=1.15)
        v_rp1, _ = ref.head_topk(lg[:8], z_, 6, seen=seen_t, rep_pen=1.15)
        v_rp2, _ = fast._head_topk(lg[:8], z_, 6, seen=seen_t, rep_pen=1.15)
        s1 = seen_t.clone(); s2 = seen_t.clone()
        fast.ACC2 = True
        ref.accept(eng_t, ids_, par_, A_, dpt_, t_rp1[:48], out1, lg=lg[:48], thr=th_rp1[:48], seen=s1, rep_pen=1.15)
        fast._accept(eng_t, ids_, par_, A_, dpt_, t_rp2[:48], out2, lg=lg[:48], thr=th_rp2[:48], seen=s2, rep_pen=1.15)
        rp_ok = (float((th_rp1 - th_rp2).abs().max()) < 1e-2 and float((v_rp1 - v_rp2).abs().max()) < 1e-2
                 and bool(torch.equal(out1, out2)) and bool(torch.equal(s1, s2)))
        lit_chk['rep_pen_gpu_ok'] = [rp_ok, round(float((th_rp1 - th_rp2).abs().max()), 5)]
        all_lit_ok = all_lit_ok and rp_ok
        # Validate k_ngram_mask (no_repeat_ngram_size=5) against exact TorchOps reference
        thist = torch.full((512,), -1, dtype=torch.long, device=dev)
        thist[20:40] = torch.tensor([10, 20, 30, 40, 50, 11, 22, 33, 44, 55, 10, 20, 30, 40, 60, 70, 80, 10, 20, 30], device=dev)
        ids_ng = torch.zeros(48, dtype=torch.long, device=dev)
        ids_ng[0] = 40; ids_ng[1] = 10; ids_ng[2] = 20; ids_ng[3] = 30; ids_ng[4] = 40
        par_ng = torch.zeros(48, dtype=torch.long, device=dev)
        par_ng[1:5] = torch.tensor([0, 1, 2, 3], device=dev)
        cols_ng = [torch.arange(48, device=dev)]
        for _ in range(15): cols_ng.append(par_ng[cols_ng[-1]])
        A_ng = torch.stack(cols_ng, 1).int(); dpt_ng = (A_ng[:, 1:] != A_ng[:, :-1]).sum(1).int()
        n_ng = torch.tensor([40], dtype=torch.long, device=dev); n0_ng = torch.tensor([20], dtype=torch.long, device=dev)
        lg_ng1 = lg[:48].clone(); lg_ng2 = lg[:48].clone()
        ref.ngram_mask(lg_ng1, thist, ids_ng, A_ng, dpt_ng, n_ng, n0_ng, 5)
        fast._ngram_mask(lg_ng2, thist, ids_ng, A_ng, dpt_ng, n_ng, n0_ng)
        ng_ok = bool(torch.equal(lg_ng1, lg_ng2)) and float(lg_ng2[0, 50]) < -1e3 and float(lg_ng2[0, 60]) < -1e3 and float(lg_ng2[4, 50]) < -1e3
        lit_chk['ngram_mask_ok'] = [ng_ok, round(timed(lambda: fast._ngram_mask(lg_ng2, thist, ids_ng, A_ng, dpt_ng, n_ng, n0_ng), 40) * 1e6, 1)]
        all_lit_ok = all_lit_ok and ng_ok
        # Validate k_dflash_ctx fused Triton kernel against exact PyTorch reference
        kv_t = torch.randn(10, 5, 2, 8, 128, device=dev, dtype=S.BF16)
        kn_t = (1.0 + 0.1 * torch.randn(5, 128, device=dev)).to(S.BF16)
        cs_t = S.rope_cs(128, 10000.0, 256).to(dev)
        pos_t = torch.arange(10, device=dev) + 20; wsl_t = torch.arange(10, device=dev) + 64
        KV1 = torch.zeros(2, 5, 8, 256, 128, device=dev, dtype=S.BF16); KV2 = KV1.clone()
        ref.dflash_ctx_write(kv_t, kn_t, cs_t, pos_t, wsl_t, KV1, 1e-6)
        fast._dflash_ctx_write(kv_t, kn_t, cs_t, pos_t, wsl_t, KV2, 1e-6)
        df_err = float((KV1.float() - KV2.float()).abs().max())
        lit_chk['dflash_ctx_ok'] = [df_err < 0.05, round(df_err, 5), round(timed(lambda: fast._dflash_ctx_write(kv_t, kn_t, cs_t, pos_t, wsl_t, KV2, 1e-6), 40) * 1e6, 1)]
        all_lit_ok = all_lit_ok and (df_err < 0.05)
        fast.ACC2 = False
        del eng_t
        assert all_lit_ok, lit_chk
     except Exception as ex:
        yield log(stage='check_lit_error', error=repr(ex)[:400], tb=traceback.format_exc()[-2000:])
        raise
    yield log(stage='check_lit_kernels', **lit_chk, fast_ops=chk)

    # ---- Step 2: Activation calibration on general non-poetry CALIB prompts (zero benchmark leakage) ----
    if 'plain' not in e0.graphs:
        e0.capture('plain', e0.plain_step)
    cal_seqs = [c + e0.generate(c, int(req.get('calib_new', 128)), EOS, 'plain')[0] for c in calib_ids]
    S.CAL = {}; S.GRAM = None; S.GRAM_FOR = ()
    TREE_CAL = {'eagle': (60, 7, 10), 'nebius': (60, 7, 10), 'dflash': (48, 8, 6), 'pard': (48, 14, 6), 'small': (36, 8, 4)}
    c_rounds = int(req.get('calib_rounds', 10))
    tau_cal = {}
    for idx_d, nm_ in enumerate(used):
        dr_ = drafters[(nm_, 'bf16')]
        tot_, dep_, tk_ = TREE_CAL.get(nm_, (60, 7, 10))
        if isinstance(dr_, S.DFlash):
            dep_ = min(dep_, dr_.B - 2)
        ecx = S.Engine(tb, dr_, tot_, dep_, tk_)
        r_ = n_ = 0
        for q_ in cal_seqs:
            ecx.prefill(q_)
            for _ in range(c_rounds):
                ecx.round2(); r_ += 1; n_ += int(ecx.outs[0, 0])
        tau_cal[nm_] = round(n_ / max(r_, 1), 2)
        del ecx
    if not used:
        for q_ in cal_seqs:
            e0.prefill(q_)
    calib = S.CAL; S.CAL = None
    yield log(stage='calibrated', n_keys=len(calib), tau_cal_bf16=tau_cal, calib_tokens=sum(len(q_) for q_ in cal_seqs))

    # ---- Step 3: Build NVFP4-GPTQ target (cached /solo/gptq/et_v1.pt) + NVFP4 drafters ----
    pre = {}
    gptq_tag = req.get('gptq_tag', 'et_v1')
    if gptq_tag and os.path.exists(f'/solo/gptq/{gptq_tag}.pt'):
        pre = torch.load(f'/solo/gptq/{gptq_tag}.pt', map_location=dev)
        yield log(stage='gptq_loaded', tag=gptq_tag, keys=len(pre))

    need_nv4 = any(a_['fmt'].startswith('nvfp4') for a_ in req['arms'])
    if need_nv4:
        if any(a_['fmt'] == 'nvfp4' for a_ in req['arms']) or not pre:
            targets['nvfp4'] = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=calib)
        if pre:
            targets['nvfp4g'] = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=calib, pre=pre)
        for fm_ in sorted({a_['fmt'] for a_ in req['arms'] if '@' in a_['fmt']}):
            b_, sc_ = fm_.split('@')
            cal_ = {k: (v * float(sc_) if k[0] == 't' else v) for k, v in calib.items()}
            targets[fm_] = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=cal_, pre=(pre if b_ == 'nvfp4g' else None))
        # Validate FUSEQ + attn3 + srck + draft_in + norm_copy
        t4_ref = targets.get('nvfp4g') or targets['nvfp4']
        import flashinfer
        L0 = t4_ref.layers[3]['gu']; Ld = t4_ref.layers[3]['down']
        h_ = torch.randn(48, tb.HS, device=dev, dtype=S.BF16) * 2; a_ = torch.randn_like(h_) * 0.5; w_ = t4_ref.layers[3]['ln2']
        h1 = h_.clone(); x1 = ops.add_rmsnorm(a_.clone(), h1, w_, t4_ref.eps); q1, s1 = flashinfer.fp4_quantize(x1.contiguous(), L0.gx, 16, False, True)
        h2 = h_.clone(); q2, s2 = fast.q_add_norm(a_, h2, w_, L0.gxf, t4_ref.eps)
        gu_ = torch.randn(48, 2 * Ld.K, device=dev, dtype=S.BF16) * 2
        q3, s3 = flashinfer.fp4_quantize(ops.silu_mul(gu_).contiguous(), Ld.gx, 16, False, True); q4, s4 = fast.q_silu(gu_, Ld.gxf)
        S.FUSEQ = (float((q1.view(torch.uint8) == q2).float().mean()) >= 0.97 and float((q3.view(torch.uint8) == q4).float().mean()) >= 0.97)
        # Validate attn3 + srck + splitk
        H_, KVH_, D_ = t4_ref.H, t4_ref.KVH, t4_ref.D; Lo = t4_ref.layers[0]['o']
        qkv_ = torch.randn(48, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); pos_ = torch.arange(48, device=dev) // 3 + 200; lim_ = torch.full((48,), 199, device=dev)
        KVa = (torch.randn(2, KVH_, 1024, D_, device=dev) * 0.3).to(S.BF16); KVb = KVa.clone(); scr_ = max(128, fast.BKS.get(D_, fast.BK))
        A_ = torch.full((48, 8), -1, dtype=torch.int32, device=dev); ar_ = torch.arange(48, device=dev); A_[:, 0] = ar_; A_[:, 1] = (ar_ - 1).clamp(min=0)
        q_ = ops.rope_kv(qkv_, pos_, t4_ref.cs, KVa, slice(0, 48), H_, KVH_, D_); ao_ = ops.attend(q_, KVa[0], KVa[1], (lim_, A_, scr_), None, 48, H_, KVH_, D_)
        r1 = Lo.q(ao_); fast.SRCK = 64; r2 = fast._attend3(qkv_, pos_, t4_ref.cs, KVb, slice(0, 48), (lim_, A_, scr_), H_, KVH_, D_, Lo, False, ops); fast.SRCK = 0
        srck_match = float((r1[0].view(torch.uint8) == r2[0].view(torch.uint8)).float().mean())
        ops.attn3 = srck_match >= 0.93; ops.attn3_self = ops.attn3; ops.srck_ok = ops.attn3; ops.split_ok = ops.attn3; ops.norm_copy = S.FUSEQ
        for nm_ in used:
            need_d4 = any((a_.get('drafter') == nm_ and a_.get('efmt', 'nvfp4') == 'nvfp4') or
                          (a_.get('drafter2') == nm_ and a_.get('efmt2', a_.get('efmt', 'nvfp4')) == 'nvfp4') for a_ in req['arms'])
            if need_d4:
                drafters[(nm_, 'nvfp4')] = make_drafter(nm_, 'nvfp4', calib)
        # Validate draft_in / draft_in2 on any NVFP4 EAGLE drafter
        any_e4 = next((drafters[(nm_, 'nvfp4')] for nm_ in used if (nm_, 'nvfp4') in drafters and isinstance(drafters[(nm_, 'nvfp4')], S.Eagle)), None)
        if any_e4 is not None and S.FUSEQ:
            tok_ = torch.randint(0, 128000, (10,), device=dev); hid_ = torch.randn(10, any_e4.HS, device=dev, dtype=S.BF16) * 2
            xr = torch.cat([ops.rmsnorm(torch.nn.functional.embedding(tok_, any_e4.embed), any_e4.ln_in, any_e4.eps), ops.rmsnorm(hid_, any_e4.ln_hid, any_e4.eps)], -1)
            q1, _ = flashinfer.fp4_quantize(xr.contiguous(), any_e4.qkv.gx, 16, False, True)
            q2, _ = fast.q_draft_in(tok_, any_e4.embed, hid_, any_e4.ln_in, any_e4.ln_hid, any_e4.qkv.gxf, any_e4.eps)
            ops.draft_in = float((q1.view(torch.uint8) == q2).float().mean()) >= 0.97
            ops.draft_in2 = ops.draft_in
            ops.mq_ok = any_e4.lmq is not None
        yield log(stage='nvfp4_ready', fuseq=S.FUSEQ, attn3=ops.attn3, srck_ok=ops.srck_ok, srck_match=round(srck_match, 4),
                  draft_in=getattr(ops, 'draft_in', False), gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    del sd, sd1
    torch.cuda.empty_cache()

    # ---- Step 3.5: Optional Baseten TVP-anneal vs KL fine-tuning of PARD-2 (parallel Llama-3.2-1B) on strictly disjoint poetry ----
    tvp_cfg = req.get('tvp_pard')
    if tvp_cfg:
        import tvp_train as TVP
        t_tvp0 = time.time()
        n_tr = int(tvp_cfg.get('n_prompts', 36))
        n_val = int(tvp_cfg.get('n_val', 4))
        tr_max = int(tvp_cfg.get('max_new', 280))
        all_prompts = [enc_ids(p_, sys_msg) for p_ in TVP.DISJOINT_POETRY_TRAIN_PROMPTS[:n_tr + n_val]]
        # Generate target self-rollouts rapidly with NVFP4-GPTQ + off-the-shelf PARD-2 (no_rep_ng=5)
        fast.ACC2 = True; fast.SRCK = 64 if getattr(ops, 'srck_ok', False) else 0
        gen_eng = S.Engine(targets['nvfp4g'], drafters[('pard', 'nvfp4')], 48, 14, 6)
        gen_eng.no_rep_ng = 5; gen_eng.fuse = True
        gen_eng.prefill(calib_ids[0]); gen_eng.capture('spec2@0', lambda: gen_eng.round2(0)); gen_eng.capture('spec2@1', lambda: gen_eng.round2(1))
        all_rollouts = []
        p_fl = drafters[('pard', 'bf16')].feat_layers
        for pids in all_prompts:
            toks_r, _ = gen_eng.generate_pipe(pids, tr_max, EOS, 'spec2')
            full_ids = pids + toks_r
            x_t = torch.tensor(full_ids, device=dev); pos_t = torch.arange(len(full_ids), device=dev)
            lg_b, ft_b = tb.fwd(x_t, pos_t, slice(tb.SCR, tb.SCR + len(full_ids)), (pos_t, None, tb.SCR), None, feats=p_fl)
            f_cat = ft_b.permute(1, 0, 2).reshape(len(full_ids), -1).contiguous()
            all_rollouts.append(dict(ids=x_t, feats=f_cat, logits=lg_b.contiguous(), prompt_len=len(pids)))
        del gen_eng; torch.cuda.empty_cache()
        tr_rollouts = all_rollouts[:n_tr]
        val_rollouts = all_rollouts[n_tr:] if n_val > 0 else None
        yield log(stage='tvp_rollouts', n_tr=len(tr_rollouts), n_val=len(val_rollouts or []),
                  tokens=sum(len(r['ids']) - r['prompt_len'] for r in all_rollouts), secs=round(time.time() - t_tvp0, 1))

        base_psd, pcfg = heads['pard']
        for v_ in tvp_cfg['variants']:
            vnm = v_['name']
            with torch.enable_grad():
                (new_sd, new_pw), m_tr = TVP.finetune_pard(
                    pcfg, base_psd[0], base_psd[1], cfg['num_hidden_layers'], tr_rollouts, dev,
                    mode=v_['mode'], steps=int(v_.get('steps', 72)), lr=float(v_.get('lr', 1.5e-5)),
                    temp=float(v_.get('temp', 1.0)), K=int(v_.get('K_tr', 10)),
                    batch_seqs=int(v_.get('batch_seqs', 4)), val_rollouts=val_rollouts,
                    seed=int(v_.get('seed', 0)),
                )
            # Re-quantize updated PARD-2 to NVFP4 reusing PARD-2 calibrated activation scales
            drafters[(vnm, 'nvfp4')] = S.Pard(pcfg, new_sd, new_pw, cfg['num_hidden_layers'], dev, 'nvfp4', Stot, ESCR,
                                              req.get('pard_k', 16), 16, calib=calib, name='p')
            del new_sd, new_pw; torch.cuda.empty_cache()
            yield log(stage='tvp_trained', variant=vnm, **m_tr)
        del all_rollouts, tr_rollouts, val_rollouts; torch.cuda.empty_cache()

    # ---- Step 4: Run benchmark arms ----
    outs = {}; outs_p = {}; summary = []
    warm_ids = calib_ids[1]
    for arm in req['arms']:
        name = arm['name']
        try:
            t = targets[arm['fmt']]
            spec = arm['mode'] in ('spec', 'spec2')
            fastr = arm['mode'] == 'spec2'
            wl = arm.get('wl', 'short')
            plist, mnew = (prompts_1k, max_new_1k) if wl == '1k' else (prompts_short, max_new)
            fast.ACC2 = bool(arm.get('acc2', True))
            fast.BW = int(arm.get('bw', 4))
            fast.QBL = int(arm.get('qbl', 16))
            fast.ATT_WARPS = int(arm.get('aw', 0))
            fast.SRCK = int(arm.get('srck', 64)) if getattr(ops, 'srck_ok', False) else 0
            if spec and arm.get('drafter2'):
                e1 = drafters[(arm['drafter'], arm.get('efmt', 'nvfp4'))]
                e2 = drafters[(arm['drafter2'], arm.get('efmt2', arm.get('efmt', 'nvfp4')))]
                eng = S.SpecInferEngine(t, e1, e2, m1=arm['m1'], d1=arm['d1'], tk1=arm['tk1'],
                                        m2=arm['m2'], d2=arm['d2'], tk2=arm['tk2'])
                e = e1
            else:
                e = drafters[(arm['drafter'], arm.get('efmt', 'nvfp4'))] if spec else None
                dep_ = arm.get('depth', 7)
                if isinstance(e, S.DFlash):
                    dep_ = min(dep_, e.B - 2)
                eng = S.Engine(t, e, arm.get('total', 60), dep_, arm.get('tk', 10))
            eng.lit_rule = arm.get('lit_rule')
            eng.tree_cal = tuple(arm['tree_cal']) if arm.get('tree_cal') else None
            eng.rep_pen = float(arm.get('rep_pen', 1.0))
            eng.no_rep_ng = int(arm.get('no_rep_ng', 0))
            eng.relax = float(arm['relax']) if arm.get('relax') is not None else None
            eng.fuse = bool(arm.get('fuse', True)) and getattr(ops, 'norm_copy', False)
            if isinstance(e, S.Eagle):
                e.ksp = int(arm.get('dksp', 0))
                e.mq_on = bool(arm.get('mq', False)) and getattr(ops, 'mq_ok', False)
                e.win = int(arm.get('dwin', 0))
            if isinstance(eng, S.SpecInferEngine):
                for sub_e in (eng.sub1.e, eng.sub2.e):
                    if isinstance(sub_e, S.Eagle):
                        sub_e.ksp = int(arm.get('dksp', 0))
                        sub_e.mq_on = False
                        sub_e.win = int(arm.get('dwin', 0))
            eng.RPL = int(arm.get('rpl', 1))
            pipe = bool(arm.get('pipe', True)) and (fastr or not spec)
            step_fn = (eng.round2 if fastr else eng.round) if spec else eng.plain_step

            tc = time.time()
            eng.prefill(warm_ids)
            eng.capture(arm['mode'], step_fn)
            ks_ = int(arm.get('splitk', 0))
            if ks_ > 1 and ops.attn3 and getattr(ops, 'split_ok', False):
                fast.SPLITK = ks_
                eng.prefill(warm_ids)
                eng.capture(arm['mode'] + 'L', step_fn)
                if pipe:
                    eng.capture(arm['mode'] + 'L@0', lambda: step_fn(0))
                    eng.capture(arm['mode'] + 'L@1', lambda: step_fn(1))
                fast.SPLITK = 1
                eng.split_at = int(arm.get('split_at', 640))
            if pipe:
                eng.capture(arm['mode'] + '@0', lambda: step_fn(0))
                eng.capture(arm['mode'] + '@1', lambda: step_fn(1))
            cap_s = time.time() - tc

            gen = (lambda ids_, n_: eng.generate_pipe(ids_, n_, EOS, arm['mode'])) if pipe else (lambda ids_, n_: eng.generate(ids_, n_, EOS, arm['mode']))
            # Warmup generation
            gen(warm_ids, 48)
            # Measure pure single-round GPU graph time
            eng.prefill(warm_ids)
            round_ms = timed(eng.graphs[arm['mode']], 30) * 1e3

            rows = []
            for p in plist:
                toks, info = gen(p['ids'], mnew)
                tm = PP.text_metrics(toks)
                tm.pop('n', None)
                rows.append(dict(id=p['id'], form=p['form'], **info, **tm, tokens=toks))
            outs[name] = rows; outs_p[name] = plist

            n = sum(r['n'] for r in rows); gs = sum(r['gen_s'] for r in rows); rd = sum(r['rounds'] for r in rows)
            hist = [sum(r['hist'][i_] for r in rows if 'hist' in r) for i_ in range(max([len(r.get('hist', [])) for r in rows] + [0]))]
            for r in rows: r.pop('hist', None)
            d2 = sum(r['distinct2'] for r in rows) / len(rows)
            d3 = sum(r['distinct3'] for r in rows) / len(rows)
            r4 = sum(r['rep4'] for r in rows) / len(rows)
            r4_max = max(r['rep4'] for r in rows)
            rec = dict(
                name=name, wl=wl, drafter=arm.get('drafter', 'plain'), drafter2=arm.get('drafter2'),
                fmt=arm['fmt'], efmt=arm.get('efmt'),
                tree=[eng.total, eng.depth, eng.tk] if spec else None,
                lit_rule=arm.get('lit_rule'), tree_cal=arm.get('tree_cal'), rep_pen=eng.rep_pen, no_rep_ng=eng.no_rep_ng, pipe=pipe,
                tok_s=round(n / gs, 1), tokens=n, gen_s=round(gs, 3), rounds=rd,
                tok_per_round=round(n / rd, 3), ms_per_round=round(gs / rd * 1e3, 3),
                graph_round_ms=round(round_ms, 3), capture_s=round(cap_s, 1),
                distinct2=round(d2, 4), distinct3=round(d3, 4), rep4=round(r4, 4), rep4_max=round(r4_max, 4),
                hist=hist,
                per_prompt=[dict(id=r['id'], n=r['n'], tok_s=round(r['n'] / r['gen_s'], 1), tpr=round(r['n'] / r['rounds'], 2), rep4=r['rep4']) for r in rows],
            )
            summary.append({k: v for k, v in rec.items() if k != 'per_prompt'})
            yield log(stage='arm', **rec)
            del eng; torch.cuda.empty_cache()
        except Exception as ex:
            yield log(stage='arm_error', name=name, arm=arm, error=repr(ex)[:500], tb=traceback.format_exc()[-1800:])

    # ---- Step 5: Teacher-forced BF16 Llama-3.1-8B quality scoring on EVERY arm ----
    fast.ACC2 = False; fast.SRCK = 0; fast.SPLITK = 1; fast.QBL = 16; fast.ATT_WARPS = 0
    scores = {}
    if req.get('score', True):
        eb_ = S.Engine(tb, None, 60, 7, 10)
        for nm_, rows_ in outs.items():
            n_tot = 0; b_top1 = b_top5 = b_nuc90 = b_nll = b_gap = b_H = 0.0; gaps_all = []
            for p, r in zip(outs_p[nm_], rows_):
                if not r['tokens']:
                    continue
                seq = p['ids'] + r['tokens']; lo = len(p['ids']) - 1
                tg_ = torch.tensor(r['tokens'], device=dev)
                lb = eb_.prefill(seq)[lo:-1].float()
                lse = torch.logsumexp(lb, -1, keepdim=True)
                lp = lb - lse
                pr = lp.exp()
                H = -(pr * lp).sum(-1)
                z_tok = lb.gather(1, tg_[:, None])[:, 0]
                gap = lb.max(-1).values - z_tok
                top1 = (lb.argmax(-1) == tg_)
                rank_gt = (lb > z_tok[:, None]).sum(-1)
                top5 = (rank_gt < 5)
                p_above = torch.where(lb > z_tok[:, None], pr, torch.zeros_like(pr)).sum(-1)
                nuc90 = (p_above < 0.90) | top1
                nll = -lp.gather(1, tg_[:, None])[:, 0]
                n_tot += len(tg_)
                b_top1 += float(top1.sum()); b_top5 += float(top5.sum()); b_nuc90 += float(nuc90.sum())
                b_nll += float(nll.sum()); b_gap += float(gap.sum()); b_H += float(H.sum())
                gaps_all.append(gap.cpu())
            n_ = max(n_tot, 1)
            gcat = torch.cat(gaps_all) if gaps_all else torch.zeros(1)
            sc = dict(
                arm=nm_, tokens=n_tot,
                bf16_nll=round(b_nll / n_, 4), bf16_ppl=round(math.exp(min(b_nll / n_, 20.0)), 3),
                bf16_top1=round(b_top1 / n_, 4), bf16_top5=round(b_top5 / n_, 4), bf16_nuc90=round(b_nuc90 / n_, 4),
                bf16_gap_mean=round(b_gap / n_, 4), bf16_gap_p95=round(float(torch.quantile(gcat, 0.95)), 3),
                bf16_gap_max=round(float(gcat.max()), 2), bf16_H_mean=round(b_H / n_, 4),
            )
            scores[nm_] = sc
            yield log(stage='score', **sc)

    # ---- Step 6: Save actual generated poem excerpts for human quality inspection ----
    sample_ids = set(req.get('sample_ids') or ['sonnet_lighthouse', 'sestina_salt', 'ghazal_trains', 'moby_ode', 'dracula_sonnets'])
    sample_chars = int(req.get('sample_chars', 2200))
    samples = {}
    for nm_, rows_ in outs.items():
        picked = [r for r in rows_ if r['id'] in sample_ids] or rows_[:3]
        samples[nm_] = [dict(id=r['id'], n=r['n'], rep4=r['rep4'], text=tok.decode(r['tokens'], skip_special_tokens=True)[:sample_chars]) for r in picked[:3]]
    yield log(stage='samples', texts=samples)
    yield log(stage='done', summary=summary, scores=scores, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
