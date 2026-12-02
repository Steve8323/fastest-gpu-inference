"""GPU runner for solo (one B300): load Llama-3.1-8B + EAGLE-3, validate every fast path against a reference, then time
plain and speculative single-user decoding per arm. Yields JSON-able records."""
import json, time, traceback
import torch
import solo as S
import fast

T0 = time.time()
EOS = {128001, 128008, 128009}
MODEL, EAGLE, SMALL = '/m8/llama31-8b-instruct', '/solo/eagle3', '/m1/llama32-1b-instruct'


def log(**kw):
    kw['t'] = round(time.time() - T0, 1); return kw


def load_sd(path):
    from safetensors.torch import load_file
    idx = json.load(open(f'{path}/model.safetensors.index.json'))
    sd = {}
    for f in sorted(set(idx['weight_map'].values())): sd.update(load_file(f'{path}/{f}'))
    return sd


def sync(): torch.cuda.synchronize()


def timed(fn, reps):
    sync(); t = time.perf_counter()
    for _ in range(reps): fn()
    sync(); return (time.perf_counter() - t) / reps


def kprof(fn, reps=3, top=28):
    """per-kernel GPU time of an eager call (ms per call, launches per call)."""
    try:
        from torch.profiler import profile, ProfilerActivity
        from torch.autograd import DeviceType
        fn(); sync()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(reps): fn()
            sync()
        agg = {}
        for e in p.events():
            if e.device_type != DeviceType.CUDA: continue
            if 'emcpy' in e.name or 'emset' in e.name: nm = e.name
            else: nm = e.name[:70]
            d = agg.setdefault(nm, [0, 0.0]); d[0] += 1; d[1] += getattr(e, 'device_time', None) or getattr(e, 'cuda_time', 0.0)
        rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
        tot = sum(v[1] for v in agg.values()) / reps / 1e3; n = sum(v[0] for v in agg.values()) / reps
        return dict(kernel_ms=round(tot, 3), launches=round(n, 1), top=[[k, round(v[0] / reps, 1), round(v[1] / reps / 1e3, 4)] for k, v in rows[:top]])
    except Exception as ex:
        return dict(error=repr(ex)[:300], tb=traceback.format_exc()[-600:])


@torch.no_grad()
def run(req):
    dev = torch.device('cuda')
    if req.get('gdc'):
        # FlashInfer's FP4 GEMM kernel signals its dependents (programmatic dependent launch) only at its very end, so the kernel
        # after every GEMM starts launching late. Patch the source BEFORE flashinfer is imported: signal right after the kernel's
        # own wait. Every kernel launched as a dependent here waits (griddepcontrol.wait) before it reads anything.
        import importlib.util, os
        d_ = importlib.util.find_spec('flashinfer').submodule_search_locations[0] + '/gemm/kernels/'; done_ = []
        for f_ in ('dense_blockscaled_gemm_sm100.py', 'dense_blockscaled_gemm_sm103.py'):
            try:
                s_ = open(d_ + f_).read(); a_ = '        griddepcontrol_wait()\n'
                if 'griddepcontrol_wait()\n        griddepcontrol_launch_dependents()' in s_: done_.append(f_ + ':already')
                elif s_.count(a_) == 1:
                    open(d_ + f_, 'w').write(s_.replace(a_, a_ + '        griddepcontrol_launch_dependents()\n')); done_.append(f_)
                else: done_.append(f_ + ':pattern_count_%d' % s_.count(a_))
            except Exception as ex: done_.append(f_ + ':' + repr(ex)[:120])
        import sys
        yield log(stage='gdc_patch', files=done_, flashinfer_loaded='flashinfer' in sys.modules)
    yield log(stage='start', gpu=torch.cuda.get_device_name(0), mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), torch=torch.__version__,
              sms=torch.cuda.get_device_properties(0).multi_processor_count)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    cfg = json.load(open(f'{MODEL}/config.json'))
    def enc_ids(text):
        msgs = ([{'role': 'system', 'content': req['system']}] if req.get('system') else []) + [{'role': 'user', 'content': text.strip()}]
        r = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
        ids = list(r['input_ids'] if isinstance(r, dict) else r)
        assert ids[0] == 128000 and ids[1] == 128006 and ids[-5] == 128009 and ids[-4] == 128006 and ids[-2] == 128007, ids[:3] + ids[-6:]
        return ids
    prompts = [dict(p, ids=enc_ids(p['text'])) for p in req['prompts']]
    if req.get('limit'): prompts = prompts[:req['limit']]
    prompts3 = [dict(p, ids=enc_ids(p['text'])) for p in (req.get('prompts3') or [])]            # third workload (wl=3): the 24 Python tasks, max_new3
    prompts2 = [dict(p, ids=enc_ids(p['text'])) for p in (req.get('prompts2') or [])]            # second workload (arm option wl=2), with max_new2
    calib_ids = [enc_ids(t) for t in req['calib']]
    max_new = req['max_new']; Stot = req.get('S', 2048)
    yield log(stage='prompts', n=len(prompts), lens=[len(p['ids']) for p in prompts], calib_lens=[len(c) for c in calib_ids], head=tok.decode(prompts[0]['ids'][:40]))
    from safetensors.torch import load_file
    # drafters: name -> (directory, key prefix, class). 'eagle' = yuhuili EAGLE-3 head, 'nebius' = Nebius retrain of the same head,
    # 'dflash' = z-lab DFlash block drafter, 'small' = Llama-3.2-1B.
    DR = {'eagle': ('/solo/eagle3', 'e'), 'nebius': ('/solo/eagle3_nebius', 'n'), 'dflash': ('/solo/dflash', 'd'), 'pard': ('/solo/pard2', 'p')}
    marms = req.get('marms') or []          # multi-user arms (multi.MultiEngine); for model building they count as arms of the head drafter
    allarms = req['arms'] + [dict(a_, mode=('spec2' if a_['mode'] == 'mspec' else 'plain'), drafter=('eagle' if str(a_.get('drafter', 'eagle')).startswith('eagle_') else a_.get('drafter', 'eagle')), efmt=a_.get('efmt', 'nvfp4')) for a_ in marms]      # 'eagle_ft' (fine-tuned copy) is built later from the eagle checkpoint
    used = sorted({a_.get('drafter', 'small') for a_ in allarms if a_['mode'] != 'plain'})
    heads = {}; hinfo = {}
    for nm_ in used:
        if nm_ == 'small': continue
        d_ = DR[nm_][0]; cf_ = json.load(open(f'{d_}/config.json'))
        sdh = torch.load(f'{d_}/pytorch_model.bin', map_location='cpu') if nm_ == 'eagle' else load_file(f'{d_}/model.safetensors')
        if nm_ == 'nebius':
            sdh = {k.replace('layers.0.', 'midlayer.'): v for k, v in sdh.items()}
            d2 = sdh['d2t'].long(); direct = bool((d2[1:] > d2[:-1]).all()) and int(d2[-1]) >= len(d2) + 100       # token ids vs offsets (yuhuili stores token - index)
            hinfo[nm_] = dict(d2t_head=d2[:6].tolist(), d2t_last=int(d2[-1]), direct=direct)
            sdh['d2t'] = d2 - torch.arange(len(d2)) if direct else d2
        if nm_ == 'pard':
            wp_ = torch.load(f'{d_}/warp_model.bin', map_location='cpu')['target_proj.weight']; sdh = ({k: v for k, v in sdh.items() if k != 'lm_head.weight'}, wp_)
            hinfo[nm_] = dict(proj=list(wp_.shape), K=req.get('pard_k', 16))
        heads[nm_] = (sdh, cf_)
    use_eagle = 'eagle' in heads
    sd = load_sd(MODEL); esd = heads['eagle'][0] if use_eagle else {}; ecfg = heads['eagle'][1] if use_eagle else None
    sd1 = load_file(f'{SMALL}/model.safetensors'); cfg1 = json.load(open(f'{SMALL}/config.json'))
    yield log(stage='loaded', keys=len(sd), drafters=used, head_info=hinfo, rope_theta=cfg.get('rope_theta'))

    SCR, ESCR = req.get('SCR', 64), req.get('ESCR', 128)
    fast.PDL = bool(req.get('pdl', True)); fast.BKS.update({int(k_): v_ for k_, v_ in (req.get('bks') or {}).items()})
    S.use_ops(S.TorchOps())
    tb = S.Target(cfg, sd, dev, 'bf16', Stot, SCR)
    eb = S.Eagle(ecfg, esd, tb.embed, dev, 'bf16', Stot, ESCR) if use_eagle else None

    def lm_for(L0, amax, key):
        """the target's LM head as a drafter output layer: same 4-bit weights, the drafter's own activation scale"""
        import copy
        l = copy.copy(L0); l.key = key
        l.gx = ((448 * 6) / (1.25 * amax.float().to(dev))).reshape(1).float(); l.inv_gx = (1.0 / l.gx).float(); l.alpha = (1.0 / (l.gx * l.gs)).float().reshape(1); l.gxf = float(l.gx)
        return l

    def make_drafter(nm, fmt, calib_=None):
        if nm == 'small': return S.Small(cfg1, sd1, dev, fmt, Stot, ESCR, calib=calib_)
        sdh_, cf_ = heads[nm]
        if nm == 'pard': return S.Pard(cf_, sdh_[0], sdh_[1], cfg['num_hidden_layers'], dev, fmt, Stot, ESCR, req.get('pard_k', 16), 16, calib=calib_)
        if nm == 'dflash':
            lm_ = S.Lin(tb.lm.w, 'bf16', ('d', 'lm')) if fmt == 'bf16' else lm_for(targets['nvfp4'].lm, calib_[('d', 'lm')], ('d', 'lm'))
            return S.DFlash(cf_, sdh_, tb, lm_, dev, fmt, Stot, ESCR, calib=calib_)
        return S.Eagle(cf_, sdh_, tb.embed, dev, fmt, Stot, ESCR, calib=calib_, name=DR[nm][1])
    TREE0 = {'eagle': (60, 7, 10), 'nebius': (60, 7, 10), 'dflash': (48, 8, 8), 'small': (36, 8, 4), 'pard': (60, 12, 8)}
    extra_b = {nm_: make_drafter(nm_, 'bf16') for nm_ in used if nm_ in ('nebius', 'dflash', 'pard')}
    sb = S.Small(cfg1, sd1, dev, 'bf16', Stot, ESCR)
    yield log(stage='bf16_built', gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))

    # ---- check 1: fast ops == reference ops (BF16), prompt logits
    e0 = S.Engine(tb, None, 60, 7, 10)
    a = e0.prefill(calib_ids[0]).float()
    chk = {}; flags = dict(fi_norm=False, triton_rope=False, triton_attn=False, sort_topk=True, fused_tree=False)
    for nm in ('fi_norm', 'triton_rope', 'triton_attn'):          # switch the fast kernels on one at a time; keep each only if it reproduces the reference
        try:
            S.use_ops(fast.FastOps(**dict(flags, **{nm: True}))); b = e0.prefill(calib_ids[0]).float()
            chk[nm] = dict(argmax_agree=float((a.argmax(-1) == b.argmax(-1)).float().mean()), max_abs=float((a - b).abs().max()), mean_abs=float((a - b).abs().mean()))
            flags[nm] = chk[nm]['argmax_agree'] >= 0.9 and chk[nm]['mean_abs'] < 0.15
        except Exception as ex:
            chk[nm] = dict(error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
    for k_, v_ in (req.get('ops') or {}).items(): flags[k_] = flags.get(k_, True) and v_
    ops = fast.FastOps(**flags); S.use_ops(ops)
    # unit checks of the fused-round kernels against their torch references
    kc = {}
    try:
        ref = S.TorchOps(); KVH, H, D, SL, SCR_ = 8, 32, 128, 512, 64
        for nm, M_, NA_ in (('plain', 1, 1), ('draft', 10, 8), ('verify', 60, 16), ('causal', 37, 0)):
            q_ = torch.randn(KVH, M_ * 4, D, device=dev, dtype=S.BF16); K_ = torch.randn(KVH, SL, D, device=dev, dtype=S.BF16) * 0.3; V_ = torch.randn(KVH, SL, D, device=dev, dtype=S.BF16)
            if NA_: lim_ = torch.full((M_,), 137, device=dev); A_ = torch.randint(0, SCR_, (M_, NA_), device=dev, dtype=torch.int32); A_[:, NA_ // 2 + 1:] = -1
            else: lim_ = torch.arange(M_, device=dev) + 100; A_ = None
            r_ = ref.attend(q_, K_, V_, (lim_, A_, SCR_), None, M_, H, KVH, D).float(); g_ = fast._attend2(q_, K_, V_, (lim_, A_, SCR_), M_, H, KVH, D).float()
            kc['attn2_' + nm] = [round(float((r_ - g_).abs().max()), 4), round(float((r_ - g_).abs().mean()), 5), round(float(r_.abs().mean()), 3)]
        qk_ = torch.randn(12, (H + 2 * KVH) * D, device=dev, dtype=S.BF16); ps_ = torch.arange(12, device=dev) + 40; cs_ = S.rope_cs(D, 1e6, 256).to(dev)
        qn_ = (1 + 0.1 * torch.randn(D, device=dev)).to(S.BF16); kn_ = (1 + 0.1 * torch.randn(D, device=dev)).to(S.BF16)
        Ka = torch.zeros(2, KVH, 256, D, device=dev, dtype=S.BF16); Kb = torch.zeros_like(Ka)
        q1_ = ref.rope_kv(qk_, ps_, cs_, Ka, slice(8, 20), H, KVH, D, qkn=(qn_, kn_, 1e-6)).float(); q2_ = fast.FastOps().rope_kv(qk_, ps_, cs_, Kb, slice(8, 20), H, KVH, D, qkn=(qn_, kn_, 1e-6)).float()
        kc['rope_qknorm'] = [round(float((q1_ - q2_).abs().max()), 4), round(float((Ka.float() - Kb.float()).abs().max()), 4)]
        for R_ in (1, 10):
            lg = (torch.randn(R_, 128256, device=dev) * 3).to(S.BF16); z_ = torch.zeros(128256, dtype=torch.long, device=dev); d2_ = torch.randint(0, 5, (128256,), device=dev)       # bf16 logits tie exactly: compare values, and that each index holds its value
            v1, t1 = ref.head_topk(lg, z_, 10); v2, t2 = fast._head_topk(lg, z_, 10); lp_ = torch.log_softmax(lg.float(), -1)
            v3, t3 = fast._head_topk(lg, d2_, 10)
            kc[f'head_topk_{R_}'] = [bool(torch.equal(t3, t2 + d2_[t2])) and bool((t2.sort(-1).values.diff(dim=-1) != 0).all()), round(max(float((v1 - v2).abs().max()), float((lp_.gather(1, t2) - v2).abs().max())), 5)]
        ok_k = all(v[0] < 0.08 for k_, v in kc.items() if k_.startswith('attn2')) and all(v[0] and v[1] < 1e-2 for k_, v in kc.items() if k_.startswith('head'))
    except Exception as ex:
        ok_k = False; kc['error'] = repr(ex)[:400]; kc['tb'] = traceback.format_exc()[-2500:]
    flags['fused_tree'] = ok_k and flags['triton_attn'] and (req.get('ops') or {}).get('fused_tree', True)
    ops = fast.FastOps(**flags); S.use_ops(ops)
    try:        # sampling kernels vs the torch reference (bf16 logits tie exactly, which reorders equal candidates: agreement, not identity)
        sp_ = (0.7, 20, 0.8, 4321); lg = (torch.randn(256, 128256, device=dev) * 3).to(S.BF16); ps_ = torch.arange(256, device=dev) + 77
        t1 = ref.pick(lg, ps_, sp_); t2 = fast._head_topk_s(lg, None, 1, sp_, ps_, 1, sp_[2])[1][:, 0]
        v1, k1 = ref.head_topk(lg[:16], z_, 10, sp_, ps_[:16]); v2, k2 = fast._head_topk_s(lg[:16], z_, 10, sp_, ps_[:16], 2, 2.0)
        kc['samp_pick_agree'] = round(float((t1 == t2).float().mean()), 4); kc['samp_top1_agree'] = round(float((k1[:, 0] == k2[:, 0]).float().mean()), 4)
        ops.fused_samp = kc['samp_pick_agree'] >= 0.9 and kc['samp_top1_agree'] >= 0.85
    except Exception as ex:
        ops.fused_samp = False; kc['samp_error'] = repr(ex)[:300]; kc['tb'] = traceback.format_exc()[-2500:]
    kc['fused_samp'] = ops.fused_samp
    yield log(stage='check_fast_ops', **chk, kernels={k_: v for k_, v in kc.items() if k_ != 'tb'}, using=flags, logit_scale=float(a.abs().mean()))
    if 'tb' in kc: yield log(stage='check_tb', tb=kc['tb'])
    if any('tb' in v_ for v_ in chk.values()): yield log(stage='check_tb', tb=[v_.get('tb') for v_ in chk.values()])

    # ---- check 2: plain decoding == HuggingFace greedy (BF16)
    if req.get('hf_check'):
        try:
            from transformers import AutoModelForCausalLM
            hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map='cuda')
            e0.capture('plain', e0.plain_step); res = []
            for c in calib_ids[:3]:
                ref = hf.generate(torch.tensor([c], device=dev), max_new_tokens=48, do_sample=False, temperature=None, top_p=None, pad_token_id=128009)[0, len(c):].tolist()
                got, _ = e0.generate(c, 48, EOS, 'plain')
                ref = ref[:len(got)]
                first = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), None); gap = None
                if first is not None:        # HF's own logits at the first differing position: how close were the two tokens?
                    lg = hf(torch.tensor([c + ref[:first]], device=dev)).logits[0, -1].float(); gap = float(lg[ref[first]] - lg[got[first]])
                res.append(dict(n=len(got), first_diff=first, hf_gap=gap, text=tok.decode(got)[:120]))
            del hf; torch.cuda.empty_cache()
            yield log(stage='check_hf', results=res)
        except Exception as ex:
            yield log(stage='check_hf', error=repr(ex)[:400], tb=traceback.format_exc()[-1200:])

    # ---- calibration of activation ranges (BF16 model, calibration prompts only)
    # ---- calibration text = each calibration prompt + the BF16 model's own greedy answer (never the benchmark prompts)
    gq = set(req.get('gptq') or [])
    if 'plain' not in e0.graphs: e0.capture('plain', e0.plain_step)
    cal_seqs = [c + e0.generate(c, req.get('calib_new', 160), EOS, 'plain')[0] for c in calib_ids]
    import os
    have_pre = bool(gq and req.get('gptq_tag') and os.path.exists(f"/solo/gptq/{req.get('gptq_tag')}.pt"))      # cached codes: no Hessians needed
    S.CAL = {}; S.GRAM = {} if (gq and not have_pre) else None
    ec = S.Engine(tb, sb, 36, 8, 4); cr = cn = 0
    for q_ in cal_seqs:
        S.GRAM_FOR = tuple(gq); ec.prefill(q_); S.GRAM_FOR = tuple(gq - {'t'})        # target Hessians from real text rows only
        for _ in range(req.get('calib_rounds', 12)): ec.round2(); cr += 1; cn += int(ec.outs[0, 0])
    if use_eagle:
        ec2 = S.Engine(tb, eb, 60, 7, 10); S.GRAM_FOR = tuple(gq - {'t', 's'})
        for q_ in cal_seqs:
            ec2.prefill(q_)
            for _ in range(req.get('calib_rounds', 12)): ec2.round2()
    S.GRAM_FOR = ()
    tau_cal = {}
    for nm_, dr_ in extra_b.items():                      # activation ranges of the other drafters (same calibration text)
        ecx = S.Engine(tb, dr_, *TREE0[nm_]); r_ = n_ = 0
        for q_ in cal_seqs:
            ecx.prefill(q_)
            for _ in range(req.get('calib_rounds', 12)): ecx.round2(); r_ += 1; n_ += int(ecx.outs[0, 0])
        tau_cal[nm_] = round(n_ / r_, 2)
    calib = S.CAL; gram = S.GRAM; S.CAL = None; S.GRAM = None
    asc = req.get('amax_scale')               # {key prefix: factor} on the calibrated activation ranges, e.g. {'t': 0.8}
    if asc: calib = {k: (v * float(asc[k[0]]) if k[0] in asc else v) for k, v in calib.items()}
    yield log(stage='calibrated', tau_eager_bf16=tau_cal, n=len(calib), tau_eager_small=cn / cr, calib_tokens=sum(len(q_) for q_ in cal_seqs), gram_keys=len(gram or {}),
              sample={str(k): round(float(v), 2) for k, v in list(calib.items())[:4]})

    # ---- GPTQ: calibrated NVFP4 codes (same format and kernels as round-to-nearest; only the rounding choices differ)
    pre = {}
    if gq:
        import sys, os
        sys.path.insert(0, '/opt/tb'); import gptq_nvfp4 as GQ; import flashinfer
        tag = req.get('gptq_tag'); cache_f = f'/solo/gptq/{tag}.pt' if tag else None; tg = time.time(); fails = []
        if cache_f and os.path.exists(cache_f):
            pre = torch.load(cache_f, map_location=dev); src = 'cache'
        else:
            src = 'computed'; lay = GQ.layout_check(dev)
            for key in sorted(gram.keys(), key=str):
                Hm, nr = gram[key]; W = S.REG[key].w
                try:
                    Q, Sc, ts = GQ.gptq_codes(W, Hm)
                    wq0, wsf0 = flashinfer.fp4_quantize(W.contiguous(), (1.0 / ts).reshape(1).float(), 16, False, True)
                    pre[key] = GQ.pack(Q, Sc, ts, wq0, wsf0); del Q, Sc
                except Exception as ex:
                    fails.append([str(key), repr(ex)[:160]])
                gram[key] = None
            if cache_f:
                os.makedirs('/solo/gptq', exist_ok=True); torch.save({k: tuple(t.cpu() for t in v) for k, v in pre.items()}, cache_f)
        del gram; torch.cuda.empty_cache()
        yield log(stage='gptq', source=src, keys=len(pre), secs=round(time.time() - tg, 1), fails=fails[:6], n_fail=len(fails), layout=(lay if src == 'computed' else None))

    targets = {'bf16': tb}; eagles = {('eagle', 'bf16'): eb, ('small', 'bf16'): sb}
    for nm_, dr_ in extra_b.items(): eagles[(nm_, 'bf16')] = dr_
    F4 = ('nvfp4', 'nvfp4g')
    need4 = any(a_['fmt'].split('@')[0] in F4 for a_ in allarms); neede4 = any(a_.get('efmt') in F4 and a_.get('drafter') == 'eagle' for a_ in allarms)
    needs4 = any(a_.get('efmt') in F4 and a_.get('drafter', 'small') == 'small' and a_['mode'] != 'plain' for a_ in allarms)
    if need4:
        tb4 = time.time()
        t4 = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=calib); targets['nvfp4'] = t4
        e4 = S.Engine(t4, None, 60, 7, 10)
        S.FUSEQ = False; a4 = e4.prefill(calib_ids[0]).float()
        info = dict(vs_bf16_argmax=float((a4.argmax(-1) == a.argmax(-1)).float().mean()), build_s=round(time.time() - tb4, 1))
        if req.get('fuseq', True):
            try:
                import flashinfer
                L0 = t4.layers[3]['gu']; Ld = t4.layers[3]['down']; fq = {}
                for M_ in (1, 10, 60):
                    h_ = torch.randn(M_, tb.HS, device=dev, dtype=S.BF16) * 2; a_ = torch.randn_like(h_) * 0.5; w_ = t4.layers[3]['ln2']
                    h1 = h_.clone(); x1 = ops.add_rmsnorm(a_.clone(), h1, w_, t4.eps); q1, s1 = flashinfer.fp4_quantize(x1.contiguous(), L0.gx, 16, False, True)
                    h2 = h_.clone(); q2, s2 = fast.q_add_norm(a_, h2, w_, L0.gxf, t4.eps)
                    gu_ = torch.randn(M_, 2 * Ld.K, device=dev, dtype=S.BF16) * 2
                    q3, s3 = flashinfer.fp4_quantize(ops.silu_mul(gu_).contiguous(), Ld.gx, 16, False, True); q4, s4 = fast.q_silu(gu_, Ld.gxf)
                    n1 = s1.numel(); n3 = s3.numel()
                    fq[M_] = [float((q1.view(torch.uint8) == q2).float().mean()), float((s1.view(torch.uint8).flatten()[:n1] == s2.flatten()[:n1]).float().mean()), float((h1 == h2).float().mean()),
                              float((q3.view(torch.uint8) == q4).float().mean()), float((s3.view(torch.uint8).flatten()[:n3] == s4.flatten()[:n3]).float().mean()), n1, int(s2.numel()), n3, int(s4.numel())]
                info['fuseq_bytes'] = fq
                S.FUSEQ = all(min(v[:5]) >= 0.97 for v in fq.values())      # ~1.5% of codes differ: the two norm kernels round the last bf16 bit differently
            except Exception as ex:
                S.FUSEQ = False; info.update(fuseq_error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
        yield log(stage='nvfp4_built', fuseq=S.FUSEQ, **info, gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    if need4 and 't' in gq:
        targets['nvfp4g'] = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=calib, pre=pre)
    for fm_ in sorted({a_['fmt'] for a_ in allarms if '@' in a_['fmt']}):
        # 'nvfp4g@0.8': the same 4-bit weights with the target's activation ranges scaled (an independent numeric draw of the 4-bit text)
        b_, sc_ = fm_.split('@'); cal_ = {k: (v * float(sc_) if k[0] == 't' else v) for k, v in calib.items()}
        targets[fm_] = S.Target(cfg, sd, dev, 'nvfp4', Stot, SCR, calib=cal_, pre=(pre if b_ == 'nvfp4g' else None))
    if neede4:
        eagles[('eagle', 'nvfp4')] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=any(a_.get('mq') for a_ in allarms))
        mq_ = any(a_.get('mq') for a_ in allarms)
        if 'e' in gq: eagles[('eagle', 'nvfp4g')] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, pre=pre, mq=mq_)
        for ef_ in sorted({a_.get('efmt') for a_ in req['arms'] if str(a_.get('efmt', '')).startswith('hp:')}):
            # ablation heads: the named linears dense bf16, the rest 4-bit (which of the head's GEMMs loses the tokens/round?)
            eagles[('eagle', ef_)] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=mq_, hp=set(ef_[3:].split('+')))
        if req.get('hgptq'):
            # GPTQ codes for the draft head only (the target keeps its cached codes), incl. the merged LM + q/k/v head (same input as the
            # LM head, so the LM head's Hessian). Variants: Hessian source 'narrow' = the original pass (BF16 target, calibration
            # answers + 12 rounds) or 'broad' = 4-bit target with the serving tree and margin, fresh answers to the calibration
            # prompts plus long-document prompts built from those answers; and the Hessian damping.
            try:
                import sys
                sys.path.insert(0, '/opt/tb'); import gptq_nvfp4 as GQ; import flashinfer
                th_ = time.time(); HSe = eb.HS
                Wcat = torch.cat([eb.lm.w, (eb.qkv.w[:, HSe:].float() * (eb.ln_hid.float() / eb.norm.float())[None, :]).to(S.BF16)])
                Wsrc = {('e', 'fc'): eb.fc.w, ('e', 'qkv'): eb.qkv.w, ('e', 'o'): eb.o.w, ('e', 'gu'): eb.gu.w, ('e', 'down'): eb.down.w, ('e', 'lm'): eb.lm.w, ('e', 'lmq'): Wcat}
                def collect(tgt_, seqs, rounds, tree, relax, stop):
                    S.CAL = {}; S.GRAM = {}; S.GRAM_FOR = ('e',); nr_ = 0
                    try:
                        eng_ = S.Engine(tgt_, eb, *tree); eng_.relax = relax
                        for q_ in seqs:
                            eng_.prefill(q_)
                            for _ in range(rounds):
                                eng_.round2(); nr_ += 1; o_ = eng_.outs[0].tolist()
                                if stop and any(t_ in EOS for t_ in o_[1:1 + o_[0]]): break
                        return S.CAL, S.GRAM, nr_
                    finally:
                        S.CAL = None; S.GRAM = None; S.GRAM_FOR = ()
                srcs = {}; info_ = {}; import os
                hc_ = {v_['name']: f"/solo/gptq/head_{v_['tag']}.pt" for v_ in req['hgptq'] if v_.get('tag')}        # cached head codes + activation ranges
                todo_ = [v_ for v_ in req['hgptq'] if not (v_['name'] in hc_ and os.path.exists(hc_[v_['name']]))]
                info_['cached'] = [v_['name'] for v_ in req['hgptq'] if v_ not in todo_]
                if any(v_['src'] == 'narrow' for v_ in todo_): srcs['narrow'] = collect(tb, cal_seqs, req.get('calib_rounds', 12), (60, 7, 10), None, False)
                if any(v_['src'] == 'broad' for v_ in todo_):
                    ans_ = [tok.decode(q_[len(c_):], skip_special_tokens=True) for q_, c_ in zip(cal_seqs, calib_ids)]
                    heads_ = ['Summarize the following text in about 150 words, then list three questions it leaves open.', 'Translate the following text into German, then into French.',
                              'Using only the text below, answer: what are its main points, and which claim is the least supported?']
                    docs_ = [enc_ids(heads_[i_ % 3] + '\n\n' + '\n\n'.join(ans_[4 * i_:4 * i_ + 4])) for i_ in range(6)]
                    srcs['broad'] = collect(targets.get('nvfp4g') or targets['nvfp4'], calib_ids + docs_, 40, (48, 9, 6), 1.0, True)
                    info_['doc_lens'] = [len(d_) for d_ in docs_]
                for nm_, (c_, g_, nr_) in srcs.items(): info_[nm_] = dict(rounds=nr_, rows={str(k_): int(v_[1]) for k_, v_ in g_.items()})
                for v_ in req['hgptq']:
                    if v_ not in todo_:
                        d_ = torch.load(hc_[v_['name']], map_location=dev)
                        eagles[('eagle', 'gq:' + v_['name'])] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib={**calib, **d_['cal']}, pre=d_['pre'], mq=mq_)
                        continue
                    c_, g_, _ = srcs[v_['src']]; pre_ = {}
                    for key_, W_ in Wsrc.items():
                        Hm_ = g_[('e', 'lm') if key_[1] == 'lmq' else key_][0].clone()
                        Q_, Sc_, ts_ = GQ.gptq_codes(W_, Hm_, percdamp=float(v_['damp']))
                        wq0, wsf0 = flashinfer.fp4_quantize(W_.contiguous(), (1.0 / ts_).reshape(1).float(), 16, False, True)
                        pre_[key_] = GQ.pack(Q_, Sc_, ts_, wq0, wsf0); del Q_, Sc_, Hm_
                    cal_ = dict(calib)
                    for k_, a_ in c_.items():
                        if k_[0] == 'e' and k_ in cal_: cal_[k_] = torch.maximum(cal_[k_], a_)
                    eagles[('eagle', 'gq:' + v_['name'])] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=cal_, pre=pre_, mq=mq_)
                    if v_['name'] in hc_:
                        os.makedirs('/solo/gptq', exist_ok=True)
                        torch.save(dict(pre={k_: tuple(t_.cpu() for t_ in p_) for k_, p_ in pre_.items()}, cal={k_: a_.cpu() for k_, a_ in cal_.items() if k_[0] == 'e'}), hc_[v_['name']])
                del srcs; torch.cuda.empty_cache()
                yield log(stage='hgptq', secs=round(time.time() - th_, 1), variants=[v_['name'] for v_ in req['hgptq']], **info_)
            except Exception as ex:
                S.CAL = None; S.GRAM = None; S.GRAM_FOR = ()
                yield log(stage='hgptq', error=repr(ex)[:400], tb=traceback.format_exc()[-2500:])
        if any(a_.get('efmt') == 'cal4' for a_ in req['arms']):
            # the head's activation ranges re-measured with the 4-bit target producing the features (what the head sees when serving)
            try:
                S.CAL = {}; ecq = S.Engine(targets.get('nvfp4g') or targets['nvfp4'], eb, 60, 7, 10)
                for q_ in cal_seqs:
                    ecq.prefill(q_)
                    for _ in range(req.get('calib_rounds', 12)): ecq.round2()
                cal4 = S.CAL; S.CAL = None; calib4 = dict(calib); rat_ = {}
                for k_, v_ in cal4.items():
                    if k_[0] == 'e' and k_ in calib: rat_[str(k_)] = round(float(v_ / calib[k_]), 3); calib4[k_] = v_
                eagles[('eagle', 'cal4')] = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib4, mq=mq_)
                yield log(stage='cal4', amax_ratio_fp4_over_bf16=rat_)
            except Exception as ex:
                S.CAL = None; yield log(stage='cal4', error=repr(ex)[:400], tb=traceback.format_exc()[-2000:])
        if any(a_.get('efmt') == 'w4a16' for a_ in req['arms']):       # the head's GEMMs as W4A16 (4-bit weights, bf16 activations)
            try:
                e16 = S.Eagle(ecfg, esd, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=mq_, a16=True); eagles[('eagle', 'w4a16')] = e16
                x_ = torch.randn(6, e16.gu.K, device=dev, dtype=S.BF16); ref_ = x_.float() @ eb.gu.w.float().t(); rel_ = lambda y_: round(float((y_.float() - ref_).norm() / ref_.norm()), 4)
                e4_ = eagles[('eagle', 'nvfp4')]
                yield log(stage='w4a16_built', gu_rel_w4a16=rel_(e16.gu.mm(x_)), gu_rel_w4a4=rel_(e4_.gu.mm(e4_.gu.q(x_))), bp=list(e16.gu.bp.shape), sfp=list(e16.gu.sfp.shape))
            except Exception as ex:
                yield log(stage='w4a16_built', error=repr(ex)[:400], tb=traceback.format_exc()[-2000:])
        yield log(stage='eagle_nvfp4_built')

    for nm_ in extra_b:
        if any(a_.get('efmt') in F4 and a_.get('drafter') == nm_ for a_ in allarms): eagles[(nm_, 'nvfp4')] = make_drafter(nm_, 'nvfp4', calib)
    if needs4:
        eagles[('small', 'nvfp4')] = S.Small(cfg1, sd1, dev, 'nvfp4', Stot, ESCR, calib=calib)
        if 's' in gq: eagles[('small', 'nvfp4g')] = S.Small(cfg1, sd1, dev, 'nvfp4', Stot, ESCR, calib=calib, pre=pre)
        yield log(stage='small_nvfp4_built', gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
    del sd, sd1

    # ---- unit check of the fused rope/attention/quantize kernel against the separate kernels
    if req.get('attn3', True) and flags['fused_tree']:
        try:
            a3 = {}
            for mn_, tm_ in ([('8b', targets['nvfp4'])] if need4 else [('8b', tb)]) + ([('1b', eagles[('small', 'nvfp4')].m)] if needs4 else []):
                H_, KVH_, D_ = tm_.H, tm_.KVH, tm_.D; Lo = tm_.layers[0]['o']
                for nm_, M_, self_ in (('self', 8, True), ('self1', 1, True), ('tree', 60, False)):
                    qkv_ = torch.randn(M_, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); pos_ = torch.arange(M_, device=dev) + 200; lim_ = torch.full((M_,), 450, device=dev)
                    KVa = (torch.randn(2, KVH_, 1024, D_, device=dev) * 0.3).to(S.BF16); KVb = KVa.clone(); scr_ = max(128, fast.BKS.get(D_, fast.BK))
                    A_ = torch.full((M_, 8), -1, dtype=torch.int32, device=dev); A_[:, 0] = torch.arange(M_, device=dev)
                    A_[:, 1] = 100 if self_ else (torch.arange(M_, device=dev) - 1).clamp(min=0)
                    sp_ = (lim_, A_, scr_)
                    q_ = ops.rope_kv(qkv_, pos_, tm_.cs, KVa, slice(0, M_), H_, KVH_, D_); ao_ = ops.attend(q_, KVa[0], KVa[1], sp_, None, M_, H_, KVH_, D_)
                    r1 = Lo.q(ao_); r2 = fast._attend3(qkv_, pos_, tm_.cs, KVb, slice(0, M_), sp_, H_, KVH_, D_, Lo, self_, ops)
                    if isinstance(r1, tuple):
                        n1 = r1[1].numel()
                        a3[f'{mn_}_{nm_}'] = [round(float((r1[0].view(torch.uint8) == r2[0].view(torch.uint8)).float().mean()), 4),
                                              round(float((r1[1].view(torch.uint8).flatten()[:n1] == r2[1].view(torch.uint8).flatten()[:n1]).float().mean()), 4), float((KVa.float() - KVb.float()).abs().max())]
                    else:
                        a3[f'{mn_}_{nm_}'] = [round(float((r1.float() - r2.float()).abs().max()), 4), 1.0, float((KVa.float() - KVb.float()).abs().max())]
            if neede4 and S.FUSEQ:
                ee = eagles[('eagle', 'nvfp4')]; import flashinfer
                tok_ = torch.randint(0, 128000, (10,), device=dev); hid_ = torch.randn(10, ee.HS, device=dev, dtype=S.BF16) * 2
                xr = torch.cat([ops.rmsnorm(torch.nn.functional.embedding(tok_, ee.embed), ee.ln_in, ee.eps), ops.rmsnorm(hid_, ee.ln_hid, ee.eps)], -1)
                q1, s1 = flashinfer.fp4_quantize(xr.contiguous(), ee.qkv.gx, 16, False, True); q2, s2 = fast.q_draft_in(tok_, ee.embed, hid_, ee.ln_in, ee.ln_hid, ee.qkv.gxf, ee.eps)
                n1 = s1.numel(); di = [round(float((q1.view(torch.uint8) == q2).float().mean()), 4), round(float((s1.view(torch.uint8).flatten()[:n1] == s2.flatten()[:n1]).float().mean()), 4)]
                ops.draft_in = di[0] >= 0.97 and di[1] >= 0.97; a3['draft_in'] = di + [0.0]
                try:        # gather / broadcast / bias variants of the same kernel and the add+norm copy output: must equal the separate launches exactly
                    src_ = torch.randn(12, ee.HS, device=dev, dtype=S.BF16) * 2; ix_ = torch.randint(0, 12, (10,), device=dev); i1_ = torch.tensor([7], device=dev)
                    b_ = (torch.randn(ee.HS, device=dev) * 0.3).to(S.BF16); eqs = []
                    s10_ = src_[:10].contiguous()
                    for hr_, sr_, kw_ in ((src_[ix_], src_, dict(idx=ix_)), (src_[i1_].expand(10, -1).contiguous(), src_, dict(idx=i1_, bcast=True)), (s10_ + b_, s10_, dict(bias=b_)), (src_[ix_] + b_, src_, dict(idx=ix_, bias=b_))):
                        q1, s1 = fast.q_draft_in(tok_, ee.embed, hr_, ee.ln_in, ee.ln_hid, ee.qkv.gxf, ee.eps); q1 = q1.clone(); s1 = s1.clone()
                        (q2, s2), hd_ = fast.q_draft_in2(tok_, ee.embed, sr_, ee.ln_in, ee.ln_hid, ee.qkv.gxf, ee.eps, **kw_)
                        eqs.append(bool(torch.equal(q1, q2)) and bool(torch.equal(s1, s2)) and bool(torch.equal(hd_, hr_)))
                    Lg = t4.layers[3]['gu']; h_ = torch.randn(10, tb.HS, device=dev, dtype=S.BF16) * 2; a_ = torch.randn_like(h_) * 0.5; w_ = t4.layers[3]['ln2']
                    h1 = h_.clone(); q1, s1 = fast.q_add_norm(a_, h1, w_, Lg.gxf, t4.eps); q1 = q1.clone(); s1 = s1.clone()
                    h2 = h_.clone(); c2 = torch.zeros_like(h_); q2, s2 = fast.q_add_norm(a_, h2, w_, Lg.gxf, t4.eps, copy=c2)
                    eqs.append(bool(torch.equal(q1, q2)) and bool(torch.equal(s1, s2)) and bool(torch.equal(h1, h2)) and bool(torch.equal(c2, h2)))
                    ops.draft_in2 = ops.draft_in and all(eqs[:4]); ops.norm_copy = eqs[4]; a3['fuse_eq'] = eqs
                except Exception as ex:
                    ops.draft_in2 = False; ops.norm_copy = False; a3['fuse_error'] = repr(ex)[:300]; a3['fuse_tb'] = traceback.format_exc()[-1800:]
                if ee.lmq is not None:
                    try:      # merged head: the table kernel must equal its torch definition; its q/k/v and logits are compared with the separate GEMMs
                        G_ = torch.randn(12, ee.NVd + ee.qtab.shape[1], device=dev, dtype=S.BF16); hs_ = torch.randn(12, ee.HS, device=dev, dtype=S.BF16)
                        o_, hd_ = fast.q_qkv_tab(tok_, ee.qtab, G_, ee.NVd, hs_, ix_, False); o1_, hd1_ = fast.q_qkv_tab(tok_, ee.qtab, G_, ee.NVd, hs_, i1_, True)
                        eq_ = [bool(torch.equal(o_, (ee.qtab[tok_].float() + G_[ix_, ee.NVd:].float()).to(S.BF16))), bool(torch.equal(hd_, hs_[ix_])),
                               bool(torch.equal(o1_, (ee.qtab[tok_].float() + G_[i1_, ee.NVd:].float()).to(S.BF16))), bool(torch.equal(hd1_, hs_[i1_].expand(10, -1)))]
                        hh_ = torch.randn(10, ee.HS, device=dev, dtype=S.BF16) * 2; z_ = torch.zeros_like(hh_); ar10 = torch.arange(10, device=dev)
                        Gm = ee.lmq.mm(ee.lmq.add_norm(z_, hh_.clone(), ee.norm, ee.eps)).float(); lg0 = ee.lm.mm(ee.lm.add_norm(z_, hh_.clone(), ee.norm, ee.eps)).float()
                        q_mq = fast.q_qkv_tab(tok_, ee.qtab, Gm.to(S.BF16), ee.NVd, hh_, ar10, False)[0].float()
                        q_ref = ee.qkv.mm(fast.q_draft_in(tok_, ee.embed, hh_.clone(), ee.ln_in, ee.ln_hid, ee.qkv.gxf, ee.eps)).float()
                        q_bf = torch.cat([ops.rmsnorm(torch.nn.functional.embedding(tok_, ee.embed), ee.ln_in, ee.eps), ops.rmsnorm(hh_.clone(), ee.ln_hid, ee.eps)], -1).float() @ eb.qkv.w.float().t()
                        rel = lambda a_, b_: round(float((a_ - b_).norm() / b_.norm()), 4)
                        a3['mq'] = dict(eq=eq_, ratio=ee.mq_ratio, qkv_mq_vs_bf16=rel(q_mq, q_bf), qkv_fp4_vs_bf16=rel(q_ref, q_bf), logits_mq_vs_fp4=rel(Gm[:, :ee.NVd], lg0),
                                        top1_same=float((Gm[:, :ee.NVd].argmax(-1) == lg0.argmax(-1)).float().mean()))
                        ops.mq_ok = all(eq_) and a3['mq']['qkv_mq_vs_bf16'] < 2.5 * max(a3['mq']['qkv_fp4_vs_bf16'], 0.02)
                    except Exception as ex:
                        ops.mq_ok = False; a3['mq_error'] = repr(ex)[:300]; a3['mq_tb'] = traceback.format_exc()[-1800:]
            # split-key variant of the same kernel (long contexts): compared on the unquantized bf16 output (fp32 summation order and
            # the bf16 rounding of the probabilities differ, so codes can flip; the values must agree to rounding level)
            try:
                tm_ = targets['nvfp4'] if need4 else tb; H_, KVH_, D_ = tm_.H, tm_.KVH, tm_.D; Lo = tb.layers[0]['o']; sk = {}
                for nm_, M_, self_ in (('self', 8, True), ('self1', 1, True), ('tree', 60, False), ('causal', 40, False)):
                    qkv_ = torch.randn(M_, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); pos_ = torch.arange(M_, device=dev) + 900; lim_ = torch.full((M_,), 850, device=dev)
                    KVa = (torch.randn(2, KVH_, 1024, D_, device=dev) * 0.3).to(S.BF16); KVb = KVa.clone()
                    A_ = torch.full((M_, 8), -1, dtype=torch.int32, device=dev); A_[:, 0] = torch.arange(M_, device=dev); A_[:, 1] = 100 if self_ else (torch.arange(M_, device=dev) - 1).clamp(min=0)
                    if nm_ == 'causal': A_ = None
                    sp_ = (lim_, A_, max(128, fast.BKS.get(D_, fast.BK)))
                    fast.SPLITK = 1; r1 = fast._attend3(qkv_, pos_, tm_.cs, KVa, slice(0, M_), sp_, H_, KVH_, D_, Lo, self_, ops).float().clone()
                    for ks_, qbl_ in ((2, 16), (4, 16), (1, 32), (1, 64), (2, 64)):
                        fast.SPLITK = ks_; fast.QBL = qbl_; r2 = fast._attend3(qkv_, pos_, tm_.cs, KVb, slice(0, M_), sp_, H_, KVH_, D_, Lo, self_, ops).float(); fast.SPLITK = 1; fast.QBL = 16
                        sk[f'{nm_}_k{ks_}q{qbl_}'] = [round(float((r1 - r2).abs().mean() / r1.abs().mean()), 5), round(float((r1 - r2).abs().max()), 4), round(float(r1.abs().mean()), 4), float((KVa.float() - KVb.float()).abs().max())]
                ops.split_ok = all(v[0] < 0.02 and v[3] <= 0.02 for v in sk.values()); a3['splitk'] = sk; a3['split_ok'] = ops.split_ok
            except Exception as ex:
                fast.SPLITK = 1; fast.QBL = 16; ops.split_ok = False; a3['splitk_error'] = repr(ex)[:300]; a3['splitk_tb'] = traceback.format_exc()[-1800:]
            # scratch keys rotated inside the attention kernel (no rope kernel) for tree verification: same reference, both chunk sizes
            try:
                tm_ = targets['nvfp4'] if need4 else tb; H_, KVH_, D_ = tm_.H, tm_.KVH, tm_.D; Lo = tm_.layers[0]['o']; sr = {}
                for cb_ in (32, 64):
                    for M_ in (60, 33):
                        qkv_ = torch.randn(M_, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); pos_ = torch.arange(M_, device=dev) // 3 + 200; lim_ = torch.full((M_,), 199, device=dev)
                        KVa = (torch.randn(2, KVH_, 1024, D_, device=dev) * 0.3).to(S.BF16); KVb = KVa.clone(); scr_ = max(128, fast.BKS.get(D_, fast.BK))
                        A_ = torch.full((M_, 8), -1, dtype=torch.int32, device=dev); ar_ = torch.arange(M_, device=dev); A_[:, 0] = ar_; A_[:, 1] = (ar_ - 1).clamp(min=0); A_[:, 2] = ar_ // 2; A_[:, 3] = ar_ // 7
                        sp_ = (lim_, A_, scr_)
                        q_ = ops.rope_kv(qkv_, pos_, tm_.cs, KVa, slice(0, M_), H_, KVH_, D_); ao_ = ops.attend(q_, KVa[0], KVa[1], sp_, None, M_, H_, KVH_, D_)
                        r1 = Lo.q(ao_); fast.SRCK = cb_; r2 = fast._attend3(qkv_, pos_, tm_.cs, KVb, slice(0, M_), sp_, H_, KVH_, D_, Lo, False, ops); fast.SRCK = 0
                        kvd = float((KVa.float() - KVb.float()).abs().max())
                        if isinstance(r1, tuple):
                            n1 = r1[1].numel()
                            sr[f'c{cb_}_M{M_}'] = [round(float((r1[0].view(torch.uint8) == r2[0].view(torch.uint8)).float().mean()), 4),
                                                    round(float((r1[1].view(torch.uint8).flatten()[:n1] == r2[1].view(torch.uint8).flatten()[:n1]).float().mean()), 4), kvd]
                        else: sr[f'c{cb_}_M{M_}'] = [round(float((r1.float() - r2.float()).abs().max()), 4), 1.0, kvd]
                a3['srck'] = sr
            except Exception as ex:
                fast.SRCK = 0; a3['srck_error'] = repr(ex)[:300]; a3['srck_tb'] = traceback.format_exc()[-1500:]
            quant = need4 and S.FUSEQ
            good = lambda v: (v[0] >= 0.93 and v[1] >= 0.95 if quant else v[0] < 0.05) and v[2] <= 0.02      # cache rows may differ in the last bf16 bit
            ops.attn3 = all(good(v) for k_, v in a3.items() if 'tree' in k_ and isinstance(v, list)); ops.attn3_self = all(good(v) for k_, v in a3.items() if 'self' in k_ and isinstance(v, list))
            ops.srck_ok = 'srck' in a3 and all(good(v) for v in a3['srck'].values()); a3['srck_ok'] = ops.srck_ok
            a3['draft_in_on'] = ops.draft_in
            yield log(stage='check_attn3', results=a3, attn3=ops.attn3, attn3_self=ops.attn3_self, quantized=bool(quant))
        except Exception as ex:
            ops.attn3 = False; yield log(stage='check_attn3', error=repr(ex)[:400], tb=traceback.format_exc()[-2500:])

    # ---- FP4 GEMM micro-benchmark: all body GEMMs of one pass as a CUDA graph, per model, backend and row count
    if req.get('bench_gemm') and need4:
        import flashinfer, splitk_fp4
        res = {'flashinfer': flashinfer.__version__}
        models_ = [('8b', t4)] + ([('1b', eagles[('small', 'nvfp4')].m)] if needs4 else [])
        for mn, tm in models_:
            for M_ in req['bench_gemm']:
                xs = {}
                for nm in ('qkv', 'o', 'gu', 'down'):
                    L = tm.layers[1][nm]; xs[nm] = flashinfer.fp4_quantize(torch.randn(M_, L.K, device=dev, dtype=S.BF16), L.gx, 16, False, True)
                def one(L, x, kind):
                    xq, xsf = x
                    if kind == 'base': return L.mm(x)
                    if kind.startswith('sk'): return splitk_fp4.mm_fp4_splitk_rowmajor(xq, L.wq, xsf, L.wsf, L.alpha, M_, L.N, int(kind[2:]))
                    out = torch.empty(M_, L.N, dtype=S.BF16, device=dev)
                    flashinfer.mm_fp4(xq.view(torch.uint8), L.wqT, xsf.view(torch.uint8), L.wsfT, L.alpha, S.BF16, out, backend=kind); return out
                for kind in ['base'] + list(req.get('bench_backends', [])):
                    for names in (('qkv', 'o', 'gu', 'down'), ('qkv',), ('o',), ('gu',), ('down',)):
                        key = f'{mn}_M{M_}_{kind}_{"all" if len(names) == 4 else names[0]}'
                        try:
                            def f():
                                for W in tm.layers:
                                    for nm in names: one(W[nm], xs[nm], kind)
                            f(); f(); sync(); g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g): f()
                            res[key] = round(timed(g.replay, 20) * 1e3, 4)
                            if len(names) == 4 and kind != 'base':
                                a_ = one(tm.layers[1]['gu'], xs['gu'], 'base').float(); b_ = one(tm.layers[1]['gu'], xs['gu'], kind).float()
                                res[key + '_relerr'] = round(float((a_ - b_).norm() / a_.norm()), 5)
                        except Exception as ex:
                            res[key] = repr(ex)[:300]; break
        yield log(stage='bench_gemm', ms_per_pass=res)

    # ---- diagnostic: the same token computed as 1 row and as each of 60 identical rows (kernel variants differ with the row count)
    if req.get('diag_m'):
        for fm, t_ in targets.items():
            eg = S.Engine(t_, None, 60, 7, 10); eg.prefill(calib_ids[2]); n_ = eg.n
            l1 = t_.fwd(eg.root, n_, slice(0, 1), t_.mask_rows(eg.one11, t_.com_add(n_)), t_.SCR + n_).float()
            eye = torch.eye(60, dtype=torch.bool, device=dev)
            l60 = t_.fwd(eg.root.expand(60).contiguous(), n_.expand(60).contiguous(), slice(0, 60), t_.mask_rows(eye, t_.com_add(n_)), t_.SCR + n_).float()
            yield log(stage='diag_m', fmt=fm, row0_vs_single_mean_abs=float((l60[0] - l1[0]).abs().mean()), row0_vs_single_max_abs=float((l60[0] - l1[0]).abs().max()),
                      rows_spread_mean_abs=float((l60 - l60[:1]).abs().mean()), rows_spread_max_abs=float((l60 - l60[:1]).abs().max()),
                      argmax_same=int((l60.argmax(-1) == l1.argmax(-1)).sum()), top2_gap=float(l1[0].topk(2).values.diff().abs()))

    # ---- pilot for the recycling cascade: how often does a successor table predict the 1B drafter's next choices?
    if req.get('tr_pilot'):
        tk_, dp_ = 8, 6
        eng = S.Engine(targets[req['tr_pilot']], eagles[('small', 'nvfp4' if needs4 else 'bf16')], 56, dp_, tk_)
        rec = []; orig_step = S.OPS.tree_step; orig_head = S.OPS.head_topk; cur = {}
        def head_(lg, d2t, k):
            v, t_ = orig_head(lg, d2t, k); cur.setdefault('heads', []).append((v.tolist(), t_.tolist())); return v, t_
        def step_(val, tok, sc, csi, A, eng_, i):
            r_ = orig_step(val, tok, sc, csi, A, eng_, i)
            cur.setdefault('next', []).append(None if r_ is None else (r_[2].tolist(), r_[3].tolist())); return r_
        S.OPS.head_topk = head_; S.OPS.tree_step = step_
        try:
            for pi, p in enumerate(prompts[:req.get('tr_prompts', 8)]):
                eng.prefill(p['ids']); toks = []
                for rd in range(req.get('tr_rounds', 30)):
                    cur.clear(); root = int(eng.root); res = eng.draft2(); eng.verify2(*res, eng.outs[0]); o = eng.outs[0].tolist()
                    rec.append(dict(p=pi, root=root, heads=cur['heads'], nxt=cur['next'], out=o[1:1 + o[0]])); toks += o[1:1 + o[0]]
                    if any(t_ in EOS for t_ in o[1:1 + o[0]]): break
        finally:
            S.OPS.head_topk = orig_head; S.OPS.tree_step = orig_step
        yield log(stage='tr_pilot', tk=tk_, depth=dp_, rounds=rec)

    if req.get('dd_pilot'):
        # pilot for depth chosen during the round: per round, the best cumulative draft log-probability at every tree level and
        # the number of accepted draft tokens (eager rounds, deep tree) -> offline estimate of what a stop rule could save
        dp = req['dd_pilot']
        try:
            eng = S.Engine(targets[dp.get('fmt', 'nvfp4g')], eagles[('eagle', 'nvfp4')], dp['total'], dp['depth'], dp['tk']); eng.relax = dp.get('relax')
            fast.SRCK = 64 if getattr(ops, 'srck_ok', False) else 0
            orig_step = S.OPS.tree_step; cur = []; recs = []
            def step_(val, tok, sc, csi, A, eng_, i):
                cur.append(sc[0:1].clone()); return orig_step(val, tok, sc, csi, A, eng_, i)
            S.OPS.tree_step = step_
            try:
                for pi, p in enumerate((prompts2 if dp.get('wl') == 2 else prompts)[:dp.get('prompts', 6)]):
                    eng.prefill(p['ids']); nt = 0
                    while nt < dp.get('max_new', 1024):
                        cur.clear(); eng.verify2(*eng.draft2(), eng.outs[0]); o = eng.outs[0].tolist(); nt += o[0]
                        recs.append([pi, o[0] - 1] + [round(v, 3) for v in torch.cat(cur).tolist()])
                        if any(t_ in EOS for t_ in o[1:1 + o[0]]): break
            finally:
                S.OPS.tree_step = orig_step; fast.SRCK = 0
            yield log(stage='dd_pilot', cfg=dp, rounds=recs)
        except Exception as ex:
            yield log(stage='dd_pilot', error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])

    if req.get('bench_lm') and need4:
        # isolated latency of single FP4 GEMMs (16 consecutive calls in one CUDA graph): target and draft-head shapes
        import flashinfer
        res = {}; tg_ = targets.get('nvfp4g') or targets['nvfp4']; ee = eagles.get(('eagle', 'nvfp4'))
        items = [('t_lm', tg_.lm), ('t_qkv', tg_.layers[1]['qkv']), ('t_o', tg_.layers[1]['o']), ('t_gu', tg_.layers[1]['gu']), ('t_down', tg_.layers[1]['down'])]
        if ee is not None: items += [('e_lm', ee.lm), ('e_qkv', ee.qkv), ('e_o', ee.o), ('e_gu', ee.gu), ('e_down', ee.down), ('e_fc', ee.fc)]
        e16 = eagles.get(('eagle', 'w4a16'))
        if e16 is not None:
            items += [('a16e_lm', e16.lm), ('a16e_o', e16.o), ('a16e_gu', e16.gu), ('a16e_down', e16.down), ('a16e_fc', e16.fc)] + ([('a16e_lmq', e16.lmq)] if e16.lmq is not None else [])
            try:
                for nm_ in ('qkv', 'o', 'gu', 'down'):      # target-shaped W4A16 GEMMs (layer 1 weights, round-to-nearest codes)
                    items.append(('a16t_' + nm_, S.Lin(tb.layers[1][nm_].w, 'nvfp4', ('x16', nm_), calib[('t', 1, nm_)], a16=True)))
            except Exception as ex:
                res['a16t_error'] = repr(ex)[:300]
        for nm_, L_ in items:
            for M_ in (1, 6, 48):
                try:
                    x_ = torch.randn(M_, L_.K, device=dev, dtype=S.BF16) if L_.a16 else flashinfer.fp4_quantize(torch.randn(M_, L_.K, device=dev, dtype=S.BF16), L_.gx, 16, False, True)
                    def f_():
                        for _ in range(16): L_.mm(x_)
                    f_(); f_(); sync(); g_ = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_): f_()
                    sync(); g_.replay(); res[f'{nm_}_M{M_}'] = round(timed(g_.replay, 20) / 16 * 1e6, 2); del g_
                except Exception as ex:
                    res[f'{nm_}_M{M_}'] = repr(ex)[:200]
            res[nm_ + '_NK'] = [L_.N, L_.K]
        torch.cuda.empty_cache()
        yield log(stage='bench_lm', us_per_call=res)

    # GEMM tactic override (arm option gpf = x): FlashInfer's untuned heuristic never turns on the kernel's own weight prefetch
    # (TMA prefetch of the next k-blocks); gpf enables it for every GEMM whose 4-bit weight matrix is at least x MB.
    # gtac = [[M bucket, N (0 = any), K (0 = any), tile_m, tile_n, cluster_m, cluster_n, swap_ab], ...]: forced tile / cluster shapes
    # for the GEMMs of that row bucket (first matching rule; ignored when the kernel cannot implement it).
    GT = dict(pf=None, tac=None, used={})
    try:
        from flashinfer.gemm.kernels import utils as FU
        _orig_tac = FU._compute_tactic_for_m
        def _tac(rep_m, n, real_k, sm_count, sf):
            t_ = _orig_tac(rep_m, n, real_k, sm_count, sf)
            for r_ in (GT['tac'] or []):
                if r_[0] == rep_m and r_[1] in (0, n) and r_[2] in (0, real_k) and t_ is not None:
                    import cutlass
                    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import Sm100BlockScaledPersistentDenseGemmKernel as KK_
                    tile_, cl_, sw_ = (r_[3], r_[4]), (r_[5], r_[6]), bool(r_[7]); km_, kn_ = (n, rep_m) if sw_ else (rep_m, n)
                    ok_ = KK_.can_implement(cutlass.Float4E2M1FN, cutlass.Float8E4M3FN if sf == 16 else cutlass.Float8E8M0FNU, sf, cutlass.BFloat16, tile_, cl_, km_, kn_, real_k, 1,
                                            'k', 'k', 'm' if sw_ else 'n') and not (tile_[0] == 256 and cl_[0] < 2)
                    GT['used'][str((rep_m, n, real_k))] = [list(tile_), list(cl_), sw_, bool(ok_)]
                    if ok_: t_ = (tile_, cl_, sw_, t_[3], t_[4], t_[5])
                    break
            if t_ is not None and GT['pf'] is not None and n * real_k / 2 / 2**20 >= GT['pf']: t_ = (t_[0], t_[1], t_[2], True, t_[4], t_[5])
            return t_
        FU._compute_tactic_for_m = _tac
        def set_gpf(v, tac=None):
            if v != GT['pf'] or tac != GT['tac']: GT['pf'] = v; GT['tac'] = tac; GT['used'] = {}; FU._SM100_MM_FP4_TACTIC_CACHE.clear()
    except Exception as ex:
        def set_gpf(v, tac=None): pass
        yield log(stage='gpf_setup', error=repr(ex)[:300])

    # ---- row-count benchmark (2026-11-13): each FP4 GEMM shape and each glue kernel as a 16-call CUDA-graph chain, us per call vs rows.
    # Finds which kernel makes a round jump ~0.6 ms past 64 verify rows. bench_tac = extra tactic rule sets tried per row count.
    if req.get('bench_rows') and need4:
        import flashinfer, inspect
        res = {}; tg_ = targets.get('nvfp4g') or targets['nvfp4']; ee_ = eagles.get(('eagle', 'nvfp4'))
        try:
            from flashinfer.gemm.kernels import utils as FU2
            res['tactic_src'] = inspect.getsource(_orig_tac)[:7000]
            for fn_ in ('_get_rep_m', '_rep_m', 'get_rep_m', '_select_rep_m', '_bucket_m'):
                if hasattr(FU2, fn_): res['rep_src_' + fn_] = inspect.getsource(getattr(FU2, fn_))[:3000]
            res['utils_names'] = [n_ for n_ in dir(FU2) if not n_.startswith('__')][:120]
        except Exception as ex: res['tactic_src_error'] = repr(ex)[:300]
        yield log(stage='bench_rows_src', **res); res = {}
        seen = {}
        def _spy(rep_m, n, real_k, sm_count, sf):
            t_ = _tac(rep_m, n, real_k, sm_count, sf); seen[(rep_m, n, real_k)] = repr(t_)[:160]; return t_
        FU._compute_tactic_for_m = _spy
        items = [(nm_, tg_.layers[1][nm_]) for nm_ in ('qkv', 'o', 'gu', 'down')] + [('lm', tg_.lm)]
        if ee_ is not None: items += [('e_lmq' if ee_.lmq is not None else 'e_lm', ee_.lmq if ee_.lmq is not None else ee_.lm)]
        for tacname, rules in [('default', None)] + list((req.get('bench_tac') or {}).items()):
            set_gpf(None, rules); seen.clear(); r_ = {}
            for nm_, L_ in items:
                for M_ in req['bench_rows']:
                    try:
                        x_ = flashinfer.fp4_quantize(torch.randn(M_, L_.K, device=dev, dtype=S.BF16), L_.gx, 16, False, True)
                        def f_():
                            for _ in range(16): L_.mm(x_)
                        f_(); f_(); sync(); g_ = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_): f_()
                        sync(); g_.replay(); r_[f'{nm_}_M{M_}'] = round(timed(g_.replay, 20) / 16 * 1e6, 2); del g_
                    except Exception as ex:
                        r_[f'{nm_}_M{M_}'] = repr(ex)[:160]
            yield log(stage='bench_rows', tactic=tacname, rules=rules, us_per_call=r_, tactics_seen={str(k_): v_ for k_, v_ in seen.items()}, used=dict(GT['used']))
        set_gpf(None, None); FU._compute_tactic_for_m = _tac
        r_ = {}
        for M_ in req['bench_rows']:       # glue kernels on M rows
            try:
                h_ = torch.randn(M_, tg_.HS, device=dev, dtype=S.BF16); a_ = torch.randn(M_, tg_.HS, device=dev, dtype=S.BF16)
                gu_ = torch.randn(M_, tg_.layers[1]['gu'].N, device=dev, dtype=S.BF16); W_ = tg_.layers[1]
                for nm_, fn_ in (('add_norm_q', lambda: W_['gu'].add_norm(a_, h_, W_['ln2'], tg_.eps)), ('silu_q', lambda: W_['down'].silu(gu_))):
                    def f_():
                        for _ in range(16): fn_()
                    f_(); f_(); sync(); g_ = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_): f_()
                    sync(); g_.replay(); r_[f'{nm_}_M{M_}'] = round(timed(g_.replay, 20) / 16 * 1e6, 2); del g_
            except Exception as ex:
                r_[f'glue_M{M_}'] = repr(ex)[:200]
        yield log(stage='bench_rows_glue', us_per_call=r_)
        torch.cuda.empty_cache()

    # ---- precision pilot (2026-11-13): how much of the 4-bit target's disagreement with BF16 is ACTIVATION quantization? Teacher-forced on the
    # prompt documents: BF16 vs (a) the W4A4 target, (b) the same 4-bit weights with bf16 activations, (c) a torch model of the activation
    # quantizer in 1 / 2 / 3 residual stages feeding the same GEMMs (1 must reproduce (a); 2 = one extra 4-bit code per activation).
    if req.get('prec_pilot') and need4:
        try:
            sdA = load_sd(MODEL); tA = S.Target(cfg, sdA, dev, 'nvfp4', Stot, SCR, calib=calib, pre=(pre if 'nvfp4g' in targets else None), a16=True); del sdA
            eb_ = S.Engine(tb, None, 60, 7, 10); e4_ = S.Engine(targets.get('nvfp4g') or targets['nvfp4'], None, 60, 7, 10); eA_ = S.Engine(tA, None, 60, 7, 10)
            var = [('w4a4_kernels', e4_, 0), ('w4a16', eA_, 0), ('emu_1stage', eA_, 1), ('emu_2stage', eA_, 2), ('emu_3stage', eA_, 3)]
            acc = {v_[0]: dict(n=0, agree=0.0, kl=0.0, gap=0.0, gap_gt1=0.0, gap_gt2=0.0) for v_ in var}
            for p in prompts[:int(req['prec_pilot'])]:
                ids_ = p['ids'][:1400]; lb = eb_.prefill(ids_).float(); pb = torch.log_softmax(lb, -1); bmax = lb.max(-1).values
                for nm_, en_, st_ in var:
                    S.ACT_EMU = st_
                    try: l4 = en_.prefill(ids_).float()
                    finally: S.ACT_EMU = 0
                    a4 = l4.argmax(-1); gp = bmax - lb.gather(1, a4[:, None])[:, 0]; d_ = acc[nm_]
                    d_['n'] += len(ids_); d_['agree'] += float((a4 == lb.argmax(-1)).sum()); d_['kl'] += float((pb.exp() * (pb - torch.log_softmax(l4, -1))).sum())
                    d_['gap'] += float(gp.sum()); d_['gap_gt1'] += float((gp > 1.0).sum()); d_['gap_gt2'] += float((gp > 2.0).sum())
                    del l4
                del lb, pb
            yield log(stage='prec_pilot', results={k_: dict(positions=v_['n'], top1_agree_bf16=round(v_['agree'] / v_['n'], 4), kl_nats=round(v_['kl'] / v_['n'], 4),
                                                             mean_bf16_gap_of_its_top1=round(v_['gap'] / v_['n'], 4), frac_gap_gt1=round(v_['gap_gt1'] / v_['n'], 4),
                                                             frac_gap_gt2=round(v_['gap_gt2'] / v_['n'], 4)) for k_, v_ in acc.items()})
            del tA, eA_; torch.cuda.empty_cache()
        except Exception as ex:
            S.ACT_EMU = 0; yield log(stage='prec_pilot', error=repr(ex)[:500], tb=traceback.format_exc()[-2500:])

    if req.get('_export') is not None:          # live.make_cache: hand the validated FP4 models and kernel flags to the caller
        req['_export'].update(targets=targets, eagles=eagles, ops=ops, flags=dict(flags), tok=tok, cfg=cfg, ecfg=ecfg, FUSEQ=S.FUSEQ)
        if req.get('_export_only'): return
    # ---- arms
    if req.get('bench_attn'):
        # isolated GPU latency of the fused attention kernel: 32 consecutive calls in one CUDA graph, per variant and context length
        tm_ = targets['nvfp4'] if need4 else tb; H_, KVH_, D_ = tm_.H, tm_.KVH, tm_.D; Lo = tm_.layers[0]['o']; res = {}
        KVx = (torch.randn(2, KVH_, 4096, D_, device=dev) * 0.3).to(S.BF16)
        for var in req['bench_attn']:
            nm_ = var['name']
            try:
                fast.ATT_WARPS = var.get('aw', 0); fast.ATT_STAGES = var.get('st', 0); fast.QBL = var.get('qbl', 16); fast.SRCK = var.get('srck', 0); fast.SPLITK = var.get('ks', 1)
                bk0 = fast.BKS.get(D_); fast.BKS[D_] = var.get('bk', 128); scr_ = max(128, fast.BKS[D_])
                for M_ in var.get('Ms', (60, 1)):
                    for N_ in var.get('Ns', (150, 1500, 2800)):
                        qkv_ = torch.randn(M_, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); pos_ = torch.arange(M_, device=dev) // 3 + N_; lim_ = torch.full((M_,), N_ - 1, device=dev)
                        if M_ > 1 and var.get('selfm'):        # draft-level rows: each sees the context, earlier scratch rows and itself
                            A_ = torch.full((M_, 8), -1, dtype=torch.int32, device=dev); A_[:, 0] = torch.arange(M_, device=dev); A_[:, 1] = 100; self_ = True
                        elif M_ > 1:
                            A_ = torch.full((M_, 8), -1, dtype=torch.int32, device=dev); ar_ = torch.arange(M_, device=dev); A_[:, 0] = ar_; A_[:, 1] = (ar_ - 1).clamp(min=0); A_[:, 2] = ar_ // 2
                            self_ = False
                        else: A_ = None; self_ = True
                        sp_ = (lim_, A_, scr_)
                        def f_():
                            for _ in range(32): fast._attend3(qkv_, pos_, tm_.cs, KVx, slice(0, M_), sp_, H_, KVH_, D_, Lo, self_, ops)
                        f_(); f_(); sync(); g_ = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_): f_()
                        sync(); g_.replay(); sync(); t0_ = time.perf_counter()
                        for _ in range(30): g_.replay()
                        sync(); res[f'{nm_}_M{M_}_N{N_}'] = round((time.perf_counter() - t0_) / (30 * 32) * 1e6, 2)
                fast.BKS[D_] = bk0
            except Exception as ex:
                res[f'{nm_}_error'] = repr(ex)[:240]
                try: fast.BKS[D_] = bk0
                except Exception: pass
        fast.ATT_WARPS = 0; fast.ATT_STAGES = 0; fast.QBL = 16; fast.SRCK = 0; fast.SPLITK = 1
        yield log(stage='bench_attn', us_per_call=res)
    outs = {}; outs_p = {}; summary = []
    warm_ids = calib_ids[1]
    if any(a_['fmt'].startswith('a16') for a_ in req['arms']):       # the 4-bit weights with bf16 activations ('a16'), or the activation quantizer modelled in torch in n stages ('a16:n')
        sdA = load_sd(MODEL); tA_ = S.Target(cfg, sdA, dev, 'nvfp4', Stot, SCR, calib=calib, pre=(pre if 'nvfp4g' in targets else None), a16=True); del sdA
        for a_ in req['arms']:
            if a_['fmt'].startswith('a16'): targets[a_['fmt']] = tA_
    for arm in req['arms']:
        name = arm['name']
        try:
            S.ACT_EMU = int(arm['fmt'].split(':')[1]) if arm['fmt'].startswith('a16:') else 0
            t = targets[arm['fmt']]; spec = arm['mode'] in ('spec', 'spec2'); fastr = arm['mode'] == 'spec2'
            plist, mnew = (prompts2, req['max_new2']) if arm.get('wl') == 2 else (prompts3, req['max_new3']) if arm.get('wl') == 3 else (prompts, max_new)
            fast.ACC2 = bool(arm.get('acc2', False)); fast.BW = int(arm.get('bw', 4))
            set_gpf(arm.get('gpf'), arm.get('gtac'))
            e = eagles[(arm.get('drafter', 'small'), arm.get('efmt', 'bf16'))] if spec else None
            eng = S.Engine(t, e, arm.get('total', 60), arm.get('depth', 7), arm.get('tk', 10))
            tc = time.time(); eng.prefill(warm_ids)
            eng.samp = tuple(arm['samp']) if arm.get('samp') else None
            eng.relax = float(arm['relax']) if arm.get('relax') is not None else None; eng.lam = arm.get('lam')
            eng.fuse = bool(arm.get('fuse', False)) and getattr(ops, 'norm_copy', False)
            if isinstance(e, S.Eagle): e.ksp = int(arm.get('dksp', 0)); e.mq_on = bool(arm.get('mq', False)) and getattr(ops, 'mq_ok', False)
            fast.QBL = int(arm.get('qbl', req.get('qbl', 16))) if getattr(ops, 'split_ok', False) else 16
            fast.ATT_WARPS = int(arm.get('aw', req.get('aw', 0)))
            if isinstance(e, S.Eagle): e.win = int(arm.get('dwin', req.get('dwin', 0)))
            fast.SRCK = int(arm.get('srck', req.get('srck', 0))) if getattr(ops, 'srck_ok', False) else 0
            eng.RPL = arm.get('rpl', 1); fast.PDL = bool(arm.get('pdl', req.get('pdl', True))); pipe = bool(arm.get('pipe', req.get('pipe', True))) and (fastr or not spec)
            step_fn = (eng.round2 if fastr else eng.round) if spec else eng.plain_step
            if arm.get('autotune'):               # FlashInfer picks the fastest GEMM tactic per shape (cached process-wide from here on)
                try:
                    from flashinfer.autotuner import autotune
                    st_ = eng.save()
                    with autotune(True):
                        for _ in range(2): step_fn()
                    sync(); eng.load(st_); yield log(stage='autotune', arm=name, s=round(time.time() - tc, 1))
                except Exception as ex:
                    yield log(stage='autotune', arm=name, error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
            eng.capture(arm['mode'], step_fn); cap_s = time.time() - tc
            ks_ = int(arm.get('splitk', req.get('splitk', 0)))
            if ks_ > 1 and ops.attn3 and getattr(ops, 'split_ok', False):
                fast.SPLITK = ks_; eng.prefill(warm_ids); eng.capture(arm['mode'] + 'L', step_fn); fast.SPLITK = 1; eng.split_at = int(arm.get('split_at', req.get('split_at', 448)))
            if pipe:
                eng.capture(arm['mode'] + '@0', lambda: step_fn(0)); eng.capture(arm['mode'] + '@1', lambda: step_fn(1))
            gen = (lambda ids_, n_: eng.generate_pipe(ids_, n_, EOS, arm['mode'])) if pipe else (lambda ids_, n_: eng.generate(ids_, n_, EOS, arm['mode']))
            if spec and fastr and arm.get('long_tree') and not pipe:
                # tree chosen by prompt length: a second engine (same target and drafter) with the long-prompt tree
                tk2, dp2, tot2 = arm['long_tree']; eng2 = S.Engine(t, e, tot2, dp2, tk2); eng2.samp = eng.samp; eng2.relax = eng.relax; eng2.RPL = 1
                eng2.prefill(warm_ids); eng2.capture(arm['mode'], eng2.round2); eng2.generate(warm_ids, 32, EOS, arm['mode']); la_ = int(arm.get('long_at', 700))
                gen = lambda ids_, n_: (eng2 if len(ids_) >= la_ else eng).generate(ids_, n_, EOS, arm['mode'])
            gen(warm_ids, 64)
            prof = {}
            if req.get('profile'):
                eng.prefill(warm_ids)
                if fastr:
                    tr = timed(eng.graphs['spec2'], 40) / eng.RPL
                    prof = dict(round_ms=tr * 1e3)
                elif spec:
                    eng._pi = torch.zeros(eng.total, dtype=torch.long, device=dev); eng._pp = torch.zeros_like(eng._pi)
                    def d_():
                        i_, p_ = eng.draft(); eng._pi.copy_(i_); eng._pp.copy_(p_)
                    def v_(): eng.verify(eng._pi, eng._pp)
                    eng.capture('p_draft', d_); eng.capture('p_verify', v_)
                    td = tv = 0.0
                    for _ in range(40):
                        td += timed(eng.graphs['p_draft'], 1); tv += timed(eng.graphs['p_verify'], 1)
                    eng.prefill(warm_ids); tr = timed(eng.graphs['spec'], 40)
                    prof = dict(draft_ms=td / 40 * 1e3, verify_ms=tv / 40 * 1e3, round_ms=tr * 1e3)
                else:
                    prof = dict(step_ms=timed(eng.graphs['plain'], 100) * 1e3)
            rows = []
            for p in plist:
                toks, info = gen(p['ids'], mnew)
                rows.append(dict(id=p['case_id'], group=p['group'], **info, tokens=toks))
            outs[name] = rows; outs_p[name] = plist
            if req.get('profile') and fastr and arm.get('long_prof', req.get('long_prof')):
                # the same round timed at a long context: longest prompt of the arm's workload + up to 600 of its generated tokens
                li_ = max(range(len(plist)), key=lambda i_: len(plist[i_]['ids'])); seq_ = plist[li_]['ids'] + rows[li_]['tokens'][:600]
                eng.prefill(seq_); prof['round_ms_long'] = timed(eng.graphs['spec2'], 40) / eng.RPL * 1e3; prof['long_n'] = len(seq_)
            if req.get('kprof_long') or arm.get('kprof_long'):       # per-kernel times of one round at a long context (prompt + 600 generated tokens), short- and long-context kernels
                seq_ = plist[0]['ids'] + rows[0]['tokens'][:600]
                for kk_ in sorted({1, ks_ if ks_ > 1 else 1}):
                    fast.SPLITK = kk_; eng.prefill(seq_)
                    yield log(stage='kprof', arm=name, part=f'long_n{len(seq_)}_split{kk_}', **kprof(eng.round2 if fastr else eng.round if spec else eng.plain_step))
                fast.SPLITK = 1
            if req.get('kprof') or arm.get('kprof'):
                r1 = eng.RPL; eng.RPL = 1; eng.prefill(warm_ids)
                yield log(stage='kprof', arm=name, part='round', **kprof(eng.round2 if fastr else eng.round if spec else eng.plain_step)); eng.RPL = r1
            n = sum(r['n'] for r in rows); gs = sum(r['gen_s'] for r in rows); rd = sum(r['rounds'] for r in rows)
            groups = sorted(set(r['group'] for r in rows))
            hist = [sum(r['hist'][i_] for r in rows if 'hist' in r) for i_ in range(max([len(r.get('hist', [])) for r in rows] + [0]))]
            for r in rows: r.pop('hist', None)
            rec = dict(arm=arm, tok_s=n / gs, tokens=n, gen_s=gs, tok_per_round=n / rd, ms_per_round=gs / rd * 1e3, capture_s=round(cap_s, 1), profile=prof, hist=hist, gtac_used=dict(GT['used']), fuse=bool(eng.fuse), mq=bool(getattr(e, 'mq_on', False)) if spec else False,
                       prefill_ms_mean=1e3 * sum(r['prefill_s'] for r in rows) / len(rows),
                       by_group={g: dict(tok_s=sum(r['n'] for r in rows if r['group'] == g) / sum(r['gen_s'] for r in rows if r['group'] == g),
                                         tok_per_round=sum(r['n'] for r in rows if r['group'] == g) / sum(r['rounds'] for r in rows if r['group'] == g)) for g in groups},
                       per_prompt=[dict(id=r['id'], n=r['n'], tok_s=r['n'] / r['gen_s'], tpr=r['n'] / r['rounds']) for r in rows])
            ref = arm.get('ref')
            if ref and ref in outs:
                same = [r['tokens'] == q['tokens'] for r, q in zip(rows, outs[ref])]
                firsts = [next((i for i, (x, y) in enumerate(zip(r['tokens'], q['tokens'])) if x != y), min(len(r['tokens']), len(q['tokens']))) for r, q in zip(rows, outs[ref])]
                rec.update(ref=ref, identical=sum(same), of=len(same), first_diff=firsts)
                if req.get('gap_check') and not arm.get('samp'):
                    gaps = []; eg = S.Engine(t, None, 60, 7, 10)
                    for p, r, q, s_, f_ in zip(prompts, rows, outs[ref], same, firsts):
                        if s_ or f_ >= min(len(r['tokens']), len(q['tokens'])): continue
                        lg = eg.prefill(p['ids'] + q['tokens'][:f_])[-1].float()
                        gaps.append(dict(id=p['case_id'], at=f_, gap=float(lg[q['tokens'][f_]] - lg[r['tokens'][f_]]), top=float(lg.max() - lg[q['tokens'][f_]])))
                    rec['near_tie_gaps'] = gaps
            summary.append({k: v for k, v in rec.items() if k not in ('per_prompt',)})
            yield log(stage='arm', **rec)
            yield log(stage='arm_tokens', name=name, rows=[dict(id=r['id'], tokens=r['tokens'], gen_s=r['gen_s'], rounds=r['rounds']) for r in rows])
            if req.get('texts') or arm.get('wl') == 3: yield log(stage='arm_text', name=name, rows=[dict(id=r['id'], text=tok.decode(r['tokens'], skip_special_tokens=True)) for r in rows])
            del eng; torch.cuda.empty_cache()
        except Exception as ex:
            yield log(stage='arm_error', arm=arm, error=repr(ex)[:500], tb=traceback.format_exc()[-1500:])

    # ---- multi-user arms: U users share every kernel launch of a round (multi.MultiEngine), continuous refill from a job queue
    if marms:
        import multi as MU
        mc = {}; mok = True
        try:        # fused attention with per-user key ranges vs the reference visibility mask (fp32 reference, bf16 kernel)
            ref = S.TorchOps(); tm_ = targets['nvfp4'] if need4 else tb; H_, KVH_, D_ = tm_.H, tm_.KVH, tm_.D; Lo = tb.layers[0]['o']; SL_, scr_, cap_ = 16896, 256, 1024
            for nm_, U_, RU_, self_, na_ in (('verify', 4, 8, False, 16), ('verify16', 16, 12, False, 16), ('level', 4, 3, True, 8), ('plain', 8, 1, True, 1),
                                             ('causal', 1, 40, False, 0), ('catchup', 4, 8, False, 0), ('level16', 16, 4, True, 8)):
                M_ = U_ * RU_; uo = torch.arange(U_, device=dev).repeat_interleave(RU_); loc = torch.arange(RU_, device=dev).repeat(U_)
                qkv_ = torch.randn(M_, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16); base_ = (scr_ + cap_ * uo).contiguous()
                KVa = (torch.randn(2, KVH_, SL_, D_, device=dev) * 0.3).to(S.BF16); KVb = KVa.clone()
                if na_:
                    lim_ = (5 + 9 * uo).contiguous(); pos_ = lim_ + 1 + loc; ws_ = (uo * RU_ + loc).contiguous()
                    A_ = torch.full((M_, na_), -1, dtype=torch.int32, device=dev); A_[:, 0] = ws_.int()
                    if not self_ and na_ > 1: A_[:, 1] = (uo * RU_ + (loc - 1).clamp(min=0)).int()
                    if not self_ and na_ > 2: A_[:, 2] = (uo * RU_).int()
                else:
                    lim_ = (5 + 9 * uo + loc).contiguous(); pos_ = lim_.clone(); ws_ = (base_ + lim_).contiguous(); A_ = None
                sp_ = (lim_, A_, scr_, 0, self_, base_, RU_, RU_)
                q_ = ops.rope_kv(qkv_, pos_, tm_.cs, KVa, ws_, H_, KVH_, D_)
                r1 = ref.attend(q_.float(), KVa[0].float(), KVa[1].float(), sp_, None, M_, H_, KVH_, D_)
                r2 = fast._attend3(qkv_, pos_, tm_.cs, KVb, ws_, sp_, H_, KVH_, D_, Lo, self_, ops).float()
                mc[nm_] = [round(float((r1 - r2).abs().mean() / r1.abs().mean()), 5), round(float((r1 - r2).abs().max()), 4), round(float(r1.abs().mean()), 4), float((KVa.float() - KVb.float()).abs().max())]
                if na_ > 1 and not self_:       # tree verification with the scratch keys rotated inside the kernel (srck), rows at slots 0..M-1
                    KVc = KVa.clone(); KVc[:, :, :M_] = 0; fast.SRCK = 64
                    try: r3 = fast._attend3(qkv_, pos_, tm_.cs, KVc, slice(0, M_), sp_, H_, KVH_, D_, Lo, False, ops).float()
                    finally: fast.SRCK = 0
                    mc[nm_ + '_srck'] = [round(float((r1 - r3).abs().mean() / r1.abs().mean()), 5), round(float((r1 - r3).abs().max()), 4), round(float(r1.abs().mean()), 4), float((KVa.float()[:, :, :M_] - KVc.float()[:, :, :M_]).abs().max())]
                if self_ and na_ > 1 and getattr(ops, 'split_ok', False):     # draft-head level rows with 4 key splits
                    KVd = KVa.clone(); r4 = fast._attend3(qkv_, pos_, tm_.cs, KVd, ws_, sp_, H_, KVH_, D_, Lo, True, ops, ksp=4).float()
                    mc[nm_ + '_ksp4'] = [round(float((r1 - r4).abs().mean() / r1.abs().mean()), 5), round(float((r1 - r4).abs().max()), 4), round(float(r1.abs().mean()), 4), float((KVa.float() - KVd.float()).abs().max())]
            # draft-head recent window (WIN): the windowed kernel on the real cache == the unwindowed kernel on a cache whose base is moved to the window start
            Uw, tkw, Ww, capw = 2, 3, 1024, 4096; SLw = 256 + Uw * capw + 1; Mw = Uw * tkw; uo = torch.arange(Uw, device=dev).repeat_interleave(tkw); loc = torch.arange(tkw, device=dev).repeat(Uw)
            KVw = (torch.randn(2, KVH_, SLw, D_, device=dev) * 0.3).to(S.BF16); qkvw = torch.randn(Mw, (H_ + 2 * KVH_) * D_, device=dev, dtype=S.BF16)
            limw = torch.tensor([3000, 2500], device=dev).repeat_interleave(tkw).contiguous(); posw = limw + 1 + (loc % 2); wsw = (uo * 16 + loc).contiguous()
            Aw = torch.full((Mw, 8), -1, dtype=torch.int32, device=dev); Aw[:, 0] = wsw.int(); basew = (256 + capw * uo).contiguous()
            for ks_ in (0, 4):
                if ks_ and not getattr(ops, 'split_ok', False): continue
                Ka, Kb = KVw.clone(), KVw.clone()
                ra = fast._attend3(qkvw, posw, tm_.cs, Ka, wsw, (limw, Aw, 256, 0, True, basew, tkw, 16), H_, KVH_, D_, Lo, True, ops, win=Ww, ksp=ks_).float()
                rb = fast._attend3(qkvw, posw, tm_.cs, Kb, wsw, ((limw * 0 + Ww - 1).contiguous(), Aw, 256, 0, True, (basew + limw - Ww + 1).contiguous(), tkw, 16), H_, KVH_, D_, Lo, True, ops, win=0, ksp=ks_).float()
                rc = fast._attend3(qkvw, posw, tm_.cs, KVw.clone(), wsw, (limw, Aw, 256, 0, True, basew, tkw, 16), H_, KVH_, D_, Lo, True, ops, win=0, ksp=ks_).float()
                mc[f'win_ksp{ks_}'] = [round(float((ra - rb).abs().mean() / rb.abs().mean()), 5), round(float((ra - rb).abs().max()), 4), round(float(rb.abs().mean()), 4), 0.0]
                mc[f'win_differs_from_full_ksp{ks_}'] = [0.0, 0.0, round(float((ra - rc).abs().mean() / rc.abs().mean()), 5), 0.0]
            mok = all(v[0] < 0.03 and v[1] < 0.05 and v[3] <= 0.02 for v in mc.values()) and ops.attn3 and flags['fused_tree']
        except Exception as ex:
            mok = False; mc['error'] = repr(ex)[:400]; mc['tb'] = traceback.format_exc()[-2500:]
        yield log(stage='check_multi_attn', ok=mok, results={k_: v for k_, v in mc.items() if k_ != 'tb'}, attn3=ops.attn3, fused_tree=flags['fused_tree'])
        if 'tb' in mc: yield log(stage='check_tb', tb=mc['tb'])
        jobs_all = [p['ids'] for p in prompts]; NP = len(prompts); mtok = {}; qeng = {}; pfs_ = {}
        def own_quality(rows_):
            """teacher-forced on the arm's OWN output: does each emitted token equal the BF16 model's (and the single-row FP4 model's)
            best next token, and how far below the best logit is it."""
            if 'b' not in qeng: qeng['b'] = S.Engine(tb, None, 60, 7, 10); qeng['4'] = S.Engine(targets['nvfp4'], None, 60, 7, 10) if 'nvfp4' in targets else None
            ab = a4 = n_ = 0.0; gb = 0.0; kl = 0.0; worst = 0.0; nll = 0.0
            for pi_, tk_ in rows_:
                if not tk_: continue
                seq = jobs_all[pi_] + tk_; lo = len(jobs_all[pi_]) - 1; o_ = torch.tensor(tk_, device=dev)
                lb = qeng['b'].prefill(seq)[lo:-1].float(); g_ = lb.max(-1).values - lb.gather(1, o_[:, None])[:, 0]
                ab += float((lb.argmax(-1) == o_).sum()); gb += float(g_.sum()); worst = max(worst, float(g_.max())); n_ += len(tk_)
                nll -= float(torch.log_softmax(lb, -1).gather(1, o_[:, None]).sum())
                if qeng['4'] is not None:
                    l4 = qeng['4'].prefill(seq)[lo:-1].float(); a4 += float((l4.argmax(-1) == o_).sum())
                    pb = torch.log_softmax(lb, -1); kl += float((pb.exp() * (pb - torch.log_softmax(l4, -1))).sum())
            return dict(positions=n_, bf16_nll=nll / n_, emitted_is_bf16_top1=ab / n_, emitted_is_fp4_top1=a4 / n_, mean_bf16_logit_gap=gb / n_, worst_bf16_logit_gap=worst, kl_bf16_fp4_on_own_text=kl / n_)

        if mok and any(a_.get('ks') for a_ in marms):
            # K-split `down` GEMM (solo.KSPLIT): same operand codes, same product (up to bf16 rounding of the two half sums), same next-layer input?
            try:
                ks_ = max(int(a_.get('ks', 0)) for a_ in marms); tq_ = targets[next(a_['fmt'] for a_ in marms if a_.get('ks'))]; res = {}
                for li_ in (1, 17):
                    L_ = tq_.layers[li_]['down'].make_ksplit(ks_); nl_ = tq_.layers[li_ + 1]['qkv']; w_ = tq_.layers[li_ + 1]['ln1']; I_ = L_.K
                    for M_ in (8, 48, 128):
                        gu_ = (torch.randn(M_, 2 * I_, device=dev) * 1.5).to(S.BF16); h_ = torch.randn(M_, tq_.HS, device=dev).to(S.BF16)
                        S.KSPLIT = 0; q0, s0 = L_.silu(gu_); q0 = q0.clone(); m0 = L_.mm((q0, s0)).float(); h0 = h_.clone(); a0 = nl_.add_norm(m0.to(S.BF16), h0, w_, tq_.eps)[0].clone()
                        S.KSPLIT = ks_; q2, s2 = L_.silu(gu_); q2 = q2.clone(); mk_ = L_.mm((q2, s2)); m2 = mk_.dense().float(); h2 = h_.clone(); a2 = nl_.add_norm(mk_, h2, w_, tq_.eps)[0].clone()
                        S.KSPLIT = 0; KS_ = I_ // ks_
                        codes_same = all(bool((q2.view(torch.uint8)[s_ * M_:(s_ + 1) * M_] == q0.view(torch.uint8)[:, s_ * KS_ // 2:(s_ + 1) * KS_ // 2]).all()) for s_ in range(ks_))
                        res[f'L{li_}_M{M_}'] = dict(operand_codes_identical=codes_same, out_max_abs=round(float((m0 - m2).abs().max()), 5), out_mean_abs=round(float((m0 - m2).abs().mean()), 6),
                                                    out_ref_mean=round(float(m0.abs().mean()), 4), h_max_abs=round(float((h0.float() - h2.float()).abs().max()), 5),
                                                    next_codes_equal=round(float((a0.view(torch.uint8) == a2.view(torch.uint8)).float().mean()), 5))
                yield log(stage='check_ksplit', ks=ks_, results=res)
            except Exception as ex:
                S.KSPLIT = 0; yield log(stage='check_ksplit', error=repr(ex)[:500], tb=traceback.format_exc()[-2500:])
        if req.get('long_diag') and mok:
            # ---- does anything degrade with POSITION? Teacher-forced on one long natural-text sequence, by position bucket:
            # (a) 4-bit target top-1 == BF16 top-1; (b) the engine's head (true features, its kernels) predicts the 4-bit target's next token;
            # (c) the torch reference head (ft_head.HeadFT, same weights, 4-bit rounding) with full attention and with recent-key windows.
            import ft_head as FT
            try:
                L_ = int(req['long_diag']); txt_ = ''; k_ = 0
                while len(tok.encode(txt_)) < L_: txt_ += f'Document {k_ + 1}.\n' + req['prompts'][k_ % len(req['prompts'])]['text'] + '\n\n'; k_ += 1
                ids_ = enc_ids(txt_)[:L_]; N_ = len(ids_); x_ = torch.tensor(ids_, device=dev); pos_ = torch.arange(N_, device=dev)
                tg_ = targets.get('nvfp4g') or targets['nvfp4']; e_ = eagles[('eagle', 'nvfp4')]; S.KSPLIT = 0
                lb_ = tb.fwd(x_, pos_, slice(tb.SCR, tb.SCR + N_), (pos_, None, tb.SCR), None).float().argmax(-1)
                l4_, ft_ = tg_.fwd(x_, pos_, slice(tg_.SCR, tg_.SCR + N_), (pos_, None, tg_.SCR), None, feats=tg_.feat_layers); a4_ = l4_.float().argmax(-1); del l4_
                f3_ = ft_.permute(1, 0, 2).reshape(N_, -1).contiguous(); p1_ = pos_[:-1].contiguous()
                out_ = e_.layer(x_[1:], e_.hid(f3_[:-1]), p1_, slice(e_.SCR, e_.SCR + N_ - 1), (p1_, None, e_.SCR), None); lgh_ = e_.head(out_).float()
                t2d_ = FT.t2d_map(e_.d2t, cfg['vocab_size']); lab_ = t2d_[a4_[1:]]                 # head row p predicts the token after x[p+1] = the target's choice at row p+1
                hit_e = (lgh_.argmax(-1) == lab_); edges = [0, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32768]
                gx_ = {k2: float(getattr(e_, k2).gxf) for k2 in ('fc', 'qkv', 'o', 'gu', 'down', 'lm')}
                mdl_ = FT.HeadFT(esd, tb.embed, ecfg, dev, gx=gx_, quant=True, maxpos=max(4096, N_ + 8), theta=ecfg.get('rope_theta', 10000.0)); ref = {}
                for nm_, kw_ in (('full', {}), ('win1024', dict(win=1024)), ('win2048', dict(win=2048)), ('win2048_first128', dict(win=2048, skip_first=128)), ('win512', dict(win=512))):
                    lg_r = mdl_(x_[1:][None], f3_[:-1][None], 1, **kw_)[0][0][0]; ref[nm_] = (lg_r.argmax(-1) == lab_)
                    if nm_ == 'full': ref['_agree_engine'] = (lg_r.argmax(-1) == lgh_.argmax(-1)); ref['_maxabs'] = float((lg_r - lgh_).abs().max())
                    del lg_r
                rows_ = []
                for lo_, hi_ in zip(edges[:-1], edges[1:]):
                    if lo_ >= N_ - 1: break
                    hi_ = min(hi_, N_ - 1); sl = slice(lo_, hi_); m_ = lambda v_: round(float(v_[sl].float().mean()), 4)
                    rows_.append(dict(positions=[lo_, hi_], target_fp4_eq_bf16=round(float((a4_[sl] == lb_[sl]).float().mean()), 4), head_engine=m_(hit_e), head_ref_full=m_(ref['full']),
                                      ref_eq_engine_top1=m_(ref['_agree_engine']), ref_win512=m_(ref['win512']), ref_win1024=m_(ref['win1024']), ref_win2048=m_(ref['win2048']), ref_win2048_first128=m_(ref['win2048_first128'])))
                yield log(stage='long_diag', tokens=N_, ref_vs_engine_logit_maxabs=ref['_maxabs'], rows=rows_)
                del mdl_, lgh_, out_, f3_, ft_; torch.cuda.empty_cache()
            except Exception as ex:
                yield log(stage='long_diag', error=repr(ex)[:500], tb=traceback.format_exc()[-2500:])
        if req.get('eagle_ft') and mok:          # a saved fine-tuned head (ft stage of an earlier run): drafter 'eagle_ft'
            try:
                upd_ = torch.load(f"/solo/eagle3_ft/{req['eagle_ft']}.pt", map_location='cpu'); new_ = dict(esd); new_.update(upd_)
                eagles[('eagle_ft', 'nvfp4')] = S.Eagle(ecfg, new_, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=True)
                yield log(stage='eagle_ft_loaded', tag=req['eagle_ft'], keys=len(upd_))
            except Exception as ex:
                yield log(stage='eagle_ft_loaded', error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
        for nx_, sp_ in (req.get('eagle_extra') or {}).items() if mok else []:
            # further heads assembled from saved fine-tunes: a list of (tag, key substrings or None = every tensor), later entries override earlier ones.
            # Used for the long-context head (live.HEAD_LONG): the short head's fc / input norms / k and v projections (so both heads write the
            # same cache) with another fine-tune's q projection, o projection and MLP.
            try:
                new_ = dict(esd); took_ = []
                for tag_, keys_ in sp_:
                    upd_ = torch.load(f"/solo/eagle3_ft/{tag_}.pt", map_location='cpu'); sel_ = {k_: v_ for k_, v_ in upd_.items() if keys_ is None or any(p_ in k_ for p_ in keys_)}
                    new_.update(sel_); took_.append([tag_, sorted(sel_)])
                eagles[('eagle_x_' + nx_, 'nvfp4')] = S.Eagle(ecfg, new_, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=True)
                yield log(stage='eagle_extra_loaded', name=nx_, took=took_)
            except Exception as ex:
                yield log(stage='eagle_extra_loaded', name=nx_, error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
        if req.get('ft') and mok:
            # ---- fine-tune the draft head for this engine (ft_head.py): the 4-bit target's own answers and features, 4-bit rounding in the loop,
            # multi-step rollout. Prompts are NOT the benchmark's: Alpaca instructions + CNN/DailyMail validation articles with other task wordings.
            import ft_head as FT, urllib.request, random as _rnd
            fc_ = req['ft']; tF = time.time(); S.KSPLIT = 0
            try:
                os.makedirs('/tmp/ftd', exist_ok=True); rng_ = _rnd.Random(int(fc_.get('seed', 0)))
                urllib.request.urlretrieve('https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json', '/tmp/ftd/alpaca.json')
                urllib.request.urlretrieve('https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/validation-00000-of-00001.parquet', '/tmp/ftd/cnn.parquet')
                import pyarrow.parquet as pq
                alp_ = json.load(open('/tmp/ftd/alpaca.json')); rng_.shuffle(alp_); arts_ = pq.read_table('/tmp/ftd/cnn.parquet').column('article').to_pylist(); rng_.shuffle(arts_)
                texts_ = [d_['instruction'] + (('\n\n' + d_['input']) if d_.get('input') else '') for d_ in alp_[:int(fc_['n_short'])]]
                bench_ = '\n'.join(p_['text'] for p_ in req['prompts']); nb_ = len(arts_); arts_ = [a_ for a_ in arts_ if a_[40:160] not in bench_]          # no article of the benchmark prompts
                texts_ += [a_[:int(fc_.get('doc_chars', 3200))] + '\n\n' + fc_['tails'][i_ % len(fc_['tails'])] for i_, a_ in enumerate(arts_[:int(fc_['n_long'])])]
                rng_.shuffle(texts_); mxn_ = int(fc_.get('max_new', 448)); capu_ = int(req.get('CAP'))
                jobs_ = [j_ for j_ in (enc_ids(t_) for t_ in texts_) if len(j_) + mxn_ + 64 < capu_ and len(j_) + mxn_ < int(fc_.get('Tmax', 1408)) + 2]
                # long-context prompts (fc_['long']): several articles, 'lmin'..'lmax' tokens, then a task; the answers are generated and the head trained
                # under its recent-key window, as the engine runs it past ~2.5K tokens of context
                lc_ = fc_.get('long') or {}; ljobs_ = []; WC_ = int(lc_.get('wc', 2112)); mxl_ = int(lc_.get('max_new', 640)); ai_ = int(fc_['n_long'])
                for i_ in range(int(lc_.get('n', 0))):
                    L_ = rng_.randint(int(lc_['lmin']), int(lc_['lmax'])); s_ = ''; k_ = 0
                    while len(s_) < L_ * 4.4: s_ += f'Document {k_ + 1}.\n' + arts_[ai_ % len(arts_)] + '\n\n'; ai_ += 1; k_ += 1
                    j_ = enc_ids(s_[:int(L_ * 4.4)] + '\n\n' + lc_['tails'][i_ % len(lc_['tails'])])
                    if WC_ + 64 <= len(j_) and len(j_) + mxl_ + 64 < capu_: ljobs_.append(j_)
                yield log(stage='ft_prompts', n=len(jobs_), mean_len=round(sum(len(j_) for j_ in jobs_) / len(jobs_), 1), max_len=max(len(j_) for j_ in jobs_), secs=round(time.time() - tF, 1),
                          bench_articles_removed=nb_ - len(arts_), long_n=len(ljobs_), long_mean_len=round(sum(len(j_) for j_ in ljobs_) / max(1, len(ljobs_))), long_min=min([len(j_) for j_ in ljobs_] or [0]), long_max=max([len(j_) for j_ in ljobs_] or [0]))
                # generation: the 16-user tier, the serving acceptance rule
                tg_ = targets[fc_.get('fmt', 'nvfp4g')]; e_ = eagles[('eagle_ft', 'nvfp4') if fc_.get('init') else ('eagle', 'nvfp4')]; esd0_ = dict(esd)
                if fc_.get('init'): esd0_.update(torch.load(f"/solo/eagle3_ft/{fc_['init']}.pt", map_location='cpu'))          # start from a saved fine-tuned head (the run loads it as drafter 'eagle_ft')
                if ljobs_: e_.win = int(lc_.get('win', 2048)); fast.WFULL = int(lc_.get('wfull', 2560))                          # the head's recent-key window, as in live.py
                fast.QBL = 16; fast.QBU = 32; fast.ATT_WARPS = 0; fast.SPLITK = 1; fast.PDL = True; fast.ACC2 = True; fast.BW = 4; fast.SRCK = 64 if getattr(ops, 'srck_ok', False) else 0
                e_.ksp = 0; e_.mq_on = getattr(ops, 'mq_ok', False)
                ge_ = MU.MultiEngine(tg_, e_, 16, 8, 6, 2, CAP=capu_, relax=2.0, lam=1.5); ge_.fuse = getattr(ops, 'norm_copy', False)
                pk_ = (id(tg_), id(e_))
                if pk_ not in pfs_: pfs_[pk_] = MU.Prefiller(tg_, e_, ge_.feat_layers, ge_.CAP).capture()
                ge_.pf = pfs_[pk_]
                for u in range(16): ge_.prefill_user(u, calib_ids[u % len(calib_ids)])
                ge_.capture('spec', ge_.round); tG = time.time()
                toks_, info_, stt_ = ge_.serve(jobs_, mxn_, EOS, 'spec'); ntok_ = sum(len(x_) for x_ in toks_)
                yield log(stage='ft_generated', jobs=len(jobs_), tokens=ntok_, secs=round(time.time() - tG, 1), eos_stops=sum(1 for x_ in toks_ if x_ and x_[-1] in EOS), sample=tok.decode(toks_[0])[:200])
                if len(ljobs_) >= 16:
                    tG = time.time(); ltoks_, linfo_, lstt_ = ge_.serve(ljobs_, mxl_, EOS, 'spec'); nl_ = len(jobs_); jobs_ = jobs_ + ljobs_; toks_ = toks_ + ltoks_
                    yield log(stage='ft_generated_long', jobs=len(ljobs_), tokens=sum(len(x_) for x_ in ltoks_), secs=round(time.time() - tG, 1), eos_stops=sum(1 for x_ in ltoks_ if x_ and x_[-1] in EOS),
                              steady_tok_per_round_user=round(lstt_['steady_tokens'] / max(1, lstt_['steady_rounds']) / 16, 2), steady_ms_per_round=round(1e3 * lstt_['steady_s'] / max(1, lstt_['steady_rounds']), 2), sample=tok.decode(ltoks_[0])[:200])
                else: nl_ = len(jobs_)
                del ge_; fast.QBU = 0; e_.win = 0; fast.WFULL = 0
                # features of every position under the 4-bit target (teacher-forced pass; logits of the last row only)
                tS = time.time(); seqs_ = []
                for ji_, (ids_, tk_) in enumerate(zip(jobs_, toks_)):
                    if len(tk_) < 8: continue
                    seq_ = ids_ + tk_; N_ = len(seq_); x_ = torch.tensor(seq_, device=dev); pos_ = torch.arange(N_, device=dev)
                    n0_ = len(ids_); lg_, ft_ = tg_.fwd(x_, pos_, slice(tg_.SCR, tg_.SCR + N_), (pos_, None, tg_.SCR), None, feats=tg_.feat_layers, last=pos_[n0_ - 1:N_ - 1].contiguous())
                    tv_, ti_ = torch.topk(lg_.float(), 8, -1)          # the target's own next-token distribution at every generated position (soft targets)
                    if ji_ >= nl_:          # long-context sequence: keep the last WC_ context rows + the answer (the head sees no earlier key there)
                        lo_ = n0_ - WC_; seqs_.append(dict(ids=x_[lo_:].clone(), f3=ft_.permute(1, 0, 2).reshape(N_, -1)[lo_:].clone(), n0=WC_, tv=tv_.to(torch.float16), ti=ti_.int(), long=True, ctx=n0_))
                    else: seqs_.append(dict(ids=x_, f3=ft_.permute(1, 0, 2).reshape(N_, -1).contiguous(), n0=n0_, tv=tv_.to(torch.float16), ti=ti_.int()))
                    del ft_, lg_
                yield log(stage='ft_features', seqs=len(seqs_), long_seqs=sum(1 for s_ in seqs_ if s_.get('long')), long_gen_positions=sum(len(s_['ids']) - s_['n0'] for s_ in seqs_ if s_.get('long')),
                          positions=sum(len(s_['ids']) for s_ in seqs_), gen_positions=sum(len(s_['ids']) - s_['n0'] for s_ in seqs_), secs=round(time.time() - tS, 1),
                          gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
                gx_ = {k_: float(getattr(e_, k_).gxf) for k_ in ('fc', 'qkv', 'o', 'gu', 'down', 'lm')}
                torch.backends.cuda.matmul.allow_tf32 = True; flog = []
                bud_ = min(float(fc_.get('budget_s', 300)), float(req.get('deadline_s', 1e9)) - (time.time() - T0) - 75.0)          # leave time to export and save before the container's timeout
                # the KV caches of every model (17 GB per target at CAP 8192) are not needed while training: release them, restore zero-filled afterwards
                kvs_ = []; seen_ = set(); loc_ = list(locals().values())
                for o_ in list(targets.values()) + list(eagles.values()) + [v_ for v_ in loc_ if hasattr(v_, 'KV')]:
                    if id(o_) in seen_ or not torch.is_tensor(getattr(o_, 'KV', None)): continue
                    seen_.add(id(o_)); kvs_.append((o_, tuple(o_.KV.shape), o_.KV.dtype)); o_.KV = None
                pfs_.clear(); o_ = None; loc_ = None; torch.cuda.empty_cache()
                yield log(stage='ft_budget', budget_s=round(bud_, 1), elapsed_s=round(time.time() - T0, 1), caches_released=len(kvs_), released_gb=round(sum(torch.tensor(sh_).prod().item() * 2 for _, sh_, _ in kvs_) / 2**30, 1),
                          gpu_gb=round(torch.cuda.memory_allocated() / 2**30, 1))
                with torch.enable_grad():
                    mdl_ = FT.HeadFT(esd0_, tb.embed, ecfg, dev, gx=gx_, quant=bool(fc_.get('quant', True)), maxpos=4096, theta=ecfg.get('rope_theta', 10000.0))
                    t2d_ = FT.t2d_map(e_.d2t, cfg['vocab_size'])
                    hist_ = FT.train(mdl_, seqs_, t2d_, dev, K=int(fc_.get('K', 6)), Tmax=int(fc_.get('Tmax', 1408)), max_tok=int(fc_.get('max_tok', 6000)), lr=float(fc_.get('lr', 2e-5)),
                                     w=float(fc_.get('w', 0.8)), budget_s=bud_, log=flog.append, eval_every=int(fc_.get('eval_every', 0)),
                                     kd=float(fc_.get('kd', 0.0)), keep_best=bool(fc_.get('keep_best', False)), long=(dict(win=int(lc_.get('win', 2048)), bs=int(lc_.get('bs', 4))) if ljobs_ else None))
                for d_ in flog:
                    if d_.get('ft') != 'step' or d_['step'] % 100 == 0: yield log(stage='ft_log', **d_)
                new_ = mdl_.export(esd0_); del mdl_, seqs_; torch.cuda.empty_cache()
                for o_, sh_, dt_ in kvs_: o_.KV = torch.zeros(sh_, dtype=dt_, device=dev)
                kvs_ = []
                eagles[('eagle_ft', 'nvfp4')] = S.Eagle(ecfg, new_, tb.embed, dev, 'nvfp4', Stot, ESCR, calib=calib, mq=True)
                saved = None
                try:
                    if fc_.get('tag') and os.access('/vol', os.W_OK):
                        os.makedirs('/vol/eagle3_ft', exist_ok=True); saved = f"/vol/eagle3_ft/{fc_['tag']}.pt"
                        torch.save({k_: v_ for k_, v_ in new_.items() if k_ in esd and torch.is_tensor(v_) and not torch.equal(v_, esd[k_])}, saved)
                except Exception as ex: saved = 'save failed: ' + repr(ex)[:200]
                yield log(stage='ft_done', steps_long=hist_.get('steps_long'), init=fc_.get('init'), steps=hist_['steps'], best_step=hist_.get('best_step'), kept_start=hist_.get('kept_start'), epochs=hist_.get('epochs'), train_s=hist_.get('train_s'), val_before=hist_['val_before'], val_after=hist_['val_after'], saved=saved, total_s=round(time.time() - tF, 1))
            except Exception as ex:
                yield log(stage='ft_error', error=repr(ex)[:600], tb=traceback.format_exc()[-3000:])
                try:
                    seqs_ = None; mdl_ = None; torch.cuda.empty_cache()
                    for o_, sh_, dt_ in (kvs_ if 'kvs_' in dir() else []): o_.KV = torch.zeros(sh_, dtype=dt_, device=dev)
                except Exception: pass
        for arm in (marms if mok else []):
            name = arm['name']
            if arm.get('drafter') == 'eagle_ft' and ('eagle_ft', 'nvfp4') not in eagles: continue
            try:
                U = arm['U']; t = targets[arm['fmt']]; spec = arm['mode'] == 'mspec'; mode = 'spec' if spec else 'plain'
                e = eagles[(arm.get('drafter', 'eagle'), arm.get('efmt', 'nvfp4'))] if spec else None
                eng = MU.MultiEngine(t, e, U, arm.get('total', 16), arm.get('depth', 6), arm.get('tk', 4), CAP=req.get('CAP'), relax=arm.get('relax'), lam=arm.get('lam'))
                fast.QBL = int(arm.get('qbl', 16)); fast.ATT_WARPS = int(arm.get('aw', 0)); fast.SPLITK = 1; fast.QBU = int(arm.get('qbu', 0)); fast.PDL = bool(arm.get('pdl', req.get('pdl', True)))
                # the single-user engine's launch-fusion stack (solo run fz7): fuse, acc2, dksp, mq, srck
                fast.ACC2 = bool(arm.get('acc2', False)); fast.BW = int(arm.get('bw', 4))
                fast.SRCK = int(arm.get('srck', 0)) if getattr(ops, 'srck_ok', False) else 0
                eng.fuse = bool(arm.get('fuse', False)) and getattr(ops, 'norm_copy', False)
                if e is not None: e.ksp = int(arm.get('dksp', 0)); e.mq_on = bool(arm.get('mq', False)) and getattr(ops, 'mq_ok', False); e.win = int(arm.get('dwin', 0))
                S.KSPLIT = int(arm.get('ks', 0))
                if S.KSPLIT:
                    for W_ in t.layers: W_['down'].make_ksplit(S.KSPLIT)
                    if e is not None: e.down.make_ksplit(S.KSPLIT)
                tc = time.time()
                if arm.get('pfg') and e is not None:          # graph-captured prompt prefill (multi.Prefiller), one per (target, head) pair
                    pk_ = (id(t), id(e))
                    if pk_ not in pfs_: tp_ = time.time(); pfs_[pk_] = MU.Prefiller(t, e, eng.feat_layers, eng.CAP).capture(); yield log(stage='prefiller', arm=name, secs=round(time.time() - tp_, 1), capture_s=pfs_[pk_].capture_s)
                    eng.pf = pfs_[pk_]
                for u in range(U): eng.prefill_user(u, calib_ids[u % len(calib_ids)])
                eng.capture(mode, eng.round if spec else eng.plain_step); cap_s = time.time() - tc
                nj = int(arm.get('jobs') or max(NP, 3 * U)); jobs = [jobs_all[j % NP] for j in range(nj)]
                eng.serve([calib_ids[j % len(calib_ids)] for j in range(U)], 48, EOS, mode)
                for u in range(U): eng.prefill_user(u, jobs[u])
                round_ms = timed(eng.graphs[mode], 30) * 1e3
                toks, info, stt = eng.serve(jobs, max_new, EOS, mode)
                rows = [(j % NP, toks[j]) for j in range(nj)]; mtok[name] = rows
                outs[name] = [dict(id=prompts[j]['case_id'], group=prompts[j]['group'], tokens=toks[j]) for j in range(min(nj, NP))]
                ss, sn, sr = stt['steady_s'], stt['steady_tokens'], stt['steady_rounds']
                rec = dict(arm=arm, U=U, jobs=nj, steady_tok_s=sn / ss, used=dict(ks=S.KSPLIT, fuse=eng.fuse, srck=fast.SRCK, acc2=fast.ACC2, dksp=getattr(e, 'ksp', 0) if e is not None else 0, mq=bool(getattr(e, 'mq_on', False)) if e is not None else False), per_user_tok_s=sn / ss / U, tok_per_round_user=sn / sr / U, ms_per_round=ss / sr * 1e3,
                           round_ms_graph=round_ms, all_tok_s=stt['tokens'] / stt['gen_s'], wall_tok_s_with_refills=stt['tokens'] / (stt['gen_s'] + stt['refill_s']),
                           prefill_ms_mean=1e3 * stt['prefill_s'] / stt['prefills'], capture_s=round(cap_s, 1), stats=stt,
                           job_len_min=min(len(x) for x in toks), job_len_mean=sum(len(x) for x in toks) / nj, eos_stops=sum(1 for x in toks if x and x[-1] in EOS),
                           per_job_tpr=[round(i_['n'] / max(1, i_['rounds']), 2) for i_ in info])
                first = {}
                for j, (pi_, tk_) in enumerate(rows):
                    if pi_ in first: rec.setdefault('repeat_same', []).append(int(tk_ == rows[first[pi_]][1]))
                    else: first[pi_] = j
                if 'repeat_same' in rec: rec['repeat_identical'] = [sum(rec['repeat_same']), len(rec.pop('repeat_same'))]
                for rk in ('ref', 'ref2'):
                    rn = arm.get(rk)
                    if not rn or rn not in mtok: continue
                    rmap = {}
                    for pi_, tk_ in mtok[rn]: rmap.setdefault(pi_, tk_)
                    pairs = [(tk_, rmap[pi_]) for pi_, tk_ in rows if pi_ in rmap]
                    fd = [next((i for i, (x, y) in enumerate(zip(a_, b_)) if x != y), min(len(a_), len(b_))) for a_, b_ in pairs]
                    rec[rk] = dict(name=rn, identical=sum(int(a_ == b_) for a_, b_ in pairs), of=len(pairs), first_diff=fd,
                                   same_token_frac=sum(sum(int(x == y) for x, y in zip(a_, b_)) for a_, b_ in pairs) / max(1, sum(min(len(a_), len(b_)) for a_, b_ in pairs)))
                if arm.get('q'): rec['own_quality'] = own_quality(rows[:min(nj, 8)])
                rec['sample'] = tok.decode(toks[0])[:400]
                summary.append({k: v for k, v in rec.items() if k not in ('per_job_tpr', 'stats')})
                yield log(stage='marm', **rec)
                if arm.get('pool_pilot'):
                    # Row-sharing pilot (2026-11-13): eager rounds with a per-user tree of M nodes; logs, for every node (nodes are in score order),
                    # its depth and whether its whole path passes the acceptance rule, plus the node scores. Offline this gives the exact tokens a
                    # user gets under ANY node budget m <= M (budgets are nested prefixes), so fixed and pooled row allocations can be compared.
                    M_ = eng.total; uoff = (torch.arange(U, device=dev) * M_); recs = []; dead = [False] * U; orig_acc = eng.accept
                    def acc_(ids, par, A, dpt, tgt, lg):
                        rows_ = (par.view(U, M_) + uoff[:, None]).reshape(-1); tp = tgt[rows_]; corr = ids == tp
                        lgf = lg.float(); gap_ = (lgf[rows_, tp] - lgf[rows_, ids]).clamp(min=0.0)        # how far below the target's best logit each node's token is (at its parent)
                        if eng.relax is not None:
                            corr = corr | (gap_ <= eng.relax)
                        corr = corr.view(U, M_).clone(); corr[:, 0] = True
                        an = (A.long() - uoff.repeat_interleave(M_)[:, None]).view(U, M_, -1).clamp(0, M_ - 1)
                        okk = torch.gather(corr[:, None, :].expand(-1, M_, -1), 2, an).all(-1)
                        sc = torch.sort(eng.c_scores.float(), dim=1, descending=True).values[:, :M_ - 1]
                        r_ = orig_acc(ids, par, A, dpt, tgt, lg)
                        o_ = eng.outs.tolist(); d_ = dpt.view(U, M_).tolist(); k_ = okk.tolist(); s_ = sc.tolist(); p_ = par.view(U, M_).tolist(); g_ = gap_.view(U, M_).tolist()
                        for u in range(U):
                            if not dead[u]: recs.append([u, o_[u][0], d_[u], [int(x) for x in k_[u]], [round(x, 3) for x in s_[u]], p_[u], [round(x, 3) for x in g_[u]]])
                            if any(t_ in EOS for t_ in o_[u][1:1 + o_[u][0]]): dead[u] = True
                        return r_
                    eng.accept = acc_
                    try:
                        for b0 in range(int(arm.get('pool_batches', 2))):
                            for u in range(U): eng.prefill_user(u, jobs[(b0 * U + u) % nj]); dead[u] = False
                            for _ in range(int(arm['pool_pilot'])): eng.round()
                    finally: eng.accept = orig_acc
                    yield log(stage='pool_pilot', arm=name, U=U, M=M_, tk=eng.tk, depth=eng.depth, n=len(recs), rows=recs)
                if arm.get('kprof'):       # per-kernel GPU time of one eager round (sums overlap under PDL; compare arms, not totals). Slows later arms: keep kprof arms last.
                    for u in range(U): eng.prefill_user(u, jobs[u])
                    yield log(stage='kprof', arm=name, U=U, rows=U * eng.total, **kprof(eng.round if spec else eng.plain_step))
                yield log(stage='arm_tokens', name=name, rows=[dict(id=prompts[pi_]['case_id'], job=j, tokens=tk_, rounds=info[j]['rounds'], user=info[j]['user']) for j, (pi_, tk_) in enumerate(rows)])
                del eng; torch.cuda.empty_cache()
            except Exception as ex:
                yield log(stage='arm_error', arm=arm, error=repr(ex)[:500], tb=traceback.format_exc()[-2500:])
                if req.get('stop_on_error'): break
            finally: S.KSPLIT = 0
            fast.SRCK = 0; fast.ACC2 = False; fast.BW = 4


    fast.ACC2 = False; fast.BW = 4; set_gpf(None); S.ACT_EMU = 0
    # ---- quality of the NVFP4 target vs BF16, teacher-forced on the BF16 model's own greedy answers
    if req.get('score'):
        # every arm's own output scored teacher-forced by the BF16 model and by the 4-bit target (plain single-row numerics):
        # how often the emitted token is that model's top choice, the mean logit gap to its top choice, and the BF16 NLL.
        try:
            f4s = next((f_ for f_ in ('nvfp4g', 'nvfp4') if f_ in targets), None)
            eb_ = S.Engine(tb, None, 60, 7, 10); e4_ = S.Engine(targets[f4s], None, 60, 7, 10) if f4s else None
            for nm_, rows_ in outs.items():
                acc = dict(n=0, b_top1=0.0, b_nll=0.0, b_gap=0.0, b_gap_max=0.0, q_top1=0.0, q_gap=0.0, q_gap_max=0.0, q_gt1=0.0)
                for p, r in zip(outs_p[nm_], rows_):
                    if not r['tokens']: continue
                    seq = p['ids'] + r['tokens']; lo = len(p['ids']) - 1; tg_ = torch.tensor(r['tokens'], device=dev)
                    lb = eb_.prefill(seq)[lo:-1].float(); gb = lb.max(-1).values - lb.gather(1, tg_[:, None])[:, 0]
                    acc['n'] += len(tg_); acc['b_top1'] += float((gb <= 0).sum()); acc['b_gap'] += float(gb.sum()); acc['b_gap_max'] = max(acc['b_gap_max'], float(gb.max()))
                    acc['b_nll'] += float(-torch.log_softmax(lb, -1).gather(1, tg_[:, None]).sum())
                    if e4_ is not None:
                        l4 = e4_.prefill(seq)[lo:-1].float(); g4 = l4.max(-1).values - l4.gather(1, tg_[:, None])[:, 0]
                        acc['q_top1'] += float((g4 <= 0).sum()); acc['q_gap'] += float(g4.sum()); acc['q_gap_max'] = max(acc['q_gap_max'], float(g4.max())); acc['q_gt1'] += float((g4 > 1.0).sum())
                n_ = max(acc['n'], 1)
                yield log(stage='score', arm=nm_, tokens=acc['n'], bf16_top1=round(acc['b_top1'] / n_, 4), bf16_nll=round(acc['b_nll'] / n_, 4), bf16_gap_mean=round(acc['b_gap'] / n_, 4),
                          bf16_gap_max=round(acc['b_gap_max'], 2), fp4_top1=round(acc['q_top1'] / n_, 4), fp4_gap_mean=round(acc['q_gap'] / n_, 4), fp4_gap_max=round(acc['q_gap_max'], 2),
                          fp4_gap_gt1=round(acc['q_gt1'] / n_, 4), fp4_fmt=f4s)
        except Exception as ex:
            yield log(stage='score_error', error=repr(ex)[:400], tb=traceback.format_exc()[-1500:])
    qref = req.get('quality_ref')
    for f4 in [f_ for f_ in ('nvfp4', 'nvfp4g') if f_ in targets]:
        if not (qref and qref in outs): break
        try:
            eb_, e4_ = S.Engine(tb, None, 60, 7, 10), S.Engine(targets[f4], None, 60, 7, 10)
            agree = kl = n = top1b = top14 = 0.0
            for p, r in zip(prompts, outs[qref]):
                seq = p['ids'] + r['tokens']; lo = len(p['ids']) - 1; tgt = torch.tensor(r['tokens'], device=dev)
                lb = eb_.prefill(seq)[lo:-1].float(); l4 = e4_.prefill(seq)[lo:-1].float()
                pb = torch.log_softmax(lb, -1); p4 = torch.log_softmax(l4, -1)
                kl += float((pb.exp() * (pb - p4)).sum()); agree += float((lb.argmax(-1) == l4.argmax(-1)).sum()); n += len(tgt)
                top1b += float((lb.argmax(-1) == tgt).sum()); top14 += float((l4.argmax(-1) == tgt).sum())
            yield log(stage='quality', fmt=f4, positions=n, top1_agree_fp4_vs_bf16=agree / n, kl_nats=kl / n, bf16_reproduces_own=top1b / n, fp4_matches_bf16_text=top14 / n)
        except Exception as ex:
            yield log(stage='quality_error', error=repr(ex)[:400], tb=traceback.format_exc()[-1200:])
    if req.get('bench_bf16') and use_eagle:
        # isolated latency of dense bf16 GEMMs at the head's shapes (16 calls per CUDA graph): torch (cuBLAS) and FlashInfer's small-M backends
        import flashinfer
        res = {}
        for nm_, L_ in (('fc', eb.fc), ('qkv', eb.qkv), ('o', eb.o), ('gu', eb.gu), ('down', eb.down), ('lm', eb.lm)):
            for M_ in (6, 11):
                x_ = torch.randn(M_, L_.K, device=dev, dtype=S.BF16); wt_ = L_.w.t()
                for be_ in ('torch', 'tgv', 'tinygemm', 'cute-dsl'):
                    try:
                        def f_():
                            for _ in range(16):
                                if be_ == 'torch': torch.nn.functional.linear(x_, L_.w)
                                else:
                                    o_ = torch.empty(M_, L_.N, dtype=S.BF16, device=dev); flashinfer.mm_bf16(x_, wt_, pdl=True, out=o_, backend=be_)
                        f_(); f_(); sync(); g_ = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_): f_()
                        sync(); g_.replay(); res[f'{nm_}_M{M_}_{be_}'] = round(timed(g_.replay, 20) / 16 * 1e6, 2); del g_
                        if be_ != 'torch':
                            o_ = torch.empty(M_, L_.N, dtype=S.BF16, device=dev); flashinfer.mm_bf16(x_, wt_, pdl=True, out=o_, backend=be_); r_ = torch.nn.functional.linear(x_, L_.w).float()
                            res[f'{nm_}_M{M_}_{be_}_rel'] = round(float((o_.float() - r_).norm() / r_.norm()), 5)
                    except Exception as ex:
                        res[f'{nm_}_M{M_}_{be_}'] = repr(ex)[:160]
            yield log(stage='bench_bf16', layer=nm_, us_per_call={k: v for k, v in res.items() if k.startswith(nm_ + '_')})
    if req.get('samples'):
        yield log(stage='samples', texts={nm: [dict(id=r['id'], text=tok.decode(r['tokens'])[:req['samples']]) for r in rows[:3]] for nm, rows in outs.items()})
    yield log(stage='done', summary=summary, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
