"""GPTQ for the NVFP4 drafter, written straight into FlashInfer's NVFP4 layout (codes + swizzled E4M3 block scales).
Hessians come from a BF16 forward over calibration chunks of real text (full causal attention inside each chunk); every
layer sees BF16 inputs (non-sequential GPTQ). Scale/rounding definitions are compress.Fmt('nvfp4') = FlashInfer's:
block scale = e4m3(max|w_block| / 6 / ts), ts = max|W| / (6*448), values on the E2M1 grid (round half to even)."""
import math, time
import torch
import torch.nn.functional as F
import compress as C
import twobox as T

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _block(g, fmt, bs):
    gs = fmt.gs; p = None
    for i in range(bs):
        if i % gs == 0:
            p = fmt.params(g.W1[:, i:i + gs]); g.S1[:, i // gs] = p[0]
        w = g.W1[:, i]; q = fmt.q(w, p); g.Q1[:, i] = q
        e = (w - q) / g.Hi[i, i]
        g.W1[:, i:] -= e[:, None] * g.Hi[i, i:][None, :]
        g.E1[:, i] = e


_RUN = {}


def _runner(rows, fmt, bs, dev):
    from types import SimpleNamespace
    key = (rows, bs, str(dev))
    if key in _RUN:
        g = _RUN[key]; g.fmt._ts.copy_(fmt._ts); return g
    f2 = C.Fmt('nvfp4', dev); f2._ts.copy_(fmt._ts)
    g = SimpleNamespace(W1=torch.zeros(rows, bs, device=dev), Hi=torch.eye(bs, device=dev), Q1=torch.zeros(rows, bs, device=dev),
                        E1=torch.zeros(rows, bs, device=dev), S1=torch.zeros(rows, bs // fmt.gs, device=dev), graph=None, fmt=f2)
    if dev.type == 'cuda':
        st = torch.cuda.Stream(dev); st.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(st): _block(g, f2, bs)
        torch.cuda.current_stream(dev).wait_stream(st)
        g.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g.graph): _block(g, f2, bs)
    _RUN[key] = g
    return g


# Block-scale choice (2026-11-07, ~/specdec/compress/ptq2.py): 'max' = FlashInfer absmax rule (default, unchanged);
# 'ss' = per block the max-code target T in SS with the lowest GPTQ-weighted error; 'replay' = Schur-Replay-style: every
# E4M3 bit-pattern offset in OFF replayed through the group's GPTQ recurrence. Same codes/scale layout, same kernels.
import os
SCALE = os.environ.get('GQ_SCALE', 'max')
SS = (8., 7., 6.5, 6., 5.5, 5., 4.5, 4.)
OFF = (-3, -2, -1, 0, 1, 2, 3, 4, 5, 6)


@torch.no_grad()
def gptq_codes(W, H, bs=128, percdamp=0.01):
    """returns fp32 dequantized Q, per-16 dequant scales S [rows, cols/16], tensor scale ts."""
    if SCALE != 'max':
        import ptq2
        qz = ptq2.Q4(SS, True) if SCALE == 'ss' else ptq2.Q4(replay=OFF)
        Q, S, ts = ptq2.gptq2(W, H, qz, bs, percdamp)
        return Q, S, ts.reshape(()).clone()
    fmt = C.Fmt('nvfp4', W.device)
    W = W.float().clone(); n = W.shape[1]; fmt.prepare(W)
    H = H.clone(); dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True); del H
    Q = torch.empty_like(W); S = torch.empty(W.shape[0], n // 16, device=W.device)
    g = _runner(W.shape[0], fmt, bs, W.device)
    for i1 in range(0, n, bs):
        i2 = i1 + bs
        g.W1.copy_(W[:, i1:i2]); g.Hi.copy_(Hinv[i1:i2, i1:i2])
        if g.graph is not None: g.graph.replay()
        else: _block(g, g.fmt, bs)
        Q[:, i1:i2] = g.Q1; S[:, i1 // 16:i2 // 16] = g.S1
        W[:, i2:] -= g.E1 @ Hinv[i1:i2, i2:]
    return Q, S, fmt.ts.clone()


def rtn_codes(W):
    fmt = C.Fmt('nvfp4', W.device); fmt.prepare(W); Wg = W.float().reshape(-1, 16); p = fmt.params(Wg)
    return fmt.q(Wg, p).reshape(W.shape), p[0].reshape(W.shape[0], -1), fmt.ts.clone()


def swizzle_128x4(sf):
    """[rows, cols] uint8 -> FlashInfer 128x4 swizzled flat buffer (rows padded to 128, cols to 4)."""
    R, Cc = sf.shape; Rp = -(-R // 128) * 128; Cp = -(-Cc // 4) * 4
    pad = torch.zeros(Rp, Cp, dtype=torch.uint8, device=sf.device); pad[:R, :Cc] = sf
    # [m_tile][k_tile][outer_m 32][inner_m 4][inner_k 4], outer_m = r % 32, inner_m = (r % 128) // 32
    t = pad.view(Rp // 128, 4, 32, Cp // 4, 4)            # [m_tile, inner_m, outer_m, k_tile, inner_k]
    return t.permute(0, 3, 2, 1, 4).contiguous().view(-1)


def pack(Q, S, ts, tmpl_q, tmpl_sf):
    """dequantized values + per-block dequant scales -> (wq uint8 like tmpl_q, wsf like tmpl_sf, global scale 1/ts)."""
    R, K = Q.shape
    packed = torch.empty(R, K // 2, dtype=torch.uint8, device=Q.device)
    for r0 in range(0, R, 8192):                           # bounded temporaries (lm head is 152K rows)
        q = Q[r0:r0 + 8192]; s = S[r0:r0 + 8192].repeat_interleave(16, 1); safe = torch.where(s > 0, s, torch.ones_like(s))
        v = torch.where(s > 0, q / safe, torch.zeros_like(q)); a = v.abs()
        mag = torch.zeros_like(a, dtype=torch.uint8)       # values sit exactly on the E2M1 grid: midpoint thresholds
        for th in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0): mag += (a >= th).to(torch.uint8)
        code = mag + 8 * ((v < 0) & (mag > 0)).to(torch.uint8)
        packed[r0:r0 + 8192] = code[:, 0::2] | (code[:, 1::2] << 4)
        del q, s, safe, v, a, mag, code
    sfb = (S / ts).to(torch.float8_e4m3fn).view(torch.uint8)
    wq = packed.view(tmpl_q.dtype).reshape(tmpl_q.shape) if tmpl_q.dtype != torch.uint8 else packed.reshape(tmpl_q.shape)
    sw = swizzle_128x4(sfb)
    assert sw.numel() == tmpl_sf.numel(), (sw.numel(), tmpl_sf.shape)
    wsf = sw.view(tmpl_sf.dtype).reshape(tmpl_sf.shape) if tmpl_sf.dtype != torch.uint8 else sw.reshape(tmpl_sf.shape)
    return wq.contiguous(), wsf.contiguous(), (1.0 / ts).reshape(1).float()


@torch.no_grad()
def layout_check(dev):
    """my RTN codes packed/swizzled vs flashinfer.fp4_quantize bytes on a random matrix."""
    import flashinfer
    W = (torch.randn(1000, 4096, device=dev) * 0.02).to(torch.bfloat16)
    Q, S, ts = rtn_codes(W)
    wq0, wsf0 = flashinfer.fp4_quantize(W.contiguous(), (1.0 / ts).reshape(1).float(), 16, False, True)
    wq, wsf, _ = pack(Q, S, ts, wq0, wsf0)
    dec = lambda b: torch.stack([b & 7, (b >> 4) & 7], -1)   # magnitudes only: FlashInfer writes -0 as code 8
    sgn = lambda b: torch.stack([(b >> 3) & 1, (b >> 7) & 1], -1)
    a, b = wq.view(torch.uint8), wq0.view(torch.uint8)
    same_mag = dec(a) == dec(b); same_sign = (sgn(a) == sgn(b)) | (dec(a) == 0)
    return dict(byte_equal=float((a == b).float().mean()), value_equal=float((same_mag & same_sign).float().mean()),
                wsf_equal=float((wsf.view(torch.uint8) == wsf0.view(torch.uint8)).float().mean()))


@torch.no_grad()
def calibrate_and_quantize(cfg, sd, dev, chunks, yarn, max_pos, log=print):
    """chunks: list of (token ids list, start position). Returns {key: (wq, wsf, gs)} for every NVFP4 linear + lm head."""
    import flashinfer
    L, H, KVH = cfg['num_hidden_layers'], cfg['num_attention_heads'], cfg['num_key_value_heads']
    D = cfg.get('head_dim') or cfg['hidden_size'] // H; eps = cfg['rms_norm_eps']; G = H // KVH
    cs = T.rope_cache(D, cfg.get('rope_theta', 1e6), max_pos, yarn).to(dev)
    g = lambda k: sd[k].to(dev, torch.bfloat16)
    ids = [torch.tensor(c, device=dev) for c, _ in chunks]; pos = [torch.arange(p0, p0 + len(c), device=dev) for c, p0 in chunks]
    hs = [F.embedding(x, g('model.embed_tokens.weight')) for x in ids]
    out = {}; t0 = time.time(); amax = {}
    gram = lambda xs: sum(x.float().t() @ x.float() for x in xs)
    mx = lambda key, xs: amax.__setitem__(key, torch.stack([x.detach().abs().amax().float() for x in xs]).amax())

    def quant(key, W, Hm):
        Q, S, ts = gptq_codes(W, Hm)
        wq0, wsf0 = flashinfer.fp4_quantize(W.contiguous(), (1.0 / ts).reshape(1).float(), 16, False, True)
        out[key] = pack(Q, S, ts, wq0, wsf0)
        return Q

    for i in range(L):
        p = f'model.layers.{i}.'
        Wqkv = torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')])
        Wo, Wgu, Wd = g(p + 'self_attn.o_proj.weight'), torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]), g(p + 'mlp.down_proj.weight')
        x1 = [T.rmsnorm(h, g(p + 'input_layernorm.weight'), eps) for h in hs]
        quant((i, 'qkv'), Wqkv, gram(x1)); mx((i, 'qkv'), x1)
        att = []
        for x, ps in zip(x1, pos):
            qkv = F.linear(x, Wqkv); n = x.shape[0]
            q = T.rope(T.rmsnorm(qkv[:, :H * D].reshape(n, H, D), g(p + 'self_attn.q_norm.weight'), eps), ps, cs)
            k = T.rope(T.rmsnorm(qkv[:, H * D:(H + KVH) * D].reshape(n, KVH, D), g(p + 'self_attn.k_norm.weight'), eps), ps, cs)
            v = qkv[:, (H + KVH) * D:].reshape(n, KVH, D)
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.repeat_interleave(G, 1).transpose(0, 1)[None],
                                               v.repeat_interleave(G, 1).transpose(0, 1)[None], is_causal=True)[0].transpose(0, 1)
            att.append(o.reshape(n, H * D))
        quant((i, 'o'), Wo, gram(att)); mx((i, 'o'), att)
        hs = [h + F.linear(a, Wo) for h, a in zip(hs, att)]; del att, x1
        x2 = [T.rmsnorm(h, g(p + 'post_attention_layernorm.weight'), eps) for h in hs]
        quant((i, 'gu'), Wgu, gram(x2)); mx((i, 'gu'), x2)
        acts = []
        for x in x2:
            ga, ua = F.linear(x, Wgu).chunk(2, -1); acts.append(F.silu(ga) * ua)
        quant((i, 'down'), Wd, gram(acts)); mx((i, 'down'), acts)
        hs = [h + F.linear(a, Wd) for h, a in zip(hs, acts)]; del acts, x2
        if i % 6 == 0: log(f'gptq layer {i} {time.time() - t0:.0f}s')
    xl = [T.rmsnorm(h, g('model.norm.weight'), eps) for h in hs]
    Wlm = g('lm_head.weight') if 'lm_head.weight' in sd else g('model.embed_tokens.weight')
    quant(('lm',), Wlm, gram(xl)); mx(('lm',), xl)
    log(f'gptq done {time.time() - t0:.0f}s')
    calibrate_and_quantize.amax = amax           # activation ranges of THIS weight set (rotated models differ)
    return out
