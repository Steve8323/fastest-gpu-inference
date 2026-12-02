"""Training-free compression of the Qwen3-8B self-drafter (the guessing model of the self-speculation window sweep,
~/specdec/selfspec). Drafter = compressed copy of Qwen3-8B that attends to S=4 sink tokens + the last N=2000 tokens
of the TARGET's KV cache (shared cache, as in selfspec.py) plus its own key/value for the current token.

Score = KL(P || Q) per position, teacher-forced on real Qwen3-8B greedy answers:
  kl_t: P = full Qwen3-8B with the full context (what the verifier computes)  -> drafting quality
  kl_c: P = uncompressed BF16 drafter, same window                           -> compression error alone
plus top-1 agreement with each (greedy acceptance of the first guess) and sum(min(P,Q)) (sampling acceptance).

Blocks per 32K case (query positions): 4 calibration blocks (GPTQ / least squares), 1 selection block (greedy
layer dropping), 1 eval block = the 512 answer tokens (held out from every fitting/selection step). 128K cases:
eval block only. Weights are fake-quantized (quantize -> dequantize to BF16) with exact format numerics."""
import json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
SINKS = 4


# ------------------------------------------------------------------------------------------------ rope
def rope_cache(head_dim, theta, max_pos, yarn=None, orig=32768):
    """cos|sin table [max_pos, head_dim] fp32, YaRN as in HF/TRT with the attention factor folded into cos and sin
    (copied from selfspec.py so the drafter sees the same positions as the verified engine)."""
    dim = head_dim
    pos_freqs = theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    inv = 1.0 / pos_freqs
    af = 1.0
    if yarn:
        corr = lambda rot: dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
        low, high = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), dim - 1)
        if low == high: high += 0.001
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
        extra = 1 - ramp
        inv = (1.0 / (yarn * pos_freqs)) * (1 - extra) + inv * extra
        af = 0.1 * math.log(yarn) + 1.0
    ang = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    return torch.cat([ang.cos() * af, ang.sin() * af], -1)


def rope(x, pos, cs):  # x [T, h, D]
    D = x.shape[-1]; c, s = cs[pos][:, None, :D // 2], cs[pos][:, None, D // 2:]
    xf = x.float(); x1, x2 = xf[..., :D // 2], xf[..., D // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(x.dtype)


def rmsnorm(x, w, eps):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


# --------------------------------------------------------------------------------------------- formats
FP4_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
FP4_MID = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])


def fp4_round(x):
    """Nearest E2M1 value (grid 0, .5, 1, 1.5, 2, 3, 4, 6), saturating at 6."""
    a = x.abs().clamp(max=6.0)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.sign(x) * torch.round(a / step) * step


class Fmt:
    """Group quantizer. params(Wg) -> per-row group parameters for a [rows, gs] slice; q(w, p) dequantized values.
    bits = storage bits per weight including scales."""
    def __init__(self, name, dev='cpu'):
        self.name = name; self._ts = torch.ones((), device=dev)
        if name == 'fp8': self.gs, self.bits = None, 8 + 32 / 4096
        elif name == 'nvfp4': self.gs, self.bits = 16, 4 + 8 / 16
        elif name == 'mxfp4': self.gs, self.bits = 32, 4 + 8 / 32
        elif name.startswith('int'):  # int4g128 / int3g128 / int2g64 asymmetric, fp16 scale + packed zero
            b, g = name[3:].split('g'); self.ib, self.gs = int(b), int(g)
            self.bits = self.ib + (16 + self.ib) / self.gs
        else: raise ValueError(name)

    def prepare(self, W):  # per-tensor state (NVFP4 global scale), kept in a static buffer for CUDA graphs
        if self.name == 'nvfp4': self._ts.copy_((W.float().abs().amax() / (6 * 448)).clamp(min=1e-12))

    @property
    def ts(self): return self._ts

    def params(self, Wg):
        Wg = Wg.float()
        if self.name == 'nvfp4':
            sb = (Wg.abs().amax(1) / 6 / self.ts).clamp(max=448).to(torch.float8_e4m3fn).float()
            return (sb * self.ts,)
        if self.name == 'mxfp4':
            am = Wg.abs().amax(1).clamp(min=1e-30)
            return (torch.exp2(torch.floor(torch.log2(am)) - 2).clamp(min=2.0 ** -127),)
        mq = 2 ** self.ib - 1
        lo, hi = Wg.amin(1).clamp(max=0), Wg.amax(1).clamp(min=0)
        sc = ((hi - lo) / mq).clamp(min=1e-8).half().float()
        return (sc, torch.round(-lo / sc).clamp(0, mq))

    def q(self, w, p):  # w [rows] or [rows, g]; p tensors [rows]
        w = w.float(); ex = (lambda t: t) if w.dim() == 1 else (lambda t: t[:, None])
        if self.name in ('nvfp4', 'mxfp4'):
            s = ex(p[0]); safe = torch.where(s > 0, s, torch.ones_like(s))
            return torch.where(s > 0, fp4_round(w / safe) * s, torch.zeros_like(w))
        sc, z = ex(p[0]), ex(p[1]); mq = 2 ** self.ib - 1
        return sc * (torch.clamp(torch.round(w / sc) + z, 0, mq) - z)

    def rtn(self, W):
        self.prepare(W)
        if self.name == 'fp8':
            Wf = W.float(); s = (Wf.abs().amax(1, keepdim=True) / 448).clamp(min=1e-12)
            return ((Wf / s).to(torch.float8_e4m3fn).float() * s).to(BF16)
        R, C = W.shape; gs = self.gs
        out = torch.empty(R, C, dtype=BF16, device=W.device)
        for r0 in range(0, R, 16384):  # bounded memory for lm_head
            Wg = W[r0:r0 + 16384].float().reshape(-1, gs)
            out[r0:r0 + 16384] = self.q(Wg, self.params(Wg)).reshape(-1, C).to(BF16)
        return out


_GRAPHS = {}


def _gptq_block(g, fmt, bs):
    gs = fmt.gs; p = None
    for i in range(bs):
        if i % gs == 0: p = fmt.params(g.W1[:, i:i + gs])
        w = g.W1[:, i]; q = fmt.q(w, p); g.Q1[:, i] = q
        e = (w - q) / g.Hi[i, i]
        g.W1[:, i:] -= e[:, None] * g.Hi[i, i:][None, :]
        g.E1[:, i] = e


def _block_runner(rows, fmt, bs, dev):
    from types import SimpleNamespace
    key = (rows, fmt.name, bs, str(dev))
    if key in _GRAPHS: return _GRAPHS[key]
    g = SimpleNamespace(W1=torch.zeros(rows, bs, device=dev), Hi=torch.eye(bs, device=dev),
                        Q1=torch.zeros(rows, bs, device=dev), E1=torch.zeros(rows, bs, device=dev), graph=None, fmt=fmt)
    if dev.type == 'cuda':
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): _gptq_block(g, fmt, bs)
        torch.cuda.current_stream().wait_stream(st)
        g.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g.graph): _gptq_block(g, fmt, bs)
    _GRAPHS[key] = g
    return g


def gptq(W, H, fmt, blocksize=128, percdamp=0.01):
    """GPTQ (Frantar et al. 2022), sequential column order, group params taken from the error-updated weights when a
    group starts. W [rows, cols] -> dequantized BF16. H = sum x x^T (fp32)."""
    W = W.float().clone(); H = H.clone(); n = W.shape[1]; gs = fmt.gs
    fmt.prepare(W)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    del H
    assert n % blocksize == 0 and blocksize % gs == 0, (n, blocksize, gs)
    Q = torch.zeros(W.shape, dtype=BF16, device=W.device)
    g = _block_runner(W.shape[0], fmt, blocksize, W.device)
    if g.fmt is not fmt: g.fmt._ts.copy_(fmt._ts)  # the graph reads the per-tensor scale of the instance it captured
    for i1 in range(0, n, blocksize):
        i2 = i1 + blocksize
        g.W1.copy_(W[:, i1:i2]); g.Hi.copy_(Hinv[i1:i2, i1:i2])
        if g.graph is not None: g.graph.replay()
        else: _gptq_block(g, fmt, blocksize)
        Q[:, i1:i2] = g.Q1.to(BF16)
        W[:, i2:] -= g.E1 @ Hinv[i1:i2, i2:]
    return Q


def fq_act_nvfp4(x):  # dynamic NVFP4 activation quantization along the input dim (per call global scale)
    sh = x.shape; xf = x.float().reshape(-1, 16)
    ts = (xf.abs().amax() / (6 * 448)).clamp(min=1e-12)
    sb = (xf.abs().amax(1) / 6 / ts).clamp(max=448).to(torch.float8_e4m3fn).float() * ts
    safe = torch.where(sb > 0, sb, torch.ones_like(sb))[:, None]
    return torch.where(sb[:, None] > 0, fp4_round(xf / safe) * safe, torch.zeros_like(xf)).reshape(sh).to(x.dtype)


# ------------------------------------------------------------------------------------------------ model
def load_qwen3(path, dev):
    from safetensors import safe_open
    cfg = json.load(open(Path(path) / 'config.json'))
    sd = {}
    for f in sorted(Path(path).glob('*.safetensors')):
        with safe_open(str(f), framework='pt', device=str(dev)) as fh:
            for k in fh.keys(): sd[k] = fh.get_tensor(k).to(BF16)
    return cfg, sd


def mm32(x, W):
    """x [T, h] bf16 @ W[V, h]^T with fp32 output (no bf16 rounding of logits)."""
    if x.device.type == 'cuda':
        try: return torch.mm(x, W.t(), out_dtype=torch.float32)
        except Exception: pass
    return torch.cat([x.float() @ W[a:a + 32768].float().t() for a in range(0, W.shape[0], 32768)], 1)


class Base:
    """Original BF16 weights (never modified) + shapes."""
    def __init__(self, cfg, sd, yarn, max_pos):
        self.L, self.H, self.KVH = cfg['num_hidden_layers'], cfg['num_attention_heads'], cfg['num_key_value_heads']
        self.D = cfg.get('head_dim') or cfg['hidden_size'] // self.H
        self.hid, self.inter, self.eps = cfg['hidden_size'], cfg['intermediate_size'], cfg['rms_norm_eps']
        g = sd.pop
        self.embed = g('model.embed_tokens.weight')
        self.lm_head = g('lm_head.weight') if 'lm_head.weight' in sd else self.embed
        self.norm = g('model.norm.weight')
        self.layers = []
        for i in range(self.L):
            p = f'model.layers.{i}.'
            W = dict(ln1=g(p + 'input_layernorm.weight'), ln2=g(p + 'post_attention_layernorm.weight'),
                     qn=g(p + 'self_attn.q_norm.weight'), kn=g(p + 'self_attn.k_norm.weight'), o=g(p + 'self_attn.o_proj.weight'))
            W['qkv'] = torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')])
            W['gu'] = torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')])
            W['down'] = g(p + 'mlp.down_proj.weight')
            self.layers.append(W)
        self.cs = rope_cache(self.D, cfg.get('rope_theta', 1e6), max_pos, yarn).to(self.embed.device)

    # full-context target prefill: returns K/V for the requested position ranges and log-probs at requested positions
    @torch.no_grad()
    def prefill(self, ids, keep_ranges, logit_pos, chunk=16384):
        T, H, KVH, D, dev = ids.numel(), self.H, self.KVH, self.D, ids.device
        pos = torch.arange(T, device=dev)
        keep = torch.cat([torch.arange(a, b, device=dev) for a, b in keep_ranges])
        Ks, Vs = [], []
        h = F.embedding(ids, self.embed)
        for W in self.layers:
            xn = rmsnorm(h, W['ln1'], self.eps)
            k_all = torch.empty(T, KVH, D, dtype=BF16, device=dev); v_all = torch.empty_like(k_all)
            q_all = torch.empty(T, H, D, dtype=BF16, device=dev)
            for a in range(0, T, chunk):
                qkv = F.linear(xn[a:a + chunk], W['qkv']); t = qkv.shape[0]
                q = rmsnorm(qkv[:, :H * D].reshape(t, H, D), W['qn'], self.eps)
                k = rmsnorm(qkv[:, H * D:(H + KVH) * D].reshape(t, KVH, D), W['kn'], self.eps)
                q_all[a:a + t] = rope(q, pos[a:a + t], self.cs); k_all[a:a + t] = rope(k, pos[a:a + t], self.cs)
                v_all[a:a + t] = qkv[:, (H + KVH) * D:].reshape(t, KVH, D)
            del xn
            Ks.append(k_all[keep].clone()); Vs.append(v_all[keep].clone())
            kk = k_all.transpose(0, 1).repeat_interleave(H // KVH, 0)[None]; vv = v_all.transpose(0, 1).repeat_interleave(H // KVH, 0)[None]
            del k_all, v_all
            if dev.type == 'cuda':
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    o = F.scaled_dot_product_attention(q_all.transpose(0, 1)[None], kk, vv, is_causal=True)[0].transpose(0, 1).reshape(T, H * D)
            else:
                o = F.scaled_dot_product_attention(q_all.transpose(0, 1)[None].float(), kk.float(), vv.float(), is_causal=True)[0].transpose(0, 1).reshape(T, H * D).to(BF16)
            del q_all, kk, vv
            h = h + F.linear(o, W['o']); del o
            for a in range(0, T, chunk):
                x2 = rmsnorm(h[a:a + chunk], W['ln2'], self.eps)
                gu = F.linear(x2, W['gu']); g_, u_ = gu.chunk(2, -1)
                h[a:a + chunk] += F.linear(F.silu(g_) * u_, W['down'])
        hl = rmsnorm(h[logit_pos], self.norm, self.eps)
        lp = torch.cat([torch.log_softmax(mm32(hl[a:a + 512], self.lm_head), -1) for a in range(0, hl.shape[0], 512)])
        return torch.stack(Ks), torch.stack(Vs), keep, lp


class Block:
    """Teacher-forced query block: input tokens at positions p in [b0, b1) (predicting p+1), the target's K/V for
    sinks + [b0 - N, b1) (stack [L, R, KVH, D]) and their positions."""
    def __init__(self, ids, b0, b1, K, V, rpos, lp_t=None, name=''):
        self.ids, self.b0, self.b1, self.K, self.V, self.rpos, self.lp_t, self.name = ids, b0, b1, K, V, rpos, lp_t, name
        self.pos = torch.arange(b0, b1, device=ids.device)


class Drafter:
    """Compressed copy. Per layer: attn/mlp weights or None (dropped). Linear inputs optionally NVFP4-quantized."""
    def __init__(self, base, N=2000):
        self.b, self.N = base, N
        self.qkv = [W['qkv'] for W in base.layers]; self.o = [W['o'] for W in base.layers]
        self.gu = [W['gu'] for W in base.layers]; self.down = [W['down'] for W in base.layers]
        self.attn_on = [True] * base.L; self.mlp_on = [True] * base.L
        self.lm_head = base.lm_head; self.act_q = False
        self.lin = [None] * base.L  # linear stand-in [hid, hid] for a dropped MLP (None = plain drop)
        self.thr = {}      # (matrix, layer) -> |x| threshold below which the input entry (and its weight column) is skipped
        self.track = False; self.stat = {}
        self.fmt_bits = {}  # tensor-name -> bits per weight (default 16)

    def lin_(self, x, W, key=None):
        if key is not None and key in self.thr:
            keep = x.abs() >= self.thr[key]
            if self.track:
                z, n = self.stat.get(key, (0, 0)); self.stat[key] = (z + int((~keep).sum()), n + keep.numel())
            x = x * keep
        if W.dtype != x.dtype: W = W.to(x.dtype)       # fp32 master weights during gradient training
        return F.linear(fq_act_nvfp4(x) if self.act_q else x, W)

    def attn(self, i, x, blk, qkv_w=None):
        b, H, KVH, D, N = self.b, self.b.H, self.b.KVH, self.b.D, self.N
        T = x.shape[0]; G = H // KVH; W = b.layers[i]
        qkv = self.lin_(rmsnorm(x, W['ln1'], b.eps), qkv_w if qkv_w is not None else self.qkv[i], ('qkv', i))
        q = rope(rmsnorm(qkv[:, :H * D].reshape(T, H, D), W['qn'], b.eps), blk.pos, b.cs)
        k = rope(rmsnorm(qkv[:, H * D:(H + KVH) * D].reshape(T, KVH, D), W['kn'], b.eps), blk.pos, b.cs)
        v = qkv[:, (H + KVH) * D:].reshape(T, KVH, D)
        Kr, Vr, rp = blk.K[i], blk.V[i], blk.rpos
        out = torch.empty(T, KVH, G, D, dtype=BF16, device=x.device)
        sc = 1 / math.sqrt(D); Kr32, Vr32 = Kr.float(), Vr.float()
        for a in range(0, T, 256):
            qa = q[a:a + 256].view(-1, KVH, G, D); t = qa.shape[0]; P = blk.pos[a:a + t]
            s = torch.einsum('tkgd,rkd->kgtr', qa.float(), Kr32) * sc            # [KVH, G, t, R] fp32
            ok = (rp[None, :] <= P[:, None] - 1) & ((rp[None, :] < SINKS) | (rp[None, :] >= P[:, None] - N) if N else True)
            s = s.masked_fill(~ok[None, None], float('-inf'))
            ss = (qa.float() * k[a:a + t].float()[:, :, None, :]).sum(-1).permute(1, 2, 0)[..., None] * sc  # self
            pr = torch.cat([s, ss], -1).softmax(-1)
            o = torch.einsum('kgtr,rkd->tkgd', pr[..., :-1], Vr32) + \
                pr[..., -1].permute(2, 0, 1)[..., None] * v[a:a + t].float()[:, :, None, :]
            out[a:a + t] = o.to(BF16)
        return out.reshape(T, H * D)

    def mlp_act(self, i, x, gu_w=None):
        gu = self.lin_(rmsnorm(x, self.b.layers[i]['ln2'], self.b.eps), gu_w if gu_w is not None else self.gu[i], ('gu', i))
        g_, u_ = gu.chunk(2, -1)
        return F.silu(g_) * u_

    def sub(self, j, h, blk):  # sublayer j = 2*layer + (0 attn | 1 mlp); returns new h
        i, m = divmod(j, 2)
        if m == 0:
            if not self.attn_on[i]: return h
            return h + self.lin_(self.attn(i, h, blk), self.o[i], ('o', i))
        if not self.mlp_on[i]:
            if self.lin[i] is None: return h
            return h + self.lin_(rmsnorm(h, self.b.layers[i]['ln2'], self.b.eps), self.lin[i], ('lin', i))
        return h + self.lin_(self.mlp_act(i, h), self.down[i], ('down', i))

    @torch.no_grad()
    def logprobs(self, blk, h=None, start=0):
        if h is None: h = F.embedding(blk.ids, self.b.embed)
        for j in range(start, 2 * self.b.L): h = self.sub(j, h, blk)
        return self.head(h)

    def head(self, h):
        hl = rmsnorm(h, self.b.norm, self.b.eps)
        if self.act_q: hl = fq_act_nvfp4(hl)
        return torch.cat([torch.log_softmax(mm32(hl[a:a + 512], self.lm_head), -1) for a in range(0, hl.shape[0], 512)])

    def dens(self, key):  # fraction of weight columns read (1 - realized input sparsity)
        z, n = self.stat.get(key, (0, 0))
        return 1.0 - z / n if n else 1.0

    def nbytes(self, kv_tokens=None, vocab=None):
        """Bytes read per draft step: kept weight matrices at their format (times the fraction of input columns that are
        nonzero, if activation sparsity is on) + lm_head (kept vocabulary rows) + window KV (BF16)."""
        b = self.b; kv_tokens = kv_tokens or (SINKS + self.N + 1)
        tot = 0.0; kv = 0.0; d = self.dens
        for i in range(b.L):
            if self.attn_on[i]:
                tot += self.qkv[i].numel() * self.fmt_bits.get(('qkv', i), 16) / 8 * d(('qkv', i)) + self.o[i].numel() * self.fmt_bits.get(('o', i), 16) / 8 * d(('o', i))
                kv += kv_tokens * b.KVH * b.D * 2 * 2
            if not self.mlp_on[i] and self.lin[i] is not None:
                tot += self.lin[i].numel() * self.fmt_bits.get(('lin', i), 16) / 8 * d(('lin', i))
            if self.mlp_on[i]:
                tot += self.gu[i].numel() * self.fmt_bits.get(('gu', i), 16) / 8 * d(('gu', i)) + self.down[i].numel() * self.fmt_bits.get(('down', i), 16) / 8 * d(('down', i))
        tot += self.lm_head.numel() * self.fmt_bits.get(('lm', 0), 16) / 8 * ((vocab or self.lm_head.shape[0]) / self.lm_head.shape[0])
        return dict(weights_GB=tot / 1e9, kv_GB=kv / 1e9, total_GB=(tot + kv) / 1e9,
                    attn_kept=sum(self.attn_on), mlp_kept=sum(self.mlp_on), mlp_width=[self.down[i].shape[1] for i in range(b.L)])


# ------------------------------------------------------------------------------------------------ metrics
@torch.no_grad()
def compare(lp_p, lp_q):
    """Per-position KL(P||Q), top-1 agreement, sum min(P,Q). Chunked over positions."""
    kl, agree, ov = [], [], []
    for a in range(0, lp_p.shape[0], 256):
        p, q = lp_p[a:a + 256], lp_q[a:a + 256]
        pp = p.exp()
        kl.append((pp * (p - q)).sum(-1)); agree.append(p.argmax(-1) == q.argmax(-1)); ov.append(torch.minimum(pp, q.exp()).sum(-1))
    kl, agree, ov = torch.cat(kl), torch.cat(agree).float(), torch.cat(ov)
    return dict(kl=kl.mean().item(), kl_p50=kl.median().item(), kl_p90=kl.quantile(0.9).item(), top1=agree.mean().item(), accept_sample=ov.mean().item())


def evaluate(dr, blocks, ref):
    """ref[name] = drafter-reference log-probs for kl_c (None -> skip). Returns per-context summary."""
    out = {}
    for ctx, bl in blocks.items():
        lq = [dr.logprobs(b) for b in bl]
        lp_t = torch.cat([b.lp_t for b in bl]); lq_all = torch.cat(lq)
        r = {'t': compare(lp_t, lq_all), 'per_case_kl_t': [compare(b.lp_t, q)['kl'] for b, q in zip(bl, lq)],
             'per_case_top1_t': [compare(b.lp_t, q)['top1'] for b, q in zip(bl, lq)]}
        if ref.get(ctx) is not None: r['c'] = compare(ref[ctx], lq_all)
        out[ctx] = r
        del lq, lq_all
    return out


# ------------------------------------------------------------------------------------------------ calibration
class Calib:
    """Sequential layer-wise compression over calibration blocks (hidden states come from the already-compressed
    earlier layers; K/V of context tokens come from the target cache)."""
    def __init__(self, dr, blocks):
        self.dr, self.blocks = dr, blocks
        self.h = [F.embedding(b.ids, dr.b.embed) for b in blocks]

    @staticmethod
    def gram(xs):
        H = None
        for x in xs:
            xf = x.float(); g = xf.t() @ xf
            H = g if H is None else H + g
        return H

    def run(self, fmt=None, use_gptq=True, mlp_keep=None, lm=True, log=None, lin_layers=()):
        """fmt None = BF16 (only structural changes). mlp_keep = fraction of intermediate channels kept (least-squares
        refit of down_proj). Updates dr weights in place; returns nothing."""
        dr, b = self.dr, self.dr.b
        Q = (lambda W, H: gptq(W, H, fmt)) if (fmt and use_gptq) else ((lambda W, H: fmt.rtn(W)) if fmt else (lambda W, H: W))
        need_h = fmt is not None and use_gptq
        t0 = time.time()
        for i in range(b.L):
            W = b.layers[i]
            if dr.attn_on[i]:
                xs = [rmsnorm(h, W['ln1'], b.eps) for h in self.h]
                dr.qkv[i] = Q(W['qkv'], self.gram(xs) if need_h else None); del xs
                os_ = [dr.attn(i, h, blk) for h, blk in zip(self.h, self.blocks)]
                dr.o[i] = Q(W['o'], self.gram(os_) if need_h else None)
                self.h = [h + F.linear(o, dr.o[i]) for h, o in zip(self.h, os_)]; del os_
            if not dr.mlp_on[i] and i in lin_layers:
                # least-squares linear map  rmsnorm(h) -> original MLP output, then quantized like the rest
                xs = [rmsnorm(h, W['ln2'], b.eps) for h in self.h]
                X = self.gram(xs)
                ys = [F.linear(F.silu(g_) * u_, W['down']) for g_, u_ in (F.linear(x, W['gu']).chunk(2, -1) for x in xs)]
                XY = None
                for x, yv in zip(xs, ys):
                    t = x.float().t() @ yv.float(); XY = t if XY is None else XY + t
                lam = 1e-3 * torch.diag(X).mean()
                Wl = torch.linalg.solve(X + lam * torch.eye(X.shape[0], device=X.device), XY).t().to(BF16).contiguous()
                dr.lin[i] = Q(Wl, X if need_h else None)
                self.h = [h + F.linear(x, dr.lin[i]) for h, x in zip(self.h, xs)]; del xs, ys, X, XY
            if dr.mlp_on[i]:
                xs = [rmsnorm(h, W['ln2'], b.eps) for h in self.h]
                Hgu = self.gram(xs) if need_h else None
                gu_w, down_w = W['gu'], W['down']
                if mlp_keep is not None and mlp_keep < 1:
                    acts = [F.silu(g_) * u_ for g_, u_ in (F.linear(x, gu_w).chunk(2, -1) for x in xs)]
                    G = self.gram(acts); del acts
                    score = torch.diag(G) * down_w.float().pow(2).sum(0)
                    k = int(round(mlp_keep * b.inter / 128)) * 128
                    S = torch.sort(torch.topk(score, k).indices).values
                    Gss = G[S][:, S]; lam = 1e-4 * torch.diag(Gss).mean()
                    rhs = G[S] @ down_w.float().t()                       # [k, hid]
                    down_w = torch.linalg.solve(Gss + lam * torch.eye(k, device=G.device), rhs).t().to(BF16).contiguous()
                    gu_w = torch.cat([gu_w[:b.inter][S], gu_w[b.inter:][S]]).contiguous(); del G, Gss, rhs
                dr.gu[i] = Q(gu_w, Hgu); del Hgu
                acts = [F.silu(g_) * u_ for g_, u_ in (F.linear(x, dr.gu[i]).chunk(2, -1) for x in xs)]; del xs
                dr.down[i] = Q(down_w, self.gram(acts) if need_h else None)
                self.h = [h + F.linear(a, dr.down[i]) for h, a in zip(self.h, acts)]; del acts
            if log and (i % 6 == 5 or i == b.L - 1): log(f'calib layer {i} {time.time() - t0:.0f}s')
        if lm:
            hs = [rmsnorm(h, b.norm, b.eps) for h in self.h]
            dr.lm_head = Q(b.lm_head, self.gram(hs) if need_h else None)
        if fmt:
            for i in range(b.L):
                for nm in ('qkv', 'o', 'gu', 'down', 'lin'): dr.fmt_bits[(nm, i)] = fmt.bits
            if lm: dr.fmt_bits[('lm', 0)] = fmt.bits


def make_drafter(base, N, fmt_name=None, drops=(), calib_blocks=None, use_gptq=False, mlp_keep=None, log=None, lin=False):
    dr = Drafter(base, N)
    for j in drops:
        i, m = divmod(j, 2)
        if m == 0: dr.attn_on[i] = False
        else: dr.mlp_on[i] = False
    if fmt_name is None and mlp_keep is None and not lin: return dr
    fmt = Fmt(fmt_name, base.embed.device) if fmt_name else None
    if fmt is not None and not use_gptq and mlp_keep is None and not lin:  # plain RTN, no calibration needed
        for i in range(base.L):
            if dr.attn_on[i]: dr.qkv[i], dr.o[i] = fmt.rtn(dr.qkv[i]), fmt.rtn(dr.o[i])
            if dr.mlp_on[i]: dr.gu[i], dr.down[i] = fmt.rtn(dr.gu[i]), fmt.rtn(dr.down[i])
            for nm in ('qkv', 'o', 'gu', 'down'): dr.fmt_bits[(nm, i)] = fmt.bits
        dr.lm_head = fmt.rtn(base.lm_head); dr.fmt_bits[('lm', 0)] = fmt.bits
        return dr
    lin_layers = {j // 2 for j in drops if j % 2 == 1} if lin else ()
    Calib(dr, calib_blocks).run(fmt, use_gptq=use_gptq, mlp_keep=mlp_keep, log=log, lin_layers=lin_layers)
    return dr


# ------------------------------------------------------------------------------------------------ hidden-width slicing
class SlicedBase:
    """SliceGPT-style residual-stream slicing with one global rotation. RMSNorm weights are folded into the following
    linears; Q (hid x d_keep) = top principal directions of the RMS-normalized residual stream (all layer inputs, calibration
    tokens, BF16 windowed drafter). Every residual-side dimension of every matrix shrinks to d_keep; the norm keeps the
    original 1/hid divisor through a constant weight sqrt(d_keep/hid)."""
    def __init__(self, base, Q):
        d, dk = base.hid, Q.shape[1]
        for k in ('L', 'H', 'KVH', 'D', 'eps', 'inter', 'cs'): setattr(self, k, getattr(base, k))
        self.hid = dk
        Qb = Q.to(BF16)
        c = torch.full((dk,), math.sqrt(dk / d), dtype=BF16, device=Q.device)
        rot_in = lambda W, ln: ((W.float() * ln.float()[None, :]) @ Q).to(BF16).contiguous()   # input side
        rot_out = lambda W: (Q.t() @ W.float()).to(BF16).contiguous()                          # output side
        self.embed = (base.embed.float() @ Q).to(BF16).contiguous()
        self.lm_head = rot_in(base.lm_head, base.norm); self.norm = c
        self.layers = []
        for W in base.layers:
            self.layers.append(dict(ln1=c, ln2=c, qn=W['qn'], kn=W['kn'], qkv=rot_in(W['qkv'], W['ln1']), o=rot_out(W['o']),
                                    gu=rot_in(W['gu'], W['ln2']), down=rot_out(W['down'])))
        del Qb


@torch.no_grad()
def slicing_basis(base, N, blocks):
    """Eigenvectors (descending) of sum x x^T over RMS-normalized residual states at every sublayer input + final norm."""
    dr = Drafter(base, N); d = base.hid
    C = torch.zeros(d, d, dtype=torch.float32, device=base.embed.device)
    for blk in blocks:
        h = F.embedding(blk.ids, base.embed)
        for j in range(2 * base.L + 1):
            xf = h.float(); xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + base.eps)
            C += xn.t() @ xn
            if j < 2 * base.L: h = dr.sub(j, h, blk)
    ev, V = torch.linalg.eigh(C.double())
    ev, V = ev.flip(0), V.flip(1)
    return V.float(), (ev / ev.sum()).float()


# ------------------------------------------------------------------------------------------------ activation sparsity
@torch.no_grad()
def calibrate_sparsity(dr, blocks, sp, sample=1 << 22):
    """TEAL-style: for every linear input, the |x| threshold that zeroes a fraction sp of entries on the calibration
    tokens. Walks the layers in order with earlier thresholds already applied (so later inputs see the sparse model)."""
    b = dr.b; dr.thr = {}
    g = torch.Generator(device=blocks[0].ids.device).manual_seed(0)

    def thr_of(xs):
        a = torch.cat([x.reshape(-1) for x in xs]).abs().float()
        if a.numel() > sample: a = a[torch.randint(0, a.numel(), (sample,), device=a.device, generator=g)]
        return torch.kthvalue(a, max(1, int(sp * a.numel()))).values.to(BF16)

    hs = [F.embedding(blk.ids, b.embed) for blk in blocks]
    for i in range(b.L):
        W = b.layers[i]
        if dr.attn_on[i]:
            dr.thr[('qkv', i)] = thr_of([rmsnorm(h, W['ln1'], b.eps) for h in hs])
            os_ = [dr.attn(i, h, blk) for h, blk in zip(hs, blocks)]
            dr.thr[('o', i)] = thr_of(os_)
            hs = [h + dr.lin_(o, dr.o[i], ('o', i)) for h, o in zip(hs, os_)]; del os_
        if dr.mlp_on[i]:
            dr.thr[('gu', i)] = thr_of([rmsnorm(h, W['ln2'], b.eps) for h in hs])
            acts = [dr.mlp_act(i, h) for h in hs]
            dr.thr[('down', i)] = thr_of(acts)
            hs = [h + dr.lin_(a, dr.down[i], ('down', i)) for h, a in zip(hs, acts)]; del acts
        elif dr.lin[i] is not None:
            xs = [rmsnorm(h, W['ln2'], b.eps) for h in hs]
            dr.thr[('lin', i)] = thr_of(xs)
            hs = [h + dr.lin_(x, dr.lin[i], ('lin', i)) for h, x in zip(hs, xs)]
    del hs


def trim_metrics(lp_p, lp_q, keep):
    """Drafter restricted to the kept vocabulary (softmax over kept rows = renormalized Q). KL is reported on the kept
    vocabulary with P renormalized there, plus the target mass outside it (KL over the full vocabulary is infinite)."""
    out = dict(top1=[], accept_sample=[], kl_kept=[], mass_outside=[])
    for a in range(0, lp_p.shape[0], 256):
        p, q = lp_p[a:a + 256], lp_q[a:a + 256]
        qk = q.masked_fill(~keep, float('-inf')); qk = qk - torch.logsumexp(qk, -1, keepdim=True)
        pk = p.masked_fill(~keep, float('-inf')); lz = torch.logsumexp(pk, -1, keepdim=True); pk = pk - lz
        pp = p.exp(); ppk = pk.exp()
        out['top1'].append((p.argmax(-1) == qk.argmax(-1)).float())
        out['accept_sample'].append(torch.minimum(pp, qk.exp()).sum(-1))
        out['kl_kept'].append(torch.where(keep, ppk * (pk - qk), torch.zeros_like(pk)).sum(-1))
        out['mass_outside'].append(1 - lz.exp().squeeze(-1))
    return {k: torch.cat(v).mean().item() for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ greedy depth
@torch.no_grad()
def greedy_depth(dr, sel_blocks, max_drops, log, refresh=6, lazy_top=12, protect=(), only=None):
    """Drop sublayers one at a time, each step choosing the candidate with the smallest KL increase per GB saved
    (selection blocks only). Lazy: only the best `lazy_top` candidates by last score are re-measured, with a full
    re-measure every `refresh` steps. Returns the path."""
    b = dr.b; L2 = 2 * b.L
    lp_t = torch.cat([blk.lp_t for blk in sel_blocks])

    def bytes_of(j):
        i, m = divmod(j, 2)
        if m == 0: return (dr.qkv[i].numel() * dr.fmt_bits.get(('qkv', i), 16) + dr.o[i].numel() * dr.fmt_bits.get(('o', i), 16)) / 8 + (SINKS + dr.N + 1) * b.KVH * b.D * 4
        return (dr.gu[i].numel() * dr.fmt_bits.get(('gu', i), 16) + dr.down[i].numel() * dr.fmt_bits.get(('down', i), 16)) / 8

    def on(j): i, m = divmod(j, 2); return dr.attn_on[i] if m == 0 else dr.mlp_on[i]

    def setj(j, v):
        i, m = divmod(j, 2)
        if m == 0: dr.attn_on[i] = v
        else: dr.mlp_on[i] = v

    def boundaries():  # hidden state entering each sublayer, per block
        hs = []
        for blk in sel_blocks:
            h = F.embedding(blk.ids, b.embed); bl = []
            for j in range(L2): bl.append(h); h = dr.sub(j, h, blk)
            hs.append(bl)
        return hs

    def kl_with(j, hs):
        setj(j, False)
        lq = torch.cat([dr.logprobs(blk, hs[k][j], j) for k, blk in enumerate(sel_blocks)])
        setj(j, True)
        return compare(lp_t, lq)['kl']

    hs = boundaries()
    base_kl = compare(lp_t, torch.cat([dr.logprobs(blk) for blk in sel_blocks]))['kl']
    path = [dict(step=0, drop=None, kl_sel=base_kl, **dr.nbytes())]
    log(f'greedy start kl_sel {base_kl:.4f}')
    scores = {}; cur = base_kl; t0 = time.time()
    for step in range(1, max_drops + 1):
        cands = [j for j in range(L2) if on(j) and j not in protect and (only is None or (only == 'mlp') == (j % 2 == 1))]
        if step == 1 or (step - 1) % refresh == 0 or not scores: test = cands
        else: test = sorted(cands, key=lambda j: scores.get(j, 1e9))[:lazy_top]
        for j in test:
            scores[j] = (kl_with(j, hs) - cur) / (bytes_of(j) / 1e9)
        j = min(test, key=lambda j: scores[j])
        setj(j, False); scores.pop(j)
        hs = boundaries()
        cur = compare(lp_t, torch.cat([dr.logprobs(blk) for blk in sel_blocks]))['kl']
        rec = dict(step=step, drop=j, kind='attn' if j % 2 == 0 else 'mlp', layer=j // 2, kl_sel=cur, tested=len(test), **dr.nbytes())
        rec.pop('mlp_width'); path.append(rec)
        log(f'greedy step {step}: drop {rec["kind"]}{rec["layer"]} kl_sel {cur:.4f} weights {rec["weights_GB"]:.2f} GB ({time.time() - t0:.0f}s)')
    del hs
    return path


# ------------------------------------------------------------------------------------------------ standalone drafter
@torch.no_grad()
def standalone_logprobs(dr, blk, N, par_am=()):
    """Drafter with its OWN KV cache (separate machine): it processes sinks + the token stream [s, b1) itself, every
    query seeing the 4 sinks + its own last N tokens (KV computed by the drafter). Returns log-probs at [b0, b1)."""
    b = dr.b; H, KVH, D = b.H, b.KVH, b.D; G = H // KVH
    ids = torch.cat([blk.sink_ids, blk.stream_ids]); pos = torch.cat([torch.arange(SINKS, device=ids.device), blk.stream_pos])
    S = ids.numel(); n_eval = blk.b1 - blk.b0
    h = F.embedding(ids, b.embed)
    pq = pos[:, None]; pk = pos[None, :]
    idx = torch.arange(S, device=ids.device)
    for i in range(b.L):
        W = b.layers[i]
        a_out = torch.zeros_like(h)
        if dr.attn_on[i]:
            qkv = dr.lin_(rmsnorm(h, W['ln1'], b.eps), dr.qkv[i], ('qkv', i))
            q = rope(rmsnorm(qkv[:, :H * D].reshape(S, H, D), W['qn'], b.eps), pos, b.cs)
            k = rope(rmsnorm(qkv[:, H * D:(H + KVH) * D].reshape(S, KVH, D), W['kn'], b.eps), pos, b.cs).float()
            v = qkv[:, (H + KVH) * D:].reshape(S, KVH, D).float()
            att = torch.empty(S, H * D, dtype=BF16, device=h.device)
            for a in range(0, S, 512):
                qa = q[a:a + 512].float().view(-1, KVH, G, D); t = qa.shape[0]
                ok = (idx[None, :] <= idx[a:a + t, None]) & ((idx[None, :] < SINKS) | (pk >= pq[a:a + t] - N))
                sc = torch.einsum('tkgd,rkd->kgtr', qa, k) / math.sqrt(D)
                sc = sc.masked_fill(~ok[None, None], float('-inf')).softmax(-1)
                att[a:a + t] = torch.einsum('kgtr,rkd->tkgd', sc, v).reshape(t, H * D).to(BF16)
            a_out = dr.lin_(att, dr.o[i], ('o', i))
        m_in = h if i in par_am else h + a_out
        m_out = dr.lin_(dr.mlp_act(i, m_in), dr.down[i], ('down', i)) if dr.mlp_on[i] else torch.zeros_like(h)
        h = h + a_out + m_out
    return dr.head(h[S - n_eval:])
