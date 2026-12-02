"""solo: fastest single-user (batch 1) decoding of Llama-3.1-8B-Instruct on one B300.

  target  : Llama-3.1-8B, BF16 or NVFP4 (W4A4, FlashInfer block-scaled GEMMs), slot KV cache, greedy
  drafter : EAGLE-3 head (1 decoder layer + 32K-token head, published weights), dynamic draft tree
  round   : draft tree -> one target pass over the whole tree -> accept longest correct path -> commit
            everything (tree build, acceptance, cache commit) runs on the GPU inside ONE CUDA graph replay.

Slots: cache tensors are [.., S, D] with slots [0, SCR) = scratch for the rows of the current pass, slot SCR + p =
committed position p, last slot = trash (never attended; padding rows are written there).
All code paths run on CPU in float32 (pure torch reference ops) for the tests in test_cpu.py."""
import math
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
FP4_BACKEND = 'cute-dsl'
OPS = None            # set by use_ops(); TorchOps (reference) or FastOps (FlashInfer / Triton)
FUSEQ = False         # NVFP4: Triton fused (add+)RMSNorm+quantize and SwiGLU+quantize kernels (fast.py; validated at startup)
CAL = None            # dict key -> max |x| seen at the input of each linear (recorded while a BF16 model runs)
GRAM = None           # dict key -> X^T X of each linear's inputs (GPTQ Hessians), recorded with CAL for the key prefixes in GRAM_FOR
GRAM_FOR = ()
REG = {}              # key -> the BF16 Lin (source weights for GPTQ)
KSPLIT = 0            # 2: Lins prepared with make_ksplit run as ONE [2M rows] x [2N, K/2] product (the two half-K products of the same GEMM in
                      # one launch). The MLP `down` GEMM (K = 14,336) is paced by its K loop: 11.2 -> 8.6 us cold at 48 rows (run gp1). Read when called.


_KS_TMPL = {}
BANCTX = None         # (flags [U] int32, rows per user, banned columns): while set, pick / head_topk never return those columns for rows of a flagged
                      # user (the "don't stop" mode: stop tokens are removed from the vocabulary for that user only). Read when called.


def _ban(logits):
    if BANCTX is None: return logits
    flags, rdiv, cols = BANCTX; cols = [c for c in cols if 0 <= c < logits.shape[1]]
    if not cols: return logits
    rowf = flags[torch.arange(logits.shape[0], device=logits.device) // rdiv] != 0
    out = logits.clone(); sub = out[:, cols]; sub[rowf] = float('-inf'); out[:, cols] = sub
    return out
ACT_EMU = 0           # precision pilot only: W4A16 Lins (a16) quantize their input in torch as the NVFP4 activation kernels do, in ACT_EMU stages
                      # (1 = W4A4; 2 = W4A4 plus a second 4-bit code for the residual x - dequant(code1), i.e. the product W4.q1 + W4.q2)


_LUT = {}


def fakeq_act(x, gxf, stages=1):
    """torch model of fast._quant_store (E2M1 codes, 16-element blocks, E4M3 block scale amax * gx / 6): the dequantized activations,
    summed over `stages` successive residual quantizations."""
    xf = x.float(); M, K = xf.shape; out = torch.zeros_like(xf); r = xf
    lut = _LUT.get(str(x.device))
    if lut is None: lut = _LUT[str(x.device)] = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)      # made in a warm-up call, never during graph capture
    for _ in range(stages):
        g = r.reshape(M, K // 16, 16); amax = g.abs().amax(-1)
        sf = (amax * gxf / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        scale = torch.where(sf > 0, gxf / sf, torch.zeros_like(sf))[..., None]
        v = g * scale; a = v.abs()
        m = (a > 0.25).long() + (a >= 0.75).long() + (a > 1.25).long() + (a >= 1.75).long() + (a > 2.5).long() + (a >= 3.5).long() + (a > 5.0).long()
        dq = (torch.sign(v) * lut[m] / torch.where(scale > 0, scale, torch.ones_like(scale))).reshape(M, K)
        out = out + dq; r = r - dq
    return out.to(x.dtype)


class KSplit:
    """output of a K-split GEMM: buf [S*M, S*N]; the product is sum_s buf[s*M + m, s*N:(s+1)*N] (summed by the consumer's add+norm kernel)."""
    __slots__ = ('buf', 'S', 'M', 'N')

    def __init__(self, buf, S, M, N): self.buf, self.S, self.M, self.N = buf, S, M, N

    def dense(self):
        M, N = self.M, self.N; y = self.buf[0:M, 0:N].float()
        for s in range(1, self.S): y = y + self.buf[s * M:(s + 1) * M, s * N:(s + 1) * N].float()
        return y.to(self.buf.dtype)


def dense(m): return m.dense() if isinstance(m, KSplit) else m
FUSE_DEFAULT = False  # tests: Engine.fuse of new engines


# ------------------------------------------------------------------------------------------------ small ops
def rope_cs(D, theta, max_pos, scaling=None):
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    if scaling is not None:                 # Llama 3.1 'llama3' frequency scaling (same formula as transformers)
        assert scaling.get('rope_type', scaling.get('type')) == 'llama3', scaling
        f, lo, hi, old = scaling['factor'], scaling['low_freq_factor'], scaling['high_freq_factor'], scaling['original_max_position_embeddings']
        wl = 2 * math.pi / inv
        inv2 = torch.where(wl > old / lo, inv / f, inv)
        sm = (old / wl - lo) / (hi - lo)
        mid = ~(wl < old / hi) & ~(wl > old / lo)
        inv = torch.where(mid, (1 - sm) * inv2 / f + sm * inv2, inv2)
    ang = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    return torch.cat([ang.cos(), ang.sin()], -1).contiguous()


def gumbel(tok, pos, seed):
    """Gumbel(0,1) noise that depends only on (seed, absolute position of the token being chosen, token id). The target and
    the drafter add the SAME noise to their log-probabilities and take the argmax, so each samples exactly from its own
    distribution and they agree whenever the distributions do (coupled Gumbel-max sampling). 64-bit mix, 24-bit uniform."""
    x = tok * 6364136223846793005 + pos * 1442695040888963407 + seed_const(seed)
    x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * 0x3F58476D1CE4E5B9
    x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * 0x14D049BB133111EB
    x = x ^ ((x >> 31) & 0x1FFFFFFFF)
    u = (((x >> 40) & 0xFFFFFF).float() + 0.5) / 16777216.0
    return -torch.log(-torch.log(u))


def seed_const(seed):
    v = (int(seed) * 1181783497276652981 + 88172645463325252) % (1 << 64)
    return v - (1 << 64) if v >= (1 << 63) else v


class TorchOps:
    """reference ops (CPU or GPU, any dtype)."""
    name = 'torch'

    def rmsnorm(self, x, w, eps):
        xf = x.float()
        return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    def add_rmsnorm(self, a, h, w, eps):
        h.add_(a)
        return self.rmsnorm(h, w, eps)

    def silu_mul(self, gu):
        g, u = gu.chunk(2, -1)
        return F.silu(g) * u

    def rope_kv(self, qkv, pos, cs, KV, wslots, H, KVH, D, qkn=None):
        """qkv [M, (H+2KVH)D] -> rotated q as [KVH, M*G, D]; rotated k and v written to KV[0/1][:, wslots].
        qkn = (q_norm weight [D], k_norm weight [D], eps): RMSNorm over each head's D values before the rotation."""
        M = qkv.shape[0]; HD, KD, G = H * D, KVH * D, H // KVH; h = D // 2
        c = cs[pos]; cos, sin = c[:, None, :h], c[:, None, h:]

        def rot(x):
            xf = x.float(); a, b = xf[..., :h], xf[..., h:]
            return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(x.dtype)
        qr, kr = qkv[:, :HD].reshape(M, H, D), qkv[:, HD:HD + KD].reshape(M, KVH, D)
        if qkn is not None: qr, kr = self.rmsnorm(qr, qkn[0], qkn[2]), self.rmsnorm(kr, qkn[1], qkn[2])
        q = rot(qr); k = rot(kr); v = qkv[:, HD + KD:].reshape(M, KVH, D)
        if isinstance(wslots, slice):
            KV[0][:, wslots] = k.transpose(0, 1); KV[1][:, wslots] = v.transpose(0, 1)
        else:
            KV[0].index_copy_(1, wslots, k.transpose(0, 1)); KV[1].index_copy_(1, wslots, v.transpose(0, 1))
        return q.view(M, KVH, G, D).permute(1, 0, 2, 3).reshape(KVH, M * G, D)

    def attend(self, q, K, V, mask, bound, M, H, KVH, D):
        """q [KVH, M*G, D]; K, V [KVH, S, D]; mask additive [M, S]; bound [1] = slots [0, bound) may be visible.
        Returns [M, H*D]."""
        if isinstance(mask, tuple): mask = vis_mask(mask, K.shape[1], q.dtype)
        sc = torch.bmm(q, K.transpose(1, 2))
        sc = torch.add(rep_g(mask, H // KVH), sc, alpha=1.0 / math.sqrt(D))
        p = torch.softmax(sc, -1)
        o = torch.bmm(p, V)
        return o.view(KVH, M, H // KVH, D).permute(1, 0, 2, 3).reshape(M, H * D)

    def topk(self, x, k):
        """top-k of each row of x [R, N] (values descending, indices)"""
        return torch.topk(x, k, -1)

    # ---- round bookkeeping (reference versions of the fused kernels in fast.py) ----------------------
    def head_topk(self, logits, d2t, k, samp=None, pos=None, nv=None):
        """logits [R, NV] -> (log-probabilities of the k best draft tokens [R, k] fp32, their token ids [R, k]). nv: only the
        first nv columns are logits.
        samp = (T, top_k, top_p, seed): candidates are ranked by log q + the shared Gumbel noise of the position being chosen
        (row position + 2), scores = log-softmax of those perturbed values over the top_k candidates."""
        if nv is not None: logits = logits[:, :nv]
        logits = _ban(logits)
        if samp is None:
            val, idx = torch.topk(torch.log_softmax(logits.float(), -1), k, -1)
            return val, idx + d2t[idx]
        T, K, P, seed = samp
        v, idx = torch.topk(logits.float(), K, -1); tok = idx + d2t[idx]
        sc = torch.log_softmax(v / T, -1) + gumbel(tok, pos[:, None] + 2, seed)
        val, j = torch.log_softmax(sc, -1).topk(k, -1)
        return val, tok.gather(1, j)

    def head_topk_at(self, logits, idx, d2t, k, out_val, out_tok, nv=None, ost=None):
        """greedy head_topk of the rows logits[idx], written straight into out_val[:k] / out_tok[:k] (one row), or into
        out_val[r, :k] / out_tok[r, :k] when the outputs are 2-D (multi-user candidate tables)"""
        val, tok = self.head_topk(logits[idx], d2t, k, nv=nv)
        if out_val.dim() == 2: out_val[:, :k] = val; out_tok[:, :k] = tok
        else: out_val[:k] = val[0]; out_tok[:k] = tok[0]

    def commit(self, eng, feats):
        """after accept: the accepted rows' K/V go from their scratch slots to their committed slots, their target features to
        accF (the drafter's input next round), st2 -> st."""
        t = eng.t
        t.KV[:, :, :, eng.dst] = t.KV[:, :, :, eng.path]
        if feats is not None: eng.accF.copy_(feats[:, eng.path].permute(1, 0, 2).reshape(eng.path.shape[0], -1))
        eng.st.copy_(eng.st2)

    def pick(self, logits, pos, samp=None):
        """the target's next token for each row (row at position pos chooses the token of position pos + 1): argmax, or an
        exact sample from softmax(logits / T) restricted to top_k then nucleus top_p, drawn with the shared Gumbel noise."""
        logits = _ban(logits)
        if samp is None: return logits.argmax(-1)
        T, K, P, seed = samp
        v, idx = torch.topk(logits.float(), K, -1); p = torch.softmax(v / T, -1)
        if P < 1.0:
            c = p.cumsum(-1); p = p * ((c - p) < P); p = p / p.sum(-1, keepdim=True)
        sc = torch.where(p > 0, p.clamp(min=1e-30).log(), torch.full_like(p, float('-inf'))) + gumbel(idx, pos[:, None] + 1, seed)
        return idx.gather(1, sc.argmax(-1, keepdim=True))[:, 0]

    def tree_step(self, val, tok, sc, csi, A, eng, i):
        """one tree level. val/tok [tk, tk]: children of the tk rows just run; sc [tk] their cumulative scores; csi [tk]
        their indices in the previous candidate block; A [tk, NA] their ancestor scratch slots.
        Writes the level's candidates and parents; returns the next rows (scores, csi, parent row, token, A)."""
        tk = eng.tk; cu = val + sc[:, None]; tok = tok.expand(tk, tk)        # val/tok may be [1, tk]: the same children for every parent
        o = tk + i * tk * tk
        eng.c_scores[o:o + tk * tk] = cu.reshape(-1); eng.c_tok[o:o + tk * tk] = tok.reshape(-1)
        eng.parents[1 + i * tk:1 + (i + 1) * tk] = csi + (1 + tk * tk * max(0, i - 1) + (tk if i > 0 else 0))
        if i + 1 == eng.depth: return None
        sc2, ci = torch.topk(cu.reshape(-1), tk); oi = ci // tk
        A2 = A.index_select(0, oi).clone(); A2[:, i + 1] = (i + 1) * tk + torch.arange(tk, device=A.device, dtype=A.dtype)
        return sc2, ci, oi, tok.reshape(-1)[ci], A2

    def tree_final(self, eng):
        """picks the total-1 best candidates -> node tokens ids [M], parent node par [M], ancestor chains A [M, NAT]
        (self, parent, ..., root, root, ...), positions, visibility limits, depths."""
        M, tk, NAT = eng.total, eng.tk, eng.NAT; dev = eng.dev
        sel = torch.topk(eng.c_scores, M - 1).indices
        dp = eng.parents[sel // tk]                                       # 0 = root, else parent's candidate index + 1
        hit = (sel[None, :] == (dp - 1)[:, None])
        pn = torch.where(dp == 0, torch.zeros_like(dp), (hit * torch.arange(1, M, device=dev)[None, :]).sum(1))
        ids = torch.cat([eng.root, eng.c_tok[sel]]); par = torch.cat([eng.zero1, pn])
        cols = [torch.arange(M, device=dev)]
        for _ in range(NAT - 1): cols.append(par[cols[-1]])
        A = torch.stack(cols, 1)
        dpt = (A[:, 1:] != A[:, :-1]).sum(1)
        return ids, par, A.int(), eng.n + dpt, (eng.n - 1).expand(M).contiguous(), dpt.int()

    def accept(self, eng, ids, par, A, dpt, tgt, out, lg=None):
        """longest fully-correct path; writes path/dst (cache commit), out (count + tokens), accT, st2 and the drafter's
        inputs for the next round. lg (the target's logits) + eng.relax: LOSSY acceptance - a drafted token also counts as
        correct when the target's logit for it is within eng.relax of the target's best logit at that position."""
        t, e, AM, tk = eng.t, eng.e, eng.AMAX, eng.tk; dev = eng.dev; n = eng.n; A = A.long(); dpt = dpt.long()
        corr = (ids == tgt[par]) | (torch.arange(ids.shape[0], device=dev) == 0)
        lam = float(getattr(eng, 'lam', 0) or 0)
        if lg is not None:
            lf = lg.float().index_select(0, par.long())
            gap = (lf.gather(1, tgt[par][:, None].long())[:, 0] - lf.gather(1, ids[:, None].long())[:, 0])
            if lam > 0: gap = torch.where(corr, torch.zeros_like(gap), gap.clamp(min=0.0))
            corr = corr | (gap <= float(eng.relax))
        ok = corr[A].all(1)
        if lg is not None and lam > 0:
            # LOSSY, path-level rule: among the paths whose every gap <= relax, take the one with the largest (tokens - lam * sum of its gaps):
            # a token below the target's best is accepted only when the run it opens is long enough to pay for it. The root alone scores 1.
            cost = torch.zeros(ids.shape[0], device=dev)
            for c in range(eng.AMAX): cost = cost + gap[A[:, c]]           # self, parent, ..., root, root, ...: the chain repeats only the root, whose gap is 0
            keyf = torch.where(ok, (dpt + 1).float() - lam * cost, torch.zeros_like(cost)); best = keyf.argmax().reshape(1); a = dpt[best]
        else:
            key = torch.where(ok, dpt + 1, torch.zeros_like(dpt)); best = key.argmax().reshape(1); a = key.max().reshape(1) - 1
        dd = torch.arange(AM, device=dev); pm = dd <= a
        Ab = A.index_select(0, best)[0]
        path = torch.where(pm, Ab[(a - dd).clamp(min=0)], torch.zeros_like(dd))
        ptok = torch.where(pm, ids[path], torch.zeros_like(dd)); nr = tgt[best]
        tnx = ids[Ab[(a - dd - 1).clamp(min=0)]]
        eng.path.copy_(path); eng.dst.copy_(torch.where(pm, t.SCR + n + dd, torch.full_like(dd, t.trash)))
        out[0:1] = a + 1; out[1:] = ptok
        eng.accT.copy_(torch.where(dd < a, tnx, nr.expand(AM)))
        eng.st2[0:1] = n + a + 1; eng.st2[1:2] = nr; eng.st2[2:3] = a + 1
        eng.dpos.copy_(torch.where(pm, n + dd, n + a)); eng.wsl.copy_(torch.where(pm, e.SCR + n + dd, torch.full_like(dd, e.trash)))
        eng.lastidx.copy_(a); eng.elim.copy_((n + a).expand(tk))
        eng.epos.copy_((n + a + 1 + torch.arange(eng.depth, device=dev))[:, None].expand(-1, tk))


def vis_mask(spec, S, dt):
    """(lim [M], A [M, NA] or None, SCR) -> additive [M, S]: a row sees committed positions <= lim and the scratch slots
    listed in A."""
    lim, A, SCR = spec[:3]; loff = spec[3] if len(spec) > 3 else 0; ar = torch.arange(S, device=lim.device)
    base = spec[5] if len(spec) > 5 else None        # multi-user: per-row slot of committed position 0 (default SCR)
    sp = ar[None, :] - (SCR if base is None else base[:, None])
    vis = (sp >= 0) & (sp <= lim[:, None] + loff)
    if A is not None: vis = vis | (A[:, :, None] == ar[None, None, :]).any(1)
    return torch.zeros(vis.shape, dtype=dt, device=lim.device).masked_fill_(~vis, float('-inf'))


def rep_g(m, G):
    """additive [M, S] -> [M*G, S]"""
    return m.unsqueeze(1).expand(-1, G, -1).reshape(m.shape[0] * G, m.shape[1]) if G > 1 else m


class Slots:
    """slot bookkeeping shared by the target and drafter caches"""
    def init_slots(self):
        self.arS = torch.arange(self.S, device=self.dev)
        self.sp = self.arS - self.SCR                                  # committed position of each slot (< 0: scratch)
        self.slot_ok = (self.sp >= 0) & (self.arS != self.trash)
        self.ninf = torch.full((self.SCR, self.SCR), float('-inf'), dtype=self.dt, device=self.dev)
        self.z0 = torch.zeros((), dtype=self.dt, device=self.dev); self.ni0 = torch.full((), float('-inf'), dtype=self.dt, device=self.dev)

    def com_add(self, n):
        """additive row [S]: committed slots with position < n are visible"""
        return torch.where(self.slot_ok & (self.sp < n), self.z0, self.ni0)

    def mask_rows(self, tm, com):
        """tm bool [R, W] over scratch slots [0, W); com = com_add(n). Returns additive [R, S]."""
        R, W = tm.shape
        parts = [torch.where(tm, self.z0, self.ni0)]
        if W < self.SCR: parts.append(self.ninf[:R, :self.SCR - W])
        parts.append(com[self.SCR:].expand(R, -1))
        return torch.cat(parts, 1)

    def mask_causal(self, dpos):
        """rows at positions dpos [R] attend committed slots with position <= their own."""
        ok = self.slot_ok[None, :] & (self.sp[None, :] <= dpos[:, None])
        return torch.where(ok, self.z0, self.ni0)


# ------------------------------------------------------------------------------------------------ weights
def fake_nvfp4(W):
    """reference NVFP4 values (E2M1 codes, block 16, E4M3 block scales, fp32 tensor scale)."""
    Wf = W.float(); R, C = Wf.shape
    ts = (Wf.abs().amax() / (6 * 448)).clamp(min=1e-12)
    g = Wf.reshape(-1, 16)
    sb = (g.abs().amax(1) / 6 / ts).clamp(max=448).to(torch.float8_e4m3fn).float() * ts
    safe = torch.where(sb > 0, sb, torch.ones_like(sb))[:, None]
    a = (g / safe).abs().clamp(max=6.0)
    step = torch.where(a < 2, torch.full_like(a, 0.5), torch.where(a < 4, torch.ones_like(a), torch.full_like(a, 2.0)))
    q = torch.sign(g) * torch.round(a / step) * step
    return (q * safe).reshape(R, C).to(W.dtype)


class Lin:
    """y = x W^T. 'bf16' (dense, cuBLAS) or 'nvfp4' (W4A4 on GPU via FlashInfer mm_fp4 with a static activation scale from
    calibration; on CPU the weights are fake-quantized and the activations exact)."""

    def __init__(self, W, fmt, key, amax=None, headroom=1.25, pre=None, a16=False):
        self.fmt, self.key = fmt, key; self.N, self.K = W.shape; self.a16 = False
        self.gpu4 = fmt == 'nvfp4' and W.device.type == 'cuda'
        if fmt == 'bf16': self.w = W.contiguous(); REG[key] = self
        elif not self.gpu4: self.w = fake_nvfp4(W)
        else:
            import flashinfer
            assert amax is not None, f'no calibration for {key}'
            if pre is not None:           # GPTQ-calibrated codes in FlashInfer's layout: (codes, swizzled block scales, global scale)
                self.wq, self.wsf, self.gs = [t.to(W.device) for t in pre]
            else:
                self.gs = ((448 * 6) / W.float().abs().amax()).reshape(1)
                self.wq, self.wsf = flashinfer.fp4_quantize(W.contiguous(), self.gs, 16, False, True)
            self.wqT, self.wsfT = self.wq.T, self.wsf.T
            self.gx = ((448 * 6) / (headroom * amax.float().to(W.device))).reshape(1).float()
            self.inv_gx = (1.0 / self.gx).float()
            self.alpha = (1.0 / (self.gx * self.gs)).float().reshape(1)
            self.gxf = float(self.gx)
            if a16:
                # W4A16: the same 4-bit weights, activations stay bf16 (FlashInfer mm_bf16_fp4). No activation quantization, so
                # this layer behaves like a dense one for the norm / activation kernels (gpu4 off).
                self.bp, self.sfp, self.alp = flashinfer.prepare_bf16_fp4_weights(self.wq.contiguous().view(torch.uint8).view(self.N, self.K // 2), self.wsf,
                                                                                 (1.0 / self.gs).float().reshape(1), backend='cute-dsl')
                self.a16 = True; self.gpu4 = False

    def make_ksplit(self, S=2):
        """adds the K-split layout of this NVFP4 weight: rows s*N + n = columns [s*K/S, (s+1)*K/S) of row n. Codes and block scales are
        moved, not requantized (16-element blocks stay whole), so every product term is bit-identical."""
        if not self.gpu4 or getattr(self, 'ks', 0) == S or self.K % (S * 1024) or self.a16: return self
        import flashinfer
        N, K = self.N, self.K; KS = K // S; dev = self.wq.device
        q = self.wq.contiguous().view(torch.uint8).reshape(N, K // 2)
        q2 = torch.cat([q[:, s * KS // 2:(s + 1) * KS // 2] for s in range(S)], 0).contiguous()
        Rp = -(-N // 128) * 128; C = K // 16; Cp = -(-C // 4) * 4          # FlashInfer's 128x4 swizzle (tb/gptq_nvfp4.swizzle_128x4) is its own inverse
        sf = self.wsf.contiguous().view(torch.uint8).reshape(Rp // 128, Cp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(Rp, Cp)[:N, :C]
        sf2 = torch.cat([sf[:, s * KS // 16:(s + 1) * KS // 16] for s in range(S)], 0)
        R2 = S * N; Rp2 = -(-R2 // 128) * 128; C2 = KS // 16; Cp2 = -(-C2 // 4) * 4
        pad = torch.zeros(Rp2, Cp2, dtype=torch.uint8, device=dev); pad[:R2, :C2] = sf2
        sw = pad.view(Rp2 // 128, 4, 32, Cp2 // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)
        tk_ = (R2, KS, str(dev))
        if tk_ not in _KS_TMPL:          # shapes / dtypes of FlashInfer's layout for this operand, taken from its own quantizer once
            tq, tsf = flashinfer.fp4_quantize(torch.zeros(R2, KS, dtype=BF16, device=dev), self.gs, 16, False, True)
            _KS_TMPL[tk_] = (tuple(tq.shape), tq.dtype, tq.element_size(), tuple(tsf.shape), tsf.dtype, tsf.element_size()); del tq, tsf
        qs, qd, qe, ss, sd_, se = _KS_TMPL[tk_]
        assert q2.numel() == math.prod(qs) * qe and sw.numel() == math.prod(ss) * se, (q2.shape, qs, sw.shape, ss)
        wq2 = (q2.view(qd) if qd != torch.uint8 else q2).reshape(qs).contiguous()
        wsf2 = (sw.view(sd_) if sd_ != torch.uint8 else sw).reshape(ss).contiguous()
        self.ks, self.KS, self.ks_wqT, self.ks_wsfT = S, KS, wq2.T, wsf2.T
        return self

    def _ks(self): return getattr(self, 'ks', 0) if (KSPLIT and self.gpu4) else 0

    def q(self, x):
        """plain activations -> GEMM input"""
        if CAL is not None:
            a = x.detach().abs().amax().float(); CAL[self.key] = torch.maximum(CAL[self.key], a) if self.key in CAL else a
            if GRAM is not None and self.key[0] in GRAM_FOR:
                xf = x.detach().float(); g_ = xf.t() @ xf
                if self.key in GRAM: GRAM[self.key][0].add_(g_); GRAM[self.key][1] += xf.shape[0]
                else: GRAM[self.key] = [g_, xf.shape[0]]
        if self.a16 and ACT_EMU and CAL is None: return fakeq_act(x, self.gxf, ACT_EMU)
        if not self.gpu4: return x
        import flashinfer
        ks = self._ks()
        if ks: x = torch.cat([x[:, s * self.KS:(s + 1) * self.KS] for s in range(ks)], 0)
        return flashinfer.fp4_quantize(x.contiguous(), self.gx, 16, False, True)

    def mm(self, x):
        if self.a16:
            import flashinfer
            out = torch.empty(x.shape[0], self.N, dtype=BF16, device=x.device)
            flashinfer.mm_bf16_fp4(x.contiguous(), self.bp, self.sfp, self.alp, backend='cute-dsl', out=out)
            return out
        if not self.gpu4: return F.linear(x, self.w)
        import flashinfer
        xq, xsf = x
        if xq.dtype != torch.uint8: xq = xq.view(torch.uint8)
        if xsf.dtype != torch.uint8: xsf = xsf.view(torch.uint8)
        ks = self._ks()
        if ks:
            out = torch.empty(xq.shape[0], ks * self.N, dtype=BF16, device=xq.device)
            flashinfer.mm_fp4(xq, self.ks_wqT, xsf, self.ks_wsfT, self.alpha, BF16, out, backend=FP4_BACKEND)
            return KSplit(out, ks, xq.shape[0] // ks, self.N)
        out = torch.empty(xq.shape[0], self.N, dtype=BF16, device=xq.device)
        flashinfer.mm_fp4(xq, self.wqT, xsf, self.wsfT, self.alpha, BF16, out, backend=FP4_BACKEND)
        return out

    def norm(self, h, w, eps):
        if self.gpu4 and FUSEQ:
            import fast
            return fast.q_add_norm(None, h, w, self.gxf, eps)
        return self.q(OPS.rmsnorm(h, w, eps))

    def add_norm(self, a, h, w, eps, copy=None):
        """h += a (in place); returns the GEMM input made from rmsnorm(h) * w. copy: tensor that also receives the updated h."""
        if self.gpu4 and FUSEQ:
            import fast
            return fast.q_add_norm(a, h, w, self.gxf, eps, copy=copy)
        x = self.q(OPS.add_rmsnorm(dense(a), h, w, eps))
        if copy is not None: copy.copy_(h)
        return x

    def silu(self, gu):
        if self.gpu4 and FUSEQ:
            import fast
            return fast.q_silu(gu, self.gxf, ks=(self._ks() or 1))
        return self.q(OPS.silu_mul(gu))


def _amax(calib, key): return None if calib is None else calib[key]


# ------------------------------------------------------------------------------------------------ target
class Target(Slots):
    def __init__(self, cfg, sd, dev, fmt, S, SCR, dt=BF16, calib=None, name='t', pre=None, a16=False):
        self.L, self.H, self.KVH = cfg['num_hidden_layers'], cfg['num_attention_heads'], cfg['num_key_value_heads']
        self.HS = cfg['hidden_size']; self.D = self.HS // self.H; self.G = self.H // self.KVH
        self.eps, self.dev, self.dt, self.S, self.SCR, self.fmt = cfg['rms_norm_eps'], dev, dt, S, SCR, fmt
        self.trash = S - 1; self.NMAX = S - SCR - 1
        self.feat_layers = (2, self.L // 2, self.L - 3)          # EAGLE-3: inputs of these layers
        g = lambda k: sd[k].to(dev, dt)
        mk = lambda W, key: Lin(W, fmt, (name,) + key, _amax(calib, (name,) + key), pre=(pre or {}).get((name,) + key), a16=a16)
        self.embed = g('model.embed_tokens.weight'); self.norm = g('model.norm.weight')
        self.lm = mk(g('lm_head.weight') if 'lm_head.weight' in sd else self.embed, ('lm',))
        self.layers = []
        for i in range(self.L):
            p = f'model.layers.{i}.'
            self.layers.append(dict(
                ln1=g(p + 'input_layernorm.weight'), ln2=g(p + 'post_attention_layernorm.weight'),
                qkv=mk(torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')]), (i, 'qkv')),
                o=mk(g(p + 'self_attn.o_proj.weight'), (i, 'o')),
                gu=mk(torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]), (i, 'gu')),
                down=mk(g(p + 'mlp.down_proj.weight'), (i, 'down'))))
        self.cs = rope_cs(self.D, cfg.get('rope_theta', 10000.0), S, cfg.get('rope_scaling')).to(dev)
        self.KV = torch.zeros(2, self.L, self.KVH, S, self.D, dtype=dt, device=dev)
        self.init_slots()

    def fwd(self, ids, pos, wslots, mask, bound, feats=None, cs=None, h0=None, fcopy=False, last=None):
        """ids/pos [M]; rows write their K/V to wslots; mask additive [M, S]; bound [1] slot bound. Returns logits [M, V]
        (+ [3, M, HS] features). fcopy: the features are written by the add+norm kernel that produces each feature layer's
        input (no clone / stack launches). last ([1] long): the logits of that one row only ([1, V]; a prompt prefill needs no
        other row's logits, and the vocabulary GEMM over every prompt row is its largest single product)."""
        M, eps = pos.shape[0], self.eps; fl = []
        h = F.embedding(ids, self.embed) if h0 is None else h0
        Fb = None
        if fcopy and feats and all(isinstance(f_, int) and 1 <= f_ < self.L for f_ in feats) and list(feats) == sorted(set(feats)):
            Fb = torch.empty(len(feats), M, self.HS, dtype=h.dtype, device=h.device)
        x = self.layers[0]['qkv'].norm(h, self.layers[0]['ln1'], eps)
        for i, W in enumerate(self.layers):
            if feats and Fb is None and i in feats: fl.append(h.clone())
            qkv = W['qkv'].mm(x)
            if getattr(OPS, 'attn3', False) and isinstance(mask, tuple) and qkv.dtype == BF16 and CAL is None:
                a = W['o'].mm(OPS.attend3(qkv, pos, self.cs if cs is None else cs, self.KV[:, i], wslots, mask, self.H, self.KVH, self.D, W['o'],
                                          len(mask) > 4 and mask[4]))
            else:
                q = OPS.rope_kv(qkv, pos, self.cs if cs is None else cs, self.KV[:, i], wslots, self.H, self.KVH, self.D)
                ao = OPS.attend(q, self.KV[0, i], self.KV[1, i], mask, bound, M, self.H, self.KVH, self.D)
                a = W['o'].mm(W['o'].q(ao))
            gu = W['gu'].mm(W['gu'].add_norm(a, h, W['ln2'], eps))
            m = W['down'].mm(W['down'].silu(gu))
            nl, nw = (self.layers[i + 1]['qkv'], self.layers[i + 1]['ln1']) if i + 1 < self.L else (self.lm, self.norm)
            if last is not None and i + 1 == self.L: x = nl.add_norm(dense(m).index_select(0, last), h.index_select(0, last), nw, eps)
            else: x = nl.add_norm(m, h, nw, eps, copy=(Fb[feats.index(i + 1)] if Fb is not None and (i + 1) in feats else None))
        if feats and 'final' in feats: fl.append(OPS.rmsnorm(h, self.norm, eps))      # h now holds the last layer's output
        logits = self.lm.mm(x)
        return (logits, Fb if Fb is not None else torch.stack(fl)) if feats else logits


# ------------------------------------------------------------------------------------------------ EAGLE-3 drafter
class Eagle(Slots):
    """EAGLE-3 draft head: x = [rmsnorm(embed(token_{p+1})), rmsnorm(hidden_p)] -> one decoder layer whose q/k/v read 2*HS
    -> hidden; hidden_p of a committed position = fc([target features of 3 layers]); head = lm(rmsnorm(hidden)) over a
    reduced vocabulary (d2t maps draft ids to token ids). RoPE base 10000 (the checkpoint's config default)."""

    def __init__(self, cfg, sd, embed, dev, fmt, S, SCR, dt=BF16, calib=None, name='e', pre=None, mq=False, a16=False, hp=()):
        # hp: names of this head's linears kept dense bf16 ('fc', 'qkv', 'o', 'gu', 'down', 'lm' = LM head and merged head) while the rest use fmt
        self.H, self.KVH = cfg['num_attention_heads'], cfg['num_key_value_heads']; self.HS = cfg['hidden_size']
        self.D = self.HS // self.H; self.G = self.H // self.KVH
        self.eps, self.dev, self.dt, self.S, self.SCR = cfg['rms_norm_eps'], dev, dt, S, SCR
        self.trash = S - 1
        g = lambda k: sd[k].to(dev, dt)
        mk = lambda W, key: Lin(W, 'bf16' if key[0] in hp else fmt, (name,) + key, _amax(calib, (name,) + key), pre=(pre or {}).get((name,) + key), a16=a16)
        p = 'midlayer.'
        self.embed = embed
        self.ln_in, self.ln_hid, self.ln2 = g(p + 'input_layernorm.weight'), g(p + 'hidden_norm.weight'), g(p + 'post_attention_layernorm.weight')
        self.norm = g('norm.weight')
        self.fc = mk(g('fc.weight'), ('fc',)); self.fc_b = g('fc.bias') if 'fc.bias' in sd else None
        Wqkv = torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')])
        self.qkv = mk(Wqkv, ('qkv',))
        self.o = mk(g(p + 'self_attn.o_proj.weight'), ('o',))
        self.gu = mk(torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]), ('gu',))
        self.down = mk(g(p + 'mlp.down_proj.weight'), ('down',))
        self.lm = mk(g('lm_head.weight'), ('lm',))
        self.lmq = None
        if mq and dev.type == 'cuda' and fmt == 'nvfp4':
            # merged head ("mq"): the q/k/v projection of a tree row is W_tok . n1(embed(token)) + W_hid . n2(parent hidden).
            # The token half is a table over the vocabulary; the hidden half rides the PARENT's LM-head GEMM: its columns are
            # rescaled so that it reads the head's own input rmsnorm(h) * norm (instead of rmsnorm(h) * hidden_norm) and its
            # rows are appended to the LM head. A tree level then needs no input kernel and no q/k/v GEMM.
            HS = self.HS; ratio = self.ln_hid.float() / self.norm.float(); Wl = g('lm_head.weight')
            self.lmq = Lin(torch.cat([Wl, (Wqkv[:, HS:].float() * ratio[None, :]).to(dt)]), 'bf16' if 'lm' in hp else fmt, (name, 'lmq'), _amax(calib, (name, 'lm')), a16=a16, pre=(pre or {}).get((name, 'lmq')))
            self.NVd = Wl.shape[0]; self.mq_ratio = [float(ratio.abs().min()), float(ratio.abs().max())]
            T = torch.empty(embed.shape[0], Wqkv.shape[0], dtype=dt, device=dev); We = Wqkv[:, :HS].float().t().contiguous()
            for c0 in range(0, embed.shape[0], 8192):
                ef = embed[c0:c0 + 8192].float()
                x = ((ef * torch.rsqrt(ef.pow(2).mean(-1, keepdim=True) + self.eps)).to(dt).float() * self.ln_in.float()).to(dt).float()
                T[c0:c0 + 8192] = (x @ We).to(dt)
            self.qtab = T
        V, DV = cfg['vocab_size'], self.lm.N
        self.d2t = sd['d2t'].to(dev).long() if DV != V else torch.zeros(DV, dtype=torch.long, device=dev)
        self.cs = rope_cs(self.D, cfg.get('rope_theta', 10000.0), S).to(dev)
        self.KV = torch.zeros(2, self.KVH, S, self.D, dtype=dt, device=dev)
        self.init_slots()

    def hid(self, feats3):
        y = self.fc.mm(self.fc.q(feats3))
        return y + self.fc_b if self.fc_b is not None else y

    def _mlp_in(self, tok, hid, pos, wslots, mask, hsrc=None):
        """attention half of the layer; returns (the gate/up GEMM output, hid); hid is updated in place: hid += attention.
        hsrc = (src, idx, bcast, bias) instead of hid: hid = src[idx] (idx None: src itself; bcast: the single row src[idx[0]]
        for every row) (+ bias) - made inside the fused input kernel when that is on (no index / add launches)."""
        R, eps = tok.shape[0], self.eps; x = None; qkv = None
        fused = self.qkv.gpu4 and FUSEQ and getattr(OPS, 'draft_in', False) and CAL is None
        if hsrc is not None:
            src, idx, bc, bias, G = hsrc
            if G is not None:          # merged head: q/k/v = token table row + the parent's extra LM-GEMM columns (see __init__)
                import fast
                qkv, hid = fast.q_qkv_tab(tok, self.qtab, G, self.NVd, src, idx, bc is True, idiv=(bc if type(bc) is int else 1))   # int bc: row r uses idx[r // bc] (multi)
            elif fused and getattr(OPS, 'draft_in2', False):
                import fast
                x, hid = fast.q_draft_in2(tok, self.embed, src, self.ln_in, self.ln_hid, self.qkv.gxf, eps, idx, bc, bias)
            else:
                if type(bc) is int: hid = src[idx].repeat_interleave(bc, 0)
                else: hid = src if idx is None else (src[idx].expand(R, -1).contiguous() if bc else src[idx])
                if bias is not None: hid = hid + bias
        if x is not None or qkv is not None: pass
        elif fused:
            import fast
            x = fast.q_draft_in(tok, self.embed, hid, self.ln_in, self.ln_hid, self.qkv.gxf, eps)
        else:
            x = self.qkv.q(torch.cat([OPS.rmsnorm(F.embedding(tok, self.embed), self.ln_in, eps), OPS.rmsnorm(hid, self.ln_hid, eps)], -1))
        if qkv is None: qkv = self.qkv.mm(x)
        if getattr(OPS, 'attn3', False) and isinstance(mask, tuple) and qkv.dtype == BF16 and CAL is None:
            a = self.o.mm(OPS.attend3(qkv, pos, self.cs, self.KV, wslots, mask, self.H, self.KVH, self.D, self.o, mask[1] is not None, win=getattr(self, 'win', 0),
                                      ksp=(getattr(self, 'ksp', 0) if R <= 32 else 0)))
        else:
            q = OPS.rope_kv(qkv, pos, self.cs, self.KV, wslots, self.H, self.KVH, self.D)
            ao = OPS.attend(q, self.KV[0], self.KV[1], mask, None, R, self.H, self.KVH, self.D)
            a = self.o.mm(self.o.q(ao))
        return self.gu.mm(self.gu.add_norm(a, hid, self.ln2, eps)), hid

    def layer(self, tok, hid, pos, wslots, mask, bound):
        """tok [R] (token following each row's position), hid [R, HS] (overwritten), pos [R]. Returns hidden [R, HS]."""
        gu, hid = self._mlp_in(tok, hid, pos, wslots, mask)
        return hid + dense(self.down.mm(self.down.silu(gu)))

    def head(self, h):
        return self.lm.mm(self.lm.norm(h, self.norm, self.eps))

    # drafter interface used by Engine.draft2 ------------------------------------------------------
    uses_feats = True

    def rows(self, tok, hid, pos, wslots, mask, hsrc=None, mq=False):
        """-> (logits [R, NV], hidden [R, HS]); the residual add of the MLP is fused with the head's norm (+ quantize).
        mq: the merged head - logits [R, NV + q/k/v width]: the extra columns are the hidden half of the children's q/k/v."""
        gu, hid = self._mlp_in(tok, hid, pos, wslots, mask, hsrc)
        m = self.down.mm(self.down.silu(gu)); L_ = self.lmq if mq else self.lm
        return L_.mm(L_.add_norm(m, hid, self.norm, self.eps)), hid

    def prefill(self, x, pos, f3):
        N = x.shape[0]
        if N > 1: self.layer(x[1:], self.hid(f3[:-1]), pos[:-1].contiguous(), slice(self.SCR, self.SCR + N - 1), (pos[:-1].contiguous(), None, self.SCR), None)


# ------------------------------------------------------------------------------------------------ small-model drafter
class Small:
    """A smaller model of the same family (Llama-3.2-1B for Llama-3.1-8B) as the tree drafter. Row for committed position p
    consumes token p+1 (the model's own position p+1) and predicts token p+2, the same indexing the engine uses for its
    drafter rows; the cache keeps the model's position q at slot SCRi + q, so the engine-facing SCR is SCRi + 1."""
    uses_feats = False

    def __init__(self, cfg, sd, dev, fmt, S, SCRi, dt=BF16, calib=None, name='s', pre=None):
        self.m = Target(cfg, sd, dev, fmt, S, SCRi, dt=dt, calib=calib, name=name, pre=pre)
        m = self.m
        self.cs1 = rope_cs(m.D, cfg.get('rope_theta', 10000.0), S + 1, cfg.get('rope_scaling'))[1:].contiguous().to(dev)
        self.SCR, self.SCRi, self.trash, self.S, self.dev, self.dt = SCRi + 1, SCRi, S - 1, S, dev, dt
        self.d2t = torch.zeros(m.lm.N, dtype=torch.long, device=dev)
        self.KV = m.KV[:, 0]                       # only for Engine.save/load of the scratch region (all layers saved below)

    def hid(self, feats3): return None

    def rows(self, tok, hid, pos, wslots, mask):
        lim, A = mask[0], mask[1]
        return self.m.fwd(tok, pos, wslots, (lim, A, self.SCRi, 1, A is not None), None, cs=self.cs1), None      # tree-level rows only see earlier passes + themselves

    def prefill(self, x, pos, f3):
        N = x.shape[0]
        self.m.fwd(x, pos, slice(self.SCRi, self.SCRi + N), (pos, None, self.SCRi), None)


# ------------------------------------------------------------------------------------------------ PARD-2 parallel drafter
class Pard(Small):
    """AMD PARD-2: a Llama-3.2-1B-shaped model whose input embedding of the token at position p is
    embed(token) + scale * proj(target hidden features of position p-1), and which is trained to continue with K-1 placeholder
    ("pard") tokens: one pass over [newly accepted tokens, last token, pard x (K-1)] yields K draft tokens. The pard rows reuse
    the last real row's features and are dropped from the cache after the round. Features: the target's final normed hidden
    state and the inputs of three of its layers (checkpoint order hidden_states[-1, -8, -16, -24])."""
    uses_feats = True

    def __init__(self, cfg, sd, proj_w, n_target_layers, dev, fmt, S, SCRi, K, AMAX, dt=BF16, calib=None, name='p', pre=None):
        super().__init__(cfg, sd, dev, fmt, S, SCRi, dt=dt, calib=calib, name=name, pre=pre)
        tl = cfg['pard2_target_layers']; assert tl[0] == -1
        idx = [n_target_layers + 1 + i for i in tl[1:]]                    # hidden_states index = input of that target layer
        order = sorted(range(len(idx)), key=lambda j: idx[j])              # my feature order: ascending layers, then 'final'
        self.feat_layers = tuple(idx[j] for j in order) + ('final',)
        HT = proj_w.shape[1] // len(tl); blocks = [proj_w[:, (1 + j) * HT:(2 + j) * HT] for j in order] + [proj_w[:, :HT]]
        W = (torch.cat(blocks, 1).float() * float(cfg.get('pard2_scale', 1.0))).to(dev, dt)
        self.proj = Lin(W, fmt, (name, 'proj'), _amax(calib, (name, 'proj')), pre=(pre or {}).get((name, 'proj')))
        self.K = K; K1 = K - 1
        self.pard_ids = torch.full((K1,), cfg['pard_token'], dtype=torch.long, device=dev); self.arK1 = torch.arange(K1, device=dev)
        self.set_amax(AMAX)

    def set_amax(self, AMAX):
        """the engine's accepted-token buffer length (depth + 2) fixes the row layout: AMAX real rows, then K-1 pard rows"""
        K1 = self.K - 1; self.AM = AMAX
        A = torch.full((AMAX + K1, 16), -1, dtype=torch.int32, device=self.dev)
        for j in range(K1): A[AMAX + j, :j + 1] = torch.arange(j + 1, dtype=torch.int32)
        self.A = A

    def fuse(self, tok, feats):
        return F.embedding(tok, self.m.embed) + self.proj.mm(self.proj.q(feats))

    def round_rows(self, accT, accF, dpos, wsl, lastidx, n):
        """rows = the newly accepted tokens (extend the cache) followed by K-1 pard rows; returns logits [K, V]: the last real
        row proposes position n+1, pard row j proposes position n+2+j."""
        K1 = self.K - 1; AM = self.AM
        pf = self.proj.mm(self.proj.q(accF))
        h0 = F.embedding(torch.cat([accT, self.pard_ids]), self.m.embed) + torch.cat([pf, pf[lastidx].expand(K1, -1)], 0)
        pos = torch.cat([dpos, n + self.arK1]); ws = torch.cat([wsl, self.arK1]); lim = torch.cat([dpos, (n - 1).expand(K1)])
        lg = self.m.fwd(None, pos, ws, (lim, self.A, self.SCRi, 1), None, cs=self.cs1, h0=h0)
        return torch.cat([lg[lastidx], lg[AM:]], 0)

    def prefill(self, x, pos, f):
        N = x.shape[0]; h0 = F.embedding(x, self.m.embed)
        if N > 1: h0 = h0 + torch.cat([torch.zeros_like(h0[:1]), self.proj.mm(self.proj.q(f[:-1]))], 0)
        self.m.fwd(None, pos, slice(self.SCRi, self.SCRi + N), (pos, None, self.SCRi), None, h0=h0)


# ------------------------------------------------------------------------------------------------ DFlash block drafter
class DFlash(Slots):
    """z-lab DFlash draft model: one pass over a block [last token, mask x (B-1)] proposes B-1 tokens at once.
    Context = the target's hidden states after 5 of its layers, concatenated -> fc -> RMSNorm; every draft layer projects that
    context with its own k/v weights and keeps it as extra cache entries. Block tokens attend to all of the context and to
    each other (not causal). Layers are Qwen3-style (RMSNorm on each head's q and k). Logits come from the target's LM head."""
    uses_feats = True

    def __init__(self, cfg, sd, target, lm, dev, fmt, S, SCR, dt=BF16, calib=None, name='d', pre=None):
        self.L, self.H, self.KVH = cfg['num_hidden_layers'], cfg['num_attention_heads'], cfg['num_key_value_heads']
        self.HS = cfg['hidden_size']; self.D = cfg.get('head_dim') or self.HS // self.H; self.G = self.H // self.KVH
        self.eps, self.dev, self.dt, self.S, self.SCR = cfg['rms_norm_eps'], dev, dt, S, SCR
        self.trash = S - 1; self.B = cfg['block_size']; self.mask_id = cfg['dflash_config']['mask_token_id']
        self.feat_layers = tuple(i + 1 for i in cfg['dflash_config']['target_layer_ids'])       # hidden state after target layer i
        g = lambda k: sd[k].to(dev, dt)
        mk = lambda W, key: Lin(W, fmt, (name,) + key, _amax(calib, (name,) + key), pre=(pre or {}).get((name,) + key))
        self.embed = target.embed
        self.fc = mk(g('fc.weight'), ('fc',)); self.hn = g('hidden_norm.weight'); self.norm = g('norm.weight')
        self.layers = []; kv = []
        for i in range(self.L):
            p = f'layers.{i}.'
            kv += [g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')]
            self.layers.append(dict(
                ln1=g(p + 'input_layernorm.weight'), ln2=g(p + 'post_attention_layernorm.weight'),
                qn=g(p + 'self_attn.q_norm.weight'), kn=g(p + 'self_attn.k_norm.weight'),
                qkv=mk(torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')]), (i, 'qkv')),
                o=mk(g(p + 'self_attn.o_proj.weight'), (i, 'o')),
                gu=mk(torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]), (i, 'gu')),
                down=mk(g(p + 'mlp.down_proj.weight'), (i, 'down'))))
        self.kvall = mk(torch.cat(kv), ('kvall',))                # the context k/v projections of all layers as one GEMM
        self.kn_all = torch.stack([W['kn'] for W in self.layers])   # [L, D]
        self.lm = lm                                                # Lin over the target's LM head (own activation scale)
        self.cs = rope_cs(self.D, cfg.get('rope_theta', 10000.0), S).to(dev)
        self.KV = torch.zeros(2, self.L, self.KVH, S, self.D, dtype=dt, device=dev)
        self.d2t = torch.zeros(lm.N, dtype=torch.long, device=dev)
        self.blkA = torch.full((self.B, 16), -1, dtype=torch.int32, device=dev); self.blkA[:, :self.B] = torch.arange(self.B, device=dev, dtype=torch.int32)
        self.arB = torch.arange(self.B, device=dev); self.masks = torch.full((self.B - 1,), self.mask_id, dtype=torch.long, device=dev)
        self.init_slots()

    def ctx(self, feats, pos, wslots):
        """feats [R, nfeat*HS] of committed positions pos -> their k/v in every draft layer's cache (slots wslots)."""
        R = feats.shape[0]; L, KVH, D = self.L, self.KVH, self.D
        tg = self.fc.mm(self.fc.q(feats))
        kv = self.kvall.mm(self.kvall.norm(tg, self.hn, self.eps)).view(R, L, 2, KVH, D)
        kf = kv[:, :, 0].float()
        k = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + self.eps) * self.kn_all.float()[None, :, None, :]
        h = D // 2; c = self.cs[pos]; cos, sin = c[:, None, None, :h], c[:, None, None, h:]
        k = torch.cat([k[..., :h] * cos - k[..., h:] * sin, k[..., h:] * cos + k[..., :h] * sin], -1).to(self.dt)
        kvw = torch.stack([k, kv[:, :, 1]], 0).permute(0, 2, 3, 1, 4)            # [2, L, KVH, R, D]
        if isinstance(wslots, slice): self.KV[:, :, :, wslots] = kvw
        else: self.KV[:, :, :, wslots] = kvw

    def block(self, root, n):
        """root [1] = token at position n (tensor [1]); returns logits [B-1, V] for positions n+1 .. n+B-1."""
        B, eps = self.B, self.eps; pos = n + self.arB; lim = (n - 1).expand(B).contiguous()
        h = F.embedding(torch.cat([root, self.masks]), self.embed)
        spec = (lim, self.blkA, self.SCR)
        x = self.layers[0]['qkv'].norm(h, self.layers[0]['ln1'], eps)
        for i, W in enumerate(self.layers):
            qkv = W['qkv'].mm(x); qkn = (W['qn'], W['kn'], eps)
            if getattr(OPS, 'attn3', False) and qkv.dtype == BF16 and CAL is None:
                a = W['o'].mm(OPS.attend3(qkv, pos, self.cs, self.KV[:, i], slice(0, B), spec, self.H, self.KVH, self.D, W['o'], False, qkn=qkn))
            else:
                q = OPS.rope_kv(qkv, pos, self.cs, self.KV[:, i], slice(0, B), self.H, self.KVH, self.D, qkn=qkn)
                a = W['o'].mm(W['o'].q(OPS.attend(q, self.KV[0, i], self.KV[1, i], spec, None, B, self.H, self.KVH, self.D)))
            gu = W['gu'].mm(W['gu'].add_norm(a, h, W['ln2'], eps))
            m = W['down'].mm(W['down'].silu(gu))
            nl, nw = (self.layers[i + 1]['qkv'], self.layers[i + 1]['ln1']) if i + 1 < self.L else (self.lm, self.norm)
            x = nl.add_norm(m, h, nw, eps)
        self.last_h = h
        return self.lm.mm(x)[1:]

    def prefill(self, x, pos, f):
        N = x.shape[0]
        if N > 1: self.ctx(f[:-1], pos[:-1], slice(self.SCR, self.SCR + N - 1))


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    def __init__(self, target, eagle=None, total=60, depth=7, top_k=10):
        self.t, self.e = target, eagle; dev = target.dev; self.dev = dev
        self.total, self.depth, self.tk = total, depth, top_k
        self.AMAX = depth + 2                       # root + up to depth+1 accepted draft tokens
        assert total <= target.SCR and (eagle is None or depth * top_k <= eagle.SCR - (0 if eagle.uses_feats else 1) or isinstance(eagle, (DFlash, Pard)))
        assert eagle is None or top_k + depth * top_k * top_k >= total - 1
        self.sq = max(1, math.ceil(math.log2(depth + 1)))
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=dev)
        self.st, self.st2 = z(3), z(3)              # [committed positions n, next token (root), rows accepted last round]
        self.n, self.root, self.A = self.st[0:1], self.st[1:2], self.st[2:3]
        self.RPL = 1                                # rounds per graph launch (fast path)
        self.fuse = FUSE_DEFAULT                    # fused bookkeeping launches (draft-loop gathers, feature copies, cache commit); same values
        self.relax = None                           # None = exact; x = LOSSY greedy acceptance within x logits of the target's best (fused path)
        self.samp = None                            # None = greedy; (T, top_k, top_p, seed) = exact coupled sampling
        self.outs = z(8, self.AMAX + 1); self.out = self.outs[0]        # per round: [count, tokens...]
        self.NA, self.NAT = (8 if depth <= 8 else 16), 16; assert depth <= self.NA and depth + 2 <= self.NAT
        self.NC = top_k + depth * top_k * top_k; self.NCP = -(-self.NC // 64) * 64
        self.c_scores = torch.full((self.NCP,), float('-inf'), device=dev); self.c_tok = z(self.NCP); self.parents = z(1 + depth * top_k)
        self.path, self.dst, self.dpos, self.wsl, self.lastidx = z(self.AMAX), z(self.AMAX), z(self.AMAX), z(self.AMAX), z(1)
        self.elim = z(top_k); self.epos = z(depth, top_k)
        self.A0 = torch.full((top_k, self.NA), -1, dtype=torch.int32, device=dev); self.A0[:, 0] = torch.arange(top_k, device=dev)
        self.A1 = torch.zeros(1, 1, dtype=torch.int32, device=dev)
        self.arD = torch.arange(depth + 1, device=dev)
        assert not isinstance(eagle, DFlash) or depth + 2 <= eagle.B
        if isinstance(eagle, Pard):
            assert depth + 1 <= eagle.K and eagle.K - 1 <= 16; eagle.set_amax(self.AMAX)
        self.accT = z(self.AMAX)
        self.feat_layers = getattr(eagle, 'feat_layers', None) or target.feat_layers
        self.accF = z(self.AMAX, len(self.feat_layers) * target.HS if (eagle is None or eagle.uses_feats) else 1, dt=target.dt)
        self.arA = torch.arange(self.AMAX, device=dev); self.arM = torch.arange(total, device=dev)
        self.eyeM = torch.eye(total, device=dev); self.notroot = (torch.arange(total, device=dev) > 0).float(); self.eyeK = torch.eye(top_k, dtype=torch.bool, device=dev); self.arK = torch.arange(top_k, device=dev)
        self.one11 = torch.ones(1, 1, dtype=torch.bool, device=dev)
        self.zero1 = z(1); self.stat = z(4)         # [rounds, accepted draft tokens, 0, 0]
        self.graphs = {}

    # ---- prompt ----------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids):
        """ids: list[int]. Fills the target cache (and the drafter's), sets root = first generated token.
        Returns logits [N, V] of the prompt rows."""
        t = self.t; N = len(ids); assert N + 8 < t.NMAX
        x = torch.tensor(ids, device=self.dev); pos = torch.arange(N, device=self.dev)
        logits, feats = t.fwd(x, pos, slice(t.SCR, t.SCR + N), (pos, None, t.SCR), None, feats=self.feat_layers)
        root = OPS.pick(logits[-1:], pos[-1:], self.samp).reshape(1)
        self.n.fill_(N); self.root.copy_(root)
        if self.e is not None:
            e = self.e; f3 = feats.permute(1, 0, 2).reshape(N, -1) if e.uses_feats else None
            e.prefill(x, pos, f3)
            self.accF.zero_(); self.accT.fill_(int(root)); self.A.fill_(1)
            if e.uses_feats: self.accF[0] = f3[-1]
            self.dpos.fill_(N - 1); self.wsl.fill_(e.trash); self.wsl[0] = e.SCR + N - 1; self.lastidx.zero_()
            self.elim.fill_(N - 1); self.epos.copy_((N + torch.arange(self.depth, device=self.dev))[:, None].expand(-1, self.tk))
        self.stat.zero_()
        return logits

    # ---- one plain step ----------------------------------------------------------------------------
    def plain_step(self, row=0):
        t = self.t; n = self.n; out = self.outs[row]
        logits = t.fwd(self.root, n, slice(0, 1), (n - 1, self.A1, t.SCR, 0, True), None)
        new = OPS.pick(logits, n, self.samp)
        t.KV.index_copy_(3, t.SCR + n, t.KV.index_select(3, self.zero1))
        out[0:1].fill_(1); out[1:2] = self.root
        self.n.add_(1); self.root.copy_(new)

    # ---- one speculative round ---------------------------------------------------------------------
    def draft(self):
        """extends the drafter cache with the rows accepted last round, grows the tree, returns (ids [M], par [M])."""
        e, tk, depth, M, n, A = self.e, self.tk, self.depth, self.total, self.n, self.A
        valid = self.arA < A
        dpos = torch.where(valid, n - A + self.arA, n - 1)
        wsl = torch.where(valid, e.SCR + dpos, torch.full_like(dpos, e.trash))
        eb = e.SCR + n
        out = e.layer(self.accT, e.hid(self.accF), dpos, wsl, e.mask_causal(dpos), eb)
        last = out.index_select(0, A - 1)                                   # [1, HS]
        val, idx = OPS.topk(torch.log_softmax(e.head(last).float(), -1), tk)
        scores = val[0]; tok = idx[0] + e.d2t[idx[0]]
        hid = last.expand(tk, -1).contiguous()
        tm = self.eyeK; cs_index = self.arK; com = e.com_add(n)
        c_scores, c_tok, parents = [scores], [tok], [self.zero1]
        for i in range(depth):
            out = e.layer(tok, hid, (n + i).expand(tk), slice(i * tk, (i + 1) * tk), e.mask_rows(tm, com), eb)
            parents.append(cs_index + (1 + tk * tk * max(0, i - 1) + (tk if i > 0 else 0)))
            val, idx = OPS.topk(torch.log_softmax(e.head(out).float(), -1), tk)      # [tk, tk]
            cu = val + scores[:, None]; ct = idx + e.d2t[idx]
            c_scores.append(cu.reshape(-1)); c_tok.append(ct.reshape(-1))
            if i + 1 < depth:
                scores, cs_index = OPS.topk(cu.reshape(1, -1), tk); scores, cs_index = scores[0], cs_index[0]
                oi = cs_index // tk
                hid = out.index_select(0, oi); tok = ct.reshape(-1)[cs_index]
                tm = torch.cat([tm.index_select(0, oi), self.eyeK], 1)
        sel = torch.sort(OPS.topk(torch.cat(c_scores)[None], M - 1)[1][0]).values
        d_tok = torch.cat(c_tok)[sel]; d_par = torch.cat(parents)[sel // tk]
        mi = torch.searchsorted(sel, d_par - 1) + 1
        mi = torch.where(d_par == 0, torch.zeros_like(mi), mi).clamp_(max=M - 1)
        return torch.cat([self.root, d_tok]), torch.cat([self.zero1, mi])

    def verify(self, ids, par):
        t, M, n = self.t, self.total, self.n
        anc = self.eyeM.clone().scatter_(1, par.unsqueeze(1), 1.0)
        for _ in range(self.sq): anc = (anc @ anc).clamp_(max=1.0)
        dpt = anc.sum(1).long() - 1
        logits, feats = t.fwd(ids, n + dpt, slice(0, M), t.mask_rows(anc > 0, t.com_add(n)), t.SCR + n, feats=self.feat_layers)
        tgt = logits.argmax(-1)
        bad = (ids != tgt[par]).float() * self.notroot
        ok = (anc @ bad) == 0                                               # every node on the path matched the target
        best = torch.where(ok, dpt + 1, torch.zeros_like(dpt)).argmax().reshape(1)
        a = dpt[best]                                                       # accepted draft tokens
        path = torch.topk(torch.where(anc.index_select(0, best)[0] > 0, dpt, torch.full_like(dpt, 1 << 20)), self.AMAX, largest=False).indices
        new_root = tgt[best]
        dst = torch.where(self.arA <= a, t.SCR + n + self.arA, torch.full_like(self.arA, t.trash))
        t.KV.index_copy_(3, dst, t.KV.index_select(3, path))
        pt = ids[path]
        self.accF.copy_(feats.index_select(1, path).permute(1, 0, 2).reshape(self.AMAX, -1))
        self.accT.copy_(torch.where(self.arA < a, torch.roll(pt, -1), new_root.expand(self.AMAX)))
        self.out[0:1] = a + 1; self.out[1:] = pt
        self.stat[0:1].add_(1); self.stat[1:2].add_(a)
        self.A.copy_(a + 1); self.n.add_(a + 1); self.root.copy_(new_root)

    def round(self):
        ids, par = self.draft()
        self.verify(ids, par)

    # ---- the same round with the bookkeeping in fused kernels (OPS.head_topk / tree_step / tree_final / accept) ----
    def draft2(self):
        e, tk, depth = self.e, self.tk, self.depth
        if self.fuse and isinstance(e, Eagle):
            # same round with the small launches folded into kernels: the fc bias add and every `hid = out[idx]` gather happen in
            # the head's input kernel, the first top-k reads its row by index and writes straight into the candidate tables
            mq = bool(getattr(e, 'mq_on', False)) and e.lmq is not None and FUSEQ and CAL is None and getattr(OPS, 'mq_ok', False)
            nv = e.NVd if mq else None
            lg, out = e.rows(self.accT, None, self.dpos, self.wsl, (self.dpos, None, e.SCR), hsrc=(e.fc.mm(e.fc.q(self.accF)), None, False, e.fc_b, None), mq=mq)
            if self.samp is None: OPS.head_topk_at(lg, self.lastidx, e.d2t, tk, self.c_scores, self.c_tok, nv)
            else:
                val, tok = OPS.head_topk(lg[self.lastidx], e.d2t, tk, self.samp, self.dpos[self.lastidx], nv)
                self.c_scores[:tk] = val[0]; self.c_tok[:tk] = tok[0]
            nxt = (self.c_scores[:tk], self.arK, None, self.c_tok[:tk], self.A0)
            for i in range(depth):
                sc, csi, oi, tk_tok, A = nxt
                lg, out = e.rows(tk_tok, None, self.epos[i], slice(i * tk, (i + 1) * tk), (self.elim, A, e.SCR),
                                 hsrc=(out, self.lastidx if i == 0 else oi, i == 0, None, lg if mq else None), mq=mq)
                val, tok = OPS.head_topk(lg, e.d2t, tk, self.samp, self.epos[i], nv)
                nxt = OPS.tree_step(val, tok, sc, csi, A, self, i)
            return OPS.tree_final(self)
        lg, out = e.rows(self.accT, e.hid(self.accF) if e.uses_feats else None, self.dpos, self.wsl, (self.dpos, None, e.SCR))
        val, tok = OPS.head_topk(lg[self.lastidx], e.d2t, tk, self.samp, self.dpos[self.lastidx])
        self.c_scores[:tk] = val[0]; self.c_tok[:tk] = tok[0]
        nxt = (val[0], self.arK, None, tok[0], self.A0)
        hid = out[self.lastidx].expand(tk, -1).contiguous() if out is not None else None
        for i in range(depth):
            sc, csi, oi, tk_tok, A = nxt
            if i > 0 and out is not None: hid = out[oi]
            lg, out = e.rows(tk_tok, hid, self.epos[i], slice(i * tk, (i + 1) * tk), (self.elim, A, e.SCR))
            val, tok = OPS.head_topk(lg, e.d2t, tk, self.samp, self.epos[i])
            nxt = OPS.tree_step(val, tok, sc, csi, A, self, i)
        return OPS.tree_final(self)

    def verify2(self, ids, par, A, pos, lim, dpt, out):
        t, M = self.t, self.total
        uf = self.e.uses_feats
        res = t.fwd(ids, pos, slice(0, M), (lim, A, t.SCR), None, feats=self.feat_layers if uf else None, fcopy=self.fuse)
        logits, feats = res if uf else (res, None)
        OPS.accept(self, ids, par, A, dpt, OPS.pick(logits, pos, self.samp), out, lg=(logits if self.relax is not None and self.samp is None else None))
        if self.fuse: OPS.commit(self, feats); return
        t.KV[:, :, :, self.dst] = t.KV[:, :, :, self.path]
        if uf: self.accF.copy_(feats[:, self.path].permute(1, 0, 2).reshape(self.AMAX, -1))
        self.st.copy_(self.st2)

    def round2(self, row=0):
        for r in range(self.RPL):
            d = self.draft3() if isinstance(self.e, DFlash) else self.draft4() if isinstance(self.e, Pard) else self.draft2()
            self.verify2(*d, self.outs[row + r])

    def draft4(self):
        """PARD-2 round: one drafter pass proposes depth+1 positions; the tree is built from the per-position candidates."""
        e, tk, depth, n = self.e, self.tk, self.depth, self.n
        lg = e.round_rows(self.accT, self.accF, self.dpos, self.wsl, self.lastidx, n)
        val, tok = OPS.head_topk(lg[:depth + 1].contiguous(), e.d2t, tk, self.samp, (n - 1) + self.arD)
        self.c_scores[:tk] = val[0]; self.c_tok[:tk] = tok[0]
        nxt = (val[0], self.arK, None, tok[0], self.A0)
        for i in range(depth):
            sc, csi, oi, tk_tok, A = nxt
            nxt = OPS.tree_step(val[i + 1:i + 2], tok[i + 1:i + 2], sc, csi, A, self, i)
        return OPS.tree_final(self)

    def draft3(self):
        """DFlash round: commit the newly accepted positions' context, one block pass, then the tree from the per-position
        candidates (the same top-k children for every node of a level, scored by cumulative log-probability)."""
        e, tk, depth, n = self.e, self.tk, self.depth, self.n
        e.ctx(self.accF, self.dpos, self.wsl)
        lg = e.block(self.root, n)                                           # [B-1, V]
        val, tok = OPS.head_topk(lg[:depth + 1].contiguous(), e.d2t, tk, self.samp, (n - 1) + self.arD)      # level l proposes position n+1+l
        self.c_scores[:tk] = val[0]; self.c_tok[:tk] = tok[0]
        nxt = (val[0], self.arK, None, tok[0], self.A0)
        for i in range(depth):
            sc, csi, oi, tk_tok, A = nxt
            nxt = OPS.tree_step(val[i + 1:i + 2], tok[i + 1:i + 2], sc, csi, A, self, i)
        return OPS.tree_final(self)


    # ---- graphs / generation -----------------------------------------------------------------------
    def capture(self, name, fn, warm=2):
        """CUDA graph of fn (state tensors are saved and restored around warm-up and capture)."""
        if self.dev.type != 'cuda': self.graphs[name] = fn; return
        st = self.save()
        for _ in range(warm): fn()
        torch.cuda.synchronize(); self.load(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        torch.cuda.synchronize(); self.load(st)
        self.graphs[name] = g.replay

    def save(self):
        e = self.e
        return [x.clone() for x in self._state()] + \
               [self.t.KV[:, :, :, :self.t.SCR].clone(), None if e is None else self._ekv()[..., :e.SCR - (1 if isinstance(e, Small) else 0), :].clone()]

    def _state(self):
        return (self.st, self.st2, self.outs, self.accT, self.accF, self.stat, self.c_scores, self.c_tok, self.parents, self.path, self.dst,
                self.dpos, self.wsl, self.lastidx, self.elim, self.epos)

    def load(self, st):
        for x, y in zip(self._state(), st): x.copy_(y)
        self.t.KV[:, :, :, :self.t.SCR] = st[-2]
        if st[-1] is not None: self._ekv()[..., :st[-1].shape[-2], :] = st[-1]

    def _ekv(self): return self.e.KV if not isinstance(self.e, Small) else self.e.m.KV

    @torch.no_grad()
    def generate_pipe(self, prompt, max_new, eos, mode):
        """as generate(), but round k+1 is launched before round k's tokens are read (its launch then overlaps round k on the
        GPU); the tokens are copied on a side stream once an event after round k has fired. One round is wasted at the end.
        Needs the graphs mode@0 / mode@1 (writing output rows 0 / 1)."""
        import time
        t0 = time.perf_counter(); self.prefill(prompt); torch.cuda.synchronize(); t1 = time.perf_counter()
        g = (self.graphs[mode + '@0'], self.graphs[mode + '@1'])
        if not hasattr(self, '_side'): self._side = torch.cuda.Stream(); self._ev = (torch.cuda.Event(), torch.cuda.Event())
        ev = self._ev; toks = []; k = 0; done = False
        limit = self.t.NMAX - len(prompt) - 3 * (self.AMAX + 2)
        g[0](); ev[0].record()
        while True:
            g[(k + 1) % 2](); ev[(k + 1) % 2].record()
            ev[k % 2].synchronize()
            with torch.cuda.stream(self._side): o = self.outs[k % 2].tolist()
            for tk_ in o[1:1 + o[0]]:
                toks.append(tk_)
                if tk_ in eos or len(toks) >= max_new or len(toks) >= limit: done = True; break
            k += 1
            if done: break
        torch.cuda.synchronize(); t2 = time.perf_counter()
        return toks, dict(prefill_s=t1 - t0, gen_s=t2 - t1, rounds=k, n=len(toks), prompt=len(prompt))

    @torch.no_grad()
    def generate(self, prompt, max_new, eos, mode='spec', timer=None):
        """returns (tokens, info). mode 'spec' | 'plain'. Tokens stop at the first eos or max_new."""
        import time
        sync = torch.cuda.synchronize if self.dev.type == 'cuda' else (lambda: None)
        t0 = time.perf_counter(); self.prefill(prompt); sync(); t1 = time.perf_counter()
        step = self.graphs[mode]; toks = []; rounds = 0; done = False; hist = [0] * (self.AMAX + 2)
        stepL = self.graphs.get(mode + 'L'); split_at = getattr(self, 'split_at', 448) - len(prompt)      # long-context graph (split-key attention)
        rpl = self.RPL if mode == 'spec2' else 1
        limit = self.t.NMAX - len(prompt) - (rpl + 1) * (self.AMAX + 2)
        while not done:
            if stepL is not None and len(toks) >= split_at: stepL()
            else: step()
            for o in self.outs[:rpl].tolist():
                if done: break
                rounds += 1; hist[min(o[0], self.AMAX + 1)] += 1
                for tk_ in o[1:1 + o[0]]:
                    toks.append(tk_)
                    if tk_ in eos or len(toks) >= max_new or len(toks) >= limit: done = True; break
        sync(); t2 = time.perf_counter()
        return toks, dict(prefill_s=t1 - t0, gen_s=t2 - t1, rounds=rounds, n=len(toks), prompt=len(prompt), hist=hist)


def use_ops(ops):
    global OPS
    OPS = ops


use_ops(TorchOps())
