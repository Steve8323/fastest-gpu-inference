"""ft_head (2026-11-13): fine-tune the EAGLE-3 draft head for THIS engine.

The published head was trained against the BF16 model and runs here with 4-bit weights and activations, drafting up to 11
levels deep on its own outputs. HeadFT is a differentiable copy of the head exactly as the engine runs it:
  row p (committed position p):  x = [rmsnorm(embed(token_{p+1})) * ln_in, rmsnorm(hid_p) * ln_hid] -> q/k/v -> attention over
  the head's own cache -> o -> +residual -> rmsnorm * ln2 -> gate/up -> SwiGLU -> down -> +residual = out_p;
  logits_p = lm(rmsnorm(out_p) * norm) over the draft vocabulary (predicts token_{p+2}).
  hid_p = fc(target features of position p) for accepted positions (pass 1), and the PARENT's out for tree rows (pass j >= 2:
  hid_p = out^{j-1}_{p-1}), whose attention sees accepted positions' pass-1 keys and its ancestors' keys from the passes that
  produced them.
Quantization in the loop (straight-through): NVFP4 weights (solo.fake_nvfp4) and NVFP4 activations (solo.fakeq_act with the
engine's static scales), including the merged head: a tree row's q/k/v = exact token-table half + the hidden half read from
the parent's LM-head GEMM (weights W_hid * ln_hid / norm appended to the LM head, quantized together with it).
Trained: fc, the layer's linears and its three norms. Frozen: the LM head, the final norm, the token embedding."""
import math
import torch
import torch.nn.functional as F
import solo as S


def ste(x, q): return x + (q - x).detach()


class HeadFT(torch.nn.Module):
    def __init__(self, esd, embed, cfg, dev, gx=None, quant=True, maxpos=4096, theta=10000.0):
        super().__init__()
        f = lambda k: esd[k].detach().float().to(dev)
        P = torch.nn.Parameter; p = 'midlayer.'
        self.H, self.KVH = cfg['num_attention_heads'], cfg['num_key_value_heads']; self.HS = cfg['hidden_size']; self.D = self.HS // self.H
        self.G = self.H // self.KVH; self.eps = cfg['rms_norm_eps']; self.quant = quant; self.gx = gx or {}
        self.fc_w = P(f('fc.weight')); self.fc_b = P(f('fc.bias')) if 'fc.bias' in esd else None
        self.ln_in, self.ln_hid, self.ln2 = P(f(p + 'input_layernorm.weight')), P(f(p + 'hidden_norm.weight')), P(f(p + 'post_attention_layernorm.weight'))
        self.wqkv = P(torch.cat([f(p + 'self_attn.q_proj.weight'), f(p + 'self_attn.k_proj.weight'), f(p + 'self_attn.v_proj.weight')]))
        self.wo = P(f(p + 'self_attn.o_proj.weight'))
        self.wgu = P(torch.cat([f(p + 'mlp.gate_proj.weight'), f(p + 'mlp.up_proj.weight')])); self.wdown = P(f(p + 'mlp.down_proj.weight'))
        self.register_buffer('norm', f('norm.weight')); self.register_buffer('lm', f('lm_head.weight')); self.embed = embed
        self.register_buffer('cs', S.rope_cs(self.D, theta, maxpos).to(dev))
        self.NV = self.lm.shape[0]; self.nq = self.H * self.D

    # ---- quantizers (straight-through)
    def wq_(self, W): return ste(W, S.fake_nvfp4(W)) if self.quant else W

    def aq_(self, x, key):
        if not self.quant or key not in self.gx: return x
        sh = x.shape
        return ste(x, S.fakeq_act(x.reshape(-1, sh[-1]), self.gx[key]).float().reshape(sh))

    def lin(self, x, W, key): return F.linear(self.aq_(x, key), self.wq_(W))

    def rms(self, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def rope(self, x, pos):
        """x [B, T, h, D]; HF rotate-half with the engine's cos/sin table."""
        half = self.D // 2; c = self.cs[pos]; cos = torch.cat([c[:, :half], c[:, :half]], -1)[None, :, None, :]; sin = torch.cat([c[:, half:], c[:, half:]], -1)[None, :, None, :]
        xr = torch.cat([-x[..., half:], x[..., :half]], -1)
        return x * cos + xr * sin

    def _forward_ctx(self, tok_in, feat3, K, rows, win, q0):
        """long sequences: rows < q0 are context only - they give the keys/values of accepted rows (pass 1) and nothing else is computed for
        them. Everything returned (and the `rows` masks) covers rows q0.. only. Same arithmetic as forward() on those rows."""
        B, T = tok_in.shape; HS, H, KVH, D, G = self.HS, self.H, self.KVH, self.D, self.G; dev = tok_in.device; Tq = T - q0; nq = self.nq
        pos = torch.arange(T, device=dev); posq = pos[q0:]; scale = 1.0 / math.sqrt(D)
        n1 = self.rms(self.embed[tok_in].float()) * self.ln_in
        ratio = self.ln_hid / self.norm
        lmq = self.wq_(torch.cat([self.lm, self.wqkv[:, HS:] * ratio[None, :]]))
        lm_w, hid_w = lmq[:self.NV], lmq[self.NV:]
        hid = F.linear(self.aq_(feat3.float(), 'fc'), self.wq_(self.fc_w))
        if self.fc_b is not None: hid = hid + self.fc_b
        qkv1 = self.lin(torch.cat([n1, self.rms(hid) * self.ln_hid], -1), self.wqkv, 'qkv')            # every row: the accepted rows' q / k / v
        k1 = self.rope(qkv1[..., nq:nq + KVH * D].reshape(B, T, KVH, D), pos).permute(0, 2, 1, 3).repeat_interleave(G, 1).transpose(-1, -2)      # [B, H, D, T]
        v1 = qkv1[..., nq + KVH * D:].reshape(B, T, KVH, D).permute(0, 2, 1, 3).repeat_interleave(G, 1)                                              # [B, H, T, D]
        n1 = n1[:, q0:]; hid = hid[:, q0:]; distc = posq[:, None] - pos[None, :]; distq = posq[:, None] - posq[None, :]
        Ks, Vs, res = [None], [None], []
        for j in range(1, K + 1):
            if j == 1: qkv = qkv1[:, q0:]
            else: qkv = F.linear(n1, self.wqkv[:, :HS]) + F.linear(self.aq_(self.rms(hid) * self.norm, 'lm'), hid_w)
            qh = self.rope(qkv[..., :nq].reshape(B, Tq, H, D), posq).permute(0, 2, 1, 3)                                                              # [B, H, Tq, D]
            if j > 1:
                Ks.append(self.rope(qkv[..., nq:nq + KVH * D].reshape(B, Tq, KVH, D), posq).permute(0, 2, 1, 3).repeat_interleave(G, 1).transpose(-1, -2))
                Vs.append(qkv[..., nq + KVH * D:].reshape(B, Tq, KVH, D).permute(0, 2, 1, 3).repeat_interleave(G, 1))
            m = distc >= (0 if j == 1 else j - 1)
            if win: m = m & (distc < win)
            sc = [(torch.matmul(qh, k1) * scale).masked_fill(~m[None, None], float('-inf'))]
            for jp in range(2, j + 1):
                m = (distq == 0) if jp == j else (distq == j - jp)
                sc.append((torch.matmul(qh, Ks[jp - 1]) * scale).masked_fill(~m[None, None], float('-inf')))
            pr = torch.softmax(torch.cat(sc, -1), -1); ao = torch.matmul(pr[..., :T], v1)
            for jp in range(2, j + 1): ao = ao + torch.matmul(pr[..., T + (jp - 2) * Tq:T + (jp - 1) * Tq], Vs[jp - 1])
            ao = ao.permute(0, 2, 1, 3).reshape(B, Tq, HS)
            h2 = hid + self.lin(ao, self.wo, 'o')
            gu = self.lin(self.rms(h2) * self.ln2, self.wgu, 'gu'); I = gu.shape[-1] // 2
            out = h2 + self.lin(F.silu(gu[..., :I]) * gu[..., I:], self.wdown, 'down')
            xl = self.rms(out) * self.norm
            if rows is not None: xl = xl[rows[j - 1]]
            res.append((F.linear(self.aq_(xl, 'lm'), lm_w), out))
            hid = torch.cat([torch.zeros_like(out[:, :1]), out[:, :-1]], 1)
        return res

    def forward(self, tok_in, feat3, K=1, rows=None, win=0, skip_first=0, q0=0):
        """tok_in [B, T] (token_{p+1} of row p), feat3 [B, T, 3 HS]. Returns a list over passes j = 1..K of (logits, out):
        logits [B, T, NV] or, with rows = list over passes of bool masks [B, T], only the masked rows [n_j, NV].
        q0 > 0: rows below q0 are context only (see _forward_ctx); rows / results then cover rows q0.. only."""
        if q0 > 0: return self._forward_ctx(tok_in, feat3, K, rows, win, int(q0))
        B, T = tok_in.shape; HS, H, KVH, D, G = self.HS, self.H, self.KVH, self.D, self.G; dev = tok_in.device
        pos = torch.arange(T, device=dev); scale = 1.0 / math.sqrt(D)
        n1 = self.rms(self.embed[tok_in].float()) * self.ln_in
        ratio = self.ln_hid / self.norm
        lmq = self.wq_(torch.cat([self.lm, self.wqkv[:, HS:] * ratio[None, :]]))      # the merged LM head, quantized as one matrix
        lm_w, hid_w = lmq[:self.NV], lmq[self.NV:]
        hid = F.linear(self.aq_(feat3.float(), 'fc'), self.wq_(self.fc_w))
        if self.fc_b is not None: hid = hid + self.fc_b
        Ks, Vs, res = [], [], []; dist = pos[:, None] - pos[None, :]            # query p - key s
        for j in range(1, K + 1):
            if j == 1:        # accepted rows: the plain projection of the quantized [token, hidden] input
                qkv = self.lin(torch.cat([n1, self.rms(hid) * self.ln_hid], -1), self.wqkv, 'qkv')
            else:             # tree rows: exact token half + hidden half from the parent's (quantized) LM-head input
                qkv = F.linear(n1, self.wqkv[:, :HS]) + F.linear(self.aq_(self.rms(hid) * self.norm, 'lm'), hid_w)
            q = self.rope(qkv[..., :self.nq].reshape(B, T, H, D), pos); k = self.rope(qkv[..., self.nq:self.nq + KVH * D].reshape(B, T, KVH, D), pos)
            v = qkv[..., self.nq + KVH * D:].reshape(B, T, KVH, D)
            Ks.append(k); Vs.append(v); sc = []
            qh = q.permute(0, 2, 1, 3)                                              # [B, H, T, D]
            for jp in range(1, j + 1):
                kk = Ks[jp - 1].permute(0, 2, 1, 3).repeat_interleave(G, 1)         # [B, H, T, D]
                s_ = torch.matmul(qh, kk.transpose(-1, -2)) * scale                 # [B, H, T(q), T(key)]
                if jp == j: m = dist == 0 if j > 1 else dist >= 0
                elif jp == 1: m = dist >= j - 1
                else: m = dist == j - jp
                if win and jp == 1:          # only the last `win` accepted keys (plus the first `skip_first` positions when > 0: diagnostic)
                    m = m & ((dist < win) | (pos[None, :] < skip_first))
                sc.append(s_.masked_fill(~m[None, None], float('-inf')))
            pr = torch.softmax(torch.cat(sc, -1), -1); ao = 0
            for jp in range(1, j + 1):
                vv = Vs[jp - 1].permute(0, 2, 1, 3).repeat_interleave(G, 1)
                ao = ao + torch.matmul(pr[..., (jp - 1) * T:jp * T], vv)
            ao = ao.permute(0, 2, 1, 3).reshape(B, T, HS)
            h2 = hid + self.lin(ao, self.wo, 'o')
            gu = self.lin(self.rms(h2) * self.ln2, self.wgu, 'gu'); I = gu.shape[-1] // 2
            out = h2 + self.lin(F.silu(gu[..., :I]) * gu[..., I:], self.wdown, 'down')
            xl = self.rms(out) * self.norm
            if rows is not None: xl = xl[rows[j - 1]]
            res.append((F.linear(self.aq_(xl, 'lm'), lm_w), out))
            hid = torch.cat([torch.zeros_like(out[:, :1]), out[:, :-1]], 1)         # next pass: row p takes its parent's output
        return res

    def export(self, esd):
        """-> a copy of the checkpoint dict with the trained tensors (bf16, original key names)."""
        o = dict(esd); p = 'midlayer.'; dt = esd['fc.weight'].dtype; g = lambda x: x.detach().to('cpu', dt)
        nq, nk = self.nq, self.KVH * self.D
        o['fc.weight'] = g(self.fc_w)
        if self.fc_b is not None: o['fc.bias'] = g(self.fc_b)
        o[p + 'input_layernorm.weight'], o[p + 'hidden_norm.weight'], o[p + 'post_attention_layernorm.weight'] = g(self.ln_in), g(self.ln_hid), g(self.ln2)
        o[p + 'self_attn.q_proj.weight'], o[p + 'self_attn.k_proj.weight'], o[p + 'self_attn.v_proj.weight'] = g(self.wqkv[:nq]), g(self.wqkv[nq:nq + nk]), g(self.wqkv[nq + nk:])
        o[p + 'self_attn.o_proj.weight'] = g(self.wo); I = self.wgu.shape[0] // 2
        o[p + 'mlp.gate_proj.weight'], o[p + 'mlp.up_proj.weight'], o[p + 'mlp.down_proj.weight'] = g(self.wgu[:I]), g(self.wgu[I:]), g(self.wdown)
        return o


def t2d_map(d2t, vocab):
    """draft-vocabulary index of every token id (-100: not in the draft vocabulary)."""
    idx = torch.arange(d2t.shape[0], device=d2t.device); m = torch.full((vocab,), -100, dtype=torch.long, device=d2t.device); m[idx + d2t.long()] = idx
    return m


def batches(seqs, max_tok, Tmax, shuffle, gen=None):
    """seqs: list of dicts(ids [N] long, f3 [N, 3HS], n0 = prompt length). Yields lists of indices with similar lengths, <= max_tok rows per batch."""
    order = sorted(range(len(seqs)), key=lambda i: min(len(seqs[i]['ids']), Tmax + 2)); out = []; cur = []; L = 0
    for i in order:
        n = min(len(seqs[i]['ids']), Tmax + 2) - 2
        if cur and max(L, n) * (len(cur) + 1) > max_tok: out.append(cur); cur = []; L = 0
        cur.append(i); L = max(L, n)
    if cur: out.append(cur)
    if shuffle:
        perm = torch.randperm(len(out), generator=gen).tolist(); out = [out[i] for i in perm]
    return out


def collate(seqs, idxs, Tmax, t2d, K, dev):
    """rows p = 0..N-3: token_in = ids[p+1], features of position p, label = draft index of ids[p+2]. The loss counts rows whose label
    is a generated token (p + 2 >= n0) and, at pass j, whose rollout started on an accepted row (p >= j - 1)."""
    T = max(min(len(seqs[i]['ids']), Tmax + 2) for i in idxs) - 2; B = len(idxs); HS3 = seqs[idxs[0]]['f3'].shape[1]
    tok = torch.zeros(B, T, dtype=torch.long, device=dev); f3 = torch.zeros(B, T, HS3, dtype=seqs[idxs[0]]['f3'].dtype, device=dev)
    lab = torch.full((B, T), -100, dtype=torch.long, device=dev); val = torch.zeros(B, T, dtype=torch.bool, device=dev)
    for b, i in enumerate(idxs):
        ids = seqs[i]['ids']; N = min(len(ids), Tmax + 2); n = N - 2
        tok[b, :n] = ids[1:N - 1]; f3[b, :n] = seqs[i]['f3'][:n]; lab[b, :n] = t2d[ids[2:N]]
        val[b, :n] = (torch.arange(n, device=dev) + 2 >= seqs[i]['n0']) & (lab[b, :n] >= 0)
    p = torch.arange(T, device=dev)[None, :]
    rows = [val & (p >= j - 1) for j in range(1, K + 1)]
    soft = None
    if 'ti' in seqs[idxs[0]]:      # the target's own top-k next-token distribution at each generated position (draft indices, probabilities)
        k8 = seqs[idxs[0]]['ti'].shape[1]; si = torch.full((B, T, k8), -100, dtype=torch.long, device=dev); sp = torch.zeros(B, T, k8, device=dev)
        for b, i in enumerate(idxs):
            sq = seqs[i]; N = min(len(sq['ids']), Tmax + 2); n = N - 2; p0 = max(0, sq['n0'] - 2)      # head row p <-> target row p + 1 = soft row p + 2 - n0
            g = n - p0
            if g <= 0: continue
            di = t2d[sq['ti'][p0 + 2 - sq['n0']:p0 + 2 - sq['n0'] + g].long()]; pv = torch.softmax(sq['tv'][p0 + 2 - sq['n0']:p0 + 2 - sq['n0'] + g].float(), -1) * (di >= 0)
            si[b, p0:n] = di; sp[b, p0:n] = pv / pv.sum(-1, keepdim=True).clamp(min=1e-9)
        soft = (si, sp)
    return tok, f3, lab, rows, soft


def objective(lg, y, soft_rows, kd):
    """(1 - kd) * CE(label) + kd * CE(target's top-k distribution). lg [n, NV]; soft_rows = (idx [n, k], prob [n, k]) or None."""
    hard = F.cross_entropy(lg, y)
    if soft_rows is None or kd <= 0: return hard, hard
    si, sp = soft_rows; lq = torch.log_softmax(lg, -1)
    soft = -(sp * lq.gather(1, si.clamp(min=0))).sum(-1).mean()
    return (1 - kd) * hard + kd * soft, hard


def run_batch(model, seqs, kind, idxs, Tmax, t2d, K, dev, long=None):
    """one batch through the model. kind 's': whole sequences up to Tmax rows, full attention. kind 'l' (long-context slices: `wc` context rows
    then the answer, every sequence with the same n0): the head sees only the newest long['win'] accepted keys, as in the engine past ~2.5K
    tokens of context, and the context rows are keys only. Returns (results per pass, labels, row masks, soft targets)."""
    if kind == 's':
        tok, f3, lab, rows, soft = collate(seqs, idxs, Tmax, t2d, K, dev); return model(tok, f3, K, rows), lab, rows, soft
    tok, f3, lab, rows, soft = collate(seqs, idxs, 10**9, t2d, K, dev); q0 = max(0, min(seqs[i]['n0'] for i in idxs) - 2 - K)
    return model(tok, f3, K, [r[:, q0:] for r in rows], win=int(long['win']), q0=q0), lab, rows, soft


def all_batches(seqs, max_tok, Tmax, shuffle, gen=None, long=None):
    """[(kind, indices)]: short sequences batched by length, long-context slices in groups of long['bs']; shuffled together."""
    si = [i for i, s in enumerate(seqs) if not s.get('long')]; li = [i for i, s in enumerate(seqs) if s.get('long')]
    out = [('s', [si[k] for k in b]) for b in batches([seqs[i] for i in si], max_tok, Tmax, False)] if si else []
    if li:
        li.sort(key=lambda i: len(seqs[i]['ids'])); bs = int(long['bs']); out += [('l', li[k:k + bs]) for k in range(0, len(li), bs)]
    if shuffle:
        perm = torch.randperm(len(out), generator=gen).tolist(); out = [out[i] for i in perm]
    return out


@torch.no_grad()
def evaluate(model, seqs, idx_batches, Tmax, t2d, K, dev, kd=0.0, w=0.8, long=None):
    """per pass: top-1 accuracy, top-2 coverage and mean NLL of the label over the counted rows; obj = the training objective.
    idx_batches: lists of indices (short sequences) or (kind, indices) pairs."""
    acc = [0.0] * K; a2 = [0.0] * K; nll = [0.0] * K; cnt = [0] * K; obj = 0.0; nb = 0; was = model.training; model.eval()
    for it in idx_batches:
        kind, idxs = it if isinstance(it, tuple) else ('s', it)
        res, lab, rows, soft = run_batch(model, seqs, kind, idxs, Tmax, t2d, K, dev, long)
        for j in range(K):
            y = lab[rows[j]]; lg = res[j][0]
            if y.numel() == 0: continue
            acc[j] += float((lg.argmax(-1) == y).sum()); a2[j] += float((lg.topk(2, -1).indices == y[:, None]).any(-1).sum())
            nll[j] += float(F.cross_entropy(lg, y, reduction='sum')); cnt[j] += y.numel()
            obj += (w ** j) * float(objective(lg, y, (soft[0][rows[j]], soft[1][rows[j]]) if soft is not None else None, kd)[0])
        nb += 1
    model.train(was)
    return dict(acc=[round(a / max(1, c), 4) for a, c in zip(acc, cnt)], top2=[round(a / max(1, c), 4) for a, c in zip(a2, cnt)],
                nll=[round(a / max(1, c), 4) for a, c in zip(nll, cnt)], obj=round(obj / max(1, nb), 4), rows=cnt[0])


def train(model, seqs, t2d, dev, K=6, Tmax=1408, max_tok=6000, lr=3e-5, w=0.8, budget_s=300.0, max_steps=10**9, val_frac=0.06, seed=0, log=None, eval_every=0, kd=0.0, keep_best=False, long=None):
    """time-boxed fine-tune. Loss = sum_j w^(j-1) * CE at pass j. Returns history; the model is updated in place.
    long = dict(win, bs): sequences marked 'long' are long-context slices trained under the head's recent-key window (run_batch); they are
    held out and evaluated separately ('long' entries of the history), and the kept checkpoint minimises short + long held-out objective."""
    import time
    g = torch.Generator().manual_seed(seed); va, tr = [], []
    for grp in ([i for i, s in enumerate(seqs) if not s.get('long')], [i for i, s in enumerate(seqs) if s.get('long')]):
        if not grp: continue
        pm = [grp[i] for i in torch.randperm(len(grp), generator=g).tolist()]; nv = max(2, int(len(grp) * val_frac)); va += pm[:nv]; tr += pm[nv:]
    vseq = [seqs[i] for i in va]; tseq = [seqs[i] for i in tr]
    vb = all_batches(vseq, max_tok, Tmax, False, long=long); vbs = [b for b in vb if b[0] == 's']; vbl = [b for b in vb if b[0] == 'l']
    def ev_all():
        r = evaluate(model, vseq, vbs, Tmax, t2d, K, dev, kd, w, long) if vbs else dict(obj=0.0)
        if vbl: r = dict(r, long=evaluate(model, vseq, vbl, Tmax, t2d, K, dev, kd, w, long)); r['obj_sum'] = round(r['obj'] + r['long']['obj'], 4)
        else: r['obj_sum'] = r['obj']
        return r
    hist = dict(val_before=ev_all(), steps=0, loss=[], steps_long=0)
    best = (hist['val_before']['obj_sum'], None, 0)          # (objective on the held-out sequences, parameters, step); None = the starting head
    if log: log(dict(ft='val_before', **hist['val_before']))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    t0 = time.time(); step = 0; done = False; ep = 0
    while not done:
        for kind, idxs in all_batches(tseq, max_tok, Tmax, True, g, long):
            el = time.time() - t0
            if el > budget_s or step >= max_steps: done = True; break
            for gp in opt.param_groups: gp['lr'] = lr * min(1.0, (step + 1) / 30) * (0.5 * (1 + math.cos(math.pi * min(1.0, el / budget_s))) * 0.9 + 0.1)
            res, lab, rows, soft = run_batch(model, tseq, kind, idxs, Tmax, t2d, K, dev, long); loss = 0.0; parts = []
            for j in range(K):
                y = lab[rows[j]]
                if y.numel() == 0: continue
                lj, hj = objective(res[j][0], y, (soft[0][rows[j]], soft[1][rows[j]]) if soft is not None else None, kd)
                loss = loss + (w ** j) * lj; parts.append(round(float(hj.detach()), 4))
            if not parts: continue
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 0.5); opt.step(); step += 1; hist['steps_long'] += int(kind == 'l')
            del res, loss
            if step % 25 == 0:
                hist['loss'].append([step, round(el, 1), parts])
                if log: log(dict(ft='step', step=step, secs=round(el, 1), kind=kind, ce_by_pass=parts, rows=int(rows[0].sum())))
            if eval_every and step % eval_every == 0:
                ev = ev_all()
                if log: log(dict(ft='val', step=step, **ev))
                if keep_best and ev['obj_sum'] < best[0]: best = (ev['obj_sum'], [p.detach().clone() for p in params], step)
        ep += 1
    hist['steps'] = step; hist['epochs'] = ep; hist['train_s'] = round(time.time() - t0, 1)
    if keep_best:
        ev = ev_all()
        if ev['obj_sum'] >= best[0] and best[1] is not None:
            with torch.no_grad():
                for p, q in zip(params, best[1]): p.copy_(q)
        elif ev['obj_sum'] < best[0]: best = (ev['obj_sum'], None, step)
        hist['best_step'] = best[2]; hist['kept_start'] = bool(best[2] == 0)
    hist['val_after'] = ev_all()
    if log: log(dict(ft='val_after', steps=step, **hist['val_after']))
    return hist
