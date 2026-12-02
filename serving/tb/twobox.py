"""Two-machine speculative decoding for Qwen3-8B (greedy, exact up to bf16 near-ties).

  verifier (device dv): BF16 weights, full per-user paged KV, checks K drafts + 1 bonus per user per round.
  drafter  (device dd): compressed weights (NVFP4 W4A4 / FP8 W8A8), per-user cache = 4 sinks + ring of the last N committed
                        positions (the VERIFIER's K/V, streamed after every round) + K slots for its own draft K/V.
  Per round the drafter sends K token ids per user; the verifier returns the accepted tokens and their K/V (147 KB/token).
  Users are split into two groups that ping-pong: the drafter drafts one group while the verifier checks the other.
Drafter steps are CUDA graphs (one per draft index j: fixed attention length SINKS+N+j+1, no masks)."""
import math, time
import numpy as np
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
SINKS = 4
PG = 16          # verifier KV page size


# ----------------------------------------------------------------------------------------------- small ops
def rope_cache(D, theta, max_pos, yarn=None, orig=32768):
    """identical to compress.rope_cache / selfspec (YaRN attention factor folded into cos and sin)."""
    pf = theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D); inv = 1.0 / pf; af = 1.0
    if yarn:
        corr = lambda rot: D * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
        lo, hi = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), D - 1)
        if lo == hi: hi += 0.001
        ramp = ((torch.arange(D // 2, dtype=torch.float32) - lo) / (hi - lo)).clamp(0, 1)
        inv = (1.0 / (yarn * pf)) * ramp + inv * (1 - ramp); af = 0.1 * math.log(yarn) + 1.0
    ang = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    return torch.cat([ang.cos() * af, ang.sin() * af], -1)


def rmsnorm(x, w, eps):
    xf = x.float(); return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rope(x, pos, cs):
    D = x.shape[-1]; c = cs[pos]; cos, sin = c[:, None, :D // 2], c[:, None, D // 2:]
    xf = x.float(); a, b = xf[..., :D // 2], xf[..., D // 2:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(x.dtype)


# ----------------------------------------------------------------------------------------------- weights
def fake_nvfp4(W):
    """CPU reference of NVFP4 (E2M1 values, block 16, E4M3 block scales, fp32 tensor scale)."""
    Wf = W.float(); R, C = Wf.shape
    ts = (Wf.abs().amax() / (6 * 448)).clamp(min=1e-12)
    g = Wf.reshape(-1, 16)
    sb = (g.abs().amax(1) / 6 / ts).clamp(max=448).to(torch.float8_e4m3fn).float() * ts
    safe = torch.where(sb > 0, sb, torch.ones_like(sb))[:, None]
    a = (g / safe).abs().clamp(max=6.0)
    step = torch.where(a < 2, torch.full_like(a, 0.5), torch.where(a < 4, torch.ones_like(a), torch.full_like(a, 2.0)))
    q = torch.sign(g) * torch.round(a / step) * step
    return (q * safe).reshape(R, C).to(W.dtype)


FP4_LUT = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


def nvfp4_quant(x, gs):
    """x [..., D] -> (packed uint8 [..., D//2] (element 2i in the low nibble), E4M3 block scales [..., D//16]).
    value = e2m1 * block_scale * gs; gs broadcastable to x[..., :1] (per-tensor/per-layer global scale).
    Rounding = floor(a/step + 0.5) (same as the Triton writer)."""
    xf = x.float(); sh = xf.shape; D = sh[-1]
    g = xf.reshape(*sh[:-1], D // 16, 16); gs_ = gs.float()[..., None]
    sb = (g.abs().amax(-1, keepdim=True) / 6 / gs_).clamp(max=448).to(torch.float8_e4m3fn)
    sc = sb.float() * gs_
    a = torch.where(sc > 0, g.abs() / torch.where(sc > 0, sc, torch.ones_like(sc)), torch.zeros_like(g)).clamp(max=6.0)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    qv = torch.floor(a / step + 0.5) * step
    code = torch.where(qv < 2, 2 * qv, torch.where(qv <= 4, qv + 2, torch.full_like(qv, 7.0))).to(torch.uint8)
    code = (code + (g < 0).to(torch.uint8) * 8).reshape(*sh[:-1], D)
    return code[..., 0::2] | (code[..., 1::2] << 4), sb.reshape(*sh[:-1], D // 16)


def nvfp4_dequant(packed, sf, gs):
    lo, hi = packed & 15, packed >> 4
    code = torch.stack([lo, hi], -1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).long()
    v = FP4_LUT.to(packed.device)[code & 7] * torch.where((code & 8) > 0, -1.0, 1.0)
    return v * sf.float().repeat_interleave(16, -1) * gs.float()


def fake_fp8_tensor(W):
    s = (W.float().abs().amax() / 448).clamp(min=1e-12)
    return ((W.float() / s).to(torch.float8_e4m3fn).float() * s).to(W.dtype)


def fake_fp8_rows(W):
    s = (W.float().abs().amax(1, keepdim=True) / 448).clamp(min=1e-12)
    return ((W.float() / s).to(torch.float8_e4m3fn).float() * s).to(W.dtype)


W4A16_BACKENDS = ['cudnn', 'cute-dsl']
FP4_BACKEND = 'cutlass'
AUTOTUNE = False
SPCAL = None      # dict key -> list of |x| quantiles (TEAL thresholds) recorded during the verifier prefill
SPARS = 0.5       # TEAL target: fraction of each linear's inputs zeroed
SPTHR = False     # build NVFP4/FP8 drafter linears with TEAL thresholds (skip near-zero inputs)
SPSTAT = None     # dict key -> [per-token active fraction, union-over-users active fraction] (eager measurement)
PRECODES = None   # dict key -> (wq, wsf, global scale) from GPTQ; used by NVFP4 Lin instead of fp4_quantize
CALIB = None      # dict key -> running max |x| (device tensor) while the BF16 verifier prefills; drafter scales come from it


DFL_LAYERS = (1, 9, 17, 25, 33)   # target layers whose outputs feed the DFlash proposer
TOPK_BLK = 128           # block size of warp_topk's two-level top-k (the Qwen3 vocabulary 151,936 = 128 x 1,187)
LIN_MINROWS = 0          # set from req['min_rows'] (run_gpu); 0 = off
LIN_PADS = [0]           # number of padded calls (evidence that the switch is on)


class Lin:
    """y = x W^T. 'bf16'; 'nvfp4' W4A4 (FlashInfer mm_fp4, dynamic per-tensor activation scale); 'fp8' W8A8 rowwise
    (torch._scaled_mm, per-channel weight + per-token activation scales). CPU: weights fake-quantized, activations exact."""
    def __init__(self, W, fmt, key=None, headroom=1.25):
        self.fmt, self.N, self.key = fmt, W.shape[0], key
        self.thr = None
        if SPTHR and SPCAL and key in SPCAL and key != ('lm',):
            self.thr = torch.tensor(float(np.mean([float(v) for v in SPCAL[key]])), device=W.device, dtype=W.dtype)
        self.fast = W.device.type == 'cuda' and fmt != 'bf16'
        amax = CALIB.get(key) if (CALIB and key in CALIB) else None
        self.static = amax is not None
        if not self.fast:
            self.w = {'bf16': lambda w: w, 'nvfp4': fake_nvfp4, 'w4a16': fake_nvfp4, 'fp8': fake_fp8_rows, 'fp8t': fake_fp8_tensor, 'fp8r': fake_fp8_rows}[fmt](W)
        elif fmt == 'fp8r':     # per-row FP8 weights; fast tensor-wise FP8 GEMM, row scales applied after (one small multiply)
            sr = (W.float().abs().amax(1) / 448).clamp(min=1e-12)
            self.w8 = (W.float() / sr[:, None]).to(torch.float8_e4m3fn); self.srow = sr.to(BF16); self.one = torch.ones((), device=W.device)
            a = amax.float().to(W.device) if self.static else torch.tensor(64.0, device=W.device)
            self.sa = (headroom * a / 448).reshape(()).float(); self.inv = (1.0 / self.sa)
        elif fmt == 'fp8t':
            st = (W.float().abs().amax() / 448).clamp(min=1e-12)
            self.w8 = (W.float() / st).to(torch.float8_e4m3fn); self.sw = st.reshape(()).float()
            a = amax.float().to(W.device) if self.static else torch.tensor(64.0, device=W.device)
            self.sa = (headroom * a / 448).reshape(()).float(); self.inv = (1.0 / self.sa)
        elif fmt == 'w4a16':
            import flashinfer
            gs = ((448 * 6) / W.float().abs().amax()).reshape(1).float()
            wq, wsf = flashinfer.fp4_quantize(W.contiguous(), gs, 16, False, True)
            x = torch.randn(64, W.shape[1], device=W.device, dtype=W.dtype)      # check against the exact NVFP4 math once
            ref = F.linear(x.float(), fake_nvfp4(W).float()); errs = {}
            for be in W4A16_BACKENDS:
                try:
                    self.be = be
                    self.b, self.sf, self.alpha = flashinfer.prepare_bf16_fp4_weights(wq.view(torch.uint8), wsf, (1.0 / gs).float(), backend=be)
                    got = self(x).float(); err = float((got - ref).norm() / ref.norm())
                    if err <= 0.05: break      # both backends agree; the residual is my reference's FP8-scale rounding
                    errs[be] = f'rel err {err:.4f}'
                except Exception as e:
                    errs[be] = repr(e)[:200]
            else:
                raise RuntimeError(f'w4a16 failed for {key}: {errs}')
        elif fmt == 'nvfp4':
            import flashinfer
            if PRECODES is not None and key in PRECODES:
                self.wq, self.wsf, self.gs = [t.to(W.device) for t in PRECODES[key]]
            else:
                self.gs = ((448 * 6) / W.float().abs().amax()).reshape(1)
                self.wq, self.wsf = flashinfer.fp4_quantize(W.contiguous(), self.gs, 16, False, True)
            if self.static:
                self.gx = ((448 * 6) / (headroom * amax.float().to(W.device))).reshape(1).float()
                self.inv_gx = (1.0 / self.gx).float()
                self.alpha = (1.0 / (self.gx * self.gs)).float().reshape(1)
        else:
            s = (W.float().abs().amax(1) / 448).clamp(min=1e-12)
            self.w8 = (W.float() / s[:, None]).to(torch.float8_e4m3fn)
            self.sw = s.reshape(1, -1).contiguous()
            if self.static:
                self.sa = float(headroom * amax.float().item() / 448); self.inv = 1.0 / self.sa; self.sx = {}

    # ---- NVFP4 fused-quantization helpers: produce (x_fp4, x_sf) for this layer's GEMM, then mm_q
    def quant_norm(self, h, w, eps):
        import flashinfer
        return flashinfer.rmsnorm_fp4quant(h, w, global_scale=self.inv_gx, eps=eps, is_sf_swizzled_layout=True)

    def quant_add_norm(self, a, h, w, eps):
        import flashinfer
        return flashinfer.add_rmsnorm_fp4quant(a, h, w, global_scale=self.inv_gx, eps=eps, is_sf_swizzled_layout=True)

    def quant_silu(self, gu):
        import flashinfer
        return flashinfer.silu_and_mul_nvfp4_quantize(gu, self.gx)

    def mm_q(self, xq, xsf):
        import flashinfer
        if xq.dtype != torch.uint8: xq = xq.view(torch.uint8)       # fused kernels emit float4_e2m1fn_x2 / float8 scales
        if xsf.dtype != torch.uint8: xsf = xsf.view(torch.uint8)
        out = torch.empty(xq.shape[0], self.N, dtype=BF16, device=xq.device)
        flashinfer.mm_fp4(xq, self.wq.T, xsf, self.wsf.T, self.alpha, BF16, out, backend=FP4_BACKEND)
        return out

    def __call__(self, x):
        if CALIB is not None and self.key is not None:
            a = x.detach().abs().amax().float(); CALIB[self.key] = torch.maximum(CALIB[self.key], a) if self.key in CALIB else a
        if SPCAL is not None and self.key is not None:
            xs = x.detach()[::max(1, x.shape[0] // 1024)].abs().float().flatten()
            SPCAL.setdefault(self.key, []).append(xs.kthvalue(max(1, int(SPARS * xs.numel()))).values)
        if self.thr is not None:                   # TEAL: zero near-zero inputs (no kernel here can skip the weights)
            act = x.abs() >= self.thr
            if SPSTAT is not None:
                SPSTAT[self.key] = (float(act.float().mean()), float(act.any(0).float().mean()))
            x = x * act.to(x.dtype)
        if not self.fast: return F.linear(x, self.w)
        if self.fmt == 'fp8r':
            x8 = (x * self.inv).clamp_(-448, 448).to(torch.float8_e4m3fn)
            return torch._scaled_mm(x8, self.w8.t(), scale_a=self.sa, scale_b=self.one, out_dtype=x.dtype) * self.srow
        if self.fmt == 'fp8t':
            if x.shape[0] < LIN_MINROWS:     # the verifier's linears are 'fp8t' (run_gpu rebuilds it with static scales); see the note in the static branch below
                LIN_PADS[0] += 1; return self(F.pad(x, (0, 0, 0, LIN_MINROWS - x.shape[0])))[:x.shape[0]]
            if Q8FUSE and x.is_cuda:
                if getattr(self, 'inv_f', None) is None: self.inv_f = float(self.inv)
                x8 = q8_fused(x.contiguous(), self.inv_f)
            else: x8 = (x * self.inv).clamp_(-448, 448).to(torch.float8_e4m3fn)
            return torch._scaled_mm(x8, self.w8.t(), scale_a=self.sa, scale_b=self.sw, out_dtype=x.dtype)
        if self.fmt == 'w4a16':
            import flashinfer
            return flashinfer.mm_bf16_fp4(x.contiguous(), self.b, self.sf, self.alpha, backend=self.be, out_dtype=x.dtype)
        if self.fmt == 'nvfp4':
            import flashinfer
            if self.static: gx, alpha = self.gx, self.alpha
            else:
                gx = ((448 * 6) / x.abs().amax().float().clamp(min=1e-6)).reshape(1); alpha = 1.0 / (gx * self.gs)
            xq, xsf = flashinfer.fp4_quantize(x.contiguous(), gx, 16, False, True)
            if getattr(self, 'use_splitk', False) and x.shape[0] <= 32:      # ported FlashInfer split-K (exact, low-M)
                import splitk_fp4
                return splitk_fp4.mm_fp4_splitk_rowmajor(xq, self.wq, xsf, self.wsf, alpha, x.shape[0], self.N, 2)
            out = torch.empty(x.shape[0], self.N, dtype=x.dtype, device=x.device)
            flashinfer.mm_fp4(xq, self.wq.T, xsf, self.wsf.T, alpha, x.dtype, out, backend=FP4_BACKEND)
            return out
        if self.static:
            M = x.shape[0]
            if M < LIN_MINROWS:      # 2026-11-12 (diagq5/6): torch._scaled_mm FP8 rounds a row differently in calls of <= 16 rows than in calls of >= 17 rows (real activations, down GEMM:
                LIN_PADS[0] += 1     # 6-18 of 16K values); zero-padding the call to >= 17 rows gives the bits of the large call. Same variant for the plain step and the verify step.
                return self(F.pad(x, (0, 0, 0, LIN_MINROWS - M)))[:M]
            if M not in self.sx: self.sx[M] = torch.full((M, 1), self.sa, dtype=torch.float32, device=x.device)
            return torch._scaled_mm((x * self.inv).to(torch.float8_e4m3fn), self.w8.t(), scale_a=self.sx[M], scale_b=self.sw, out_dtype=x.dtype)
        sx = (x.abs().amax(1, keepdim=True).float() / 448).clamp(min=1e-12)
        return torch._scaled_mm((x.float() / sx).to(torch.float8_e4m3fn), self.w8.t(), scale_a=sx, scale_b=self.sw, out_dtype=x.dtype)


class Qwen3:
    def __init__(self, cfg, sd, dev, fmt, yarn, max_pos, dtype=BF16, par=(), vocab_keep=None):
        self.L, self.H, self.KVH = cfg['num_hidden_layers'], cfg['num_attention_heads'], cfg['num_key_value_heads']
        ff = fmt if callable(fmt) else (lambda key: fmt)
        self.par = set(par)
        self.D = cfg.get('head_dim') or cfg['hidden_size'] // self.H
        self.eps, self.dev, self.dt = cfg['rms_norm_eps'], dev, dtype
        g = lambda k: sd[k].to(dev, dtype)
        self.embed = g('model.embed_tokens.weight'); self.norm = g('model.norm.weight')
        Wlm = g('lm_head.weight') if 'lm_head.weight' in sd else self.embed
        self.vocab_map = None
        if vocab_keep is not None:       # drafter predicts only the kept tokens (argmax mapped back to real ids)
            self.vocab_map = torch.as_tensor(vocab_keep, device=dev, dtype=torch.long); Wlm = Wlm[self.vocab_map]
            if CALIB and ('lm',) in CALIB: CALIB[('lm', 'trim')] = CALIB[('lm',)]
        self.lm = Lin(Wlm, ff(('lm',)), ('lm',) if vocab_keep is None else ('lm', 'trim'))
        self.layers = []
        for i in range(self.L):
            p = f'model.layers.{i}.'
            self.layers.append(dict(
                ln1=g(p + 'input_layernorm.weight'), ln2=g(p + 'post_attention_layernorm.weight'),
                qn=g(p + 'self_attn.q_norm.weight'), kn=g(p + 'self_attn.k_norm.weight'),
                qkv=Lin(torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')]), ff((i, 'qkv')), (i, 'qkv')),
                o=Lin(g(p + 'self_attn.o_proj.weight'), ff((i, 'o')), (i, 'o')),
                gu=Lin(torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]), ff((i, 'gu')), (i, 'gu')),
                down=Lin(g(p + 'mlp.down_proj.weight'), ff((i, 'down')), (i, 'down'))))
            if i in self.par and dev.type == 'cuda':
                # attention || MLP: both read x = h / rms(h); fold the two norm weights into the weights and merge the GEMMs:
                #   [qkv | gate,up] = [Wqkv * ln1 ; Wgu * ln2] x      and      out = [Wo  Wdown] [attn ; act]
                L_ = self.layers[i]
                Wm = torch.cat([torch.cat([g(p + 'self_attn.q_proj.weight'), g(p + 'self_attn.k_proj.weight'), g(p + 'self_attn.v_proj.weight')]) * L_['ln1'][None, :],
                                torch.cat([g(p + 'mlp.gate_proj.weight'), g(p + 'mlp.up_proj.weight')]) * L_['ln2'][None, :]])
                L_['qkvgu'] = Lin(Wm, ff((i, 'qkv')), (i, 'qkvgu')); del Wm
                L_['odown'] = Lin(torch.cat([g(p + 'self_attn.o_proj.weight'), g(p + 'mlp.down_proj.weight')], 1), ff((i, 'o')), (i, 'odown'))
        self.cs = rope_cache(self.D, cfg.get('rope_theta', 1e6), max_pos, yarn).to(dev)
        self.ones = torch.ones(cfg['hidden_size'], dtype=dtype, device=dev)
        self.lm_bias = None     # logit bias from a folded linear correction of the lm-head input
        self.fused = False      # FlashInfer fused norm/rope/act path (GPU); set after validation
        self.triton = False     # + Triton q/k-norm/rope/cache-write kernel (GPU); set after validation
        self.fuse_quant = False # NVFP4: fused add+RMSNorm+FP4-quantize and SwiGLU+FP4-quantize (GPU); set after validation
        self.mlp_drop = set()   # layers whose MLP is skipped
        self.layer_drop = set() # layers skipped entirely (attention + MLP)
        self.attn_drop = set()  # layers whose attention is skipped (MLP reads rmsnorm(h, ln2) of the unchanged residual)

    def forward(self, ids, pos, attn, lm=True):
        """ids/pos [T] (device); attn: object with write(i, k, v), kv(i) -> (k_cache, v_cache, slots, 1/k_scale, 1/v_scale)
        and attend(i, q) -> [T, H, D]. Returns logits [T, V] or None."""
        if self.fused: return self.forward_fused(ids, pos, attn, lm)
        return self.forward_ref(ids, pos, attn, lm)

    def forward_fused(self, ids, pos, attn, lm=True):
        """~16-18 kernels per layer: rmsnorm, qkv, q/k rmsnorm, in-place rope, kv write+attention, o, add+rmsnorm, gu,
        silu*mul, down, add+rmsnorm (next layer's input norm fused into the residual add)."""
        import flashinfer
        T, H, KVH, D, eps = ids.shape[0], self.H, self.KVH, self.D, self.eps; HD, KD = H * D, KVH * D
        fi_rms, fi_arn, fi_silu = flashinfer.norm.rmsnorm, flashinfer.norm.fused_add_rmsnorm, flashinfer.activation.silu_and_mul
        mr = getattr(self, 'minrows', 0); tr = getattr(self, 'trace', None)      # trace: list collecting (name, tensor) of layers 0-3 (run_gpu diag_q)
        def tp(i_, nm_, t_):
            if tr is not None and i_ < 4: tr.append((f'L{i_}.{nm_}', t_.detach().float().clone()))
        if mr and T < mr:       # 2026-11-12: a FlashInfer row-wise kernel changes numerical variant between 16 and 18 rows (diagq2/3: the linears do not), so a plain step with
            Pd = mr - T         # <= 16 users and its 8-row verify step disagreed. Pad these calls to >= minrows rows so both take the same variant (verifier model only).
            def fi_rms(x_, w_, e_): return flashinfer.norm.rmsnorm(F.pad(x_, (0, 0, 0, Pd)), w_, e_)[:x_.shape[0]]
            def fi_silu(x_): return flashinfer.activation.silu_and_mul(F.pad(x_, (0, 0, 0, Pd)))[:x_.shape[0]]
            def fi_arn(a_, h_, w_, e_):
                ap = F.pad(a_, (0, 0, 0, Pd)); hp = F.pad(h_, (0, 0, 0, Pd)); flashinfer.norm.fused_add_rmsnorm(ap, hp, w_, e_); a_.copy_(ap[:T]); h_.copy_(hp[:T])
        h = F.embedding(ids, self.embed)
        fq = self.fuse_quant and self.layers[0]['qkv'].fmt == 'nvfp4' and self.layers[0]['qkv'].static
        def nw(j):              # input-norm weight of the next layer that is actually run
            while j < self.L and j in self.layer_drop: j += 1
            if j < self.L and j in self.attn_drop: return self.layers[j]['ln2']
            return (self.ones if j in self.par else self.layers[j]['ln1']) if j < self.L else self.norm
        assert not (self.attn_drop and fq) and not (self.attn_drop & self.par) and not (self.attn_drop & self.mlp_drop)
        x = (self.layers[0]['qkv'].quant_norm(h, self.layers[0]['ln1'], eps) if fq else fi_rms(h, nw(0), eps))
        for i, W in enumerate(self.layers):
            if i in self.layer_drop: continue
            if i in self.attn_drop:   # attention removed: x is already rmsnorm(h, ln2) -> MLP -> residual + next norm
                m = W['down'](fi_silu(W['gu'](x)))
                fi_arn(m, h, nw(i + 1), eps); x = m
                continue
            if CALIB is not None:     # block influence (1 - cos(h_in, h_out)) for whole-layer removal; sampled rows
                h_in = h[::max(1, T // 512)].float().clone()
            if CALIB is not None:     # calibration for a parallel drafter's merged GEMM input x = h / rms(h) (any model)
                hf = h.float(); a_ = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)).abs().amax(); del hf
                CALIB[(i, 'qkvgu')] = torch.maximum(CALIB[(i, 'qkvgu')], a_) if (i, 'qkvgu') in CALIB else a_
            if i in self.par and 'qkvgu' in W:
                y = W['qkvgu'](x); qkv = y[:, :HD + 2 * KD]
                kv = attn.kv(i); kc, vc, slots, ik, iv = kv[:5]; iq = kv[5] if len(kv) > 5 else None
                q = _get_qknr()(qkv, W['qn'], W['kn'], self.cs, pos, kc, vc, slots, ik, iv, H, KVH, D, eps, iq)
                act = fi_silu(y[:, HD + 2 * KD:].contiguous())
                out = W['odown'](torch.cat([attn.attend(i, q.view(T, H, D)).reshape(T, HD), act], 1))
                fi_arn(out, h, nw(i + 1), eps); x = out
                continue
            qkv = W['qkv'].mm_q(*x) if fq else W['qkv'](x)
            if not fq: tp(i, 'x_in', x); tp(i, 'qkv', qkv)
            if self.triton:           # one kernel: q/k norm + rope -> q, and K/V straight into the cache
                kv = attn.kv(i); kc, vc, slots, ik, iv = kv[:5]; iq = kv[5] if len(kv) > 5 else None
                q = _get_qknr()(qkv, W['qn'], W['kn'], self.cs, pos, kc, vc, slots, ik, iv, H, KVH, D, eps, iq)
            else:
                q = fi_rms(qkv[:, :HD].reshape(T * H, D), W['qn'], eps)
                k = fi_rms(qkv[:, HD:HD + KD].reshape(T * KVH, D), W['kn'], eps)
                flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(pos, q.view(T, HD), k.view(T, KD), D, self.cs, True)
                attn.write(i, k.view(T, KVH, D), qkv[:, HD + KD:].view(T, KVH, D))
            tp(i, 'q', q.reshape(T, -1)); ao_ = attn.attend(i, q.view(T, H, D)).reshape(T, HD); tp(i, 'attn', ao_)
            a = W['o'](ao_); del ao_; tp(i, 'o', a)       # del: prefill runs ~130K rows at once, temporaries must not outlive their use
            nxt_w = nw(i + 1)
            nxt_l = self.layers[i + 1]['qkv'] if i + 1 < self.L else self.lm
            if i in self.mlp_drop:                                              # MLP removed: residual + next norm only
                x = nxt_l.quant_add_norm(a, h, nxt_w, eps) if fq else (fi_arn(a, h, nxt_w, eps) or a)
                continue
            if fq:
                gu = W['gu'].mm_q(*W['gu'].quant_add_norm(a, h, W['ln2'], eps))
                m = W['down'].mm_q(*W['down'].quant_silu(gu))
                x = nxt_l.quant_add_norm(m, h, nxt_w, eps)
            else:
                fi_arn(a, h, W['ln2'], eps)              # h += a ; a = rmsnorm(h)
                if CALIB is not None: # attention importance (What Matters in Transformers): 1 - cos(h, h + attn(h))
                    ai = (1 - F.cosine_similarity(h_in, h[::max(1, T // 512)].float(), dim=-1)).mean()
                    CALIB[('ai', i)] = CALIB[('ai', i)] + ai if ('ai', i) in CALIB else ai
                tp(i, 'a_norm', a); tp(i, 'h_mid', h)
                g_ = W['gu'](a); tp(i, 'gu', g_); s_ = fi_silu(g_); del g_; tp(i, 'silu', s_); m = W['down'](s_); del s_; tp(i, 'down', m)
                fi_arn(m, h, nxt_w, eps); tp(i, 'x_next', m); tp(i, 'h_out', h)
                x = m
                fc_ = getattr(self, 'feat_cap', None)            # 2026-11-12: outputs of chosen layers for the DFlash proposer (dflash_tb)
                if fc_ is not None and i in fc_['layers']: fc_['out'].append(h[fc_['rows']].clone() if fc_.get('rows') is not None else h.clone())
            if CALIB is not None:
                h_out = h[::max(1, T // 512)].float()
                bi = (1 - F.cosine_similarity(h_in, h_out, dim=-1)).mean()
                CALIB[('bi', i)] = CALIB[('bi', i)] + bi if ('bi', i) in CALIB else bi
        self.last_x = x
        if not lm: return None
        y = self.lm.mm_q(*x) if fq else self.lm(x)
        return y + self.lm_bias if self.lm_bias is not None else y

    def forward_ref(self, ids, pos, attn, lm=True):
        T, H, KVH, D = ids.shape[0], self.H, self.KVH, self.D
        h = F.embedding(ids, self.embed)
        for i, W in enumerate(self.layers):
            if i in self.layer_drop: continue
            if i in self.attn_drop:
                g_, u_ = W['gu'](rmsnorm(h, W['ln2'], self.eps)).chunk(2, -1)
                h = h + W['down'](F.silu(g_) * u_); continue
            qkv = W['qkv'](rmsnorm(h, W['ln1'], self.eps))
            q = rope(rmsnorm(qkv[:, :H * D].reshape(T, H, D), W['qn'], self.eps), pos, self.cs)
            k = rope(rmsnorm(qkv[:, H * D:(H + KVH) * D].reshape(T, KVH, D), W['kn'], self.eps), pos, self.cs)
            v = qkv[:, (H + KVH) * D:].reshape(T, KVH, D)
            attn.write(i, k, v)
            a = W['o'](attn.attend(i, q).reshape(T, H * D))
            hm = h if i in self.par else h + a
            if i in self.mlp_drop: h = hm if i not in self.par else h + a; continue
            g_, u_ = W['gu'](rmsnorm(hm, W['ln2'], self.eps)).chunk(2, -1)
            h = h + a + W['down'](F.silu(g_) * u_)
        x = rmsnorm(h, self.norm, self.eps); self.last_x = x
        if not lm: return None
        y = self.lm(x)
        return y + self.lm_bias if self.lm_bias is not None else y


_QKNR = None
Q8FUSE = False           # 2026-11-12: FP8 linears quantize their input with ONE fused kernel (scale, clamp, convert) instead of three elementwise passes
_Q8K = None


def q8_fused(x, inv):
    """x [M, K] (bf16, contiguous) -> float8_e4m3fn [M, K] = clamp(x * inv, -448, 448), one kernel. Row-independent (elementwise)."""
    global _Q8K
    if _Q8K is None:
        import triton, triton.language as tl

        @triton.jit
        def k_q8(x, out, inv, n, BS: tl.constexpr):
            i = tl.program_id(0) * BS + tl.arange(0, BS); m = i < n
            v = tl.load(x + i, mask=m, other=0.0).to(tl.float32) * inv
            tl.store(out + i, tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float8e4nv), mask=m)
        _Q8K = k_q8
    out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device); n = x.numel()
    _Q8K[((n + 4095) // 4096,)](x, out, float(inv), n, BS=4096)
    return out


def _get_qknr():
    global _QKNR
    if _QKNR is not None: return _QKNR
    import triton, triton.language as tl

    @triton.jit
    def k_qknr(qkv, qn, kn, cs, pos, qout, kc, vc, slots, inv_k, inv_v, inv_q, eps, s_qkv, s_cs,
               H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr, FP8: tl.constexpr, QFP8: tl.constexpr):
        t = tl.program_id(0); h = tl.program_id(1); HALF: tl.constexpr = D // 2
        o = tl.arange(0, HALF)
        base = qkv + t * s_qkv + h * D
        x1 = tl.load(base + o).to(tl.float32); x2 = tl.load(base + HALF + o).to(tl.float32)
        slot = tl.load(slots + t)
        if h < H + KVH:
            r = tl.rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
            if h < H:
                w1 = tl.load(qn + o).to(tl.float32); w2 = tl.load(qn + HALF + o).to(tl.float32)
            else:
                w1 = tl.load(kn + o).to(tl.float32); w2 = tl.load(kn + HALF + o).to(tl.float32)
            # same roundings as the reference: normalized -> bf16, times weight -> bf16, rope in fp32 -> bf16
            n1 = ((x1 * r).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
            n2 = ((x2 * r).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
            p = tl.load(pos + t)
            c = tl.load(cs + p * s_cs + o); sn = tl.load(cs + p * s_cs + HALF + o)
            y1 = (n1 * c - n2 * sn).to(tl.bfloat16); y2 = (n2 * c + n1 * sn).to(tl.bfloat16)
            if h < H:
                qb = qout + (t * H + h) * D
                if QFP8:
                    u1 = tl.minimum(tl.maximum(y1.to(tl.float32) * inv_q, -448.0), 448.0)
                    u2 = tl.minimum(tl.maximum(y2.to(tl.float32) * inv_q, -448.0), 448.0)
                    tl.store(qb + o, u1.to(tl.float8e4nv)); tl.store(qb + HALF + o, u2.to(tl.float8e4nv))
                else:
                    tl.store(qb + o, y1); tl.store(qb + HALF + o, y2)
            else:
                kb = kc + (slot * KVH + (h - H)) * D
                if FP8:
                    z1 = tl.minimum(tl.maximum(y1.to(tl.float32) * inv_k, -448.0), 448.0)
                    z2 = tl.minimum(tl.maximum(y2.to(tl.float32) * inv_k, -448.0), 448.0)
                    tl.store(kb + o, z1.to(tl.float8e4nv)); tl.store(kb + HALF + o, z2.to(tl.float8e4nv))
                else:
                    tl.store(kb + o, y1); tl.store(kb + HALF + o, y2)
        else:
            vb = vc + (slot * KVH + (h - H - KVH)) * D
            if FP8:
                z1 = tl.minimum(tl.maximum(x1 * inv_v, -448.0), 448.0); z2 = tl.minimum(tl.maximum(x2 * inv_v, -448.0), 448.0)
                tl.store(vb + o, z1.to(tl.float8e4nv)); tl.store(vb + HALF + o, z2.to(tl.float8e4nv))
            else:
                tl.store(vb + o, x1.to(tl.bfloat16)); tl.store(vb + HALF + o, x2.to(tl.bfloat16))

    @triton.jit
    def _q4store(y, dst, sfdst, inv_g, D: tl.constexpr):
        yb = tl.reshape(y, (D // 16, 16))
        am = tl.max(tl.abs(yb), 1)
        sb = tl.minimum(am * inv_g / 6.0, 448.0).to(tl.float8e4nv).to(tl.float32)
        sc = sb[:, None]
        a = tl.where(sc > 0, tl.abs(yb) * inv_g / tl.where(sc > 0, sc, 1.0), 0.0)
        a = tl.minimum(a, 6.0)
        step = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
        qv = tl.floor(a / step + 0.5) * step
        code = tl.where(qv < 2.0, 2.0 * qv, tl.where(qv <= 4.0, qv + 2.0, 7.0)).to(tl.int32)
        code = code + tl.where(yb < 0, 8, 0)
        lo, hi = tl.split(tl.reshape(code, (D // 2, 2)))
        tl.store(dst + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8))
        tl.store(sfdst + tl.arange(0, D // 16), sb.to(tl.float8e4nv))

    @triton.jit
    def k_qknr4(qkv, qn, kn, cs, pos, qout, kp, ksf, vp, vsf, slots, inv_gk, inv_gv, inv_q, eps, s_qkv, s_cs,
                H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr, PG_: tl.constexpr, QFP8: tl.constexpr):
        t = tl.program_id(0); h = tl.program_id(1); HALF: tl.constexpr = D // 2
        o = tl.arange(0, D); oh = o % HALF; pt = (o + HALF) % D
        base = qkv + t * s_qkv + h * D
        x = tl.load(base + o).to(tl.float32); xp = tl.load(base + pt).to(tl.float32)
        slot = tl.load(slots + t); page = slot // PG_; off = slot % PG_
        if h < H + KVH:
            r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
            if h < H:
                w = tl.load(qn + o).to(tl.float32); wp = tl.load(qn + pt).to(tl.float32)
            else:
                w = tl.load(kn + o).to(tl.float32); wp = tl.load(kn + pt).to(tl.float32)
            n = ((x * r).to(tl.bfloat16).to(tl.float32) * w).to(tl.bfloat16).to(tl.float32)
            n_ = ((xp * r).to(tl.bfloat16).to(tl.float32) * wp).to(tl.bfloat16).to(tl.float32)
            p = tl.load(pos + t)
            c = tl.load(cs + p * s_cs + oh); sn = tl.load(cs + p * s_cs + HALF + oh)
            sg = tl.where(o < HALF, -1.0, 1.0)
            y = (n * c + sg * n_ * sn).to(tl.bfloat16).to(tl.float32)
            if h < H:
                qb = qout + (t * H + h) * D
                if QFP8:
                    tl.store(qb + o, tl.minimum(tl.maximum(y * inv_q, -448.0), 448.0).to(tl.float8e4nv))
                else:
                    tl.store(qb + o, y.to(tl.bfloat16))
            else:
                row = (page * KVH + (h - H)) * PG_ + off
                _q4store(y, kp + row * HALF, ksf + row * (D // 16), inv_gk, D)
        else:
            row = (page * KVH + (h - H - KVH)) * PG_ + off
            _q4store(x, vp + row * HALF, vsf + row * (D // 16), inv_gv, D)

    def run(qkv, qn, kn, cs, pos, kc, vc, slots, inv_k, inv_v, H, KVH, D, eps, inv_q=None):
        T = qkv.shape[0]; qf8 = inv_q is not None
        q = torch.empty(T, H, D, dtype=torch.float8_e4m3fn if qf8 else qkv.dtype, device=qkv.device)
        if isinstance(kc, tuple):        # NVFP4 drafter cache: (packed pages, block scales), HND pages of PG
            (kp, ksf), (vp, vsf) = kc, vc
            k_qknr4[(T, H + 2 * KVH)](qkv, qn, kn, cs, pos, q, kp, ksf, vp, vsf, slots, float(inv_k), float(inv_v), float(inv_q or 1.0),
                                      float(eps), qkv.stride(0), cs.stride(0), H=H, KVH=KVH, D=D, PG_=kp.shape[-2], QFP8=qf8, num_warps=1)
            return q
        k_qknr[(T, H + 2 * KVH)](qkv, qn, kn, cs, pos, q, kc, vc, slots, float(inv_k), float(inv_v), float(inv_q or 1.0), float(eps),
                                 qkv.stride(0), cs.stride(0), H=H, KVH=KVH, D=D, FP8=kc.dtype == torch.float8_e4m3fn, QFP8=qf8, num_warps=1)
        return q
    _QKNR = run
    return run


def fq8(x, inv):
    """bf16/fp32 -> fp8 e4m3 with scale 1/inv (saturating)."""
    return (x.float() * inv).clamp(-448, 448).to(torch.float8_e4m3fn)


class DraftAtt:
    """drafter attention for draft index j: own K/V into slot Wr+j, attend over sinks + ring + drafts 0..j."""
    def __init__(self, g, j): self.g, self.j = g, j

    def write(self, i, k, v):
        g, j = self.g, self.j
        if g.fp4: g.store4(i, k, v, g.slots_j[j]); return
        if g.fp8: k, v = fq8(k, 1.0 / g.ks[i]), fq8(v, 1.0 / g.vs[i])
        g.Kd[i][:, g.Wr + j] = k; g.Vd[i][:, g.Wr + j] = v

    def kv(self, i):
        g = self.g; KVH, D = g.m.KVH, g.m.D
        if g.fp4:
            r = ((g.Kd[i], g.Ksf[i]), (g.Vd[i], g.Vsf[i]), g.slots_j[self.j], 1.0 / g.ks[i], 1.0 / g.vs[i])
            return r + (1.0 / g.qs[i],) if g.q8 else r
        r = (g.Kd[i].view(-1, KVH, D), g.Vd[i].view(-1, KVH, D), g.slots_j[self.j], 1.0 / g.ks[i], 1.0 / g.vs[i])
        return r + (1.0 / g.qs[i],) if g.q8 else r

    def attend(self, i, q):
        g, j = self.g, self.j; m = g.m; KVH, D, G = m.KVH, m.D, m.H // m.KVH; t = g.Wr + j + 1
        if g.trt is not None: return g.trt_attend(i, q, j)
        if g.fp4:                 # reference: dequantize this user's pages, plain attention over the first t slots
            K = g.deq4(i, 'k')[:, :t].permute(0, 2, 1, 3); V = g.deq4(i, 'v')[:, :t].permute(0, 2, 1, 3)
            return F.scaled_dot_product_attention(q.reshape(g.Bg, KVH, G, D).float(), K, V).to(BF16 if q.dtype == torch.float8_e4m3fn else q.dtype).reshape(g.Bg, m.H, D)
        if g.fi is not None:
            kw = dict(k_scale=g.ks[i], v_scale=g.vs[i]) if g.fp8 else {}
            return g.fi[j][0].run(q, (g.Kd[i].view(-1, PG, KVH, D), g.Vd[i].view(-1, PG, KVH, D)), **kw)
        qq = q.reshape(g.Bg, KVH, G, D)
        kk = g.Kd[i][:, :t].permute(0, 2, 1, 3).float() * g.ks[i]; vv = g.Vd[i][:, :t].permute(0, 2, 1, 3).float() * g.vs[i]
        return F.scaled_dot_product_attention(qq.float(), kk, vv).to(q.dtype).reshape(g.Bg, m.H, D)


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def on_stream(s): return torch.cuda.stream(s) if s is not None else _null()


def on_dev(d):
    """FlashInfer custom ops launch on the CURRENT device, not the tensors' device -> always pin it."""
    return torch.cuda.device(d) if d.type == 'cuda' else _null()


# ----------------------------------------------------------------------------------------------- attention objects
def _ix8(t, ix):
    return t.view(torch.uint8)[ix].view(torch.float8_e4m3fn) if t.dtype == torch.float8_e4m3fn else t[ix]


class CacheAtt:
    """K/V into flat caches [slots, KVH, D] at `slots`; attend via fn(i, q) or causal SDPA over the slots just written."""
    def __init__(self, Kf, Vf, slots, fn, causal_from_cache=False, G=None, amax=None):
        self.Kf, self.Vf, self.slots, self.fn, self.causal, self.G, self.amax = Kf, Vf, slots, fn, causal_from_cache, G, amax

    def write(self, i, k, v):
        if self.Kf.dtype == torch.float8_e4m3fn:     # FP8 verifier cache, scale 1.0 (saturating)
            k8 = k.float().clamp(-448, 448).to(torch.float8_e4m3fn); v8 = v.float().clamp(-448, 448).to(torch.float8_e4m3fn)
            self.Kf[i].view(torch.uint8).index_copy_(0, self.slots, k8.view(torch.uint8)); self.Vf[i].view(torch.uint8).index_copy_(0, self.slots, v8.view(torch.uint8))
            return
        self.Kf[i].index_copy_(0, self.slots, k); self.Vf[i].index_copy_(0, self.slots, v)

    def kv(self, i): return self.Kf[i], self.Vf[i], self.slots, 1.0, 1.0

    def attend(self, i, q):
        if not self.causal:
            o = self.fn(i, q); d_ = getattr(getattr(self.fn, '__self__', None), 'dbg', None)
            if d_ is not None: d_.append(((q.view(torch.uint8) if q.dtype == torch.float8_e4m3fn else q).clone(), o.clone()))     # diagnostic: queries in, attention out
            return o
        if self.Kf.dtype == torch.float8_e4m3fn:     # index bytes (fp8 indexing is not implemented everywhere)
            k = self.Kf[i].view(torch.uint8)[self.slots].view(torch.float8_e4m3fn).to(q.dtype)
            v = self.Vf[i].view(torch.uint8)[self.slots].view(torch.float8_e4m3fn).to(q.dtype)
        else:
            k = self.Kf[i][self.slots]; v = self.Vf[i][self.slots]
        if self.amax is not None:
            a = torch.stack([k.abs().amax().float(), v.abs().amax().float(), q.abs().amax().float()])
            self.amax[i] = torch.maximum(self.amax[i], a) if i in self.amax else a
        kk = k.repeat_interleave(self.G, 1).transpose(0, 1)[None]; vv = v.repeat_interleave(self.G, 1).transpose(0, 1)[None]
        if q.device.type == 'cuda':
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kk, vv, is_causal=True)
        else:
            o = F.scaled_dot_product_attention(q.transpose(0, 1)[None].float(), kk.float(), vv.float(), is_causal=True).to(q.dtype)
        return o[0].transpose(0, 1)


# ----------------------------------------------------------------------------------------------- verifier
class Verifier:
    """U users x S slots of paged KV (page PG; user u owns pages [u*S/PG, (u+1)*S/PG)). P[u] = committed positions."""
    def __init__(self, m, U, S, kv='bf16'):
        assert S % PG == 0
        self.m, self.U, self.S = m, U, S
        L, KVH, D = m.L, m.KVH, m.D
        self.kv8 = kv == 'fp8'; self.trt_mode = None
        self.Kc = torch.zeros(L, U * S // PG, PG, KVH, D, dtype=torch.float8_e4m3fn if self.kv8 else m.dt, device=m.dev)
        self.Vc = torch.zeros_like(self.Kc)
        self.P = np.zeros(U, dtype=np.int64)
        self.kv_amax = {}            # layer -> [max|k|, max|v|] seen in prefill (drafter FP8 window scales)
        self.fi = None; self.backend = 'fi'
        if m.dev.type == 'cuda':
            import flashinfer
            self.ws = torch.zeros(512 * 2 ** 20, dtype=torch.uint8, device=m.dev)
            self.tws = torch.zeros(256 * 2 ** 20, dtype=torch.uint8, device=m.dev)
            self.fi = flashinfer.BatchDecodeWithPagedKVCacheWrapper(self.ws, 'NHD', use_tensor_cores=True)

    def flat(self, t): return t.view(self.m.L, -1, self.m.KVH, self.m.D)

    def _plan(self, users, q):
        n = self.P[users] + q; npg = (n + PG - 1) // PG
        self.q = q
        if self.fi is None:
            self.lists = [(u * self.S + np.arange(k)) for u, k in zip(users, n)]; return
        if self.backend == 'trtllm':      # TRT-LLM-gen decode kernel (spec-decode q_len_per_req), block tables
            mp = int(npg.max()); dev = self.m.dev
            self.bt = torch.from_numpy((np.asarray(users)[:, None] * (self.S // PG) + np.arange(mp)[None]).astype(np.int32)).to(dev)
            self.sl = torch.from_numpy(n.astype(np.int32)).to(dev); self.maxlen = int(n.max()); self.bt3 = None
            bs = getattr(self, 'bs_frac', None)
            if bs:      # 2026-11-11 block-sparse timing probe (FlashInfer >= 0.7.4): per-KV-head page lists = all pages of the last bs_recent tokens + a random fraction bs of the older pages
                key = (tuple(int(u) for u in users), int(q), float(bs)); c_ = getattr(self, '_bs_cache', None)
                if c_ is None: c_ = self._bs_cache = {}
                if key not in c_:
                    KVH = self.m.KVH; rng = np.random.default_rng(0); rp = getattr(self, 'bs_recent', 1024) // PG + 1
                    bt3 = np.zeros((KVH, len(users), mp), np.int32); sl2 = np.zeros((KVH, len(users)), np.int32)
                    for bi, (u, k, nn) in enumerate(zip(users, npg, n)):
                        old = max(int(k) - rp, 0)
                        for h in range(KVH):
                            keep = np.sort(rng.choice(old, int(round(bs * old)), replace=False)) if bs < 1 else np.arange(old)
                            pg = np.concatenate([keep, np.arange(old, int(k))])
                            bt3[h, bi, :len(pg)] = int(u) * (self.S // PG) + pg; sl2[h, bi] = (len(pg) - 1) * PG + (int(nn) - (int(k) - 1) * PG)
                    c_[key] = (torch.from_numpy(bt3).to(dev).contiguous(), torch.from_numpy(sl2).to(dev).contiguous(), int(sl2.max()))
                self.bt3, self.sl2, self.maxlen3 = c_[key]
            v = getattr(self, 'vsp', None); self._v = None
            if v is not None and not bs:      # static per-(layer, KV head) page lists (build_vsp): only the surviving lengths change per step
                us = np.asarray(users); sl = (v['k'][us] + npg - v['old'][us] - 1) * PG + (n - (npg - 1) * PG)
                self._v = (None if len(us) == self.U and (us == np.arange(self.U)).all() else torch.from_numpy(us.astype(np.int64)).to(dev),
                           torch.from_numpy(np.broadcast_to(sl.astype(np.int32), (self.m.KVH, len(us))).copy()).to(dev), int(sl.max()))
            return

        indptr = np.zeros(len(users) + 1, dtype=np.int32); indptr[1:] = np.cumsum(npg)
        idx = np.concatenate([u * (self.S // PG) + np.arange(k) for u, k in zip(users, npg)]).astype(np.int32)
        last = (n - (npg - 1) * PG).astype(np.int32)
        m = self.m
        self.fi.plan(torch.from_numpy(indptr), torch.from_numpy(idx), torch.from_numpy(last), m.H, m.KVH, m.D, PG,
                     q_data_type=m.dt, kv_data_type=self.Kc.dtype, q_len_per_req=q)

    def build_vsp(self, Sc, nP, f, plen, recent=1024):
        """2026-11-11 KVzip-sparse verifier (FlashInfer >= 0.7.4 block-sparse decode): each (layer, KV head) of user u reads only its top
        f share of the prompt pages older than the last `recent` prompt tokens (page score = best KVzip token score in the page; page 0
        always) plus every later page. Query-independent, so nothing is selected per step. NOT exact: a lossy KV read."""
        L, KVH = self.m.L, self.m.KVH; npu = self.S // PG; rows = []; ks = []; olds = []
        for u in range(self.U):
            S = Sc[u % nP]; Tp = min(int(plen[u % nP]), S.shape[-1]); old = max((Tp - recent) // PG, 1); k = max(int(round(f * old)), 1)
            Sp = S[..., :old * PG].float().reshape(L, KVH, old, PG).amax(-1); Sp[..., 0] = float('inf')
            keep = Sp.topk(k, -1).indices.sort(-1).values
            tail = torch.arange(old, npu, device=keep.device).expand(L, KVH, -1)
            rows.append(torch.cat([keep, tail], -1) + u * npu); ks.append(k); olds.append(old)
        W = max(r.shape[-1] for r in rows)
        bt3 = torch.stack([F.pad(r, (0, W - r.shape[-1])) for r in rows], 2).to(torch.int32).contiguous()      # [L, KVH, U, W]
        return dict(bt3=bt3, k=np.array(ks), old=np.array(olds), f=f)

    def _attend(self, i, q):
        rw = getattr(self, 'att_rows', None)           # 2026-11-11: split the q verify rows into kernel calls of <= rw rows (the decode kernel is bit-equal to a 1-row step only up to 8 rows)
        if rw and self.q > rw and self.backend == 'trtllm' and getattr(self, '_v', None) is None and getattr(self, 'bt3', None) is None:
            q0, sl = self.q, self.sl; n_ = q.shape[0] // q0; qv = q.view(n_, q0, *q.shape[1:]); outs = []
            try:
                for r in range(0, q0, rw):
                    c = min(rw, q0 - r); self.q = c; self.sl = (sl - (q0 - r - c)).contiguous()      # rows r..r+c-1 see the cache up to their own position
                    qc = qv[:, r:r + c]
                    qc = qc.view(torch.uint8).reshape(n_ * c, *q.shape[1:]).view(q.dtype) if q.dtype == torch.float8_e4m3fn else qc.reshape(n_ * c, *q.shape[1:])
                    outs.append(self._attend_u(i, qc).view(n_, c, *q.shape[1:]))
            finally: self.q, self.sl = q0, sl
            return torch.cat(outs, 1).reshape(n_ * q0, *q.shape[1:])
        return self._attend_u(i, q)

    def _attend_u(self, i, q):
        ck = getattr(self, 'att_chunk', None)          # 2026-11-10: run the decode kernel on sub-batches of ck users (kernel efficiency fell from 12 to 24 users)
        if ck and self.backend == 'trtllm' and self.fi is not None and self.bt.shape[0] > ck and self.bt.shape[0] * self.m.KVH > getattr(self, 'att_sms', 0):
            bt, sl, outs = self.bt, self.sl, []; bt3, sl2 = getattr(self, 'bt3', None), getattr(self, 'sl2', None)
            try:
                for a in range(0, bt.shape[0], ck):
                    self.bt, self.sl = bt[a:a + ck], sl[a:a + ck]
                    if bt3 is not None: self.bt3, self.sl2 = bt3[:, a:a + ck].contiguous(), sl2[:, a:a + ck].contiguous()
                    self._vr = (a, a + ck)
                    outs.append(self._attend1(i, q[a * self.q:(a + ck) * self.q]))
            finally: self.bt, self.sl, self.bt3, self.sl2 = bt, sl, bt3, sl2; self._vr = None
            return torch.cat(outs)
        return self._attend1(i, q)

    def _attend1(self, i, q):
        if self.backend == 'trtllm' and self.kv8 and getattr(self, 'qs', None) is not None:   # FP8 query + FP8 KV (fast E4M3 kernel)
            import flashinfer
            qs = self.qs[i]
            q8 = (q.float() / qs).clamp_(-448, 448).to(torch.float8_e4m3fn) if q.dtype != torch.float8_e4m3fn else q
            v_ = getattr(self, '_v', None)
            if v_ is not None:                              # static KVzip page lists of this layer
                T3 = self.vsp['bt3'][i]; sl2 = v_[1]; r_ = getattr(self, '_vr', None)
                if v_[0] is not None: T3 = T3.index_select(1, v_[0])
                if r_: T3, sl2 = T3[:, r_[0]:r_[1]], sl2[:, r_[0]:r_[1]]
                return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    q8.contiguous(), (self.Kc[i], self.Vc[i]), self.tws, T3.contiguous(), sl2.contiguous(), v_[2],
                    bmm1_scale=qs / math.sqrt(self.m.D), bmm2_scale=1.0, kv_layout='NHD', q_len_per_req=self.q, out_dtype=BF16, enable_block_sparse_attention=True)
            if getattr(self, 'bt3', None) is not None:      # per-KV-head sparse page lists
                return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    q8.contiguous(), (self.Kc[i], self.Vc[i]), self.tws, self.bt3, self.sl2, self.maxlen3,
                    bmm1_scale=qs / math.sqrt(self.m.D), bmm2_scale=1.0, kv_layout='NHD', q_len_per_req=self.q, out_dtype=BF16, enable_block_sparse_attention=True)
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q8.contiguous(), (self.Kc[i], self.Vc[i]), self.tws, self.bt, self.sl, self.maxlen,
                bmm1_scale=qs / math.sqrt(self.m.D), bmm2_scale=1.0, kv_layout='NHD', q_len_per_req=self.q, out_dtype=BF16, **(getattr(self, 'att_kw', None) or {}))
        if self.backend == 'trtllm':
            import flashinfer
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q.contiguous(), (self.Kc[i], self.Vc[i]), self.tws, self.bt, self.sl, self.maxlen,
                bmm1_scale=1.0 / math.sqrt(self.m.D), bmm2_scale=1.0, kv_layout='NHD', q_len_per_req=self.q,
                **({} if self.trt_mode in (None, 'plain') else dict(bf16q_fp8kv_transform_mode=self.trt_mode)))
        if self.fi is not None: return self.fi.run(q, (self.Kc[i], self.Vc[i]))
        m = self.m; G = m.H // m.KVH; out = torch.empty_like(q); Kf, Vf = self.flat(self.Kc)[i], self.flat(self.Vc)[i]
        for r, idx in enumerate(self.lists):
            qq = q[r * self.q:(r + 1) * self.q].float(); n = len(idx); ix = torch.from_numpy(idx)
            K = _ix8(Kf, ix).float().repeat_interleave(G, 1); V = _ix8(Vf, ix).float().repeat_interleave(G, 1)
            s = torch.einsum('thd,nhd->htn', qq, K) / math.sqrt(m.D)
            ok = torch.arange(n)[None, :] < (n - self.q + torch.arange(self.q) + 1)[:, None]
            out[r * self.q:(r + 1) * self.q] = torch.einsum('htn,nhd->thd', s.masked_fill(~ok[None], float('-inf')).softmax(-1), V).to(q.dtype)
        return out

    @torch.no_grad()
    def step(self, users, toks):
        """users: int array; toks [n, q] int64 at positions P..P+q-1. Writes KV, returns greedy next tokens [n, q] (np)."""
        with on_dev(self.m.dev): return self._step(users, toks)

    def _utab(self, name, dev):
        """uniform table [U * S], fixed per (user, absolute position), one per purpose (A: accept test, R: residual / direct draw) and per seed (self.crn)."""
        d = self.__dict__.setdefault('utabs', {}); key = (name, int(getattr(self, 'crn', None) or 1))
        if key not in d:
            g_ = torch.Generator(device=dev); g_.manual_seed({'A': 2000, 'R': 3000}[name] + key[1]); d[key] = torch.rand(len(self.P) * self.S, device=dev, generator=g_)
        return d[key]

    def _coin(self, slots, n, q, shape, dev):
        """uniform draw for each draft token, fixed per (user, absolute position) when self.crn is set (common random numbers: every config sees
        the same coin at the same place); otherwise the old sequential generator."""
        if getattr(self, 'crn', None):
            if getattr(self, 'crn_tab', None) is None or self.crn_seed != self.crn:
                g_ = torch.Generator(device=dev); g_.manual_seed(int(self.crn)); self.crn_seed = self.crn
                self.crn_tab = torch.rand(len(self.P) * self.S, device=dev, generator=g_)
            return self.crn_tab[slots.view(n, q)[:, 1:]]
        if getattr(self, 'soft_gen', None) is None: self.soft_gen = torch.Generator(device=dev); self.soft_gen.manual_seed(1234)
        return torch.rand(shape, device=dev, generator=self.soft_gen)

    def _step(self, users, toks):
        users = np.asarray(users); n, q = toks.shape; dev = self.m.dev
        q_real = q; pr_ = int(getattr(self, 'pad_rows', 0) or 0)
        if pr_ > q:                   # 2026-11-12 kernel-matched evaluation: run the call with >= pad_rows rows (extra rows repeat the last token and are discarded) so every
            toks = np.concatenate([toks, np.repeat(toks[:, -1:], pr_ - q, 1)], 1); q = pr_      # step uses NVIDIA's multi-row decode variant, the one a long verify call uses
        pos = (self.P[users][:, None] + np.arange(q)[None, :]).reshape(-1)
        slots = torch.from_numpy(np.repeat(users, q) * self.S + pos).to(dev)
        t0 = time.time(); self._plan(users, q); t1 = time.time()
        Kf, Vf = self.flat(self.Kc), self.flat(self.Vc)
        attn = CacheAtt(Kf, Vf, slots, self._attend)
        fcap = None
        if getattr(self, 'dfl_cap', False): fcap = self.m.feat_cap = dict(layers=set(DFL_LAYERS), out=[])
        logits = self.m.forward(torch.from_numpy(np.ascontiguousarray(toks).reshape(-1)).to(dev), torch.from_numpy(pos).to(dev), attn)
        if fcap is not None: self.m.feat_cap = None; self.last_feats = [f.view(n, q, -1)[:, :q_real] for f in fcap['out']]
        if q != q_real:               # drop the padded rows
            logits = logits.view(n, q, -1)[:, :q_real].reshape(n * q_real, -1); pos = pos.reshape(n, q)[:, :q_real].reshape(-1); slots = slots.view(n, q)[:, :q_real].reshape(-1)
            toks = toks[:, :q_real]; q = q_real
        if getattr(self, 'dbg', None) is not None: self.dbg_logits = logits.clone()
        self.samp_tau = None
        if getattr(self, 'samp', None):               # 2026-11-12 EXACT speculative sampling (q > 1) / verifier-only sampling (q == 1), same warped distribution
            T_, k_, pp_ = self.samp[:3]; ids, pw = warp_topk(logits, T_, k_, pp_); ids = ids.view(n, q, -1); pw = pw.view(n, q, -1)
            if getattr(self, 'gum', False):           # coupled (Gumbel-max) sampling: the verifier's own draw at every row; a draft is accepted iff it EQUALS that draw, so the
                # output is token-identical to verifier-only sampling with the same seed (q == 1 is exactly that reference)
                ur_ = torch.from_numpy(np.repeat(users, q).reshape(n, q).astype(np.int64)).to(dev); pp1 = torch.from_numpy((pos.reshape(n, q) + 1).astype(np.int64)).to(dev)
                out_ = ids.gather(-1, gumbel_pick(ids, pw, int(getattr(self, 'crn', None) or 1), ur_[..., None], pp1[..., None])[..., None])[..., 0]
                tau = torch.zeros(n, dtype=torch.long, device=dev)
                if q > 1:
                    eq_ = torch.from_numpy(np.ascontiguousarray(toks[:, 1:])).to(dev) == out_[:, :q - 1]; tau = torch.where(eq_.all(1), torch.full_like(tau, q - 1), (~eq_).int().argmax(1))
                m_ = torch.arange(q, device=dev)[None] <= tau[:, None]; pe_ = (pw * (ids == out_[..., None])).sum(-1).double(); pd_ = pw.double()
                c_ = torch.stack([m_.sum().double(), (m_ & (out_ == ids[..., 0])).sum().double(), (m_ * pd_[..., 0]).sum(), (m_ & (out_ == ids[..., 1])).sum().double(), (m_ * pd_[..., 1]).sum(),
                                  (m_ * pe_.clamp(min=1e-30).log()).sum(), (m_ * (pd_ * pd_.clamp(min=1e-30).log()).sum(-1)).sum()])
                self.cal = c_ if getattr(self, 'cal', None) is None else self.cal + c_
                t2 = time.time(); idx = out_.cpu().numpy(); self.tie_ok = None; self.sw_gap = None; self.margin = np.zeros((n, q), dtype=np.float32)
                self.timing = (t1 - t0, t2 - t1, time.time() - t2)
                return idx
            if getattr(self, 'samp_gen', None) is None: self.samp_gen = torch.Generator(device=dev); self.samp_gen.manual_seed(2000 + int(getattr(self, 'crn', None) or 1))
            eta = torch.rand((n, q), device=dev, generator=self.samp_gen); uR = torch.rand((n, q), device=dev, generator=self.samp_gen)     # fresh every call
            out_ = ids.gather(-1, pick_u(pw, uR)[..., None])[..., 0]             # direct draw from the verifier (last row / plain decoding)
            tau = torch.zeros(n, dtype=torch.long, device=dev)
            if q > 1:
                dr = torch.from_numpy(np.ascontiguousarray(toks[:, 1:])).to(dev); r_ = q - 1; kk = ids.shape[-1]
                qi = torch.zeros(n, r_, kk, dtype=torch.long, device=dev); qp = torch.zeros(n, r_, kk, dtype=pw.dtype, device=dev); ck = torch.zeros(n, r_, dtype=torch.bool, device=dev)
                cs = getattr(self, 'cmp_s', None)
                if cs is not None:
                    gqi, gqp, Lq = cs; kq = min(r_, gqi.shape[1]); qi[:, :kq] = gqi[:, :kq]; qp[:, :kq] = gqp[:, :kq]
                    ck[:, :kq] = torch.arange(kq, device=dev)[None] < torch.from_numpy(np.asarray(Lq)).to(dev)[:, None]
                if getattr(self, 'block', False): tau, y_ = spec_block_rows(ids[:, :r_], pw[:, :r_], dr, qi, qp, ck, eta, uR[:, :r_])
                else:
                    tk_, ac_ = spec_sample_rows(ids[:, :r_], pw[:, :r_], dr, qi, qp, ck, eta[:, :r_], uR[:, :r_])
                    tau = torch.where(ac_.all(1), torch.full_like(tau, r_), (~ac_).int().argmax(1)); y_ = tk_.gather(1, tau.clamp(max=r_ - 1)[:, None])[:, 0]
                y_ = torch.where(tau < r_, y_, out_[:, r_]); out_[:, :r_] = dr; out_.scatter_(1, tau[:, None], y_[:, None])        # rows <= tau now hold the emitted tokens
                self.samp_tau = tau.cpu().numpy()
            m_ = torch.arange(q, device=dev)[None] <= tau[:, None]; pe_ = (pw * (ids == out_[..., None])).sum(-1).double(); pd_ = pw.double()
            c_ = torch.stack([m_.sum().double(), (m_ & (out_ == ids[..., 0])).sum().double(), (m_ * pd_[..., 0]).sum(), (m_ & (out_ == ids[..., 1])).sum().double(), (m_ * pd_[..., 1]).sum(),
                              (m_ * pe_.clamp(min=1e-30).log()).sum(), (m_ * (pd_ * pd_.clamp(min=1e-30).log()).sum(-1)).sum()])
            self.cal = c_ if getattr(self, 'cal', None) is None else self.cal + c_      # calibration of emitted tokens against the verifier's own distribution
            t2 = time.time(); idx = out_.cpu().numpy(); self.tie_ok = None; self.sw_gap = None; self.margin = np.zeros((n, q), dtype=np.float32)
            self.timing = (t1 - t0, t2 - t1, time.time() - t2)
            return idx
        if getattr(self, 'fast', False):              # production path: tokens only (first-occurrence argmax); no margin diagnostic
            am = logits.argmax(-1); self.tie_ok = None
            if getattr(self, 'tie', False) and q > 1:      # draft i is ALSO a greedy token if its logit equals the row maximum (exact tie)
                lg = logits.view(n, q, -1)[:, :q - 1]; dr = torch.from_numpy(np.ascontiguousarray(toks[:, 1:])).to(dev)
                tie = lg.gather(2, dr[..., None])[..., 0] == lg.amax(-1)
                t2 = time.time(); self.tie_ok = tie.cpu().numpy()
            else: t2 = time.time()
            sT = getattr(self, 'soft', None); th_ = getattr(self, 'theta', None); dl_ = getattr(self, 'delta', None); self.sw_gap = None
            if getattr(self, 'look', None) and dl_ is None and th_ is None and not sT and not (getattr(self, 'ratio', None) if getattr(self, 'cmp_q', None) is not None else None): dl_ = -1.0     # look alone: enter the rule block
            rT = getattr(self, 'ratio', None) if getattr(self, 'cmp_q', None) is not None else None
            if (sT or rT or th_ is not None or dl_ is not None) and q > 1:
                # "second place sometimes" family (NOT exact for greedy or sampling). A draft that matches the verifier's top token is always
                # accepted; otherwise it is accepted if  soft=T: a coin flip with the verifier's softmax(T) probability of it succeeds;
                # theta: its verifier probability (T=1) is >= theta;  delta: its logit is within delta of the top logit (near-tie).
                lg = logits.view(n, q, -1)[:, :q - 1].float(); dr = torch.from_numpy(np.ascontiguousarray(toks[:, 1:])).to(dev)
                lx = lg.gather(2, dr[..., None])[..., 0]; gap = lg.amax(-1) - lx; p1 = (lx - lg.logsumexp(-1)).exp()
                ok_t = torch.zeros_like(gap, dtype=torch.bool)
                if sT:
                    pv = (lg / float(sT)).log_softmax(-1).gather(2, dr[..., None])[..., 0].exp()
                    ok_t |= self._coin(slots, n, q, pv.shape, dev) < pv
                if rT:        # speculative-sampling odds: a non-top draft is accepted w.p. min(1, p_verifier(x) / q_drafter(x)) at temperature rT (q = 1 where the drafter did not check the token)
                    gq, Lq = self.cmp_q; kq = min(q - 1, gq.shape[1]); qd = torch.ones_like(gap)
                    ck_ = torch.arange(kq, device=dev)[None] < torch.from_numpy(np.asarray(Lq)).to(dev)[:, None]
                    qd[:, :kq] = torch.where(ck_, gq[:, :kq].clamp(min=1e-6), qd[:, :kq])
                    pv = (lg / float(rT)).log_softmax(-1).gather(2, dr[..., None])[..., 0].exp()
                    ok_t |= self._coin(slots, n, q, pv.shape, dev) < (pv / qd).clamp(max=1.0)
                if th_ is not None: ok_t |= p1 >= float(th_)
                if dl_ is not None: ok_t |= gap <= float(dl_)
                lk_ = getattr(self, 'look', None)
                if lk_:       # 2026-11-12 lookahead-confirmed accept: a non-top draft within D logits of the top is accepted only if the verifier, GIVEN that draft, picks the next m drafts as its own top tokens
                    m_, D_ = int(lk_[0]), float(lk_[1]); mt = (gap == 0); cont = torch.zeros_like(mt)
                    if q - 1 > m_:
                        c_ = torch.ones_like(mt[:, :q - 1 - m_])
                        for k_ in range(1, m_ + 1): c_ &= mt[:, k_:q - 1 - m_ + k_]
                        cont[:, :q - 1 - m_] = c_
                    ok_t |= (gap <= D_) & cont
                ok_ = ok_t.cpu().numpy(); t2 = time.time(); self.sw_gap = (gap.cpu().numpy(), p1.cpu().numpy())
                self.tie_ok = ok_ if self.tie_ok is None else (self.tie_ok | ok_)
            idx = am.view(n, q).cpu().numpy(); self.margin = np.zeros((n, q), dtype=np.float32)
            self.timing = (t1 - t0, t2 - t1, time.time() - t2)
            return idx
        self.tie_ok = None; self.cmp_out = None
        if getattr(self, 'cmp_logits', None) is not None and q > 1:    # sampling-acceptance statistics (not timed runs)
            Kc_ = min(q - 1, self.cmp_logits.shape[1]); lv = logits.view(n, q, -1)[:, :Kc_].float(); ld = self.cmp_logits[:, :Kc_].float()
            dr = torch.from_numpy(np.ascontiguousarray(toks[:, 1:1 + Kc_])).to(dev); o_ = {}
            for T_ in getattr(self, 'cmp_T', (1.0, 0.7, 0.5, 0.3)):
                pv = (lv / T_).softmax(-1); pd = (ld / T_).softmax(-1)
                o_[T_] = (torch.minimum(pv, pd).sum(-1).cpu().numpy(), pv.gather(2, dr[..., None])[..., 0].cpu().numpy(), pd.gather(2, dr[..., None])[..., 0].cpu().numpy())
                del pv, pd
            self.cmp_out = o_; self.cmp_r2 = (lv.topk(2, -1).indices[..., 1] == dr).cpu().numpy()      # drafter token is the verifier's 2nd choice
        top = logits.float().topk(2, -1); t2 = time.time()
        idx = top.indices[:, 0].view(n, q).cpu().numpy()
        self.margin = (top.values[:, 0] - top.values[:, 1]).view(n, q).cpu().numpy()
        self.timing = (t1 - t0, t2 - t1, time.time() - t2)      # plan, launch (host), wait for GPU
        return idx

    @torch.no_grad()
    def prefill(self, u, ids):
        """positions 0..len(ids)-1 of user u (whole prompt, causal SDPA). Sets P[u] = len(ids)."""
        with on_dev(self.m.dev): self._prefill(u, ids)

    def _prefill(self, u, ids):
        m = self.m; n = len(ids); G = m.H // m.KVH; dev = m.dev
        slots = torch.arange(n, device=dev) + u * self.S
        Kf, Vf = self.flat(self.Kc), self.flat(self.Vc)
        att = CacheAtt(Kf, Vf, slots, None, causal_from_cache=True, G=G, amax=self.kv_amax)
        m.forward(torch.as_tensor(np.asarray(ids), device=dev), torch.arange(n, device=dev), att, lm=False)
        self.P[u] = n

    def copy_user(self, dst, src):
        n = int(self.P[src]); L, KVH, D = self.m.L, self.m.KVH, self.m.D
        for t in (self.Kc, self.Vc):
            v = t.view(L, self.U, self.S, KVH, D); v[:, dst, :n] = v[:, src, :n]
        self.P[dst] = n

    def gather(self, users, pos):
        """K/V of (users[i], pos[i]) -> two [L, n, KVH, D] tensors on the verifier's device."""
        ix = torch.from_numpy(np.asarray(users) * self.S + np.asarray(pos)).to(self.m.dev)
        if self.kv8:
            u8 = lambda t: self.flat(t).view(torch.uint8)[:, ix].view(torch.float8_e4m3fn)
            return u8(self.Kc), u8(self.Vc)
        return self.flat(self.Kc)[:, ix], self.flat(self.Vc)[:, ix]


# ----------------------------------------------------------------------------------------------- drafter
class DraftGroup:
    """Drafter state for one group of users on the drafter's device. Per-user cache: [sinks | ring of N committed | Kmax drafts]."""
    def __init__(self, m, users, N, Kmax, dkv='bf16', kv_amax=None, attn_backend='fi', q8=False, B=0, sel_fn=None, cq=0):
        # B > 0: per-user cache [sinks | B static KVzip slots | ring of N | drafts]; static slot s of KV head h holds the
        # K/V of that head's s-th selected older position (positions differ per head, RoPE is already in K, so the
        # standard paged kernel needs no mask: each head only reads its own entries)
        self.m, self.users, self.N, self.Kmax = m, np.asarray(users), N, Kmax
        self.B, self.sel_fn, self.cq = B, sel_fn, cq
        self.Bg = len(users); self.Wr = SINKS + B + N; T = -(-(self.Wr + Kmax + cq) // PG) * PG; self.T = T
        L, KVH, D, dev = m.L, m.KVH, m.D, m.dev
        self.fp8 = dkv == 'fp8'; self.fp4 = dkv == 'nvfp4'; kdt = torch.float8_e4m3fn if self.fp8 else m.dt
        if self.fp4:              # NVFP4 pages, HND: [L, pages, KVH, PG, D/2] codes + [L, pages, KVH, PG, D/16] E4M3 scales
            npg = self.Bg * T // PG
            self.Kd = torch.zeros(L, npg, KVH, PG, D // 2, dtype=torch.uint8, device=dev); self.Vd = torch.zeros_like(self.Kd)
            self.Ksf = torch.zeros(L, npg, KVH, PG, D // 16, dtype=torch.float8_e4m3fn, device=dev); self.Vsf = torch.zeros_like(self.Ksf)
        else:
            self.Kd = torch.zeros(L, self.Bg, T, KVH, D, dtype=kdt, device=dev); self.Vd = torch.zeros_like(self.Kd)
        # per-layer scales from the verifier's prefill: FP8 k_scale = max|k| / 448; NVFP4 global scale = max|k| / (6 * 448)
        div = 448.0 if self.fp8 else 6 * 448.0
        self.ks = [float(kv_amax[i][0]) / div if (self.fp8 or self.fp4) else 1.0 for i in range(L)]
        self.vs = [float(kv_amax[i][1]) / div if (self.fp8 or self.fp4) else 1.0 for i in range(L)]
        self.ksv = torch.tensor(self.ks, device=dev).view(L, 1, 1, 1); self.vsv = torch.tensor(self.vs, device=dev).view(L, 1, 1, 1)
        self.q8 = bool(q8 and (self.fp8 or self.fp4) and attn_backend == 'trtllm' and kv_amax and len(kv_amax[0]) > 2)
        self.qs = [float(kv_amax[i][2]) / 448 if self.q8 else 1.0 for i in range(L)]
        self.slots_j = [torch.arange(self.Bg, device=dev) * T + self.Wr + j for j in range(Kmax)]
        self.fi = None
        if dev.type == 'cuda' and not self.fp4:      # one FlashInfer decode plan per draft index j (fixed lengths -> graph-safe)
            import flashinfer
            self.fi = []
            for j in range(Kmax):
                n = self.Wr + j + 1; npg = -(-n // PG); Bg = self.Bg
                indptr = torch.arange(Bg + 1, dtype=torch.int32) * npg
                idx = (torch.arange(Bg, dtype=torch.int32)[:, None] * (T // PG) + torch.arange(npg, dtype=torch.int32)[None]).reshape(-1)
                last = torch.full((Bg,), n - (npg - 1) * PG, dtype=torch.int32)
                bufs = [indptr.to(dev), idx.to(dev), last.to(dev)]
                w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(torch.zeros(32 * 2 ** 20, dtype=torch.uint8, device=dev), 'NHD',
                        use_cuda_graph=True, use_tensor_cores=True, paged_kv_indptr_buffer=bufs[0], paged_kv_indices_buffer=bufs[1],
                        paged_kv_last_page_len_buffer=bufs[2])
                w.plan(indptr, idx, last, m.H, KVH, D, PG, q_data_type=m.dt, kv_data_type=kdt)
                self.fi.append((w, bufs))
        self.trt = None
        if dev.type == 'cuda' and attn_backend == 'trtllm':
            npg_max = T // PG
            self.trt_ws = torch.zeros(128 * 2 ** 20, dtype=torch.uint8, device=dev)
            self.trt_bt = (torch.arange(self.Bg, dtype=torch.int32, device=dev)[:, None] * npg_max + torch.arange(npg_max, dtype=torch.int32, device=dev)[None]).contiguous()
            self.trt_sl = [torch.full((self.Bg,), self.Wr + j + 1, dtype=torch.int32, device=dev) for j in range(Kmax)]
            self.trt = self._check_trt4() if self.fp4 else self._check_trt()
        self.tok = torch.zeros(self.Bg, dtype=torch.long, device=dev)
        self.pos0 = torch.zeros(self.Bg, dtype=torch.long, device=dev)
        if cq:                    # cascade: one pass checks cq tokens per user (last token + cq-1 proposals) at per-user offsets
            assert not self.fp4, 'cascade with NVFP4 KV not implemented'
            n = self.Bg * cq; pin = dev.type == 'cuda'
            self.mtok = torch.zeros(n, dtype=torch.long, device=dev); self.mpos = torch.zeros(n, dtype=torch.long, device=dev)
            self.mslots = torch.zeros(n, dtype=torch.long, device=dev); self.msl = torch.zeros(self.Bg, dtype=torch.int32, device=dev)
            self.mout = torch.zeros(self.Bg, cq, dtype=torch.long, device=dev); self.mmax = self.Wr + Kmax + cq
            self.h_in = torch.zeros(3, n, dtype=torch.long, pin_memory=pin); self.h_sl = torch.zeros(self.Bg, dtype=torch.int32, pin_memory=pin)
            self.h_out = torch.zeros(self.Bg, cq, dtype=torch.long, pin_memory=pin); self.mgraph = None
        self.out = torch.zeros(self.Bg, Kmax, dtype=torch.long, device=dev)
        cuda = dev.type == 'cuda'
        self.graphs = None
        self.stream = torch.cuda.Stream(dev) if cuda else None
        self.out_host = torch.zeros(self.Bg, Kmax, dtype=torch.long, pin_memory=cuda)
        self.conf = torch.ones(self.Bg, Kmax, dtype=torch.float32, device=dev)
        self.conf_host = torch.ones(self.Bg, Kmax, dtype=torch.float32, pin_memory=cuda)
        self.ev0 = self.ev1 = None

    def trt_attend(self, i, q, j, Kd=None, Vd=None, mode=None):
        import flashinfer
        m = self.m; KVH, D = m.KVH, m.D
        Kd = self.Kd[i] if Kd is None else Kd; Vd = self.Vd[i] if Vd is None else Vd
        q8 = q.dtype == torch.float8_e4m3fn
        kw = {} if (q8 or (mode or self.trt) in (None, 'plain')) else dict(bf16q_fp8kv_transform_mode=(mode or self.trt))
        if q8: kw['out_dtype'] = BF16
        if self.fp4:
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q.contiguous(), (self.Kd[i], self.Vd[i]), self.trt_ws, self.trt_bt, self.trt_sl[j], self.Wr + j + 1,
                bmm1_scale=(self.qs[i] if q8 else 1.0) * self.ks[i] / math.sqrt(D), bmm2_scale=self.vs[i], kv_layout='HND',
                kv_cache_sf=(self.Ksf[i], self.Vsf[i]), **({'out_dtype': BF16} if q8 else {}))
        return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            q.contiguous(), (Kd.view(-1, PG, KVH, D), Vd.view(-1, PG, KVH, D)), self.trt_ws, self.trt_bt, self.trt_sl[j], self.Wr + j + 1,
            bmm1_scale=(self.qs[i] if q8 else 1.0) * self.ks[i] / math.sqrt(D), bmm2_scale=self.vs[i], kv_layout='NHD', **kw)

    def store4(self, i, k, v, slots):
        """quantize k/v [n, KVH, D] of layer i (or all layers if i is None: [L, n, KVH, D]) into NVFP4 pages at flat slots [n]."""
        pg, off = slots // PG, slots % PG
        if i is None:
            gk = torch.tensor(self.ks, device=k.device).view(-1, 1, 1, 1); gv = torch.tensor(self.vs, device=k.device).view(-1, 1, 1, 1)
            pk, sk = nvfp4_quant(k, gk); pv, sv = nvfp4_quant(v, gv)
            self.Kd[:, pg, :, off] = pk.transpose(0, 1); self.Ksf[:, pg, :, off] = sk.transpose(0, 1)
            self.Vd[:, pg, :, off] = pv.transpose(0, 1); self.Vsf[:, pg, :, off] = sv.transpose(0, 1)
            return
        pk, sk = nvfp4_quant(k, torch.tensor(self.ks[i], device=k.device)); pv, sv = nvfp4_quant(v, torch.tensor(self.vs[i], device=k.device))
        self.Kd[i][pg, :, off] = pk; self.Ksf[i][pg, :, off] = sk; self.Vd[i][pg, :, off] = pv; self.Vsf[i][pg, :, off] = sv

    def deq4(self, i, which, P=None, S=None):
        """dequantized [Bg, T, KVH, D] of layer i from the NVFP4 pages."""
        P = (self.Kd[i] if which == 'k' else self.Vd[i]) if P is None else P
        S = (self.Ksf[i] if which == 'k' else self.Vsf[i]) if S is None else S
        g = self.ks[i] if which == 'k' else self.vs[i]
        d = nvfp4_dequant(P, S, torch.tensor(g, device=P.device))           # [pages, KVH, PG, D]
        return d.view(self.Bg, self.T // PG, self.m.KVH, PG, -1).permute(0, 1, 3, 2, 4).reshape(self.Bg, self.T, self.m.KVH, -1)

    def _check_trt4(self):
        """random K/V quantized to NVFP4: TRT-LLM-gen decode vs plain attention over the dequantized values (j=0).
        Also the Triton writer vs the torch quantizer. Returns 'nvfp4' or raises."""
        m = self.m; KVH, D, G, dev = m.KVH, m.D, m.H // m.KVH, m.dev; j = 0; n = self.Wr + 1
        Kr = (torch.randn(self.Bg, self.T, KVH, D, device=dev) * 2).to(m.dt); Vr = torch.randn(self.Bg, self.T, KVH, D, device=dev).to(m.dt)
        ks0, vs0 = self.ks[0], self.vs[0]
        self.ks[0] = float(Kr.float().abs().amax()) / (6 * 448); self.vs[0] = float(Vr.float().abs().amax()) / (6 * 448)
        info = {}
        try:
            slots = torch.arange(self.Bg * self.T, device=dev)
            self.store4(0, Kr.reshape(-1, KVH, D), Vr.reshape(-1, KVH, D), slots)
            K = self.deq4(0, 'k')[:, :n].permute(0, 2, 1, 3).repeat_interleave(G, 1); V = self.deq4(0, 'v')[:, :n].permute(0, 2, 1, 3).repeat_interleave(G, 1)
            q = torch.randn(self.Bg, m.H, D, device=dev, dtype=m.dt)
            ref = F.scaled_dot_product_attention(q.float()[:, :, None], K, V)[:, :, 0]
            got = self.trt_attend(0, q, j).float(); info['bf16q_err'] = round(float((got - ref).norm() / ref.norm()), 4)
            if self.q8:
                qs0 = float(q.float().abs().amax()) / 448; keep = self.qs[0]; self.qs[0] = qs0
                try:
                    got8 = self.trt_attend(0, (q.float() / qs0).clamp(-448, 448).to(torch.float8_e4m3fn), j).float()
                    self.q8_err = info['fp8q_err'] = round(float((got8 - ref).norm() / ref.norm()), 4)
                    if self.q8_err > 0.07: self.q8 = False
                finally:
                    self.qs[0] = keep
            if info['bf16q_err'] > 0.02 and not self.q8: raise RuntimeError(f'NVFP4 KV decode mismatch {info}')
            # Triton writer: same input row through k_qknr4 vs bf16 k_qknr + torch quantizer
            if getattr(m, 'triton', False):
                W = m.layers[0]; H = m.H; Tn = self.Bg
                qkv = (torch.randn(Tn, (H + 2 * KVH) * D, device=dev) * 3).to(m.dt); pos = torch.randint(0, 100000, (Tn,), device=dev)
                sl = torch.arange(Tn, device=dev) * self.T + self.Wr
                kc = torch.zeros(Tn * self.T, KVH, D, dtype=m.dt, device=dev); vc = torch.zeros_like(kc)
                _get_qknr()(qkv, W['qn'], W['kn'], m.cs, pos, kc, vc, sl, 1.0, 1.0, H, KVH, D, m.eps)
                Kt, Kst, Vt, Vst = [torch.zeros_like(x[0]) for x in (self.Kd, self.Ksf, self.Vd, self.Vsf)]
                _get_qknr()(qkv, W['qn'], W['kn'], m.cs, pos, (Kt, Kst), (Vt, Vst), sl, 1.0 / self.ks[0], 1.0 / self.vs[0], H, KVH, D, m.eps)
                pg, off = sl // PG, sl % PG
                pk, sk = nvfp4_quant(kc[sl], torch.tensor(self.ks[0], device=dev)); pv, sv = nvfp4_quant(vc[sl], torch.tensor(self.vs[0], device=dev))
                info['triton_k_bytes_eq'] = round(float((Kt[pg, :, off] == pk).float().mean()), 5)
                info['triton_v_bytes_eq'] = round(float((Vt[pg, :, off] == pv).float().mean()), 5)
                info['triton_sf_eq'] = round(float((Kst[pg, :, off].view(torch.uint8) == sk.view(torch.uint8)).float().mean()), 5)
                if min(info['triton_k_bytes_eq'], info['triton_v_bytes_eq'], info['triton_sf_eq']) < 0.99:
                    raise RuntimeError(f'NVFP4 Triton writer mismatch {info}')
            self.trt4_info = info
            return 'nvfp4'
        finally:
            self.ks[0], self.vs[0] = ks0, vs0
            self.Kd.zero_(); self.Vd.zero_(); self.Ksf.zero_(); self.Vsf.zero_()

    def _check_trt(self):
        """random K/V/q: TRT-LLM-gen decode vs the FlashInfer plan for j=0; returns the working mode or None."""
        m = self.m; KVH, D = m.KVH, m.D; j = 0
        Kr = (torch.randn(self.Bg, self.T, KVH, D, device=m.dev) * 2).to(self.Kd.dtype); Vr = torch.randn(self.Bg, self.T, KVH, D, device=m.dev).to(self.Kd.dtype)
        q = torch.randn(self.Bg, m.H, D, device=m.dev, dtype=m.dt)
        kw = dict(k_scale=1.0, v_scale=1.0) if self.fp8 else {}
        ref = self.fi[j][0].run(q, (Kr.view(-1, PG, KVH, D), Vr.view(-1, PG, KVH, D)), **kw).float()
        ks, vs = self.ks[0], self.vs[0]; self.ks[0] = self.vs[0] = 1.0
        errs = {}
        try:
            for mode in (['plain', 'separate_kv', 'k_only'] if self.fp8 else ['plain']):
                try:
                    got = self.trt_attend(0, q, j, Kr, Vr, mode).float(); e = float((got - ref).norm() / ref.norm())
                    if e < 0.02: break
                    errs[mode] = round(e, 4)
                except Exception as ex:
                    errs[mode] = repr(ex)[:160]
            else:
                self.trt_errors = errs; self.q8 = False; return None
            if mode is not None and self.q8:      # FP8 query path: q quantized per tensor, same reference
                qs0 = float(q.float().abs().amax()) / 448; self.qs[0], keep = qs0, self.qs[0]
                try:
                    got = self.trt_attend(0, (q.float() / qs0).clamp(-448, 448).to(torch.float8_e4m3fn), j, Kr, Vr, mode).float()
                    self.q8_err = round(float((got - ref).norm() / ref.norm()), 4)
                    if self.q8_err > 0.07: self.q8 = False      # random-data check; acceptance is the real test
                except Exception as ex:
                    self.q8_err = repr(ex)[:200]; self.q8 = False
                finally:
                    self.qs[0] = keep
                if not self.q8: self.qs = [1.0] * m.L
            return mode
        finally:
            self.ks[0], self.vs[0] = ks, vs

    def ring(self, pos):
        pos = np.asarray(pos); return np.where(pos < SINKS, pos, SINKS + self.B + (pos - SINKS) % self.N)

    @torch.no_grad()
    def dyn_init(self, Bp, R=4, decay=0.5, rows=1, prof=False):
        """2026-11-11 dynamic slots: keep a pool of Bp KVzip-ranked old tokens per (layer, KV head) and every R rounds re-pick the B slots the drafter
        reads as the pool tokens with the most attention mass (softmax over the pool) under the drafter's own first-pass queries (first `rows` rows of
        each user, decayed sum over refreshes). Pool K is kept as bf16 FP8-code values (exact), so scoring is one batched matmul with no cast."""
        m = self.m; dev = m.dev; assert self.fp8 and self.B > 0 and Bp >= self.B
        self.dyn = dict(Bp=Bp, R=R, decay=decay, rows=rows, n=0, nref=0, prof=prof)
        self.pK = torch.zeros(m.L, self.Bg, m.KVH, Bp, m.D, dtype=BF16, device=dev)
        self.pV = torch.zeros(m.L, self.Bg, m.KVH, Bp, m.D, dtype=torch.float8_e4m3fn, device=dev)
        self.pacc = torch.zeros(m.L * self.Bg * m.KVH, Bp, device=dev)
        self.poff = (torch.arange(m.L * self.Bg * m.KVH, device=dev) * Bp)[:, None]
        self.qlog = torch.zeros(m.L, self.Bg * self.cq, m.H, m.D, dtype=torch.float8_e4m3fn if self.q8 else m.dt, device=dev)
        self.dsc = torch.tensor([(self.qs[i] if self.q8 else 1.0) * self.ks[i] / math.sqrt(m.D) for i in range(m.L)], device=dev).view(m.L, 1, 1, 1).expand(m.L, self.Bg, m.KVH, 1).reshape(-1, 1, 1)

    def put_pool(self, b, u, pos, ver):
        """pos [L, KVH, Bp]: fill local user b's pool from verifier user u (same conversion as put_static)."""
        dev = self.m.dev; L, KVH = self.m.L, self.m.KVH
        Kf, Vf = ver.flat(ver.Kc), ver.flat(ver.Vc); ix = pos + int(u) * ver.S
        li = torch.arange(L, device=ix.device)[:, None, None]; hi = torch.arange(KVH, device=ix.device)[None, :, None]
        g8 = lambda t: (t.view(torch.uint8)[li, ix, hi].view(torch.float8_e4m3fn) if t.dtype == torch.float8_e4m3fn else t[li, ix, hi])
        Kx = g8(Kf); Vx = g8(Vf)                                                                  # [L, KVH, Bp, D]
        if self.stream is not None and Kx.device == dev:
            self.stream.wait_stream(torch.cuda.current_stream(dev)); Kx.record_stream(self.stream); Vx.record_stream(self.stream)
        with on_stream(self.stream):
            Kx = Kx.to(dev); Vx = Vx.to(dev)
            self.pK[:, b] = fq8(Kx, 1.0 / self.ksv).to(BF16); self.pV[:, b] = fq8(Vx, 1.0 / self.vsv); self.pacc.zero_()

    @torch.no_grad()
    def dyn_refresh(self):
        """call on the group's stream right after a cascade pass (qlog = that pass's queries)."""
        d = self.dyn; m = self.m; L, KVH, D, G = m.L, m.KVH, m.D, m.H // m.KVH; B, Bg, cq, Bp = self.B, self.Bg, self.cq, d['Bp']; X = L * Bg * KVH; r0 = SINKS + B
        prof = d.get('prof') and d['nref'] == 2; tt = {}
        def tick(k, t=[0.0]):
            if prof: torch.cuda.synchronize(); now = time.perf_counter(); tt[k] = tt.get(k, 0.0) + (now - t[0]) * 1e3 if k else 0.0; t[0] = now
        tick(None)
        q = self.qlog.view(L, Bg, cq, KVH, G, D)[:, :, :d['rows']].to(BF16).permute(0, 1, 3, 2, 4, 5).reshape(X, d['rows'] * G, D)
        sc = torch.bmm(q, self.pK.view(X, Bp, D).transpose(1, 2)).float().mul_(self.dsc); tick('bmm')                 # [X, rows*G, Bp]
        self.pacc.mul_(d['decay']).add_(torch.softmax(sc, -1).sum(1)); tick('mass')
        flat = (self.pacc.topk(B, -1).indices + self.poff).view(L, Bg, KVH, B).permute(0, 1, 3, 2).reshape(-1); tick('topk')       # rows in [l, b, slot, head] order
        Kn = torch.index_select(self.pK.view(-1, D), 0, flat).to(torch.float8_e4m3fn).view(torch.uint8).view(L, Bg, B, KVH, D); tick('gK')
        Vn = torch.index_select(self.pV.view(torch.uint8).view(-1, D), 0, flat).view(L, Bg, B, KVH, D); tick('gV')
        self.Kd.view(torch.uint8)[:, :, SINKS:r0] = Kn; self.Vd.view(torch.uint8)[:, :, SINKS:r0] = Vn; tick('write')
        if prof: d['t'] = {k: round(v, 2) for k, v in tt.items()}
        d['nref'] += 1

    def put_static(self, b, u, pos, ver):
        """pos [L, KVH, B] (verifier device): fill local user b's static slots from verifier user u, per head."""
        dev = self.m.dev; L, KVH = self.m.L, self.m.KVH
        Kf, Vf = ver.flat(ver.Kc), ver.flat(ver.Vc); ix = pos + int(u) * ver.S
        li = torch.arange(L, device=ix.device)[:, None, None]; hi = torch.arange(KVH, device=ix.device)[None, :, None]
        g8 = lambda t: (t.view(torch.uint8)[li, ix, hi].view(torch.float8_e4m3fn) if t.dtype == torch.float8_e4m3fn else t[li, ix, hi])
        Kx = g8(Kf).permute(0, 2, 1, 3).contiguous(); Vx = g8(Vf).permute(0, 2, 1, 3).contiguous()   # [L, B, KVH, D]
        if self.stream is not None and Kx.device == dev:
            self.stream.wait_stream(torch.cuda.current_stream(dev)); Kx.record_stream(self.stream); Vx.record_stream(self.stream)
        with on_stream(self.stream):
            Kx = Kx.to(dev); Vx = Vx.to(dev)
            if Kx.dtype == torch.float8_e4m3fn and not (self.fp8 or self.fp4): Kx, Vx = Kx.to(self.m.dt), Vx.to(self.m.dt)
            if self.fp4: self.store4(None, Kx, Vx, b * self.T + SINKS + torch.arange(self.B, device=dev)); return
            if self.fp8: Kx = fq8(Kx, 1.0 / self.ksv); Vx = fq8(Vx, 1.0 / self.vsv)
            self.Kd[:, b, SINKS:SINKS + self.B] = Kx; self.Vd[:, b, SINKS:SINKS + self.B] = Vx

    def body(self, j):
        logits = self.m.forward(self.tok, self.pos0 + j, DraftAtt(self, j))
        if getattr(self, 'track_conf', False):
            self.conf[:, j].copy_(torch.softmax(logits.float(), -1).amax(-1))
        if self.m.vocab_map is not None:
            nt = self.m.vocab_map[logits.argmax(-1)]; self.tok.copy_(nt); self.out[:, j].copy_(nt); return
        if getattr(self, 'samp', None) and getattr(self, 'gum', False) and getattr(self, 'g_uid', None) is not None:      # coupled Gumbel draw (same noise as the verifier's row for this position)
            sid_, sp_ = warp_topk(logits, self.samp[0], self.samp[1], self.samp[2])
            nt = sid_.gather(1, gumbel_pick(sid_, sp_, int(getattr(self, 'samp_seed', 1) or 1), self.g_uid[:, None], (self.pos0 + j + 1)[:, None])[:, None])[:, 0]
        else: nt = logits.argmax(-1)
        self.tok.copy_(nt); self.out[:, j].copy_(nt)

    @torch.no_grad()
    def capture(self, pool):
        if self.m.dev.type != 'cuda': return
        dev = self.m.dev
        torch.cuda.empty_cache()
        with torch.cuda.device(dev):
            s = torch.cuda.Stream(dev); s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                ctx = _null()
                if AUTOTUNE:
                    try:
                        from flashinfer.autotuner import autotune; ctx = autotune(True)
                    except Exception: pass
                with ctx:
                    for j in range(self.Kmax):
                        self.body(j)
                        assert torch.cuda.current_device() == dev.index, ('device switched inside drafter body', torch.cuda.current_device())
            torch.cuda.current_stream(dev).wait_stream(s); torch.cuda.synchronize(dev)
            self.graphs = []; self.cap_stream = torch.cuda.Stream(dev)
            for j in range(self.Kmax):
                g = torch.cuda.CUDAGraph()
                # relaxed: a pinned-host block freed by another object during capture must not invalidate it
                # explicit capture stream on THIS device: torch.cuda.graph's default capture stream is a class attribute
                # created on whichever device captured first, so a second device would record into an empty graph
                with torch.cuda.graph(g, pool=pool, stream=self.cap_stream, capture_error_mode='relaxed'): self.body(j)
                self.graphs.append(g)
            torch.cuda.synchronize(dev)

    @torch.no_grad()
    def launch(self, K):
        """enqueue K draft steps (async on the group's stream)."""
        if self.stream is None:
            for j in range(K): self.body(j)
            self.out_host[:, :K] = self.out[:, :K]; return
        with torch.cuda.stream(self.stream):
            self.ev0 = torch.cuda.Event(enable_timing=True); self.ev1 = torch.cuda.Event(enable_timing=True)
            self.ev0.record(self.stream)
            for j in range(K): self.graphs[j].replay()
            self.ev1.record(self.stream)
            self.out_host.copy_(self.out, non_blocking=True)
            if getattr(self, 'track_conf', False): self.conf_host.copy_(self.conf, non_blocking=True)
            self.done = torch.cuda.Event(); self.done.record(self.stream)

    @torch.no_grad()
    def launch_adaptive(self, Kmax, thr):
        """draft until the batch's expected surviving fraction (mean over users of the product of the drafter's top-1
        probabilities) drops below thr; returns the number of draft steps taken."""
        alive = np.ones(self.Bg)
        if self.stream is None:
            for j in range(Kmax):
                self.body(j); alive *= self.conf[:, j].numpy()
                if alive.mean() < thr: break
            self.out_host[:, :j + 1] = self.out[:, :j + 1]; return j + 1
        with torch.cuda.stream(self.stream):
            self.ev0 = torch.cuda.Event(enable_timing=True); self.ev1 = torch.cuda.Event(enable_timing=True); self.ev0.record(self.stream)
            for j in range(Kmax):
                self.graphs[j].replay()
                self.conf_host[:, j].copy_(self.conf[:, j], non_blocking=True)
                e = torch.cuda.Event(); e.record(self.stream); e.synchronize()
                alive *= self.conf_host[:, j].numpy()
                if alive.mean() < thr: break
            self.ev1.record(self.stream)
            self.out_host.copy_(self.out, non_blocking=True)
            self.done = torch.cuda.Event(); self.done.record(self.stream)
        return j + 1

    @torch.no_grad()
    def launch_cal(self, Kmax, thr, platt=None, kmin=1):
        """calibrated batch stop: q = sigmoid(a * logit(p1) + b) is P(verifier accepts this guess); alive_u = prod of q over
        user u's guesses so far = P(user u's whole draft is still correct). Stop once sum_u alive_u < thr, i.e. the next pass
        is expected to add fewer than ~thr accepted tokens across the batch. platt None: raw p1. Returns passes taken."""
        a, b = platt if platt is not None else (1.0, 0.0)
        cal = lambda p: 1.0 / (1.0 + np.exp(-(a * np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) + b)))
        alive = np.ones(self.Bg)
        if self.stream is None:
            for j in range(Kmax):
                self.body(j); alive *= cal(self.conf[:, j].numpy())
                if j + 1 >= kmin and alive.sum() < thr: break
            self.out_host[:, :j + 1] = self.out[:, :j + 1]; self.conf_host[:, :j + 1] = self.conf[:, :j + 1]; return j + 1
        with torch.cuda.stream(self.stream):
            self.ev0 = torch.cuda.Event(enable_timing=True); self.ev1 = torch.cuda.Event(enable_timing=True); self.ev0.record(self.stream)
            for j in range(Kmax):
                self.graphs[j].replay()
                if j + 1 < kmin: continue
                self.conf_host.copy_(self.conf, non_blocking=True)
                e = torch.cuda.Event(); e.record(self.stream); e.synchronize()
                alive = np.prod(cal(self.conf_host[:, :j + 1].numpy()), 1)
                if alive.sum() < thr: break
            self.ev1.record(self.stream)
            self.out_host.copy_(self.out, non_blocking=True)
            self.done = torch.cuda.Event(); self.done.record(self.stream)
        return j + 1

    def wait(self, K):
        """drafts [Bg, K] (np) and the drafter GPU time in ms."""
        if self.stream is None: return self.out_host[:, :K].numpy().copy(), None
        self.done.synchronize()
        return self.out_host[:, :K].numpy().copy(), self.ev0.elapsed_time(self.ev1)

    @torch.no_grad()
    def put(self, b, pos, Kx, Vx):
        """write verifier K/V [L, n, KVH, D] for (local user b[i], position pos[i]) into the ring (on the group's stream)."""
        dev = self.m.dev
        if self.stream is not None and Kx.device == dev:      # same GPU as the verifier: order after the gather
            self.stream.wait_stream(torch.cuda.current_stream(dev)); Kx.record_stream(self.stream); Vx.record_stream(self.stream)
        with on_stream(self.stream):
            bi = torch.from_numpy(np.asarray(b, dtype=np.int64)).to(dev)
            si = torch.from_numpy(self.ring(pos).astype(np.int64)).to(dev)
            Kx = Kx.to(dev); Vx = Vx.to(dev)
            if Kx.dtype == torch.float8_e4m3fn and not (self.fp8 or self.fp4): Kx, Vx = Kx.to(self.m.dt), Vx.to(self.m.dt)
            if self.fp4: self.store4(None, Kx, Vx, bi * self.T + si); return
            if self.fp8: Kx = fq8(Kx, 1.0 / self.ksv); Vx = fq8(Vx, 1.0 / self.vsv)
            self.Kd[:, bi, si] = Kx
            self.Vd[:, bi, si] = Vx

    def set_start(self, tok, pos):
        dev = self.m.dev
        self.tok_np = np.asarray(tok, dtype=np.int64).copy(); self.pos_np = np.asarray(pos, dtype=np.int64).copy()
        with on_stream(self.stream):
            self.tok.copy_(torch.from_numpy(np.asarray(tok, dtype=np.int64)).to(dev))
            self.pos0.copy_(torch.from_numpy(np.asarray(pos, dtype=np.int64)).to(dev))


    # ------------------------------------------------------------------------------------------- cascade (bottom drafter -> this drafter)
    def body_multi(self):
        logits = self.m.forward(self.mtok, self.mpos, MultiAtt(self))
        nt = logits.argmax(-1)
        if self.m.vocab_map is not None: nt = self.m.vocab_map[nt]
        self.mout.copy_(nt.view(self.Bg, self.cq))

    @torch.no_grad()
    def capture_multi(self, pool):
        if self.m.dev.type != 'cuda': return
        dev = self.m.dev
        with torch.cuda.device(dev):
            s = torch.cuda.Stream(dev); s.wait_stream(torch.cuda.current_stream(dev))
            self.msl.fill_(self.Wr + self.cq); self.mslots.copy_((torch.arange(self.Bg, device=dev) * self.T + self.Wr).repeat_interleave(self.cq) + torch.arange(self.cq, device=dev).repeat(self.Bg))
            with torch.cuda.stream(s):
                for _ in range(2): self.body_multi()
            torch.cuda.current_stream(dev).wait_stream(s); torch.cuda.synchronize(dev)
            self.mgraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.mgraph, pool=pool, stream=self.cap_stream if hasattr(self, 'cap_stream') else torch.cuda.Stream(dev), capture_error_mode='relaxed'):
                self.body_multi()
            torch.cuda.synchronize(dev)

    # ------------------------------------------------------------------------------------------- GPU-side recycling cascade (2026-11-10)
    def init_rec(self, tab, tab2=None, V=0):
        """tab [Bg, V] int64 successor table (token -> last seen / last drafted next token). All cascade state lives on the GPU:
        proposals, acceptance, chain and table updates run inside the pass graph, so a round needs no host round trip per pass."""
        dev = self.m.dev; Bg, q = self.Bg, self.cq
        self.gtab = tab.to(dev).long().contiguous(); self.gjb = torch.zeros(Bg, dtype=torch.long, device=dev)
        self.glast = torch.zeros(Bg, dtype=torch.long, device=dev); self.gK = torch.zeros((), dtype=torch.long, device=dev)
        self.gchain = torch.zeros(Bg, self.mmax + q, dtype=torch.long, device=dev); self.gdprop = torch.full((Bg, self.mmax + q + 1), -1, dtype=torch.long, device=dev); self.dprop_host = None
        self.g_ar = torch.arange(q, device=dev); self.g_bT = torch.arange(Bg, device=dev) * self.T
        if getattr(self, 'samp', None):       # sampled drafting: uniform per (user, absolute position) + the stored warped distribution of every chain token
            S_ = int(self.sampS); g_ = torch.Generator(device=dev); g_.manual_seed(1000 + int(getattr(self, 'samp_seed', 1) or 1)); self.sgen = g_
            self.su1 = torch.rand(Bg * S_, device=dev, generator=g_); self.g_bS = torch.arange(Bg, device=dev) * S_
            self.g_uid = torch.from_numpy(np.asarray(self.users, dtype=np.int64)).to(dev)
            self.gqi = torch.zeros(Bg, self.mmax + q + 1, int(self.samp[1]), dtype=torch.long, device=dev); self.gqp = torch.zeros(Bg, self.mmax + q + 1, int(self.samp[1]), dtype=torch.float32, device=dev)
        self.g_zero = torch.zeros(Bg, dtype=torch.long, device=dev); self.rgraph = None
        self.sstat = getattr(self, 'sstat', False); self.gdlog = None; self.gdq = None
        self.fill = False; self.fgraph = None; self.gfill = torch.zeros(Bg, max(1, self.mmax - self.Wr - q), dtype=torch.long, device=dev)    # Kmax guesses, not mmax
        # optional two-token-context table: bucket h(prev, cur) holds (key = prev * V + cur, next token); falls back to `tab`
        self.gcarry = torch.full((Bg, q - 1), -1, dtype=torch.long, device=dev); self.carry_np = None; self.last_ch = None
        self.g2 = tab2 is not None; self.gV = V; self.gprev = torch.full((Bg,), -1, dtype=torch.long, device=dev); self.prev_np = None
        if self.g2:
            self.g2key = tab2[0].to(dev).long().contiguous(); self.g2tok = tab2[1].to(dev).long().contiguous(); self.g2mask = self.g2key.shape[1] - 1

    def _tab_next(self, prev, cur):
        nxt = self.gtab.gather(1, cur[:, None])[:, 0]
        if self.g2:
            key = prev * self.gV + cur; h = (((prev * 1000003) ^ cur) & self.g2mask)[:, None]
            nxt = torch.where((self.g2key.gather(1, h)[:, 0] == key) & (prev >= 0), self.g2tok.gather(1, h)[:, 0], nxt)
        return nxt

    def body_fill(self):
        """unchecked table-chain continuation of every user's chain (free guesses for verify slots the chain did not reach)"""
        prev, cur = self.gprev, self.glast; cols = []
        for _ in range(self.gfill.shape[1]):
            nxt = self._tab_next(prev, cur); cols.append(nxt); prev, cur = cur, nxt
        self.gfill.copy_(torch.stack(cols, 1))

    def body_rec(self):
        Bg, q = self.Bg, self.cq; k2 = q - 1; ar = self.g_ar
        done = self.gjb >= self.gK
        cur = self.glast; cols = [cur]; prev = self.gprev; first = self.gjb == 0
        for i_ in range(k2):
            nxt = self.gtab.gather(1, cur[:, None])[:, 0]
            if self.g2:
                key = prev * self.gV + cur; h = (((prev * 1000003) ^ cur) & self.g2mask)[:, None]
                nxt = torch.where((self.g2key.gather(1, h)[:, 0] == key) & (prev >= 0), self.g2tok.gather(1, h)[:, 0], nxt)
            cy = self.gcarry[:, i_]; nxt = torch.where(first & (cy >= 0), cy, nxt)
            if getattr(self, 'use_dfl', False):      # 2026-11-12: this chain position's DFlash proposal (set once per round) replaces the table guess
                dp_ = self.gdprop.gather(1, (self.gjb + i_).clamp(max=self.gdprop.shape[1] - 1)[:, None])[:, 0]; nxt = torch.where(dp_ >= 0, dp_, nxt)
            prev = cur; cur = nxt; cols.append(cur)
        toks = torch.stack(cols, 1)                                   # [Bg, q]: last token + k2 table-chain proposals
        jbe = torch.where(done, self.g_zero, self.gjb)                # finished users idle on their first draft slots
        self.mtok.copy_(toks.reshape(-1)); self.mpos.copy_(((self.pos0 + jbe)[:, None] + ar).reshape(-1))
        self.mslots.copy_(((self.g_bT + self.Wr + jbe)[:, None] + ar).reshape(-1)); self.msl.copy_((self.Wr + jbe + q).to(torch.int32))
        logits = self.m.forward(self.mtok, self.mpos, MultiAtt(self))
        sm_ = getattr(self, 'samp', None)
        if sm_:                       # 2026-11-12 the drafter SAMPLES its token from its own warped distribution with a uniform fixed per (user, position), so table proposals can still be checked against it
            sid_, sp_ = warp_topk(logits, sm_[0], sm_[1], sm_[2])
            if getattr(self, 'gum', False):
                nt = sid_.gather(1, gumbel_pick(sid_, sp_, int(getattr(self, 'samp_seed', 1) or 1), self.g_uid[:, None].expand(Bg, q).reshape(-1, 1), ((self.pos0 + jbe)[:, None] + ar + 1).reshape(-1, 1))[:, None])[:, 0]
            else: nt = sid_.gather(1, pick_u(sp_, self.su1[(self.g_bS[:, None] + (self.pos0 + jbe)[:, None] + ar).reshape(-1)])[:, None])[:, 0]
        else: nt = logits.argmax(-1)
        if self.m.vocab_map is not None: nt = self.m.vocab_map[nt]
        y = nt.view(Bg, q)
        okg = (y[:, :k2] == toks[:, 1:])
        idl = getattr(self, 'idelta', None)
        if idl is not None:           # 2026-11-12 lenient inner check: a table proposal within idelta logits of the drafter's own top token also continues the chain
            lg_ = logits.view(Bg, q, -1)[:, :k2].float(); okg = okg | ((lg_.amax(-1) - lg_.gather(2, toks[:, 1:, None])[..., 0]) <= float(idl))
        a = okg.long().cumprod(1).sum(1)                              # accepted proposals per user
        if sm_:
            W_ = self.gqi.shape[1]; kp_ = (ar[None] <= a[:, None]) & ~done[:, None]
            rows_ = torch.where(kp_, (self.gjb[:, None] + ar).clamp(max=W_ - 2), torch.full_like(kp_, W_ - 1, dtype=torch.long)) + torch.arange(Bg, device=logits.device)[:, None] * W_
            self.gqi.view(Bg * W_, -1).index_copy_(0, rows_.reshape(-1), sid_); self.gqp.view(Bg * W_, -1).index_copy_(0, rows_.reshape(-1), sp_)
        if self.sstat and getattr(self, 'qT', None):                  # 2026-11-11 ratio rule: keep only the drafter's softmax(T) probability of its own top token per chain position
            if self.gdq is None: self.gdq = torch.ones(Bg, self.gchain.shape[1] + 1, dtype=torch.float32, device=logits.device)
            W_ = self.gdq.shape[1]; kp_ = (ar[None] <= a[:, None]) & ~done[:, None]
            rows_ = torch.where(kp_, (self.gjb[:, None] + ar).clamp(max=W_ - 2), torch.full_like(kp_, W_ - 1, dtype=torch.long)) + torch.arange(Bg, device=logits.device)[:, None] * W_
            self.gdq.view(-1).index_copy_(0, rows_.reshape(-1), (logits.float() / float(self.qT)).softmax(-1).amax(-1))
        elif self.sstat:                                              # measurement: keep the drafter's logits row of every chain token
            if self.gdlog is None: self.gdlog = torch.zeros(Bg, self.gchain.shape[1] + 1, logits.shape[-1], dtype=logits.dtype, device=logits.device)
            W_ = self.gdlog.shape[1]; kp_ = (ar[None] <= a[:, None]) & ~done[:, None]
            rows_ = torch.where(kp_, (self.gjb[:, None] + ar).clamp(max=W_ - 2), torch.full_like(kp_, W_ - 1, dtype=torch.long)) + torch.arange(Bg, device=logits.device)[:, None] * W_
            self.gdlog.view(Bg * W_, -1).index_copy_(0, rows_.reshape(-1), logits)
        self.gtab.scatter_(1, toks, y)                                # recycling: token -> what the drafter just predicted after it
        if self.g2:
            pv = torch.cat([self.gprev[:, None], toks[:, :-1]], 1); ok = pv >= 0
            h = ((pv * 1000003) ^ toks) & self.g2mask
            self.g2key.scatter_(1, h, torch.where(ok, pv * self.gV + toks, self.g2key.gather(1, h)))
            self.g2tok.scatter_(1, h, torch.where(ok, y, self.g2tok.gather(1, h)))
            self.gprev.copy_(torch.where(done, self.gprev, toks.gather(1, a[:, None])[:, 0]))
        keep = (ar[None] <= a[:, None]) & ~done[:, None]
        idx = self.gjb[:, None] + ar
        yc = torch.where(ar[None] < a[:, None], torch.cat([toks[:, 1:], y[:, -1:]], 1), y) if idl is not None else y     # accepted proposals themselves, then the drafter's own token
        self.gchain.scatter_(1, idx, torch.where(keep, yc, self.gchain.gather(1, idx)))
        self.glast.copy_(torch.where(done, self.glast, y.gather(1, a[:, None])[:, 0]))
        self.gjb.add_(torch.where(done, self.g_zero, a + 1))

    @torch.no_grad()
    def capture_rec(self, pool):
        if self.m.dev.type != 'cuda': return
        dev = self.m.dev
        with torch.cuda.device(dev):
            s = torch.cuda.Stream(dev); s.wait_stream(torch.cuda.current_stream(dev))
            self.gK.fill_(1); self.gjb.zero_(); self.glast.zero_(); tab0 = self.gtab.clone(); t2 = (self.g2key.clone(), self.g2tok.clone()) if self.g2 else None
            with torch.cuda.stream(s):
                for _ in range(2): self.body_rec()
            torch.cuda.current_stream(dev).wait_stream(s); torch.cuda.synchronize(dev)
            self.rgraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.rgraph, pool=pool, stream=self.cap_stream if hasattr(self, 'cap_stream') else torch.cuda.Stream(dev), capture_error_mode='relaxed'):
                self.body_rec()
            torch.cuda.synchronize(dev); self.gtab.copy_(tab0); self.gjb.zero_()
            if self.g2: self.g2key.copy_(t2[0]); self.g2tok.copy_(t2[1])
            s2 = torch.cuda.Stream(dev)
            with torch.cuda.stream(s2): self.body_fill()
            torch.cuda.synchronize(dev); self.fgraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.fgraph, pool=pool, stream=torch.cuda.Stream(dev), capture_error_mode='relaxed'): self.body_fill()
            torch.cuda.synchronize(dev)

    @torch.no_grad()
    def cascade_gpu(self, K, passes=None, Kd=None):
        """Same greedy chain as cascade() with the recycling table; `passes` graph replays back to back, one readback at the end."""
        dev = self.m.dev; cuda = dev.type == 'cuda'; npass = 0
        if cuda:
            ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True); ev0.record(self.stream)
        with on_stream(self.stream):
            self.gK.fill_(Kd or K); self.gjb.zero_(); self.glast.copy_(self.tok)
            if getattr(self, 'samp', None): self.su1.uniform_(generator=self.sgen)      # fresh draft uniforms every round (block verification couples a round's rows)
            if self.prev_np is not None: self.gprev.copy_(torch.from_numpy(self.prev_np).to(dev))
            else: self.gprev.fill_(-1)
            if self.carry_np is not None: self.gcarry.copy_(torch.from_numpy(self.carry_np).to(dev))
            else: self.gcarry.fill_(-1)
            if isinstance(passes, (list, tuple)):     # (pmin, pmax, target): extra passes only while the mean usable chain is short
                pmin, pmax, tgt = int(passes[0]), int(passes[1]), float(passes[2])
                while npass < pmax:
                    if self.rgraph is not None: self.rgraph.replay()
                    else: self.body_rec()
                    npass += 1
                    if npass >= pmin and float(self.gjb.clamp(max=Kd or K).float().mean()) >= tgt: break
            elif passes is not None:
                dy = getattr(self, 'dyn', None)
                if dy is not None: dy['n'] += 1
                for _ in range(passes):
                    if self.rgraph is not None: self.rgraph.replay()
                    else: self.body_rec()
                    if _ == 0 and dy is not None and dy['n'] % dy['R'] == 0: self.dyn_refresh()
                npass = passes
            else:
                while int(self.gjb.min()) < (Kd or K):
                    if self.rgraph is not None: self.rgraph.replay()
                    else: self.body_rec()
                    npass += 1
            fl = None
            if self.fill:
                if self.fgraph is not None: self.fgraph.replay()
                else: self.body_fill()
                fl = self.gfill.cpu().numpy()
            jb = self.gjb.cpu().numpy(); ch = self.gchain.cpu().numpy()
        td = None
        if cuda: torch.cuda.current_stream(dev).wait_stream(self.stream); ev1.record(self.stream); ev1.synchronize(); td = ev0.elapsed_time(ev1)
        self.chain_len = [int(x) for x in jb]; self.last_ch = (ch, jb)
        out = np.empty((self.Bg, K), dtype=np.int64)
        for b in range(self.Bg):
            dh_ = getattr(self, 'dprop_host', None) if getattr(self, 'use_dfl', False) else None
            n = min(int(jb[b]), K) if dh_ is not None else max(1, min(int(jb[b]), K))      # with block proposals the drafter may run zero passes (chain length 0)
            out[b, :n] = ch[b, :n]; out[b, n:] = (ch[b, n - 1] if n else 0) if fl is None else fl[b, :K - n]
            if dh_ is not None and getattr(self, 'use_dfl', False) and n < K:      # unchecked slots: DFlash's own tokens for those positions
                sg_ = dh_[b, n:min(K, dh_.shape[1])]; ok_ = sg_ >= 0; out[b, n:n + len(sg_)][ok_] = sg_[ok_]
        return out, td, npass

    def set_dprop(self, prop):
        """prop LongTensor [Bg, 15] on the drafter's device: proposals for the 15 positions after each user's current token (-1 = none)."""
        dev = self.m.dev
        if self.stream is not None and dev.type == 'cuda': self.stream.wait_stream(torch.cuda.current_stream(dev))
        with on_stream(self.stream): self.gdprop.fill_(-1); self.gdprop[:, :prop.shape[1]].copy_(prop)
        self.dprop_host = prop.cpu().numpy()

    @torch.no_grad()
    def casc_launch(self, K, passes, Kd=None):
        """2026-11-11: cascade_gpu split in two for ping-pong: enqueue `passes` cascade passes (+ fill) on the group's stream and return."""
        dev = self.m.dev; cuda = dev.type == 'cuda'; assert isinstance(passes, int)
        if cuda: self.cev0 = torch.cuda.Event(enable_timing=True); self.cev1 = torch.cuda.Event(enable_timing=True); self.cev0.record(self.stream)
        with on_stream(self.stream):
            self.gK.fill_(Kd or K); self.gjb.zero_(); self.glast.copy_(self.tok)
            if getattr(self, 'samp', None): self.su1.uniform_(generator=self.sgen)      # fresh draft uniforms every round (block verification couples a round's rows)
            if self.prev_np is not None: self.gprev.copy_(torch.from_numpy(self.prev_np).to(dev))
            else: self.gprev.fill_(-1)
            if self.carry_np is not None: self.gcarry.copy_(torch.from_numpy(self.carry_np).to(dev))
            else: self.gcarry.fill_(-1)
            dy = getattr(self, 'dyn', None)
            if dy is not None: dy['n'] += 1
            for _ in range(passes):
                if self.rgraph is not None: self.rgraph.replay()
                else: self.body_rec()
                if _ == 0 and dy is not None and dy['n'] % dy['R'] == 0: self.dyn_refresh()
            if self.fill:
                if self.fgraph is not None: self.fgraph.replay()
                else: self.body_fill()
        if cuda: self.cev1.record(self.stream); self.cdone = torch.cuda.Event(); self.cdone.record(self.stream)
        self._cpass = passes

    @torch.no_grad()
    def casc_wait(self, K):
        dev = self.m.dev; cuda = dev.type == 'cuda'; td = None
        if cuda: self.cdone.synchronize(); td = self.cev0.elapsed_time(self.cev1)
        with on_stream(self.stream):
            fl = self.gfill.cpu().numpy() if self.fill else None
            jb = self.gjb.cpu().numpy(); ch = self.gchain.cpu().numpy()
        self.chain_len = [int(x) for x in jb]; self.last_ch = (ch, jb)
        out = np.empty((self.Bg, K), dtype=np.int64)
        for b in range(self.Bg):
            n = max(1, min(int(jb[b]), K)); out[b, :n] = ch[b, :n]; out[b, n:] = ch[b, n - 1] if fl is None else fl[b, :K - n]
        return out, td, self._cpass

    @torch.no_grad()
    def cascade(self, K, propose, passes=None, observe=None):
        """Draft K tokens per user with the bottom drafter's proposals checked cq-1 at a time by this drafter (identical greedy chain).
        propose(b, chain, k) -> k token ids. Returns drafts [Bg, K], drafter GPU ms, passes."""
        Bg, q, T, Wr = self.Bg, self.cq, self.T, self.Wr; k2 = q - 1; dev = self.m.dev
        last = self.tok_np.copy(); pos0 = self.pos_np; jb = np.zeros(Bg, dtype=np.int64)
        chain = [[] for _ in range(Bg)]; npass = 0; ar = np.arange(q)
        cuda = dev.type == 'cuda'
        if cuda:
            ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True); ev0.record(self.stream)
        while min(len(c) for c in chain) < K and (passes is None or npass < passes):
            toks = np.empty((Bg, q), dtype=np.int64); props = []
            for b in range(Bg):
                pr = propose(b, chain[b], k2) if len(chain[b]) < K else [0] * k2
                props.append(pr); toks[b, 0] = last[b]; toks[b, 1:] = pr
            pos = (pos0 + jb)[:, None] + ar[None]; slots = (np.arange(Bg) * T + Wr + jb)[:, None] + ar[None]
            self.h_in[0].copy_(torch.from_numpy(toks.reshape(-1))); self.h_in[1].copy_(torch.from_numpy(pos.reshape(-1)))
            self.h_in[2].copy_(torch.from_numpy(slots.reshape(-1))); self.h_sl.copy_(torch.from_numpy((Wr + jb + q).astype(np.int32)))
            with on_stream(self.stream):
                self.mtok.copy_(self.h_in[0], non_blocking=cuda); self.mpos.copy_(self.h_in[1], non_blocking=cuda)
                self.mslots.copy_(self.h_in[2], non_blocking=cuda); self.msl.copy_(self.h_sl, non_blocking=cuda)
                if self.mgraph is not None: self.mgraph.replay()
                else: self.body_multi()
                self.h_out.copy_(self.mout, non_blocking=cuda)
            if cuda: torch.cuda.current_stream(dev).wait_stream(self.stream); self.stream.synchronize()
            y = self.h_out.numpy(); npass += 1
            for b in range(Bg):
                if len(chain[b]) >= K: continue
                a = 0
                while a < k2 and y[b, a] == props[b][a]: a += 1
                chain[b] += y[b, :a + 1].tolist(); last[b] = y[b, a]; jb[b] += a + 1
                if observe is not None: observe(b, toks[b], y[b], a)
        td = None
        if cuda: ev1.record(self.stream); ev1.synchronize(); td = ev0.elapsed_time(ev1)
        self.chain_len = [len(c) for c in chain]
        # users with a shorter chain (fixed pass budget) are padded; the verifier rejects the padding, so output stays exact
        return np.array([(c + [c[-1]] * K)[:K] for c in chain], dtype=np.int64), td, npass


class MultiAtt:
    """cascade pass: cq tokens per user at slots mslots (per-user offsets), attend over each user's first msl[b] slots, causal
    within the last cq."""
    def __init__(self, g): self.g = g

    def write(self, i, k, v):
        g = self.g; KVH, D = g.m.KVH, g.m.D
        if g.fp8:
            k, v = fq8(k, 1.0 / g.ks[i]), fq8(v, 1.0 / g.vs[i])
            g.Kd[i].view(torch.uint8).view(-1, KVH, D).index_copy_(0, g.mslots, k.view(torch.uint8))
            g.Vd[i].view(torch.uint8).view(-1, KVH, D).index_copy_(0, g.mslots, v.view(torch.uint8)); return
        g.Kd[i].view(-1, KVH, D).index_copy_(0, g.mslots, k.to(g.Kd.dtype)); g.Vd[i].view(-1, KVH, D).index_copy_(0, g.mslots, v.to(g.Vd.dtype))

    def kv(self, i):
        g = self.g; KVH, D = g.m.KVH, g.m.D
        r = (g.Kd[i].view(-1, KVH, D), g.Vd[i].view(-1, KVH, D), g.mslots, 1.0 / g.ks[i], 1.0 / g.vs[i])
        return r + (1.0 / g.qs[i],) if g.q8 else r

    def attend(self, i, q):
        g = self.g; m = g.m; KVH, D, G = m.KVH, m.D, m.H // m.KVH; cq = g.cq
        if getattr(g, 'qlog', None) is not None and q.shape == g.qlog[i].shape:      # dynamic slots: keep this pass's queries
            f8_ = q.dtype == torch.float8_e4m3fn; g.qlog[i].view(torch.uint8 if f8_ else q.dtype).copy_(q.view(torch.uint8) if f8_ else q)
        if g.trt is not None:
            import flashinfer
            q8 = q.dtype == torch.float8_e4m3fn
            kw = {} if (q8 or g.trt in (None, 'plain')) else dict(bf16q_fp8kv_transform_mode=g.trt)
            if q8: kw['out_dtype'] = BF16
            return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q.contiguous(), (g.Kd[i].view(-1, PG, KVH, D), g.Vd[i].view(-1, PG, KVH, D)), g.trt_ws, g.trt_bt, g.msl, g.mmax,
                bmm1_scale=(g.qs[i] if q8 else 1.0) * g.ks[i] / math.sqrt(D), bmm2_scale=g.vs[i], kv_layout='NHD', q_len_per_req=cq, **kw)
        out = torch.empty(q.shape[0], m.H, D, dtype=BF16 if q.dtype == torch.float8_e4m3fn else q.dtype, device=q.device)
        for b in range(g.Bg):
            n = int(g.msl[b]); Kb = g.Kd[i][b, :n].float() * g.ks[i]; Vb = g.Vd[i][b, :n].float() * g.vs[i]
            qq = q[b * cq:(b + 1) * cq].float().view(cq, KVH, G, D)
            sc = torch.einsum('tkgd,nkd->kgtn', qq, Kb) / math.sqrt(D)
            ok = torch.arange(n)[None, :] < (n - cq + torch.arange(cq) + 1)[:, None]
            pr = sc.masked_fill(~ok[None, None], float('-inf')).softmax(-1)
            out[b * cq:(b + 1) * cq] = torch.einsum('kgtn,nkd->tkgd', pr, Vb).reshape(cq, m.H, D).to(out.dtype)
        return out


class NGram:
    """prompt-lookup bottom drafter: longest (4, 3, 2)-gram suffix match in the committed text -> the tokens that followed it."""
    def __init__(self, toks, base=None):
        if base is not None: self.t = list(base.t); self.idx = {n: dict(d) for n, d in base.idx.items()}; self.extend(toks); return
        self.t = list(toks); self.idx = {n: {} for n in (2, 3, 4)}
        for n in (2, 3, 4):
            d = self.idx[n]
            for i in range(n, len(self.t)): d[tuple(self.t[i - n:i])] = i

    def extend(self, new):
        for x in new:
            L = len(self.t); self.t.append(int(x))
            for n in (2, 3, 4):
                if L >= n: self.idx[n][tuple(self.t[L - n:L])] = L

    def propose(self, chain, k):
        tail = (self.t[-4:] + list(chain))[-4:]
        for n in (4, 3, 2):
            p = self.idx[n].get(tuple(tail[-n:]))
            if p is not None:
                out = self.t[p:p + k]; return out + [out[-1] if out else 0] * (k - len(out))
        return [0] * k


class Prop:
    """cascade proposer mixing training-free sources (2026-11-09): 'ng' prompt-lookup n-grams, 'jac' Jacobi leftovers (the drafter's
    own outputs after the first mismatch of the previous pass), 'rec' Token-Recycling-style successor table (token -> the drafter's
    last top-1 after it, seeded with the prompt's bigrams). Sources are tried in that order; the drafter checks every proposal."""
    def __init__(self, ng, mode, tab):
        self.ng, self.mode, self.tab, self.left = ng, set(mode.split('+')), tab, []
        self.src = {'ng': 0, 'jac': 0, 'rec': 0, 'none': 0}

    def extend(self, new):
        new = [int(x) for x in new]; prev = self.ng.t[-1] if self.ng.t else None
        self.ng.extend(new); self.left = []
        if 'rec' in self.mode:
            for x in new:
                if prev is not None: self.tab[prev] = x
                prev = x

    def propose(self, chain, k):
        out = []
        if 'ng' in self.mode:
            tail = (self.ng.t[-4:] + list(chain))[-4:]
            for n in (4, 3, 2):
                q = self.ng.idx[n].get(tuple(tail[-n:]))
                if q is not None: out = self.ng.t[q:q + k]; break
            if out: self.src['ng'] += 1
        if not out and 'jac' in self.mode and self.left: out = list(self.left[:k]); self.src['jac'] += 1
        if len(out) < k and 'rec' in self.mode:
            cur = out[-1] if out else (chain[-1] if chain else self.ng.t[-1])
            if not out: self.src['rec'] += 1
            while len(out) < k:
                cur = self.tab.get(int(cur))
                if cur is None: break
                out.append(cur)
        if not out: self.src['none'] += 1
        return out + [out[-1] if out else 0] * (k - len(out))

    def observe(self, toks, y, a):
        if 'rec' in self.mode:
            for i in range(len(toks)): self.tab[int(toks[i])] = int(y[i])
        self.left = [int(v) for v in y[a + 1:]] if 'jac' in self.mode else []


# ----------------------------------------------------------------------------------------------- system
def warp_topk(logits, T, topk, topp):
    """sampling distribution used by BOTH models: temperature, then top-k, then nucleus top-p (smallest prefix with mass >= topp). Returns (ids [.., k], probs [.., k]), sorted by prob."""
    k_ = int(topk); V_ = logits.shape[-1]
    if logits.dim() == 2 and V_ % TOPK_BLK == 0 and V_ // TOPK_BLK >= 4 * k_:
        # exact two-level top-k (2026-11-12): the k largest values lie inside the k blocks with the largest block maxima, so one cheap max pass over the vocabulary replaces the full top-k
        R_ = logits.shape[0]; lb = logits.view(R_, V_ // TOPK_BLK, TOPK_BLK); tb = lb.amax(-1).topk(k_, -1).indices
        v, ii = lb.gather(1, tb[:, :, None].expand(-1, -1, TOPK_BLK)).reshape(R_, k_ * TOPK_BLK).topk(k_, -1)
        ids = tb.gather(1, torch.div(ii, TOPK_BLK, rounding_mode='floor')) * TOPK_BLK + ii % TOPK_BLK
    else: v, ids = logits.topk(k_, -1)
    p = (v.float() / float(T)).softmax(-1)
    if topp < 1.0:
        c = p.cumsum(-1); p = p * ((c - p) < float(topp)); p = p / p.sum(-1, keepdim=True)
    return ids, p


def gumbel_noise(seed, user, pos, ids):
    """Gumbel(0,1) noise that depends only on (seed, user, absolute position of the token being chosen, token id): both models add the SAME noise to their
    log-probabilities and take the argmax (Gumbel-max sampling), so each draws exactly from its own distribution and they agree whenever the distributions do.
    user/pos broadcast against ids [..., k] (int64). 64-bit mix (splitmix-style, wrapping int64 arithmetic)."""
    x = ids * 6364136223846793005 + pos * 1442695040888963407 + user * 2685821657736338717 + int(seed) * 1181783497276652981 + 88172645463325252
    x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * 0x3F58476D1CE4E5B9; x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * 0x14D049BB133111EB; x = x ^ ((x >> 31) & 0x1FFFFFFFF)
    u = (((x >> 11) & ((1 << 53) - 1)).double() + 0.5) / float(1 << 53)
    return -(-u.log()).log()


def gumbel_pick(ids, p, seed, user, pos):
    """index into ids [..., k] of argmax(log p + noise); zero-probability entries are never chosen."""
    return (p.double().clamp(min=1e-300).log().masked_fill(p <= 0, float('-inf')) + gumbel_noise(seed, user, pos, ids)).argmax(-1)


def pick_u(p, u):
    """inverse-CDF draw: index of the first entry whose cumulative mass exceeds u * total (zero-mass entries are never returned)."""
    c = p.cumsum(-1); return (c <= u[..., None] * c[..., -1:]).sum(-1).clamp(max=p.shape[-1] - 1)


def spec_sample_rows(ids, p, dr, qi, qp, ck, uA, uR):
    """EXACT speculative sampling for draft rows. ids/p [n, r, k]: verifier's warped distribution at each row; dr [n, r]: the draft token for that row;
    qi/qp [n, r, k]: the drafter's warped distribution the draft was drawn from, valid where ck [n, r]; where ~ck the draft was a deterministic guess (point mass).
    Draft accepted w.p. min(1, p(x)/q(x)); otherwise the row's token is drawn from max(p - q, 0) renormalised. Returns (tokens [n, r], accepted [n, r]).
    The emitted token at the first rejected row (and every accepted draft before it) is distributed exactly as verifier-only sampling."""
    hit = ids == dr[..., None]; px = (p * hit).sum(-1)
    qx = torch.where(ck, (qp * (qi == dr[..., None])).sum(-1).clamp(min=1e-12), torch.ones_like(px))
    q_on = torch.where(ck[..., None], ((ids[..., :, None] == qi[..., None, :]) * qp[..., None, :]).sum(-1), hit.to(p.dtype))
    acc = uA < (px / qx).clamp(max=1.0)
    res = (p - q_on).clamp(min=0); res = torch.where(res.sum(-1, keepdim=True) > 0, res, p)
    rtok = ids.gather(-1, pick_u(res, uR)[..., None])[..., 0]
    return torch.where(acc, dr, rtok), acc


def spec_block_rows(ids, p, dr, qi, qp, ck, eta, uR):
    """EXACT block verification (Sun et al. 2024, "Block Verification Accelerates Speculative Decoding") for r draft rows. Same inputs as spec_sample_rows;
    eta [n, r + 1], uR [n, r] uniforms that must be FRESH each round. w_0 = 1, w_{i+1} = min(1, w_i p_i(x_i) / q_i(x_i)); stopping after i accepted drafts has
    probability h_i = R_i / (R_i + 1 - w_i) with R_i = sum_x max(w_i p_i(x) - q_i(x), 0) (h_r = w_r), scanned from i = r down; the token after the accepted
    block is drawn from max(w_i p_i - q_i, 0) renormalised (for i = r the caller draws from the verifier's next row). Returns (tau [n], token [n] valid where tau < r)."""
    n, r, _ = p.shape; hit = ids == dr[..., None]; px = (p * hit).sum(-1)
    qx = torch.where(ck, (qp * (qi == dr[..., None])).sum(-1).clamp(min=1e-12), torch.ones_like(px))
    q_on = torch.where(ck[..., None], ((ids[..., :, None] == qi[..., None, :]) * qp[..., None, :]).sum(-1), hit.to(p.dtype))
    ratio = px / qx; w = [torch.ones(n, dtype=p.dtype, device=p.device)]
    for i in range(r): w.append((w[-1] * ratio[:, i]).clamp(max=1.0))
    w = torch.stack(w, 1)                                                   # [n, r + 1]
    res = (w[:, :r, None] * p - q_on).clamp(min=0); R = res.sum(-1)          # [n, r, k], [n, r]
    den = R + 1.0 - w[:, :r]; h = torch.where(den > 1e-12, R / den.clamp(min=1e-12), torch.ones_like(R))
    h = torch.cat([h, w[:, r:]], 1)                                         # [n, r + 1]
    stop = eta <= h; stop[:, 0] = True
    tau = r - stop.flip(1).int().argmax(1)                                  # largest i with stop
    ti = tau.clamp(max=r - 1); rs = res.gather(1, ti[:, None, None].expand(-1, 1, res.shape[-1]))[:, 0]
    rs = torch.where(rs.sum(-1, keepdim=True) > 0, rs, p.gather(1, ti[:, None, None].expand(-1, 1, p.shape[-1]))[:, 0])
    idt = ids.gather(1, ti[:, None, None].expand(-1, 1, ids.shape[-1]))[:, 0]
    tok = idt.gather(1, pick_u(rs, uR.gather(1, ti[:, None])[:, 0])[:, None])[:, 0]
    return tau, tok


class System:
    """Per-user committed state (bonus token, outputs) on top of the verifier's P; one or two draft groups."""
    def __init__(self, ver, groups, K):
        self.v, self.groups, self.K = ver, groups, K
        self.bonus = {}; self.out = {}; self.margin = {}; self.kv_bytes = 0; self.vtiming = []

    def start(self, bonus):
        """bonus[u] = token at position P[u] (not yet in the verifier cache). Fill every drafter window from the verifier."""
        for g in self.groups:
            b_all, p_all = [], []
            for b, u in enumerate(g.users):
                P = int(self.v.P[u]); lo = max(SINKS, P - g.N)
                ps = list(range(min(SINKS, P))) + list(range(lo, P))
                b_all += [b] * len(ps); p_all += ps
            p_all = np.asarray(p_all); b_all = np.asarray(b_all)
            for c0 in range(0, len(p_all), 8192):
                sl = slice(c0, c0 + 8192)
                Kx, Vx = self.v.gather(g.users[b_all[sl]], p_all[sl])
                g.put(b_all[sl], p_all[sl], Kx, Vx)
            if getattr(g, 'B', 0):          # KVzip static slots: per-head selections among positions older than the ring
                for b, u in enumerate(g.users): g.put_static(b, u, g.sel_fn(int(u), int(self.v.P[u]), g.N, g.B), self.v)
                if getattr(g, 'dyn', None) is not None:
                    for b, u in enumerate(g.users): g.put_pool(b, u, g.sel_fn(int(u), int(self.v.P[u]), g.N, g.dyn['Bp']), self.v)
                    g.dyn['n'] = 0
            for u in g.users: self.bonus[u] = int(bonus[u]); self.out[u] = []; self.margin[u] = []
            g.set_start([self.bonus[u] for u in g.users], self.v.P[g.users])

    def dfl_propose(self, g):
        """DFlash block proposals for every user of g from its current token (bonus) at position P; handed to the drafter cascade."""
        dv_ = self.v.m.dev; users = g.users
        pr = self.dfl.propose(torch.from_numpy(users.astype(np.int64)).to(dv_), torch.tensor([self.bonus[u] for u in users], dtype=torch.long, device=dv_),
                              torch.from_numpy(self.v.P[users].astype(np.int64)).to(dv_), all_users=bool(len(users) == self.dfl.U and (users == np.arange(len(users))).all()),
                              nout=min(15, self.K), timed=getattr(self, 'dfl_timed', False))
        g.set_dprop(pr.to(g.m.dev)); self.dfl_prev = g.dprop_host

    def verify(self, g, drafts):
        """verify drafts [Bg, K] of group g; commit; stream accepted K/V to the drafter; set the next draft start."""
        K = drafts.shape[1]; users = g.users
        toks = np.concatenate([np.array([[self.bonus[u]] for u in users], dtype=np.int64), drafts], 1)
        self.v.cmp_logits = g.gdlog if (getattr(g, 'sstat', False) and getattr(g, 'gdlog', None) is not None) else None
        self.v.cmp_q = (g.gdq, g.last_ch[1]) if (getattr(g, 'qT', None) and getattr(g, 'gdq', None) is not None and getattr(g, 'last_ch', None) is not None) else None
        self.v.cmp_s = (g.gqi, g.gqp, g.last_ch[1]) if (getattr(g, 'samp', None) and getattr(g, 'gqi', None) is not None and getattr(g, 'last_ch', None) is not None) else None
        t0 = time.time(); gv = self.v.step(users, toks); tv = time.time() - t0; mg = self.v.margin; self.vtiming.append(self.v.timing)
        eq = (drafts == gv[:, :K])
        if getattr(self.v, 'cmp_out', None) is not None and getattr(g, 'last_ch', None) is not None:
            # positions whose context is the accepted prefix on BOTH models: chain index i <= accepted count, and drafter-checked (i < L)
            a0 = np.where(eq.all(1), K, eq.argmin(1)); Lc = np.minimum(g.last_ch[1], K); ii = np.arange(K)[None]
            ok = (ii <= a0[:, None]) & (ii < Lc[:, None]); st = getattr(self, 'sstat', None) or {}; self.sstat = st
            for T_, (ov, pvd, pdd) in self.v.cmp_out.items():
                e = st.setdefault(T_, [0, 0.0, 0.0, 0.0, 0]); kk = ov.shape[1]; m_ = ok[:, :kk]
                e[0] += int(m_.sum()); e[1] += float(ov[m_].sum()); e[2] += float(pvd[m_].sum()); e[3] += float(np.minimum(1.0, pvd[m_] / np.maximum(pdd[m_], 1e-9)).sum())
                e[4] += int((eq[:, :kk] & m_).sum())
                ms_ = m_ & ~eq[:, :kk]; r2_ = ms_ & self.v.cmp_r2[:, :kk]           # misses on same-context positions; of those, drafter token = verifier's 2nd choice
                f = self.sstat2.setdefault(T_, [0, 0.0, 0, 0.0]) if hasattr(self, 'sstat2') else None
                if f is None: self.sstat2 = {}; f = self.sstat2.setdefault(T_, [0, 0.0, 0, 0.0])
                f[0] += int(ms_.sum()); f[1] += float(pvd[ms_].sum()); f[2] += int(r2_.sum()); f[3] += float(pvd[r2_].sum())
        if self.v.cmp_logits is not None and getattr(g, 'last_ch', None) is not None:
            # 2026-11-11 tree bound: at each user's FIRST rejected draft token, is the verifier's token the drafter's 2nd choice there, and how does that
            # position rank among the chain positions by drafter top-2 margin (0 = least confident)? -> value of m sibling rows in the verify block
            a1 = np.where(eq.all(1), K, eq.argmin(1)); Lc1 = np.minimum(g.last_ch[1], K); tl = getattr(self, 'tree_log', None)
            if tl is None: tl = self.tree_log = []
            t2 = g.gdlog[:, :K].float().topk(2, -1); mgd = (t2.values[..., 0] - t2.values[..., 1]).cpu().numpy(); alt = t2.indices[..., 1].cpu().numpy()
            for b in range(len(users)):
                a_, L_ = int(a1[b]), int(Lc1[b])
                self.__dict__.setdefault('tree_raw', []).append((a_, L_, int(a_ < K and alt[b, a_] == gv[b, a_]), int((drafts[b, :a_] >= 151643).any() or gv[b, min(a_, K)] >= 151643),
                                                                 [round(float(x), 2) for x in mgd[b]]))
                if a_ >= K or a_ >= L_: tl.append((-1, 0, L_, a_)); continue          # no miss inside the drafter-checked chain
                tl.append((int((mgd[b, :L_] < mgd[b, a_]).sum()), int(alt[b, a_] == gv[b, a_]), L_, a_))
        if getattr(self.v, 'tie_ok', None) is not None:      # exact ties: the draft token is as much an argmax as the verifier's pick
            eq2 = eq | self.v.tie_ok[:, :K]; sw_ = np.cumprod(eq2, 1).astype(bool) & ~eq
            self.ntie = getattr(self, 'ntie', 0) + int(sw_.sum())
            if getattr(self.v, 'sw_gap', None) is not None and sw_.any():     # how far from the verifier's top were the switched tokens?
                self.sw_log = getattr(self, 'sw_log', []); self.sw_log += list(zip(self.v.sw_gap[0][:, :K][sw_].tolist(), self.v.sw_gap[1][:, :K][sw_].tolist()))
            eq = eq2
        acc = np.where(eq.all(1), K, eq.argmin(1)); tp0 = time.time()
        if getattr(self.v, 'samp_tau', None) is not None: acc = self.v.samp_tau.astype(acc.dtype)       # sampling: the verifier decides the accepted length (gv[b, acc] is the next token)
        if not getattr(self.v, 'fast', False):               # diagnostic: verifier top-2 margin at each rejection
            for b in range(len(users)):
                if int(acc[b]) < K: self.rej_mg = getattr(self, 'rej_mg', []); self.rej_mg.append(float(mg[b, int(acc[b])]))
        lc_ = getattr(g, 'last_ch', None)
        if lc_ is not None and getattr(g, 'use_rec', False):  # tokens accepted beyond the drafter-checked chain (filled guesses)
            Lb = np.minimum(lc_[1], K); self.nfill_acc = getattr(self, 'nfill_acc', 0) + int(np.maximum(acc - Lb, 0).sum())
            self.nshort = getattr(self, 'nshort', 0) + int((lc_[1] < K).sum())
        bs, ps = [], []
        for b, u in enumerate(users):
            a = int(acc[b]); P0 = int(self.v.P[u])
            self.out[u] += drafts[b, :a].tolist() + [int(gv[b, a])]; self.margin[u] += mg[b, :a + 1].tolist()
            if getattr(self, 'lk', None) is not None: self.lk[u].extend(drafts[b, :a].tolist() + [int(gv[b, a])])
            if not hasattr(self, 'prevtok'): self.prevtok = {}
            self.prevtok[u] = int(drafts[b, a - 1]) if a > 0 else int(self.bonus[u])
            self.bonus[u] = int(gv[b, a]); self.v.P[u] = P0 + a + 1
            bs += [b] * (a + 1); ps += list(range(P0, P0 + a + 1))
        Kx, Vx = self.v.gather(users[np.asarray(bs)], np.asarray(ps))
        g.put(np.asarray(bs), np.asarray(ps), Kx, Vx)
        g.set_start([self.bonus[u] for u in users], self.v.P[users])
        dfl = getattr(self, 'dfl', None)
        if dfl is not None and getattr(g, 'use_dfl', False) and getattr(self.v, 'last_feats', None) is not None:
            dv_ = self.v.m.dev; bi_ = torch.from_numpy(np.asarray(bs)).to(dv_); st_ = np.concatenate([np.arange(int(a_) + 1) for a_ in acc]); ri_ = torch.from_numpy(st_).to(dv_)
            dfl.ingest(torch.from_numpy(users[np.asarray(bs)].astype(np.int64)).to(dv_), torch.from_numpy(np.asarray(ps, dtype=np.int64)).to(dv_), [f[bi_, ri_] for f in self.v.last_feats], timed=getattr(self, 'dfl_timed', False))
            pv_ = getattr(self, 'dfl_prev', None)
            if pv_ is not None:      # how much of the previous proposal block matched what was actually emitted this round
                stt = self.__dict__.setdefault('dfl_stat', [0, 0, 0])
                for b in range(len(users)):
                    a_ = int(acc[b]); em = list(drafts[b, :a_]) + [int(gv[b, a_])]; m_ = 0
                    while m_ < min(len(em), pv_.shape[1]) and int(pv_[b, m_]) == int(em[m_]): m_ += 1
                    stt[0] += m_; stt[1] += int(int(pv_[b, 0]) == int(em[0])); stt[2] += 1
            self.dfl_propose(g)
        if getattr(g, 'use_rec', False):          # GPU cascade state for the next round: token before the bonus, carried proposals
            g.prev_np = np.asarray([self.prevtok[u] for u in users], dtype=np.int64); g.carry_np = None
            mode = getattr(g, 'carry', False)
            if mode and g.last_ch is not None:
                ch_, jb_ = g.last_ch; k2_ = g.cq - 1; cn = np.full((len(users), k2_), -1, dtype=np.int64); ncar = 0; nus = 0
                for b in range(len(users)):
                    tails = carry_tails(ch_[b], int(jb_[b]), drafts[b], gv[b], int(acc[b]), K)
                    if getattr(self, 'vlog', None) is not None: self.vlog.append((users[b], len(self.out[users[b]]) - 1, int(acc[b]) == K, tails))
                    t_ = tails.get('full') if int(acc[b]) == K and 'full' in tails else (tails.get(mode) if mode in ('vt', 'dt') else None)
                    if t_ is not None and len(t_):
                        t_ = t_[:k2_]; cn[b, :len(t_)] = t_; ncar += len(t_); nus += 1
                if mode != 'stat': g.carry_np = cn
                self.ncarry = getattr(self, 'ncarry', 0) + ncar; self.ncarry_users = getattr(self, 'ncarry_users', 0) + nus
        self.tpost = getattr(self, 'tpost', []) + [time.time() - tp0]
        nb = Kx.numel() * Kx.element_size() * 2; self.kv_bytes += nb
        return acc, tv, nb


def carry_tails(ch, L, d, gv, a, K):
    """Proposals for the tokens that follow the new bonus token, from what the last round already computed (all are only
    proposals: the drafter and the verifier still check every one, so output stays exact).
    ch[:L] = drafted chain (may exceed K), d = the K drafts verified (ch[:K], padded if L < K), gv[i] = verifier token at
    draft index i (given d[:i]), a = accepted count, bonus = gv[a].
      full: every draft accepted and the drafter's next token equals the bonus -> the chain simply continues: ch[K+1:L]
      dt  : drafter tail assuming the verifier only substituted one token: ch[a+1:L]
      vt  : verifier tail under the same assumption: gv[a+1 .. Leff] (its own predictions after the mismatch), then ch beyond;
            if the bonus equals the drafter's NEXT token (the verifier skipped one), shift by one."""
    out = {}; Le = min(L, K)
    if a == K:
        if L > K + 1 and int(ch[K]) == int(gv[K]): out['full'] = [int(x) for x in ch[K + 1:L]]
        elif L > K + 1: out['dt'] = out['vt'] = [int(x) for x in ch[K + 1:L]]
        return out
    if a >= Le: return out                         # the mismatch was on padding: nothing was drafted beyond
    sh = 1 if (a + 1 < Le and int(gv[a]) == int(d[a + 1])) else 0          # deletion: bonus == next draft
    out['dt'] = [int(x) for x in ch[a + 1 + sh:L]]
    out['vt'] = [int(x) for x in gv[a + 1 + sh:Le + 1]] + ([int(x) for x in ch[Le + 1:L]] if L > Le + 1 else [])
    return out


def verify_multi(sysm, gs, drafts):
    """one verifier step for all users of several groups (each drafted concurrently on its own stream)."""
    K = drafts[0].shape[1]; users = np.concatenate([g.users for g in gs]); d = np.concatenate(drafts)
    toks = np.concatenate([np.array([[sysm.bonus[u]] for u in users], dtype=np.int64), d], 1)
    t0 = time.time(); gv = sysm.v.step(users, toks); tv = time.time() - t0; mg = sysm.v.margin; sysm.vtiming.append(sysm.v.timing)
    eq = (d == gv[:, :K]); acc = np.where(eq.all(1), K, eq.argmin(1))
    off = 0; nbt = 0
    tp0 = time.time()
    for g in gs:
        bs, ps = [], []
        for b, u in enumerate(g.users):
            i = off + b; a = int(acc[i]); P0 = int(sysm.v.P[u])
            sysm.out[u] += d[i, :a].tolist() + [int(gv[i, a])]; sysm.margin[u] += mg[i, :a + 1].tolist()
            if not hasattr(sysm, 'prevtok'): sysm.prevtok = {}
            sysm.prevtok[u] = int(d[i, a - 1]) if a > 0 else int(sysm.bonus[u])
            sysm.bonus[u] = int(gv[i, a]); sysm.v.P[u] = P0 + a + 1
            bs += [b] * (a + 1); ps += list(range(P0, P0 + a + 1))
        Kx, Vx = sysm.v.gather(g.users[np.asarray(bs)], np.asarray(ps))
        g.put(np.asarray(bs), np.asarray(ps), Kx, Vx)
        g.set_start([sysm.bonus[u] for u in g.users], sysm.v.P[g.users])
        if getattr(g, 'use_rec', False):
            g.prev_np = np.asarray([sysm.prevtok[u] for u in g.users], dtype=np.int64)
            if getattr(g, 'carry', False) and g.last_ch is not None:
                ch_, jb_ = g.last_ch; k2_ = g.cq - 1; cn = np.full((len(g.users), k2_), -1, dtype=np.int64); ncar = 0
                for b in range(len(g.users)):
                    i = off + b
                    if int(acc[i]) == K and int(jb_[b]) > K + 1 and int(ch_[b, K]) == int(gv[i, K]):
                        t_ = ch_[b, K + 1:min(int(jb_[b]), K + 1 + k2_)]; cn[b, :len(t_)] = t_; ncar += len(t_)
                g.carry_np = cn; sysm.ncarry = getattr(sysm, 'ncarry', 0) + ncar
            else: g.carry_np = None
        nbt += Kx.numel() * Kx.element_size() * 2; off += len(g.users)
    sysm.kv_bytes += nbt
    sysm.tpost = getattr(sysm, 'tpost', []) + [time.time() - tp0]
    return acc, tv, nbt


def run_spec(sysm, rounds, limit_S, concurrent=False, adaptive=None):
    """1 group: draft then verify (one device or two). 2 groups: ping-pong (drafter on group b while verifier checks a).
    Returns per-round records (wall time, verifier wall, drafter GPU ms, accepted counts)."""
    gs = sysm.groups; K = sysm.K; recs = []
    users_all = np.concatenate([g.users for g in gs])
    if concurrent:          # all groups drafted at once (separate streams, one GPU), verified together
        for r in range(rounds):
            if (sysm.v.P[users_all] + K + 1 > limit_S).any(): break
            t0 = time.time()
            for g in gs: g.launch(K)
            ds = [g.wait(K)[0] for g in gs]; tdw = time.time() - t0
            acc, tv, nb = verify_multi(sysm, gs, ds)
            recs.append(dict(r=r, t=time.time() - t0, td_wall=tdw, td_gpu=1000 * tdw, tv=tv, acc=acc.tolist(), kv_bytes=nb, group=0))
        return recs
    if len(gs) == 1:
        g = gs[0]
        for r in range(rounds):
            if (sysm.v.P[users_all] + K + 1 > limit_S).any(): break
            t0 = time.time()
            npass = None
            if getattr(g, 'use_rec', False):
                d, td, npass = g.cascade_gpu(K, getattr(g, 'passes', None), getattr(g, 'Kdraft', None))
                sysm.chain_lens = getattr(sysm, 'chain_lens', []) + [float(np.mean(g.chain_len))]
            elif getattr(g, 'cq', 0) and getattr(sysm, 'lk', None) is not None:
                d, td, npass = g.cascade(K, lambda b, chain, k: sysm.lk[g.users[b]].propose(chain, k), getattr(g, 'passes', None),
                                         observe=(lambda b, t_, y_, a_: sysm.lk[g.users[b]].observe(t_, y_, a_)) if hasattr(sysm.lk[g.users[0]], 'observe') else None)
                sysm.chain_lens = getattr(sysm, 'chain_lens', []) + [float(np.mean(g.chain_len))]
            elif isinstance(adaptive, dict) and 'fixed' in adaptive:          # tuner chose plain fixed K (no per-pass checks)
                g.launch(adaptive['fixed']); d, td = g.wait(adaptive['fixed'])
            elif isinstance(adaptive, dict):
                k_ = g.launch_cal(min(K, adaptive.get('cap', K)), adaptive['thr'], adaptive.get('platt'), adaptive.get('kmin', 1)); d, td = g.wait(k_)
            elif adaptive is not None:
                k_ = g.launch_adaptive(K, adaptive); d, td = g.wait(k_)
            else:
                g.launch(K); d, td = g.wait(K)
            tdw = time.time() - t0
            acc, tv, nb = sysm.verify(g, d)
            recs.append(dict(r=r, t=time.time() - t0, td_wall=tdw, td_gpu=td, tv=tv, acc=acc.tolist(), kv_bytes=nb, group=0, k=d.shape[1], npass=npass))
            if getattr(g, 'track_conf', False): recs[-1]['conf'] = g.conf_host[:, :d.shape[1]].numpy().round(5).tolist()
        return recs
    a, b = gs
    if getattr(a, 'use_rec', False):      # 2026-11-11 one-GPU ping-pong with the GPU cascade: group b drafts (own stream) while the verifier checks group a
        a.casc_launch(K, a.passes, getattr(a, 'Kdraft', None)); da, _, _ = a.casc_wait(K)
        for r in range(rounds):
            if (sysm.v.P[users_all] + K + 1 > limit_S).any(): break
            t0 = time.time()
            b.casc_launch(K, b.passes, getattr(b, 'Kdraft', None))
            acc, tv, nb = sysm.verify(a, da)
            db, td, npass = b.casc_wait(K); t = time.time() - t0
            sysm.chain_lens = getattr(sysm, 'chain_lens', []) + [float(np.mean(b.chain_len))]
            recs.append(dict(r=r, t=t, td_gpu=td, tv=tv, acc=acc.tolist(), kv_bytes=nb, group=int(a is not gs[0]), k=da.shape[1], npass=npass))
            a, b, da = b, a, db
        return recs
    a.launch(K); da, _ = a.wait(K)
    for r in range(rounds):
        if (sysm.v.P[users_all] + K + 1 > limit_S).any(): break
        t0 = time.time()
        b.launch(K)                                   # drafter device: group b (async)
        acc, tv, nb = sysm.verify(a, da)              # verifier device: group a, then a's accepted K/V -> drafter
        db, td = b.wait(K); t = time.time() - t0
        recs.append(dict(r=r, t=t, td_gpu=td, tv=tv, acc=acc.tolist(), kv_bytes=nb, group=int(a is not gs[0])))
        a, b, da = b, a, db
    return recs


@torch.no_grad()
def plain(ver, users, bonus, steps):
    """reference greedy decoding with the verifier alone (q=1). Returns outputs per user and per-step wall times."""
    users = np.asarray(users); tok = np.array([[bonus[u]] for u in users], dtype=np.int64); out = {u: [] for u in users}; ts = []
    mg = {u: [] for u in users}; tim = []
    for _ in range(steps):
        t0 = time.time(); g = ver.step(users, tok); ts.append(time.time() - t0); tim.append(ver.timing)
        ver.P[users] += 1
        for i, u in enumerate(users): out[u].append(int(g[i, 0])); mg[u].append(float(ver.margin[i, 0]))
        tok = g
    plain.margin, plain.timing = mg, tim
    return out, ts


# ----------------------------------------------------------------------------------------------- residual rotation
def hadamard(n, device='cpu'):
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < n: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    assert H.shape[0] == n, n
    return H


@torch.no_grad()
def rotate_state_dict(sd, cfg, dev, seed=0, out_dtype=torch.bfloat16):
    """QuaRot-style residual-stream rotation folded into the weights (same function, outlier-free hidden state):
    h' = h Q with Q = H diag(s) / sqrt(n). RMSNorm weights fold into the following linears (norms become unit weight).
    q/k/v/gate/up: W diag(ln) Q ; o/down: Q^T W ; embed: E Q ; lm head: W diag(norm) Q. K/V and q/k norms are unchanged."""
    n = cfg['hidden_size']; L = cfg['num_hidden_layers']
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float()
    Q = (hadamard(n) * s[None, :] / math.sqrt(n)).to(dev)
    f = lambda k: sd[k].to(dev, torch.float32)
    out = dict(sd)
    def put(k, W): out[k] = W.to(out_dtype).cpu()
    put('model.embed_tokens.weight', f('model.embed_tokens.weight') @ Q)
    lmk = 'lm_head.weight' if 'lm_head.weight' in sd else 'model.embed_tokens.weight'
    put('lm_head.weight', (f(lmk) * f('model.norm.weight')[None, :]) @ Q)
    out['model.norm.weight'] = torch.ones(n, dtype=out_dtype)
    for i in range(L):
        p = f'model.layers.{i}.'
        ln1, ln2 = f(p + 'input_layernorm.weight'), f(p + 'post_attention_layernorm.weight')
        for k in ('self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight'): put(p + k, (f(p + k) * ln1[None, :]) @ Q)
        for k in ('mlp.gate_proj.weight', 'mlp.up_proj.weight'): put(p + k, (f(p + k) * ln2[None, :]) @ Q)
        for k in ('self_attn.o_proj.weight', 'mlp.down_proj.weight'): put(p + k, Q.t() @ f(p + k))
        out[p + 'input_layernorm.weight'] = torch.ones(n, dtype=out_dtype); out[p + 'post_attention_layernorm.weight'] = torch.ones(n, dtype=out_dtype)
    return out



# ----------------------------------------------------------------------------------------------- linear correction
class _FullCacheAtt:
    """target: chunk [s, s+n) of a prefilled user attends causally to its own cache [0, s+i] (no writes)."""
    def __init__(self, Kc, Vc, s, n, G): self.K, self.V, self.s, self.n, self.G = Kc, Vc, s, n, G
    def write(self, i, k, v): pass
    def attend(self, i, q):
        n, s = self.n, self.s; dev = q.device
        k = self.K[i].repeat_interleave(self.G, 1).transpose(0, 1)[None]; v = self.V[i].repeat_interleave(self.G, 1).transpose(0, 1)[None]
        mask = torch.arange(s + n, device=dev)[None, :] <= (s + torch.arange(n, device=dev))[:, None]
        return F.scaled_dot_product_attention(q.transpose(0, 1)[None], k, v, attn_mask=mask)[0].transpose(0, 1)


class _WindowCacheAtt(_FullCacheAtt):
    """drafter: query at s+i attends the 4 sinks + the last N cached positions [s+i-N, s+i] (verifier K/V)."""
    def __init__(self, Kc, Vc, s, n, G, N): super().__init__(Kc, Vc, s, n, G); self.N = N
    def attend(self, i, q):
        n, s, N = self.n, self.s, self.N; dev = q.device
        j = torch.arange(s + n, device=dev)[None, :]; p = (s + torch.arange(n, device=dev))[:, None]
        mask = (j <= p) & ((j < SINKS) | (j >= p - N))
        k = self.K[i].repeat_interleave(self.G, 1).transpose(0, 1)[None]; v = self.V[i].repeat_interleave(self.G, 1).transpose(0, 1)[None]
        return F.scaled_dot_product_attention(q.transpose(0, 1)[None], k, v, attn_mask=mask)[0].transpose(0, 1)


@torch.no_grad()
def hidden_pairs(ver, mv, md, prompts, chunks, N):
    """(drafter lm-input, target lm-input) at prompt positions: chunks = [(user/prompt p, start s, length n)]."""
    X, Y = [], []; G = mv.H // mv.KVH; L, KVH, D = mv.L, mv.KVH, mv.D
    for p, s, n in chunks:
        ids = torch.tensor(prompts[p][s:s + n], device=mv.dev); pos = torch.arange(s, s + n, device=mv.dev)
        Kc = ver.flat(ver.Kc)[:, p * ver.S:p * ver.S + s + n]; Vc = ver.flat(ver.Vc)[:, p * ver.S:p * ver.S + s + n]
        mv.forward_ref(ids, pos, _FullCacheAtt(Kc, Vc, s, n, G), lm=False); Y.append(mv.last_x.float())
        md.forward_ref(ids.to(md.dev), pos.to(md.dev), _WindowCacheAtt(Kc.to(md.dev), Vc.to(md.dev), s, n, G, N), lm=False); X.append(md.last_x.float().to(mv.dev))
    return torch.cat(X), torch.cat(Y)


@torch.no_grad()
def fit_correction(X, Y, Wlm, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), holdout=0.2):
    """ridge fit of Y - X ~ [X, 1] B; picks lambda by held-out argmax agreement under the BF16 lm head."""
    n = X.shape[0]; perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(X.device)
    te, tr = perm[:int(n * holdout)], perm[int(n * holdout):]
    Xa = torch.cat([X, torch.ones(n, 1, device=X.device)], 1); D = Y - X
    G = Xa[tr].t() @ Xa[tr]; R = Xa[tr].t() @ D[tr]; sc = G.diagonal().mean()
    am = lambda Z: torch.cat([(Z[i:i + 2048].to(Wlm.dtype) @ Wlm.t()).argmax(-1) for i in range(0, Z.shape[0], 2048)])
    tgt = am(Y[te]); base = float((am(X[te]) == tgt).float().mean()); res = {}
    best = (base, None, None)
    for lam in lams:
        B = torch.linalg.solve(G + lam * sc * torch.eye(G.shape[0], device=G.device), R)
        agree = float((am(X[te] + Xa[te] @ B) == tgt).float().mean()); res[lam] = agree
        if agree > best[0]: best = (agree, lam, B)
    return dict(base=base, by_lambda=res, best_agree=best[0], best_lambda=best[1], n_train=len(tr), n_test=len(te)), best[2]


def train_correction(X, Y, Wlm, ranks=(64, 512), steps=1500, lr=2e-3, bs=1024, holdout=0.2, log=None):
    """low-rank + bias correction x' = x + (x U) V^T + b of the drafter's lm-head input, trained to minimize
    KL(target next-token distribution || drafter's) under the frozen BF16 lm head; best rank/step by held-out argmax."""
    n = X.shape[0]; dev = X.device; d = X.shape[1]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)
    te, tr = perm[:int(n * holdout)], perm[int(n * holdout):]
    Wb = Wlm.to(torch.bfloat16)
    def logits(Z): return (Z.to(torch.bfloat16) @ Wb.t()).float()
    with torch.no_grad():
        tgt_te = torch.cat([logits(Y[te][i:i + 2048]).argmax(-1) for i in range(0, len(te), 2048)])
        def agree(U, V, b):
            out = []
            for i in range(0, len(te), 2048):
                x = X[te][i:i + 2048]; out.append(logits(x + (x @ U) @ V.t() + b).argmax(-1))
            return float((torch.cat(out) == tgt_te).float().mean())
        base = agree(torch.zeros(d, 1, device=dev), torch.zeros(d, 1, device=dev), torch.zeros(d, device=dev))
    res = {'base': base}; best = (base, None)
    for r in ranks:
        g = torch.Generator(device=dev).manual_seed(r)
        U = torch.zeros(d, r, device=dev, requires_grad=True)
        V = (torch.randn(d, r, device=dev, generator=g) / math.sqrt(d)).requires_grad_(True)
        b = torch.zeros(d, device=dev, requires_grad=True)
        opt = torch.optim.Adam([U, V, b], lr=lr)
        for st in range(steps):
            idx = tr[torch.randint(0, len(tr), (bs,), device=dev)]
            x, y = X[idx], Y[idx]
            with torch.no_grad(): pt = torch.softmax(logits(y), -1)
            lq = torch.log_softmax(((x + (x @ U) @ V.t() + b).to(torch.bfloat16) @ Wb.t()).float(), -1)
            loss = -(pt * lq).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if (st + 1) % 300 == 0:
                a = agree(U.detach(), V.detach(), b.detach()); res[f'r{r}_s{st + 1}'] = a
                if log: log(f'rank {r} step {st + 1} loss {float(loss):.4f} held-out agree {a:.4f}')
                if a > best[0]: best = (a, (U.detach().clone(), V.detach().clone(), b.detach().clone()))
    res['best'] = best[0]
    return res, best[1]
