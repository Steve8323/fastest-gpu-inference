"""GPU ops: FlashInfer norm/activation kernels and one Triton kernel for RoPE + K/V cache write + query layout."""
import math
import torch
import solo as S

_K = None
_KA = None
_SLOTS = {}
QB, BK = 16, 64
QBL = 16                 # query rows per attention program when a pass has many rows (fewer programs re-read the same keys)
SRCK = 0                 # > 0: tree verification rotates the scratch keys inside the attention kernel in chunks of SRCK rows (no rope kernel)
ATT_STAGES = 0           # software-pipelining stages of the attention kernel's key loop (0 = Triton default)
ATT_WARPS = 0            # warps per attention program (0 = default: 4, or 8 when QB > 16)
SPLITK = 1               # key splits of the attention kernel (set > 1 while capturing the long-context graph)
_PB = {}
BKS = {}                  # head dim -> key block size of the attention kernels (default BK)
NEG = float('-inf')
PDL = True               # programmatic dependent launch for the Triton kernels (off under the CPU interpreter)
FORCE_FUSED = False      # tests: run the bookkeeping kernels on fp32 inputs too
BW = 4                   # warps of the single-program bookkeeping kernels (merge, tree step, select, tree final, accept)
ACC2 = False             # accept / tree-final kernels: ancestor checks by memory gathers over AMAX links instead of one-hot sums over NAT


def _get_attn():
    """flash-style decode attention over a slot cache: programs = (kv head, block of QB query rows); keys in blocks of BK
    up to the visible bound; scores and P.V on tensor cores (bf16 in, fp32 accumulate), online softmax in fp32."""
    global _KA
    if _KA is not None: return _KA
    import triton
    import triton.language as tl

    @triton.jit
    def k_attn(q_ptr, k_ptr, v_ptr, mask_ptr, bound_ptr, out_ptr, MG, SL, scale,
               G: tl.constexpr, D: tl.constexpr, HD: tl.constexpr, QB: tl.constexpr, BK: tl.constexpr, PDL: tl.constexpr = False):
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        j = tl.program_id(0); qb = tl.program_id(1)
        r = qb * QB + tl.arange(0, QB); rv = r < MG
        od = tl.arange(0, D); ok = tl.arange(0, BK)
        q = tl.load(q_ptr + (j * MG + r)[:, None] * D + od[None, :], mask=rv[:, None], other=0.0)
        m = r // G
        send = tl.load(bound_ptr).to(tl.int32)
        mi = tl.full([QB], -1e30, tl.float32); li = tl.zeros([QB], tl.float32); acc = tl.zeros([QB, D], tl.float32)
        for s0 in range(0, send, BK):
            ks = s0 + ok; kv = ks < SL
            kk = tl.load(k_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(kk)) * scale
            mk = tl.load(mask_ptr + m[:, None] * SL + ks[None, :], mask=rv[:, None] & kv[None, :], other=float('-inf')).to(tl.float32)
            sc = sc + mk
            mn = tl.maximum(mi, tl.max(sc, axis=1))
            al = tl.exp(mi - mn); p = tl.exp(sc - mn[:, None])
            li = li * al + tl.sum(p, axis=1)
            vv = tl.load(v_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            acc = acc * al[:, None] + tl.dot(p.to(tl.bfloat16), vv)
            mi = mn
        o = acc / li[:, None]
        tl.store(out_ptr + (m * HD + (j * G + r % G) * D)[:, None] + od[None, :], o.to(tl.bfloat16), mask=rv[:, None])
    _KA = k_attn
    return _KA


def _get_kernel():
    global _K
    if _K is not None: return _K
    import triton
    import triton.language as tl

    @triton.jit
    def k_rope_kv(qkv, cs, pos, slots, qo, ko, vo, qn, kn, eps, MG, SL, H: tl.constexpr, KVH: tl.constexpr, G: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
                  QKN: tl.constexpr = False, PDL: tl.constexpr = False):
        """per (row, kv head): rotate k and the G query heads (optionally RMSNorm over each head's D values first, weights qn/kn),
        write k/v to the cache slot and q in [KVH, M*G, D] layout."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        m = tl.program_id(0); j = tl.program_id(1)
        p = tl.load(pos + m); s = tl.load(slots + m)
        o = tl.arange(0, HALF); od = tl.arange(0, D)
        cos = tl.load(cs + p * D + o); sin = tl.load(cs + p * D + HALF + o)
        row = qkv + m * ((H + 2 * KVH) * D)
        kb = row + (H + j) * D
        a = tl.load(kb + o).to(tl.float32); b = tl.load(kb + HALF + o).to(tl.float32)
        if QKN:
            r = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / D + eps)
            a = (a * r).to(tl.bfloat16).to(tl.float32) * tl.load(kn + o).to(tl.float32); b = (b * r).to(tl.bfloat16).to(tl.float32) * tl.load(kn + HALF + o).to(tl.float32)
        kd = ko + (j * SL + s) * D
        tl.store(kd + o, (a * cos - b * sin).to(tl.bfloat16)); tl.store(kd + HALF + o, (b * cos + a * sin).to(tl.bfloat16))
        tl.store(vo + (j * SL + s) * D + od, tl.load(row + (H + KVH + j) * D + od))
        for g in tl.static_range(G):
            qb = row + (j * G + g) * D
            a = tl.load(qb + o).to(tl.float32); b = tl.load(qb + HALF + o).to(tl.float32)
            if QKN:
                r = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / D + eps)
                a = (a * r).to(tl.bfloat16).to(tl.float32) * tl.load(qn + o).to(tl.float32); b = (b * r).to(tl.bfloat16).to(tl.float32) * tl.load(qn + HALF + o).to(tl.float32)
            qd = qo + (j * MG + m * G + g) * D
            tl.store(qd + o, (a * cos - b * sin).to(tl.bfloat16)); tl.store(qd + HALF + o, (b * cos + a * sin).to(tl.bfloat16))
    _K = k_rope_kv
    return _K


class FastOps(S.TorchOps):
    name = 'fast'

    def __init__(self, triton_rope=True, fi_norm=True, triton_attn=True, sort_topk=True, fused_tree=True):
        self.triton_rope, self.fi_norm, self.triton_attn, self.sort_topk, self.fused_tree = triton_rope, fi_norm, triton_attn, sort_topk, fused_tree

    fused_tree = True
    attn3 = False            # fused rope/attention/quantize kernel (switched on by the runner after its unit check)

    def attend3(self, qkv, pos, cs, KV, wslots, spec, H, KVH, D, lin_o, self_ok, qkn=None, win=0, ksp=0):
        return _attend3(qkv, pos.contiguous(), cs, KV, wslots, spec, H, KVH, D, lin_o, self_ok and self.attn3_self and qkn is None, self, qkn, win, ksp)
    attn3_self = True
    draft_in = False         # fused draft-head input kernel (switched on by the runner after its unit check)

    fused_samp = True

    def head_topk(self, logits, d2t, k, samp=None, pos=None, nv=None, cal=None, seen=None, rep_pen=1.0):
        if not (self.fused_tree and (logits.dtype == torch.bfloat16 or FORCE_FUSED)): return super().head_topk(logits, d2t, k, samp, pos, nv, cal=cal, seen=seen, rep_pen=rep_pen)
        if samp is None: return _head_topk(logits, d2t, k, nv=nv, cal=cal, seen=seen, rep_pen=rep_pen)
        if not self.fused_samp: return super().head_topk(logits, d2t, k, samp, pos, nv, cal=cal, seen=seen, rep_pen=rep_pen)
        return _head_topk_s(logits, d2t, k, samp, pos, 2, 2.0, nv)

    def head_topk_at(self, logits, idx, d2t, k, out_val, out_tok, nv=None, cal=None, seen=None, rep_pen=1.0):
        if not (self.fused_tree and (logits.dtype == torch.bfloat16 or FORCE_FUSED)): return super().head_topk_at(logits, idx, d2t, k, out_val, out_tok, nv, cal=cal, seen=seen, rep_pen=rep_pen)
        _head_topk(logits, d2t, k, roff=idx, val=out_val, tok=out_tok, nv=nv, cal=cal, seen=seen, rep_pen=rep_pen)

    def pick_lit(self, logits, rule, seen=None, rep_pen=1.0):
        if not (self.fused_tree and (logits.dtype == torch.bfloat16 or FORCE_FUSED)): return super().pick_lit(logits, rule, seen=seen, rep_pen=rep_pen)
        return _pick_lit(logits, rule, seen=seen, rep_pen=rep_pen)

    def commit(self, eng, feats):
        t = eng.t
        if not (self.fused_tree and feats is not None and eng.AMAX <= 16 and (t.KV.dtype == torch.bfloat16 or FORCE_FUSED)): return super().commit(eng, feats)
        kt = _get_tree(); NF = feats.shape[0]
        kt['commit'][(t.KV.shape[0] * t.KV.shape[1] * t.KV.shape[2],)](t.KV, eng.path, eng.dst, t.KV.shape[3], D=t.KV.shape[4], AMAX=eng.AMAX, num_warps=2, PDL=PDL, launch_pdl=PDL)
        kt['fcopy'][(eng.AMAX, NF)](feats, eng.path, eng.accF, eng.st2, eng.st, feats.shape[1], HS=feats.shape[2], NF=NF, num_warps=4, PDL=PDL, launch_pdl=PDL)

    fast_argmax = True

    def pick(self, logits, pos, samp=None, seen=None, rep_pen=1.0):
        kern = self.fused_tree and (logits.dtype == torch.bfloat16 or FORCE_FUSED)
        if samp is None:
            if not (kern and self.fast_argmax): return super().pick(logits, pos, samp, seen=seen, rep_pen=rep_pen)
            key = (logits.shape[1], str(logits.device))                 # exact argmax through the chunk kernels (torch's reduce kernel takes ~38 us on 60 x 128K)
            if key not in _ZD: _ZD[key] = torch.zeros(logits.shape[1], dtype=torch.long, device=logits.device)
            return _head_topk(logits, _ZD[key], 1, seen=seen, rep_pen=rep_pen)[1][:, 0]
        if not (kern and self.fused_samp): return super().pick(logits, pos, samp, seen=seen, rep_pen=rep_pen)
        return _head_topk_s(logits, None, 1, samp, pos, 1, samp[2])[1][:, 0]

    def tree_step(self, val, tok, sc, csi, A, eng, i):
        return _tree_step(val, tok, sc, csi, A, eng, i) if self.fused_tree else super().tree_step(val, tok, sc, csi, A, eng, i)

    def tree_final(self, eng):
        return _tree_final(eng) if self.fused_tree else super().tree_final(eng)

    def accept(self, eng, ids, par, A, dpt, tgt, out, lg=None, thr=None, seen=None, rep_pen=1.0):
        return _accept(eng, ids, par, A, dpt, tgt, out, lg, thr, seen=seen, rep_pen=rep_pen) if self.fused_tree else super().accept(eng, ids, par, A, dpt, tgt, out, lg, thr, seen=seen, rep_pen=rep_pen)

    def ngram_mask(self, logits, tok_hist, ids, A, dpt, n, n0, ng):
        if not (self.fused_tree and ng == 5 and (logits.dtype == torch.bfloat16 or FORCE_FUSED)):
            return super().ngram_mask(logits, tok_hist, ids, A, dpt, n, n0, ng)
        _ngram_mask(logits, tok_hist, ids, A, dpt, n, n0)

    def dflash_ctx_write(self, kv, kn_all, cs, pos, wslots, KV, eps):
        if not (self.fused_tree and KV.dtype == torch.bfloat16):
            return super().dflash_ctx_write(kv, kn_all, cs, pos, wslots, KV, eps)
        _dflash_ctx_write(kv, kn_all, cs, pos, wslots, KV, eps)

    def attend(self, q, K, V, mask, bound, M, H, KVH, D):
        if not self.triton_attn or q.dtype != torch.bfloat16: return super().attend(q, K, V, mask, bound, M, H, KVH, D)
        if isinstance(mask, tuple): return _attend2(q, K, V, mask, M, H, KVH, D)
        G = H // KVH; MG = M * G; SL = K.shape[1]
        out = torch.empty(M, H * D, dtype=q.dtype, device=q.device)
        _get_attn()[(KVH, -(-MG // QB))](q, K, V, mask, bound, out, MG, SL, 1.0 / (D ** 0.5), G=G, D=D, HD=H * D, QB=QB, BK=BK, num_warps=4, PDL=PDL, launch_pdl=PDL)
        return out

    def topk(self, x, k):
        """two-level top-k with small sorts (torch.topk's radix select costs ~25 us per call here): the top-k elements of a
        row lie in the k blocks of 128 with the largest block maxima."""
        if not self.sort_topk: return super().topk(x, k)
        R, N = x.shape
        if N <= 2048:
            v, i = torch.sort(x, -1, descending=True)
            return v[:, :k].contiguous(), i[:, :k].contiguous()
        assert N % 128 == 0
        xb = x.view(R, N // 128, 128)
        _, bi = torch.sort(xb.amax(-1), -1, descending=True); bi = bi[:, :k]                    # [R, k] block ids
        cand = xb.gather(1, bi[:, :, None].expand(R, k, 128)).reshape(R, k * 128)
        v, li = torch.sort(cand, -1, descending=True); v, li = v[:, :k], li[:, :k]
        return v.contiguous(), bi.gather(1, li // 128) * 128 + li % 128

    def rmsnorm(self, x, w, eps):
        if not self.fi_norm: return super().rmsnorm(x, w, eps)
        import flashinfer
        return flashinfer.norm.rmsnorm(x, w, eps)

    def add_rmsnorm(self, a, h, w, eps):
        if not self.fi_norm: return super().add_rmsnorm(a, h, w, eps)
        import flashinfer
        flashinfer.norm.fused_add_rmsnorm(a, h, w, eps)          # h += a ; a = rmsnorm(h) * w
        return a

    def silu_mul(self, gu):
        if not self.fi_norm: return super().silu_mul(gu)
        import flashinfer
        return flashinfer.activation.silu_and_mul(gu)

    def rope_kv(self, qkv, pos, cs, KV, wslots, H, KVH, D, qkn=None):
        if not self.triton_rope or qkv.dtype != torch.bfloat16: return super().rope_kv(qkv, pos, cs, KV, wslots, H, KVH, D, qkn)
        M = qkv.shape[0]; G = H // KVH; SL = KV.shape[2]
        if isinstance(wslots, slice):
            key = (wslots.start, wslots.stop, str(qkv.device))
            if key not in _SLOTS: _SLOTS[key] = torch.arange(wslots.start, wslots.stop, device=qkv.device)
            wslots = _SLOTS[key]
        q = torch.empty(KVH, M * G, D, dtype=qkv.dtype, device=qkv.device)
        qn, kn, eps = qkn if qkn is not None else (cs, cs, 0.0)
        _get_kernel()[(M, KVH)](qkv, cs, pos.contiguous(), wslots, q, KV[0], KV[1], qn, kn, float(eps), M * G, SL, H=H, KVH=KVH, G=G, D=D, HALF=D // 2,
                                QKN=qkn is not None, num_warps=1, PDL=PDL, launch_pdl=PDL)
        return q


# ---- fused (add +) RMSNorm + NVFP4 quantize and SwiGLU + NVFP4 quantize (Triton), in the exact layout of flashinfer.fp4_quantize:
# packed E2M1 codes (low nibble = even column), E4M3 block-16 scales in the 128x4 swizzled layout. Rule as TRT-LLM:
# sf = e4m3(gx * max|x_block| / 6), code = e2m1_round(x * gx / sf).  (kernels from ~/specdec/twobox/fp4fuse.py)
_KQ = None


def _get_q():
    global _KQ
    if _KQ is not None: return _KQ
    import triton
    import triton.language as tl

    @triton.jit
    def _e2m1(v):
        a = tl.abs(v)
        m = (a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32) \
            + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32)
        return m + 8 * (v < 0).to(tl.int32)

    @triton.jit
    def _quant_store(y, row, col0, gx, q_ptr, sf_ptr, K: tl.constexpr, CHUNK: tl.constexpr, CP4: tl.constexpr):
        yb = tl.reshape(y, [CHUNK // 16, 16])
        amax = tl.max(tl.abs(yb), axis=1)
        sf = tl.minimum(amax * gx / 6.0, 448.0).to(tl.float8e4nv)
        sfd = sf.to(tl.float32)
        scale = tl.where(sfd > 0, gx / sfd, 0.0)
        code = _e2m1(yb * scale[:, None])
        pair = tl.reshape(code, [CHUNK // 2, 2])
        lo, hi = tl.split(pair)
        byte = (lo | (hi << 4)).to(tl.uint8)
        tl.store(q_ptr + row * (K // 2) + col0 // 2 + tl.arange(0, CHUNK // 2), byte)
        c = col0 // 16 + tl.arange(0, CHUNK // 16)
        off = (row // 128) * (CP4 // 4) * 512 + (c // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (c % 4)
        tl.store(sf_ptr + off, sf.to(tl.uint8, bitcast=True))

    @triton.jit
    def k_add_norm_q(a_ptr, h_ptr, w_ptr, q_ptr, sf_ptr, gx, eps, c_ptr, K: tl.constexpr, CP4: tl.constexpr, ADD: tl.constexpr, PDL: tl.constexpr = False,
                     COPY: tl.constexpr = False):
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); o = tl.arange(0, K)
        h = tl.load(h_ptr + row * K + o).to(tl.float32)
        if ADD:
            h = h + tl.load(a_ptr + row * K + o).to(tl.float32)
            hb = h.to(tl.bfloat16); tl.store(h_ptr + row * K + o, hb); h = hb.to(tl.float32)
            if COPY:
                tl.store(c_ptr + row * K + o, hb)
        r = tl.rsqrt(tl.sum(h * h, 0) / K + eps)
        y = ((h * r).to(tl.bfloat16).to(tl.float32) * tl.load(w_ptr + o).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        _quant_store(y, row, 0, gx, q_ptr, sf_ptr, K, K, CP4)

    @triton.jit
    def k_silu_q(gu_ptr, q_ptr, sf_ptr, gx, I: tl.constexpr, CHUNK: tl.constexpr, CP4: tl.constexpr, PDL: tl.constexpr = False):
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); ch = tl.program_id(1); o = ch * CHUNK + tl.arange(0, CHUNK)
        g = tl.load(gu_ptr + row * (2 * I) + o).to(tl.float32); u = tl.load(gu_ptr + row * (2 * I) + I + o).to(tl.float32)
        y = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16).to(tl.float32)
        _quant_store(y, row, ch * CHUNK, gx, q_ptr, sf_ptr, I, CHUNK, CP4)
    @triton.jit
    def k_draft_in(tok_ptr, emb_ptr, hid_ptr, w1_ptr, w2_ptr, q_ptr, sf_ptr, gx, eps, idx_ptr, hdst_ptr, b_ptr, HS: tl.constexpr, CP4: tl.constexpr,
                   PDL: tl.constexpr = False, GATH: tl.constexpr = 0, BIAS: tl.constexpr = False):
        """draft-head input: [rmsnorm(embed[tok]) * w1, rmsnorm(hid) * w2] quantized to NVFP4 (one program per row).
        GATH 1: the row's hid is hid[idx[row]]; GATH 2: hid[idx[0]] for every row; BIAS: + b (bf16 result). With either, the
        row's hid is also written to hdst (a different buffer), which the rest of the pass updates in place."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); o = tl.arange(0, HS)
        t = tl.load(tok_ptr + row)
        e = tl.load(emb_ptr + t * HS + o).to(tl.float32)
        r = tl.rsqrt(tl.sum(e * e, 0) / HS + eps)
        y = ((e * r).to(tl.bfloat16).to(tl.float32) * tl.load(w1_ptr + o).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        _quant_store(y, row, 0, gx, q_ptr, sf_ptr, 2 * HS, HS, CP4)
        if GATH == 1:
            hb = tl.load(hid_ptr + tl.load(idx_ptr + row) * HS + o)
        elif GATH == 2:
            hb = tl.load(hid_ptr + tl.load(idx_ptr) * HS + o)
        else:
            hb = tl.load(hid_ptr + row * HS + o)
        if BIAS:
            hb = (hb.to(tl.float32) + tl.load(b_ptr + o).to(tl.float32)).to(tl.bfloat16)
        if GATH > 0 or BIAS:
            tl.store(hdst_ptr + row * HS + o, hb)
        h = hb.to(tl.float32)
        r2 = tl.rsqrt(tl.sum(h * h, 0) / HS + eps)
        y2 = ((h * r2).to(tl.bfloat16).to(tl.float32) * tl.load(w2_ptr + o).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        _quant_store(y2, row, HS, gx, q_ptr, sf_ptr, 2 * HS, HS, CP4)

    @triton.jit
    def k_qkv_tab(tok_ptr, tab_ptr, g_ptr, idx_ptr, hs_ptr, out_ptr, hd_ptr, GS, GOFF, ROW: tl.constexpr, HS: tl.constexpr, CH: tl.constexpr, BC: tl.constexpr,
                  PDL: tl.constexpr = False):
        """a tree row's q/k/v projection without a GEMM: out[row] = tab[tok[row]] + g[idx[row], GOFF : GOFF + ROW] (bf16 sum), and
        its hidden state hd[row] = hs[idx[row]] (BC: idx[0] for every row). Programs = (row, chunk of CH columns)."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); o = tl.program_id(1) * CH + tl.arange(0, CH)
        t = tl.load(tok_ptr + row)
        if BC:
            ir = tl.load(idx_ptr)
        else:
            ir = tl.load(idx_ptr + row)
        mo = o < ROW
        x = tl.load(tab_ptr + t * ROW + o, mask=mo, other=0.0).to(tl.float32) + tl.load(g_ptr + ir * GS + GOFF + o, mask=mo, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * ROW + o, x.to(tl.bfloat16), mask=mo)
        mh = o < HS
        tl.store(hd_ptr + row * HS + o, tl.load(hs_ptr + ir * HS + o, mask=mh, other=0.0), mask=mh)

    _KQ = (k_add_norm_q, k_silu_q, k_draft_in, k_qkv_tab)
    return _KQ


_QBUF = {}


def _qout(M, K, dev):
    """persistent output buffers per (rows, width, stream): stream-keyed so concurrent 2-stream SpecInfer drafting is race-free."""
    sid = torch.cuda.current_stream(dev).cuda_stream if dev.type == 'cuda' else 0
    key = (M, K, str(dev), sid)
    if key not in _QBUF:
        Mp = -(-M // 128) * 128; cp4 = -(-(K // 16) // 4) * 4
        _QBUF[key] = (torch.empty(M, K // 2, dtype=torch.uint8, device=dev), torch.zeros(Mp * cp4, dtype=torch.uint8, device=dev), cp4)
    return _QBUF[key]


def q_add_norm(a, h, w, gxf, eps, copy=None):
    """h += a (in place, bf16; a None: no add); returns NVFP4 (codes, swizzled scales) of rmsnorm(h) * w. copy: also receives the new h."""
    M, K = h.shape; q, sf, cp4 = _qout(M, K, h.device); assert copy is None or a is not None
    _get_q()[0][(M,)](a if a is not None else h, h, w, q, sf, gxf, float(eps), copy if copy is not None else h, K=K, CP4=cp4, ADD=a is not None,
                      COPY=copy is not None, num_warps=8, PDL=PDL, launch_pdl=PDL)
    return q, sf


def q_draft_in(tok, emb, hid, w1, w2, gxf, eps):
    R, HS = hid.shape; q, sf, cp4 = _qout(R, 2 * HS, hid.device)
    _get_q()[2][(R,)](tok.contiguous(), emb, hid, w1, w2, q, sf, gxf, float(eps), tok, hid, w1, HS=HS, CP4=cp4, num_warps=8, PDL=PDL, launch_pdl=PDL)
    return q, sf


def q_qkv_tab(tok, tab, G, nv, hs, idx, bcast):
    """-> (q/k/v projection [R, ROW] bf16 = tab[tok] + G[idx, nv:], hidden [R, HS] = hs[idx]); see k_qkv_tab."""
    R = tok.shape[0]; ROW = tab.shape[1]; HS = hs.shape[1]; dev = tab.device; assert G.shape[1] == nv + ROW and idx is not None
    out = torch.empty(R, ROW, dtype=tab.dtype, device=dev); hd = torch.empty(R, HS, dtype=hs.dtype, device=dev)
    _get_q()[3][(R, -(-ROW // 1024))](tok.contiguous(), tab, G, idx, hs, out, hd, G.shape[1], int(nv), ROW=ROW, HS=HS, CH=1024, BC=bool(bcast),
                                      num_warps=4, PDL=PDL, launch_pdl=PDL)
    return out, hd


def q_draft_in2(tok, emb, src, w1, w2, gxf, eps, idx=None, bcast=False, bias=None):
    """as q_draft_in with hid = src[idx] (idx None: src; bcast: src[idx[0]] for every row) (+ bias), gathered inside the kernel.
    Returns ((codes, scales), hid): hid is a new [R, HS] buffer unless there is neither a gather nor a bias."""
    R = tok.shape[0]; HS = src.shape[1]; q, sf, cp4 = _qout(R, 2 * HS, src.device)
    g = 0 if idx is None else (2 if bcast else 1); new = g > 0 or bias is not None
    assert g > 0 or src.shape[0] == R
    hd = torch.empty(R, HS, dtype=src.dtype, device=src.device) if new else src
    _get_q()[2][(R,)](tok.contiguous(), emb, src, w1, w2, q, sf, gxf, float(eps), idx if idx is not None else tok, hd, bias if bias is not None else w1,
                      HS=HS, CP4=cp4, GATH=g, BIAS=bias is not None, num_warps=8, PDL=PDL, launch_pdl=PDL)
    return (q, sf), hd


def q_silu(gu, gxf, chunk=1024):
    M, I2 = gu.shape; I = I2 // 2; q, sf, cp4 = _qout(M, I, gu.device)
    _get_q()[1][(M, I // chunk)](gu, q, sf, gxf, I=I, CHUNK=chunk, CP4=cp4, num_warps=4, PDL=PDL, launch_pdl=PDL)
    return q, sf


# ================================================================================================================
# fused-round kernels: rule-based attention visibility, drafter head top-k, tree growth, node selection, acceptance.
# Each has a torch reference in solo.TorchOps (same name); FastOps falls back to it when its flag is off.
# A Triton program never reads memory that it also writes (threads of a program are not ordered against each other).
_KT = None


def _get_tree():
    global _KT
    if _KT is not None: return _KT
    import triton
    import triton.language as tl

    @triton.jit
    def k_attn2(q_ptr, k_ptr, v_ptr, lim_ptr, a_ptr, out_ptr, MG, SL, scale,
                G: tl.constexpr, D: tl.constexpr, HD: tl.constexpr, QB: tl.constexpr, BK: tl.constexpr, SCR: tl.constexpr, NA: tl.constexpr, LOFF: tl.constexpr, PDL: tl.constexpr = False):
        """row m sees committed positions <= lim[m] + LOFF (slot SCR + p) and the scratch slots listed in a[m, :NA]."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        j = tl.program_id(0); qb = tl.program_id(1)
        r = qb * QB + tl.arange(0, QB); rv = r < MG
        od = tl.arange(0, D); ok = tl.arange(0, BK)
        q = tl.load(q_ptr + (j * MG + r)[:, None] * D + od[None, :], mask=rv[:, None], other=0.0)
        m = r // G
        lim = tl.load(lim_ptr + m, mask=rv, other=-1 - LOFF).to(tl.int32) + LOFF
        send = SCR + tl.max(lim, axis=0) + 1
        mi = tl.full([QB], -1e30, tl.float32); li = tl.zeros([QB], tl.float32); acc = tl.zeros([QB, D], tl.float32)
        if NA > 0:
            for s0 in tl.static_range(0, SCR, BK):
                ks = s0 + ok
                vis = (ks[None, :] + 0 * m[:, None]) < 0
                for a in tl.static_range(NA):
                    aa = tl.load(a_ptr + m * NA + a, mask=rv, other=-1)
                    vis = vis | (ks[None, :] == aa[:, None])
                kk = tl.load(k_ptr + (j * SL + ks)[:, None] * D + od[None, :])
                sc = tl.where(vis, tl.dot(q, tl.trans(kk)) * scale, float('-inf'))
                mn = tl.maximum(mi, tl.max(sc, axis=1))
                al = tl.exp(mi - mn); p = tl.exp(sc - mn[:, None])
                li = li * al + tl.sum(p, axis=1)
                vv = tl.load(v_ptr + (j * SL + ks)[:, None] * D + od[None, :])
                acc = acc * al[:, None] + tl.dot(p.to(tl.bfloat16), vv)
                mi = mn
        for s0 in range(SCR, send, BK):
            ks = s0 + ok; kv = ks < SL
            vis = ((ks - SCR)[None, :] <= lim[:, None]) & kv[None, :]
            kk = tl.load(k_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            sc = tl.where(vis, tl.dot(q, tl.trans(kk)) * scale, float('-inf'))
            mn = tl.maximum(mi, tl.max(sc, axis=1))
            al = tl.exp(mi - mn); p = tl.exp(sc - mn[:, None])
            li = li * al + tl.sum(p, axis=1)
            vv = tl.load(v_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            acc = acc * al[:, None] + tl.dot(p.to(tl.bfloat16), vv)
            mi = mn
        o = acc / li[:, None]
        tl.store(out_ptr + (m * HD + (j * G + r % G) * D)[:, None] + od[None, :], o.to(tl.bfloat16), mask=rv[:, None])

    @triton.jit
    def k_head_chunk(x_ptr, cv_ptr, ci_ptr, cm_ptr, cl_ptr, NV, XS, ro_ptr, d2t_ptr, seen_ptr, rep_pen,
                     K: tl.constexpr, CH: tl.constexpr, KP: tl.constexpr, NCHP: tl.constexpr, PDL: tl.constexpr = False,
                     ROFF: tl.constexpr = False, PEN: tl.constexpr = False):
        """per (row, chunk of CH logits): chunk max, sum exp(x - max), and its K largest entries. ROFF: output row r reads
        logits row r + ro[0]. XS: row stride of x (>= NV; columns past NV are not logits). PEN: CTRL repetition penalty."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); ch = tl.program_id(1)
        o = tl.arange(0, CH); idx = ch * CH + o; valid = idx < NV
        if ROFF:
            x = tl.load(x_ptr + (row + tl.load(ro_ptr)) * XS + idx, mask=valid, other=float('-inf')).to(tl.float32)
        else:
            x = tl.load(x_ptr + row * XS + idx, mask=valid, other=float('-inf')).to(tl.float32)
        if PEN:
            tid = idx.to(tl.int64) + tl.load(d2t_ptr + idx, mask=valid, other=0)
            sn = tl.load(seen_ptr + tid, mask=valid, other=0)
            x = tl.where(valid & (sn > 0), tl.where(x > 0.0, x / rep_pen, x * rep_pen), x)
        mx = tl.max(x, axis=0)
        tl.store(cm_ptr + row * NCHP + ch, mx); tl.store(cl_ptr + row * NCHP + ch, tl.sum(tl.exp(x - mx), axis=0))
        base = (row * NCHP + ch) * KP
        for it in tl.static_range(K):
            am = tl.argmax(x, axis=0)
            tl.store(cv_ptr + base + it, tl.max(x, axis=0)); tl.store(ci_ptr + base + it, ch * CH + am)
            x = tl.where(o == am, float('-inf'), x)

    @triton.jit
    def k_head_merge(cv_ptr, ci_ptr, cm_ptr, cl_ptr, d2t_ptr, val_ptr, tok_ptr, NCH, cal_b, cal_c, cal_d,
                     K: tl.constexpr, KP: tl.constexpr, NCHP: tl.constexpr, PDL: tl.constexpr = False, CAL: tl.constexpr = False):
        """per row: log-sum-exp from the chunk partials, then the K best of the chunk winners -> scores and token ids.
        CAL: OPT-Tree / Sequoia calibrated acceptance log-prob min(0, cal_c + cal_b * log_p) - cal_d."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0)
        oc = tl.arange(0, NCHP); cvd = oc < NCH
        m = tl.load(cm_ptr + row * NCHP + oc, mask=cvd, other=-1e30); l = tl.load(cl_ptr + row * NCHP + oc, mask=cvd, other=0.0)
        M = tl.max(m, axis=0); lse = tl.log(tl.sum(l * tl.exp(m - M), axis=0)) + M
        oo = tl.arange(0, NCHP * KP); ovd = (oo // KP < NCH) & (oo % KP < K)
        v = tl.load(cv_ptr + row * NCHP * KP + oo, mask=ovd, other=float('-inf')); ix = tl.load(ci_ptr + row * NCHP * KP + oo, mask=ovd, other=0)
        for it in tl.static_range(K):
            am = tl.argmax(v, axis=0)
            gi = tl.sum(tl.where(oo == am, ix, 0), axis=0)
            lp = tl.max(v, axis=0) - lse
            if CAL:
                lp = tl.minimum(0.0, cal_c + cal_b * lp) - cal_d
            tl.store(val_ptr + row * K + it, lp)
            tl.store(tok_ptr + row * K + it, gi.to(tl.int64) + tl.load(d2t_ptr + gi))
            v = tl.where(oo == am, float('-inf'), v)

    @triton.jit
    def k_tstat_chunk(x_ptr, cv_ptr, ci_ptr, cm_ptr, cl_ptr, cw_ptr, NV, XS, seen_ptr, rep_pen,
                      K: tl.constexpr, CH: tl.constexpr, KP: tl.constexpr, NCHP: tl.constexpr,
                      PEN: tl.constexpr = False, PDL: tl.constexpr = False):
        """per (row, chunk): chunk max, sum exp(x - max), sum (x - max)*exp(x - max) for exact entropy, and top-K entries."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0); ch = tl.program_id(1)
        o = tl.arange(0, CH); idx = ch * CH + o; valid = idx < NV
        x = tl.load(x_ptr + row * XS + idx, mask=valid, other=-1e30).to(tl.float32)
        if PEN:
            sn = tl.load(seen_ptr + idx, mask=valid, other=0)
            x = tl.where(valid & (sn > 0), tl.where(x > 0.0, x / rep_pen, x * rep_pen), x)
        mx = tl.max(tl.where(valid, x, -1e30), axis=0)
        dx = tl.where(valid, x - mx, 0.0)
        ex = tl.where(valid, tl.exp(dx), 0.0)
        tl.store(cm_ptr + row * NCHP + ch, mx)
        tl.store(cl_ptr + row * NCHP + ch, tl.sum(ex, axis=0))
        tl.store(cw_ptr + row * NCHP + ch, tl.sum(ex * dx, axis=0))
        x = tl.where(valid, x, float('-inf'))
        base = (row * NCHP + ch) * KP
        for it in tl.static_range(K):
            am = tl.argmax(x, axis=0)
            tl.store(cv_ptr + base + it, tl.max(x, axis=0)); tl.store(ci_ptr + base + it, ch * CH + am)
            x = tl.where(o == am, float('-inf'), x)

    @triton.jit
    def k_tstat_merge(cv_ptr, ci_ptr, cm_ptr, cl_ptr, cw_ptr, tgt_ptr, thr_ptr, NCH, p1, p2, p3, p4, log_minp, topp,
                      MODE: tl.constexpr, KS: tl.constexpr, KP: tl.constexpr, NCHP: tl.constexpr,
                      USE_MINP: tl.constexpr = False, USE_TOPP: tl.constexpr = False, PDL: tl.constexpr = False):
        """per target row: exact global argmax + exact full-vocab lse & Shannon entropy H + per-row logit acceptance cutoff thr."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0)
        oc = tl.arange(0, NCHP); cvd = oc < NCH
        m = tl.load(cm_ptr + row * NCHP + oc, mask=cvd, other=-1e30)
        l = tl.load(cl_ptr + row * NCHP + oc, mask=cvd, other=0.0)
        w = tl.load(cw_ptr + row * NCHP + oc, mask=cvd, other=0.0)
        Mmax = tl.max(m, axis=0)
        dm = tl.where(cvd, m - Mmax, 0.0)
        al = tl.where(cvd, tl.exp(dm), 0.0)
        L = tl.sum(al * l, axis=0)
        lse = Mmax + tl.log(L)
        H = tl.maximum(tl.log(L) - tl.sum(al * (w + l * dm), axis=0) / L, 0.0)
        oo = tl.arange(0, NCHP * KP); ovd = (oo // KP < NCH) & (oo % KP < KS)
        v = tl.load(cv_ptr + row * NCHP * KP + oo, mask=ovd, other=float('-inf'))
        ix = tl.load(ci_ptr + row * NCHP * KP + oo, mask=ovd, other=0)
        if USE_TOPP:
            kk = tl.arange(0, 32)
            tv = tl.full([32], float('-inf'), tl.float32)
            am0 = tl.argmax(v, axis=0)
            gi0 = tl.sum(tl.where(oo == am0, ix, 0), axis=0)
            tl.store(tgt_ptr + row, gi0.to(tl.int64))
            for it in tl.static_range(KS):
                am = tl.argmax(v, axis=0); mx = tl.max(v, axis=0)
                tv = tl.where(kk == it, mx, tv)
                v = tl.where(oo == am, float('-inf'), v)
            kvd = kk < KS
            pv = tl.where(kvd, tl.exp(tv - lse), 0.0)
            cex = tl.sum(tl.where(kk[None, :] < kk[:, None], pv[None, :], 0.0), axis=1)
            keep = kvd & ((cex < topp) | (kk == 0))
            z_nuc = tl.min(tl.where(keep, tv, 1e30), axis=0)
        else:
            am0 = tl.argmax(v, axis=0)
            gi0 = tl.sum(tl.where(oo == am0, ix, 0), axis=0)
            tl.store(tgt_ptr + row, gi0.to(tl.int64))
            z_nuc = -1e30 + 0.0 * lse
        if MODE == 1:          # Medusa Typical Acceptance: p(x) >= min(eps, delta * exp(-H))
            thr = lse + tl.minimum(p1 + 0.0 * H, p2 - H)
        elif MODE == 2:        # Speculative Cascades Chow / Prob-Gap Deferral: p_max - p(x) <= gamma
            pmax = tl.exp(Mmax - lse)
            thr = lse + tl.log(tl.maximum(pmax - p1, p2 + 0.0 * pmax))
        elif MODE == 3:        # AdaptiveSpec / Min-p: p(x) >= alpha * p_max
            thr = Mmax + p1
        elif MODE == 4:        # Nucleus (Top-p) support acceptance
            thr = z_nuc
        else:                  # MODE == 5: union of Typical (p1,p2) and Speculative Cascades (p3,p4)
            t_typ = lse + tl.minimum(p1 + 0.0 * H, p2 - H)
            pmax = tl.exp(Mmax - lse)
            t_cas = lse + tl.log(tl.maximum(pmax - p3, p4 + 0.0 * pmax))
            thr = tl.minimum(t_typ, t_cas)
        if USE_MINP:
            thr = tl.maximum(thr, Mmax + log_minp)
        if USE_TOPP and MODE != 4:
            thr = tl.maximum(thr, z_nuc)
        tl.store(thr_ptr + row, thr)

    @triton.jit
    def k_tree_step(val_ptr, tok_ptr, sc_ptr, csi_ptr, a_in, cs_ptr, ct_ptr, par_ptr, sc_out, csi_out, oi_out, tok_out, a_out, off_c, off_p, bias,
                    TK: tl.constexpr, KP: tl.constexpr, NA: tl.constexpr, LVL: tl.constexpr, LAST: tl.constexpr, VSTR: tl.constexpr = -1, PDL: tl.constexpr = False):
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        r = tl.arange(0, KP); rvd = r < TK; v2 = rvd[:, None] & rvd[None, :]
        vs = TK if VSTR < 0 else VSTR          # VSTR 0: every parent shares the one row of children
        val = tl.load(val_ptr + r[:, None] * vs + r[None, :], mask=v2, other=float('-inf'))
        tok = tl.load(tok_ptr + r[:, None] * vs + r[None, :], mask=v2, other=0)
        sc = tl.load(sc_ptr + r, mask=rvd, other=float('-inf'))
        cu = tl.where(v2, val + sc[:, None], float('-inf'))
        tl.store(cs_ptr + off_c + r[:, None] * TK + r[None, :], cu, mask=v2); tl.store(ct_ptr + off_c + r[:, None] * TK + r[None, :], tok, mask=v2)
        tl.store(par_ptr + off_p + r, tl.load(csi_ptr + r, mask=rvd, other=0) + bias, mask=rvd)
        if not LAST:
            flat = tl.reshape(cu, [KP * KP]); tokf = tl.reshape(tok, [KP * KP]); of = tl.arange(0, KP * KP); na = tl.arange(0, NA)
            for it in tl.static_range(TK):
                am = tl.argmax(flat, axis=0); rr = am // KP; cc = am % KP
                tl.store(sc_out + it, tl.max(flat, axis=0)); tl.store(csi_out + it, (rr * TK + cc).to(tl.int64)); tl.store(oi_out + it, rr.to(tl.int64))
                tl.store(tok_out + it, tl.sum(tl.where(of == am, tokf, 0), axis=0))
                a = tl.load(a_in + rr * NA + na)
                tl.store(a_out + it * NA + na, tl.where(na == LVL + 1, (LVL + 1) * TK + it, a))
                flat = tl.where(of == am, float('-inf'), flat)

    @triton.jit
    def k_select(cs_ptr, sel_ptr, M, NCP: tl.constexpr, PDL: tl.constexpr = False):
        """rank of every candidate score (ties: lower index first); the M-1 best go to sel[rank + 1] (node id = rank + 1)."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        p = tl.program_id(0); i = p * 64 + tl.arange(0, 64); si = tl.load(cs_ptr + i)
        rank = tl.zeros([64], tl.int32)
        for jb in tl.static_range(NCP // 64):
            j = jb * 64 + tl.arange(0, 64); sj = tl.load(cs_ptr + j)
            gt = (sj[None, :] > si[:, None]) | ((sj[None, :] == si[:, None]) & (j[None, :] < i[:, None]))
            rank += tl.sum(gt.to(tl.int32), axis=1)
        tl.store(sel_ptr + rank + 1, i, mask=rank < M - 1)

    @triton.jit
    def k_tree_final(sel_ptr, ct_ptr, parc_ptr, root_ptr, n_ptr, ids_out, par_out, a_out, pos_out, lim_out, dpt_out, M,
                     TK: tl.constexpr, MP: tl.constexpr, NAT: tl.constexpr, PDL: tl.constexpr = False, NCH: tl.constexpr = 16):
        """NCH: links actually followed (no node is deeper than NCH - 1); the remaining chain columns are the root."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        i = tl.arange(0, MP); nv = (i >= 1) & (i < M); iv = i < M
        sf = tl.load(sel_ptr + i, mask=nv, other=0)
        tok = tl.where(i == 0, tl.load(root_ptr), tl.load(ct_ptr + sf, mask=nv, other=0))
        dp = tl.load(parc_ptr + sf // TK, mask=nv, other=0).to(tl.int32)
        eq = (sf[None, :] == (dp - 1)[:, None]) & nv[None, :]
        pn = tl.where(dp == 0, 0, tl.sum(tl.where(eq, i[None, :], 0), axis=1))
        tl.store(ids_out + i, tok, mask=iv); tl.store(par_out + i, pn.to(tl.int64), mask=iv)
        cur = i; dpt = tl.zeros([MP], tl.int32)
        tl.store(a_out + i * NAT, cur, mask=iv)
        for c in tl.static_range(1, NAT):
            if c < NCH:
                nxt = tl.sum(tl.where(i[None, :] == cur[:, None], pn[None, :], 0), axis=1)
                dpt += (nxt != cur).to(tl.int32)
                cur = nxt
                tl.store(a_out + i * NAT + c, cur, mask=iv)
            else:
                tl.store(a_out + i * NAT + c, tl.zeros([MP], tl.int32), mask=iv)
        n = tl.load(n_ptr)
        tl.store(pos_out + i, n + dpt.to(tl.int64), mask=iv); tl.store(lim_out + i, n - 1 + tl.zeros([MP], tl.int64), mask=iv)
        tl.store(dpt_out + i, dpt, mask=iv)

    @triton.jit
    def k_accept(ids_ptr, par_ptr, a_ptr, dpt_ptr, tgt_ptr, st_ptr, path_out, dst_out, out_ptr, acct_out, st2_out, dpos_out, wsl_out, last_out,
                 elim_out, epos_out, M, SCR, TRASH, ESCR, ETRASH, lg_ptr, thr_ptr, seen_ptr, hist_ptr, NV, relax, rep_pen,
                 MP: tl.constexpr, NAT: tl.constexpr, AMAX: tl.constexpr, TK: tl.constexpr, DEPTH: tl.constexpr, KP: tl.constexpr, PDL: tl.constexpr = False,
                 RELAX: tl.constexpr = False, THR: tl.constexpr = False, PEN: tl.constexpr = False, NG: tl.constexpr = False, GATH: tl.constexpr = False):
        """RELAX (lossy): a drafted token also counts as correct when its target logit meets the per-parent cutoff thr[par]
        (THR=True, published literature rules) or is within `relax` of the target's best logit (THR=False)."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        i = tl.arange(0, MP); nv = i < M
        idt = tl.load(ids_ptr + i, mask=nv, other=0); p = tl.load(par_ptr + i, mask=nv, other=0)
        tp = tl.load(tgt_ptr + p, mask=nv, other=0)
        corr = ((idt == tp) | (i == 0)) & nv
        if RELAX:
            rb = p.to(tl.int64) * NV
            lo = tl.load(lg_ptr + rb + idt.to(tl.int64), mask=nv, other=0.0).to(tl.float32)
            if PEN:
                sno = tl.load(seen_ptr + idt.to(tl.int64), mask=nv, other=0)
                lo = tl.where(sno > 0, tl.where(lo > 0.0, lo / rep_pen, lo * rep_pen), lo)
            if THR:
                th = tl.load(thr_ptr + p, mask=nv, other=1e30)
                corr = corr | ((lo >= th) & nv)
            else:
                lb = tl.load(lg_ptr + rb + tp.to(tl.int64), mask=nv, other=0.0).to(tl.float32)
                if PEN:
                    snb = tl.load(seen_ptr + tp.to(tl.int64), mask=nv, other=0)
                    lb = tl.where(snb > 0, tl.where(lb > 0.0, lb / rep_pen, lb * rep_pen), lb)
                corr = corr | (((lb - lo) <= relax) & nv)
        okk = corr
        if GATH:          # each ancestor's own test recomputed from memory (ancestor links beyond the node's depth are the root: always true)
            for c in tl.static_range(1, AMAX):
                an = tl.load(a_ptr + i * NAT + c, mask=nv, other=0)
                ida = tl.load(ids_ptr + an, mask=nv, other=0); pa = tl.load(par_ptr + an, mask=nv, other=0)
                tpa = tl.load(tgt_ptr + pa, mask=nv, other=0)
                ca = (ida == tpa) | (an == 0)
                if RELAX:
                    rba = pa.to(tl.int64) * NV
                    loa = tl.load(lg_ptr + rba + ida.to(tl.int64), mask=nv, other=0.0).to(tl.float32)
                    if PEN:
                        snoa = tl.load(seen_ptr + ida.to(tl.int64), mask=nv, other=0)
                        loa = tl.where(snoa > 0, tl.where(loa > 0.0, loa / rep_pen, loa * rep_pen), loa)
                    if THR:
                        tha = tl.load(thr_ptr + pa, mask=nv, other=1e30)
                        ca = ca | (loa >= tha)
                    else:
                        lba = tl.load(lg_ptr + rba + tpa.to(tl.int64), mask=nv, other=0.0).to(tl.float32)
                        if PEN:
                            snba = tl.load(seen_ptr + tpa.to(tl.int64), mask=nv, other=0)
                            lba = tl.where(snba > 0, tl.where(lba > 0.0, lba / rep_pen, lba * rep_pen), lba)
                        ca = ca | ((lba - loa) <= relax)
                okk = okk & ca
        else:
            for c in tl.static_range(1, NAT):
                an = tl.load(a_ptr + i * NAT + c, mask=nv, other=0)
                okk = okk & (tl.sum(tl.where(i[None, :] == an[:, None], corr[None, :].to(tl.int32), 0), axis=1) > 0)
        key = tl.where(okk, tl.load(dpt_ptr + i, mask=nv, other=0) + 1, 0)
        best = tl.argmax(key, axis=0); a = tl.max(key, axis=0) - 1
        dd = tl.arange(0, 16); pm = dd <= a; am = dd < AMAX
        path = tl.load(a_ptr + best * NAT + (a - dd), mask=pm, other=0)
        ptok = tl.load(ids_ptr + path, mask=pm, other=0)
        tnx = tl.load(ids_ptr + tl.load(a_ptr + best * NAT + (a - dd - 1), mask=dd < a, other=0), mask=dd < a, other=0)
        nr = tl.load(tgt_ptr + best); n = tl.load(st_ptr); a64 = a.to(tl.int64); d64 = dd.to(tl.int64)
        tl.store(path_out + dd, path.to(tl.int64), mask=am)
        tl.store(dst_out + dd, tl.where(pm, SCR + n + d64, TRASH + 0 * d64), mask=am)
        tl.store(out_ptr, a64 + 1); tl.store(out_ptr + 1 + dd, ptok, mask=am)
        tl.store(acct_out + dd, tl.where(dd < a, tnx, nr), mask=am)
        tl.store(st2_out, n + a64 + 1); tl.store(st2_out + 1, nr); tl.store(st2_out + 2, a64 + 1)
        tl.store(dpos_out + dd, tl.where(pm, n + d64, n + a64), mask=am)
        tl.store(wsl_out + dd, tl.where(pm, ESCR + n + d64, ETRASH + 0 * d64), mask=am)
        tl.store(last_out, a64)
        if PEN:
            tl.store(seen_ptr + ptok.to(tl.int64), tl.full([16], 1, tl.int8), mask=pm)
        if NG:
            tl.store(hist_ptr + n + d64, ptok, mask=pm)
        kk = tl.arange(0, KP); z64 = tl.zeros([KP], tl.int64)
        tl.store(elim_out + kk, n + a64 + z64, mask=kk < TK)
        for l in tl.static_range(DEPTH):
            tl.store(epos_out + l * TK + kk, n + a64 + 1 + l + z64, mask=kk < TK)


    @triton.jit
    def k_commit(kv_ptr, path_ptr, dst_ptr, SL, D: tl.constexpr, AMAX: tl.constexpr, PDL: tl.constexpr = False):
        """per (k|v, layer, kv head): the accepted rows' cache entries go from their scratch slots (path) to their committed
        slots (dst; rows past the accepted length go to the trash slot). Scratch slots are never destinations."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        p = tl.program_id(0)
        dd = tl.arange(0, 16); am = dd < AMAX; od = tl.arange(0, D)
        ps = tl.load(path_ptr + dd, mask=am, other=0); ds = tl.load(dst_ptr + dd, mask=am, other=0)
        x = tl.load(kv_ptr + (p * SL + ps)[:, None] * D + od[None, :], mask=am[:, None], other=0.0)
        tl.store(kv_ptr + (p * SL + ds)[:, None] * D + od[None, :], x, mask=am[:, None])

    @triton.jit
    def k_featcopy(f_ptr, path_ptr, acc_ptr, st2_ptr, st_ptr, M, HS: tl.constexpr, NF: tl.constexpr, PDL: tl.constexpr = False):
        """per (accepted row a, feature f): accF[a, f] = feats[f, path[a]]; program (0, 0) also copies st2 -> st."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        a = tl.program_id(0); f = tl.program_id(1); o = tl.arange(0, HS)
        src = tl.load(path_ptr + a)
        x = tl.load(f_ptr + (f * M + src) * HS + o)
        tl.store(acc_ptr + (a * NF + f) * HS + o, x)
        i4 = tl.arange(0, 4); m4 = (i4 < 3) & (a == 0) & (f == 0)
        tl.store(st_ptr + i4, tl.load(st2_ptr + i4, mask=m4, other=0), mask=m4)

    @triton.jit
    def _e2m1b(v):
        a = tl.abs(v)
        m = (a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32) \
            + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32)
        return m + 8 * (v < 0).to(tl.int32)

    @triton.jit
    def k_attn3(src_ptr, cs_ptr, pos_ptr, slot_ptr, k_ptr, v_ptr, lim_ptr, a_ptr, out_ptr, sf_ptr, MG, SL, scale, gx,
                G: tl.constexpr, D: tl.constexpr, HD: tl.constexpr, QB: tl.constexpr, BK: tl.constexpr, SCR: tl.constexpr, NA: tl.constexpr,
                LOFF: tl.constexpr, SELF: tl.constexpr, QOUT: tl.constexpr, ROW: tl.constexpr, KOFF: tl.constexpr, VOFF: tl.constexpr, CP4: tl.constexpr,
                KSP: tl.constexpr = 1, PDL: tl.constexpr = False, OWN: tl.constexpr = False, SRCK: tl.constexpr = 0, MSRC: tl.constexpr = 0, WIN: tl.constexpr = 0):
        """SRCK > 0 (tree verification, rows written to scratch slots 0..M-1): like SELF the program rotates q and writes its own
        rows' k/v, and the keys of the scratch block (the other rows of the same pass) are rotated from the raw qkv output in
        chunks of SRCK rows instead of being read from the cache, so no separate rope kernel runs before it. OWN = SELF or SRCK.
        KSP > 1: grid dim 2 splits the committed key blocks (block b goes to program b % KSP); each program writes its partial
        (acc, max, sum) to out_ptr and k_attn_merge finishes. k_attn2 plus two fusions. SELF: src is the raw qkv GEMM output; the program rotates q and its own row's k, writes
        that row's k/v to the cache and adds the row's own key analytically (valid when no row of the pass attends another
        row of the same pass). QOUT: the output is written NVFP4-quantized (codes + swizzled block scales) for the o GEMM."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        j = tl.program_id(0); qb = tl.program_id(1); sp = tl.program_id(2)
        r = qb * QB + tl.arange(0, QB); rv = r < MG
        od = tl.arange(0, D); ok = tl.arange(0, BK)
        m = r // G; g = r % G
        if OWN:
            HALF = D // 2
            p = tl.load(pos_ptr + m, mask=rv, other=0)
            cosd = tl.load(cs_ptr + p[:, None] * D + (od % HALF)[None, :], mask=rv[:, None], other=1.0)
            sind = tl.load(cs_ptr + p[:, None] * D + HALF + (od % HALF)[None, :], mask=rv[:, None], other=0.0)
            sgn = tl.where(od < HALF, -1.0, 1.0)
            pod = (od + HALF) % D
            qc = (m * ROW + (j * G + g) * D)[:, None]
            x = tl.load(src_ptr + qc + od[None, :], mask=rv[:, None], other=0.0).to(tl.float32)
            xp = tl.load(src_ptr + qc + pod[None, :], mask=rv[:, None], other=0.0).to(tl.float32)
            q = (x * cosd + sgn[None, :] * xp * sind).to(tl.bfloat16)
            kc = (m * ROW + KOFF + j * D)[:, None]
            x = tl.load(src_ptr + kc + od[None, :], mask=rv[:, None], other=0.0).to(tl.float32)
            xp = tl.load(src_ptr + kc + pod[None, :], mask=rv[:, None], other=0.0).to(tl.float32)
            ks_ = (x * cosd + sgn[None, :] * xp * sind).to(tl.bfloat16)
            vs_ = tl.load(src_ptr + (m * ROW + VOFF + j * D)[:, None] + od[None, :], mask=rv[:, None], other=0.0)
            slot = tl.load(slot_ptr + m, mask=rv, other=0).to(tl.int32)
            wm = (rv & (g == 0) & (sp == 0))[:, None]
            tl.store(k_ptr + (j * SL + slot)[:, None] * D + od[None, :], ks_, mask=wm)
            tl.store(v_ptr + (j * SL + slot)[:, None] * D + od[None, :], vs_, mask=wm)
        else:
            q = tl.load(src_ptr + (j * MG + r)[:, None] * D + od[None, :], mask=rv[:, None], other=0.0)
        lim = tl.load(lim_ptr + m, mask=rv, other=-1 - LOFF).to(tl.int32) + LOFF
        send = SCR + tl.max(lim, axis=0) + 1
        mi = tl.full([QB], -1e30, tl.float32); li = tl.zeros([QB], tl.float32); acc = tl.zeros([QB, D], tl.float32)
        if NA > 0 and SRCK == 0:
            for s0 in tl.static_range(0, SCR, BK):
                ks = s0 + ok
                vis = (ks[None, :] + 0 * m[:, None]) < 0
                for a in tl.static_range(NA):
                    aa = tl.load(a_ptr + m * NA + a, mask=rv, other=-1)
                    vis = vis | (ks[None, :] == aa[:, None])
                if SELF:
                    vis = vis & (ks[None, :] != slot[:, None])
                if KSP > 1:
                    vis = vis & (sp == 0)
                kk = tl.load(k_ptr + (j * SL + ks)[:, None] * D + od[None, :])
                sc = tl.where(vis, tl.dot(q, tl.trans(kk)) * scale, float('-inf'))
                mn = tl.maximum(mi, tl.max(sc, axis=1))
                al = tl.exp(mi - mn); pr = tl.exp(sc - mn[:, None])
                li = li * al + tl.sum(pr, axis=1)
                vv = tl.load(v_ptr + (j * SL + ks)[:, None] * D + od[None, :])
                acc = acc * al[:, None] + tl.dot(pr.to(tl.bfloat16), vv)
                mi = mn
        if SRCK > 0:
            for c0 in tl.static_range(0, MSRC, SRCK):
                kr = c0 + tl.arange(0, SRCK); krv = kr < MG // G
                vis_r = (kr[None, :] + 0 * m[:, None]) < 0
                for a in tl.static_range(NA):
                    aa = tl.load(a_ptr + m * NA + a, mask=rv, other=-1)
                    vis_r = vis_r | (kr[None, :] == aa[:, None])
                vis_r = vis_r & krv[None, :]
                if KSP > 1:
                    vis_r = vis_r & (sp == 0)
                pk = tl.load(pos_ptr + kr, mask=krv, other=0)
                cosk = tl.load(cs_ptr + pk[:, None] * D + (od % HALF)[None, :], mask=krv[:, None], other=1.0)
                sink = tl.load(cs_ptr + pk[:, None] * D + HALF + (od % HALF)[None, :], mask=krv[:, None], other=0.0)
                kb = (kr * ROW + KOFF + j * D)[:, None]
                xk = tl.load(src_ptr + kb + od[None, :], mask=krv[:, None], other=0.0).to(tl.float32)
                xkp = tl.load(src_ptr + kb + pod[None, :], mask=krv[:, None], other=0.0).to(tl.float32)
                kk_r = (xk * cosk + sgn[None, :] * xkp * sink).to(tl.bfloat16)
                sc_r = tl.where(vis_r, tl.dot(q, tl.trans(kk_r)) * scale, float('-inf'))
                mn_r = tl.maximum(mi, tl.max(sc_r, axis=1))
                al_r = tl.exp(mi - mn_r); pr_r = tl.exp(sc_r - mn_r[:, None])
                li = li * al_r + tl.sum(pr_r, axis=1)
                vv_r = tl.load(src_ptr + (kr * ROW + VOFF + j * D)[:, None] + od[None, :], mask=krv[:, None], other=0.0)
                acc = acc * al_r[:, None] + tl.dot(pr_r.to(tl.bfloat16), vv_r)
                mi = mn_r
        c0s = SCR + BK; lo0 = SCR + sp * BK
        if WIN > 0:           # draft head's window: the first committed block (BOS / system prompt) and the last WIN (+ up to BK-1) keys
            c0s = SCR + (tl.maximum((send - SCR + BK - 1) // BK - WIN // BK - 1, 0) + 1) * BK
            lo0 = c0s - BK
        for s0 in range(lo0, send, KSP * BK):
            sx = s0
            if WIN > 0:
                sx = tl.where(s0 < c0s, SCR, s0)
            ks = sx + ok; kv = ks < SL
            vis = ((ks - SCR)[None, :] <= lim[:, None]) & kv[None, :]
            kk = tl.load(k_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            sc = tl.where(vis, tl.dot(q, tl.trans(kk)) * scale, float('-inf'))
            mn = tl.maximum(mi, tl.max(sc, axis=1))
            al = tl.exp(mi - mn); pr = tl.exp(sc - mn[:, None])
            li = li * al + tl.sum(pr, axis=1)
            vv = tl.load(v_ptr + (j * SL + ks)[:, None] * D + od[None, :], mask=kv[:, None], other=0.0)
            acc = acc * al[:, None] + tl.dot(pr.to(tl.bfloat16), vv)
            mi = mn
        if SELF:
            ss = tl.sum(q.to(tl.float32) * ks_.to(tl.float32), axis=1) * scale
            if KSP > 1:
                ss = tl.where(sp == 0, ss, float('-inf'))
            mn = tl.maximum(mi, ss); al = tl.exp(mi - mn); pr1 = tl.exp(ss - mn)
            li = li * al + pr1
            acc = acc * al[:, None] + pr1[:, None] * vs_.to(tl.float32)
            mi = mn
        if KSP > 1:
            pb = ((j * MG + r) * KSP + sp) * (D + 2)
            tl.store(out_ptr + pb[:, None] + od[None, :], acc, mask=rv[:, None])
            tl.store(out_ptr + pb + D, mi, mask=rv); tl.store(out_ptr + pb + D + 1, li, mask=rv)
        else:
            o = (acc / li[:, None]).to(tl.bfloat16)
            h = j * G + g
            if QOUT:
                yb = tl.reshape(o.to(tl.float32), [QB, D // 16, 16])
                amax = tl.max(tl.abs(yb), axis=2)
                sf = tl.minimum(amax * gx / 6.0, 448.0).to(tl.float8e4nv)
                sfd = sf.to(tl.float32)
                scl = tl.where(sfd > 0, gx / sfd, 0.0)
                code = _e2m1b(yb * scl[:, :, None])
                pair = tl.reshape(code, [QB, D // 2, 2])
                lo, hi = tl.split(pair)
                byte = (lo | (hi << 4)).to(tl.uint8)
                tl.store(out_ptr + (m * (HD // 2) + h * (D // 2))[:, None] + tl.arange(0, D // 2)[None, :], byte, mask=rv[:, None])
                c = (h * (D // 16))[:, None] + tl.arange(0, D // 16)[None, :]
                off = ((m // 128) * (CP4 // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4)[:, None] + (c // 4) * 512 + (c % 4)
                tl.store(sf_ptr + off, sf.to(tl.uint8, bitcast=True), mask=rv[:, None])
            else:
                tl.store(out_ptr + (m * HD + h * D)[:, None] + od[None, :], o, mask=rv[:, None])

    @triton.jit
    def k_attn_merge(p_ptr, out_ptr, sf_ptr, MG, gx, G: tl.constexpr, D: tl.constexpr, HD: tl.constexpr, QB: tl.constexpr, QOUT: tl.constexpr,
                     CP4: tl.constexpr, KSP: tl.constexpr, PDL: tl.constexpr = False):
        """combines the KSP partial attention states of each query row and writes the result (bf16, or NVFP4 codes + scales)."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        j = tl.program_id(0); qb = tl.program_id(1)
        r = qb * QB + tl.arange(0, QB); rv = r < MG
        od = tl.arange(0, D); m = r // G; g = r % G
        mx = tl.full([QB], -1e30, tl.float32)
        for sp in tl.static_range(KSP):
            mx = tl.maximum(mx, tl.load(p_ptr + ((j * MG + r) * KSP + sp) * (D + 2) + D, mask=rv, other=-1e30))
        li = tl.zeros([QB], tl.float32); acc = tl.zeros([QB, D], tl.float32)
        for sp in tl.static_range(KSP):
            pb = ((j * MG + r) * KSP + sp) * (D + 2)
            w = tl.exp(tl.load(p_ptr + pb + D, mask=rv, other=-1e30) - mx)
            li += tl.load(p_ptr + pb + D + 1, mask=rv, other=0.0) * w
            acc += tl.load(p_ptr + pb[:, None] + od[None, :], mask=rv[:, None], other=0.0) * w[:, None]
        o = (acc / li[:, None]).to(tl.bfloat16)
        h = j * G + g
        if QOUT:
            yb = tl.reshape(o.to(tl.float32), [QB, D // 16, 16])
            amax = tl.max(tl.abs(yb), axis=2)
            sf = tl.minimum(amax * gx / 6.0, 448.0).to(tl.float8e4nv)
            sfd = sf.to(tl.float32)
            scl = tl.where(sfd > 0, gx / sfd, 0.0)
            code = _e2m1b(yb * scl[:, :, None])
            pair = tl.reshape(code, [QB, D // 2, 2])
            lo, hi = tl.split(pair)
            byte = (lo | (hi << 4)).to(tl.uint8)
            tl.store(out_ptr + (m * (HD // 2) + h * (D // 2))[:, None] + tl.arange(0, D // 2)[None, :], byte, mask=rv[:, None])
            c = (h * (D // 16))[:, None] + tl.arange(0, D // 16)[None, :]
            off = ((m // 128) * (CP4 // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4)[:, None] + (c // 4) * 512 + (c % 4)
            tl.store(sf_ptr + off, sf.to(tl.uint8, bitcast=True), mask=rv[:, None])
        else:
            tl.store(out_ptr + (m * HD + h * D)[:, None] + od[None, :], o, mask=rv[:, None])


    @triton.jit
    def k_head_merge_s(cv_ptr, ci_ptr, d2t_ptr, pos_ptr, val_ptr, tok_ptr, NCH, invT, TOPP, SEEDC, POFF,
                       KS: tl.constexpr, KO: tl.constexpr, KP: tl.constexpr, NCHP: tl.constexpr, PDL: tl.constexpr = False):
        """sampling version of k_head_merge: the KS best logits of the row -> softmax(./T) -> nucleus TOPP -> + shared Gumbel
        noise of (position + POFF, token id) -> the KO best perturbed scores (log-softmax of them) and their token ids."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        row = tl.program_id(0)
        oo = tl.arange(0, NCHP * KP); ovd = (oo // KP < NCH) & (oo % KP < KS)
        v = tl.load(cv_ptr + row * NCHP * KP + oo, mask=ovd, other=float('-inf')); ix = tl.load(ci_ptr + row * NCHP * KP + oo, mask=ovd, other=0)
        kk = tl.arange(0, 32)
        tv = tl.full([32], float('-inf'), tl.float32); ti = tl.zeros([32], tl.int32)
        for it in tl.static_range(KS):
            am = tl.argmax(v, axis=0); mx = tl.max(v, axis=0); gi = tl.sum(tl.where(oo == am, ix, 0), axis=0)
            tv = tl.where(kk == it, mx, tv); ti = tl.where(kk == it, gi, ti)
            v = tl.where(oo == am, float('-inf'), v)
        kvd = kk < KS
        z = tl.where(kvd, tv * invT, float('-inf')); e = tl.exp(z - tl.max(z, axis=0)); p = e / tl.sum(e, axis=0)
        cex = tl.sum(tl.where(kk[None, :] < kk[:, None], p[None, :], 0.0), axis=1)
        keep = kvd & (cex < TOPP)
        p2 = tl.where(keep, p, 0.0); p2 = p2 / tl.sum(p2, axis=0)
        tokid = ti.to(tl.int64) + tl.load(d2t_ptr + ti, mask=kvd, other=0)
        x = tokid * 6364136223846793005 + (tl.load(pos_ptr + row) + POFF) * 1442695040888963407 + SEEDC
        x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * 0x3F58476D1CE4E5B9
        x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * 0x14D049BB133111EB
        x = x ^ ((x >> 31) & 0x1FFFFFFFF)
        u = (((x >> 40) & 0xFFFFFF).to(tl.float32) + 0.5) / 16777216.0
        sc = tl.where(keep, tl.log(tl.maximum(p2, 1e-30)) - tl.log(-tl.log(u)), float('-inf'))
        sm = tl.max(sc, axis=0); ls = sc - sm - tl.log(tl.sum(tl.exp(sc - sm), axis=0))
        for it in tl.static_range(KO):
            am = tl.argmax(ls, axis=0)
            tl.store(val_ptr + row * KO + it, tl.max(ls, axis=0)); tl.store(tok_ptr + row * KO + it, tl.sum(tl.where(kk == am, tokid, 0), axis=0))
            ls = tl.where(kk == am, float('-inf'), ls)


    @triton.jit
    def k_ngram_mask(lg_ptr, hist_ptr, ids_ptr, a_ptr, dpt_ptr, n_ptr, n0_ptr, NV,
                     NAT: tl.constexpr, BLOCK: tl.constexpr = 256, PDL: tl.constexpr = False):
        """Exact no_repeat_ngram_size=5 (Paulus et al., ICLR 2018) inside CUDA graph: masks repeated 5-gram next tokens to -1e4."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        m = tl.program_id(0)
        n = tl.load(n_ptr).to(tl.int32)
        n0 = tl.load(n0_ptr).to(tl.int32)
        end = n - 4
        if end <= n0:
            return
        d = tl.load(dpt_ptr + m).to(tl.int32)
        i0 = tl.load(a_ptr + m * NAT + 0)
        i1 = tl.load(a_ptr + m * NAT + 1)
        i2 = tl.load(a_ptr + m * NAT + 2)
        i3 = tl.load(a_ptr + m * NAT + 3)
        w3 = tl.load(ids_ptr + i0)
        w2 = tl.where(d >= 1, tl.load(ids_ptr + i1), tl.load(hist_ptr + tl.maximum(n - 1, 0)))
        w1 = tl.where(d >= 2, tl.load(ids_ptr + i2), tl.load(hist_ptr + tl.maximum(n - (2 - d), 0)))
        w0 = tl.where(d >= 3, tl.load(ids_ptr + i3), tl.load(hist_ptr + tl.maximum(n - (3 - d), 0)))
        off = tl.arange(0, BLOCK)
        row_base = m.to(tl.int64) * NV
        neg = tl.full([BLOCK], -1e4, lg_ptr.dtype.element_ty)
        for j0 in range(n0, end, BLOCK):
            j = j0 + off
            v = j < end
            h0 = tl.load(hist_ptr + j, mask=v, other=-2)
            h1 = tl.load(hist_ptr + j + 1, mask=v, other=-2)
            h2 = tl.load(hist_ptr + j + 2, mask=v, other=-2)
            h3 = tl.load(hist_ptr + j + 3, mask=v, other=-2)
            match = v & (h0 == w0) & (h1 == w1) & (h2 == w2) & (h3 == w3)
            h4 = tl.load(hist_ptr + j + 4, mask=match, other=0)
            tl.store(lg_ptr + row_base + h4.to(tl.int64), neg, mask=match)

    @triton.jit
    def k_dflash_ctx(kv_ptr, kn_ptr, cs_ptr, pos_ptr, wsl_ptr, K_out, V_out, eps, L: tl.constexpr, KVH: tl.constexpr,
                     SL: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr, PDL: tl.constexpr = False):
        """Fused DFlash context KV write: per (row, layer, kv head), RMSNorm k + RoPE + scatter k/v to KV cache."""
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        r = tl.program_id(0); l = tl.program_id(1); j = tl.program_id(2)
        p = tl.load(pos_ptr + r); s = tl.load(wsl_ptr + r)
        o = tl.arange(0, HALF); od = tl.arange(0, D)
        cos = tl.load(cs_ptr + p * D + o); sin = tl.load(cs_ptr + p * D + HALF + o)
        base_k = ((r * L + l) * 2 * KVH + j) * D
        base_v = (((r * L + l) * 2 + 1) * KVH + j) * D
        a = tl.load(kv_ptr + base_k + o).to(tl.float32)
        b = tl.load(kv_ptr + base_k + HALF + o).to(tl.float32)
        inv = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / D + eps)
        a = a * inv * tl.load(kn_ptr + l * D + o).to(tl.float32)
        b = b * inv * tl.load(kn_ptr + l * D + HALF + o).to(tl.float32)
        dst = ((l * KVH + j) * SL + s) * D
        tl.store(K_out + dst + o, (a * cos - b * sin).to(tl.bfloat16))
        tl.store(K_out + dst + HALF + o, (b * cos + a * sin).to(tl.bfloat16))
        tl.store(V_out + dst + od, tl.load(kv_ptr + base_v + od))

    _KT = dict(commit=k_commit, fcopy=k_featcopy, amerge=k_attn_merge, merge_s=k_head_merge_s, attn3=k_attn3, attn2=k_attn2,
               chunk=k_head_chunk, merge=k_head_merge, tstat_chunk=k_tstat_chunk, tstat_merge=k_tstat_merge,
               ngram_mask=k_ngram_mask, dflash_ctx=k_dflash_ctx,
               step=k_tree_step, select=k_select, final=k_tree_final, accept=k_accept)
    return _KT


def _attend2(q, K, V, spec, M, H, KVH, D):
    lim, A, SCR = spec[:3]; loff = spec[3] if len(spec) > 3 else 0; G = H // KVH; MG = M * G; SL = K.shape[1]
    assert SCR % BK == 0 and lim.dtype == torch.long and (A is None or A.dtype == torch.int32)
    out = torch.empty(M, H * D, dtype=q.dtype, device=q.device)
    _get_tree()['attn2'][(KVH, -(-MG // QB))](q, K, V, lim, A if A is not None else lim, out, MG, SL, 1.0 / (D ** 0.5), G=G, D=D, HD=H * D, QB=QB, BK=BK,
                                             SCR=SCR, NA=0 if A is None else A.shape[1], LOFF=loff, num_warps=4, PDL=PDL, launch_pdl=PDL)
    return out


def _attend3(qkv, pos, cs, KV, wslots, spec, H, KVH, D, lin_o, self_ok, ops, qkn=None, win=0, ksp=0):
    """rope + cache write + attention (+ FP4 quantize of the result for the o GEMM). Returns the o GEMM's input."""
    lim, A, SCR = spec[:3]; loff = spec[3] if len(spec) > 3 else 0
    M = qkv.shape[0]; G = H // KVH; MG = M * G; SL = KV.shape[2]; HD = H * D; dev = qkv.device
    qout = lin_o.gpu4 and S.FUSEQ
    slot0 = wslots.start if isinstance(wslots, slice) else -1
    if isinstance(wslots, slice):
        key = (wslots.start, wslots.stop, str(dev))
        if key not in _SLOTS: _SLOTS[key] = torch.arange(wslots.start, wslots.stop, device=dev)
        wslots = _SLOTS[key]
    bk = BKS.get(D, BK); assert SCR % bk == 0, (SCR, bk, D)
    srck = SRCK if (SRCK and not self_ok and A is not None and qkn is None and slot0 == 0 and M <= 128 and qkv.dtype == torch.bfloat16) else 0
    if self_ok or srck: src = qkv
    else: src = ops.rope_kv(qkv, pos, cs, KV, wslots, H, KVH, D, qkn=qkn)
    if qout: out, sf, cp4 = _qout(M, HD, dev)
    else: out = torch.empty(M, HD, dtype=qkv.dtype, device=dev); sf = out; cp4 = 4
    qb_ = QBL if MG >= 48 else QB
    kt = _get_tree(); nqb = -(-MG // qb_); ksp = int(ksp) if ksp and getattr(ops, 'split_ok', False) else SPLITK      # ksp: this call's own key split (draft head)
    common = dict(G=G, D=D, HD=HD, QB=qb_, BK=bk, SCR=SCR, NA=0 if A is None else A.shape[1], LOFF=loff, SELF=bool(self_ok), OWN=bool(self_ok or srck), SRCK=srck, MSRC=(-(-M // srck) * srck if srck else 0), WIN=(int(win) // bk * bk if ksp == 1 else 0), QOUT=bool(qout),
                  ROW=(H + 2 * KVH) * D, KOFF=H * D, VOFF=(H + KVH) * D, CP4=cp4, num_warps=(ATT_WARPS or (8 if qb_ > 16 else 4)), PDL=PDL, launch_pdl=PDL, **({'num_stages': ATT_STAGES} if ATT_STAGES else {}))
    gxv = lin_o.gxf if qout else 1.0
    if ksp == 1:
        kt['attn3'][(KVH, nqb, 1)](src, cs, pos, wslots, KV[0], KV[1], lim, A if A is not None else lim, out, sf, MG, SL, 1.0 / (D ** 0.5), gxv, KSP=1, **common)
    else:
        sid = torch.cuda.current_stream(dev).cuda_stream if dev.type == 'cuda' else 0
        key = (KVH, MG, ksp, D, str(dev), sid)
        if key not in _PB: _PB[key] = torch.empty(KVH * MG * ksp * (D + 2), dtype=torch.float32, device=dev)
        pbuf = _PB[key]
        kt['attn3'][(KVH, nqb, ksp)](src, cs, pos, wslots, KV[0], KV[1], lim, A if A is not None else lim, pbuf, sf, MG, SL, 1.0 / (D ** 0.5), gxv, KSP=ksp, **common)
        kt['amerge'][(KVH, nqb)](pbuf, out, sf, MG, gxv, G=G, D=D, HD=HD, QB=qb_, QOUT=bool(qout), CP4=cp4, KSP=ksp, num_warps=4, PDL=PDL, launch_pdl=PDL)
    return (out, sf) if qout else lin_o.q(out)


def _head_topk(logits, d2t, k, roff=None, val=None, tok=None, nv=None, cal=None, seen=None, rep_pen=1.0):
    """roff ([1] long): only the row logits[roff[0]]; val / tok: output buffers (first k entries of each output row are written);
    nv: only the first nv columns of each row are logits; cal: (beta, boost, step_pen) for OPT-Tree/Sequoia calibration."""
    R, XS = logits.shape; NV = int(nv) if nv else XS; CH, KP = 2048, 16; NCH = -(-NV // CH); NCHP = 16 if NCH <= 16 else 64; dev = logits.device
    if roff is not None: R = 1
    assert NCH <= NCHP and k <= KP
    cv = torch.empty(R * NCHP * KP, dtype=torch.float32, device=dev); ci = torch.empty(R * NCHP * KP, dtype=torch.int32, device=dev)
    cm = torch.empty(R * NCHP, dtype=torch.float32, device=dev); cl = torch.empty(R * NCHP, dtype=torch.float32, device=dev)
    pen = seen is not None and float(rep_pen) > 1.0
    kt = _get_tree()
    kt['chunk'][(R, NCH)](logits, cv, ci, cm, cl, NV, XS, roff if roff is not None else d2t, d2t, seen if pen else d2t, float(rep_pen),
                          K=k, CH=CH, KP=KP, NCHP=NCHP, ROFF=roff is not None, PEN=pen, num_warps=4, PDL=PDL, launch_pdl=PDL)
    if val is None: val = torch.empty(R, k, dtype=torch.float32, device=dev); tok = torch.empty(R, k, dtype=torch.long, device=dev)
    else: assert val.dtype == torch.float32 and tok.dtype == torch.long
    cb, cc, cd = (float(cal[0]), float(cal[1]), float(cal[2])) if cal is not None else (1.0, 0.0, 0.0)
    kt['merge'][(R,)](cv, ci, cm, cl, d2t, val, tok, NCH, cb, cc, cd, K=k, KP=KP, NCHP=NCHP, CAL=(cal is not None), num_warps=BW, PDL=PDL, launch_pdl=PDL)
    return val, tok


def _pick_lit(logits, rule, seen=None, rep_pen=1.0):
    """Fused target argmax + full-vocab exact entropy/lse + published literature acceptance cutoff thr [R] fp32."""
    R, XS = logits.shape; NV = XS; CH = 2048; NCH = -(-NV // CH); NCHP = 16 if NCH <= 16 else 64; dev = logits.device
    assert NCH <= NCHP
    kind = rule['kind']
    min_p = float(rule.get('min_p', 0.0))
    topp = float(rule.get('topp', 0.0))
    p1 = p2 = p3 = p4 = 0.0
    if kind == 'typical':
        mode = 1
        p1 = math.log(max(float(rule['eps']), 1e-30))
        p2 = math.log(max(float(rule['delta']), 1e-30))
    elif kind == 'cascade':
        mode = 2
        p1 = float(rule['gamma'])
        p2 = max(float(rule.get('p_floor', 1e-6)), 1e-30)
    elif kind == 'minp':
        mode = 3
        p1 = math.log(max(float(rule['alpha']), 1e-30))
    elif kind == 'topp':
        mode = 4
        topp = float(rule['p'])
    elif kind == 'typ_or_cas':
        mode = 5
        p1 = math.log(max(float(rule['eps']), 1e-30))
        p2 = math.log(max(float(rule['delta']), 1e-30))
        p3 = float(rule['gamma'])
        p4 = max(float(rule.get('p_floor', 1e-6)), 1e-30)
    else:
        raise ValueError(f'unknown lit_rule kind: {kind}')
    use_minp = min_p > 0.0
    log_minp = math.log(min_p) if use_minp else 0.0
    use_topp = topp > 0.0
    if use_topp:
        ks = min(int(rule.get('topp_k', 16)), 32, NV)
        kp = 16 if ks <= 16 else 32
    else:
        ks, kp = 1, 1
    cv = torch.empty(R * NCHP * kp, dtype=torch.float32, device=dev)
    ci = torch.empty(R * NCHP * kp, dtype=torch.int32, device=dev)
    cm = torch.empty(R * NCHP, dtype=torch.float32, device=dev)
    cl = torch.empty(R * NCHP, dtype=torch.float32, device=dev)
    cw = torch.empty(R * NCHP, dtype=torch.float32, device=dev)
    tgt = torch.empty(R, dtype=torch.long, device=dev)
    thr = torch.empty(R, dtype=torch.float32, device=dev)
    pen = seen is not None and float(rep_pen) > 1.0
    kt = _get_tree()
    kt['tstat_chunk'][(R, NCH)](logits, cv, ci, cm, cl, cw, NV, XS, seen if pen else tgt, float(rep_pen),
                                K=ks, CH=CH, KP=kp, NCHP=NCHP, PEN=pen, num_warps=4, PDL=PDL, launch_pdl=PDL)
    kt['tstat_merge'][(R,)](cv, ci, cm, cl, cw, tgt, thr, NCH, p1, p2, p3, p4, log_minp, topp,
                            MODE=mode, KS=ks, KP=kp, NCHP=NCHP, USE_MINP=use_minp, USE_TOPP=use_topp, num_warps=BW, PDL=PDL, launch_pdl=PDL)
    return tgt, thr


_ZD = {}


def _head_topk_s(logits, d2t, k, samp, pos, poff, topp, nv=None):
    """sampling top-k / pick: chunk winners (top_k per 2048-logit chunk) then the merge-and-perturb kernel."""
    T, K, P, seed = samp; R, XS = logits.shape; NV = int(nv) if nv else XS; CH, KP = 2048, 32; NCH = -(-NV // CH); NCHP = 16 if NCH <= 16 else 64; dev = logits.device
    assert NCH <= NCHP and K <= KP and k <= K
    if d2t is None:
        key = (NV, str(dev))
        if key not in _ZD: _ZD[key] = torch.zeros(NV, dtype=torch.long, device=dev)
        d2t = _ZD[key]
    cv = torch.empty(R * NCHP * KP, dtype=torch.float32, device=dev); ci = torch.empty(R * NCHP * KP, dtype=torch.int32, device=dev)
    cm = torch.empty(R * NCHP, dtype=torch.float32, device=dev); cl = torch.empty(R * NCHP, dtype=torch.float32, device=dev)
    kt = _get_tree()
    kt['chunk'][(R, NCH)](logits, cv, ci, cm, cl, NV, XS, d2t, d2t, d2t, 1.0, K=K, CH=CH, KP=KP, NCHP=NCHP, PEN=False, num_warps=4, PDL=PDL, launch_pdl=PDL)
    val = torch.empty(R, k, dtype=torch.float32, device=dev); tok = torch.empty(R, k, dtype=torch.long, device=dev)
    kt['merge_s'][(R,)](cv, ci, d2t, pos.contiguous(), val, tok, NCH, 1.0 / T, float(topp), S.seed_const(seed), poff, KS=K, KO=k, KP=KP, NCHP=NCHP,
                        num_warps=4, PDL=PDL, launch_pdl=PDL)
    return val, tok


def _tree_step(val, tok, sc, csi, A, eng, i):
    tk = eng.tk; dev = val.device; last = i + 1 == eng.depth
    sc2 = torch.empty(tk, dtype=torch.float32, device=dev); z = lambda: torch.empty(tk, dtype=torch.long, device=dev)
    csi2, oi, tok2 = z(), z(), z(); A2 = torch.full((tk, eng.NA), -1, dtype=torch.int32, device=dev) if False else torch.empty(tk, eng.NA, dtype=torch.int32, device=dev)
    _get_tree()['step'][(1,)](val, tok, sc, csi, A, eng.c_scores, eng.c_tok, eng.parents, sc2, csi2, oi, tok2, A2, tk + i * tk * tk, 1 + i * tk,
                              1 + tk * tk * max(0, i - 1) + (tk if i > 0 else 0), TK=tk, KP=16, NA=eng.NA, LVL=i, LAST=last, VSTR=(-1 if val.shape[0] == tk else 0), num_warps=BW, PDL=PDL, launch_pdl=PDL)
    return None if last else (sc2, csi2, oi, tok2, A2)


def _tree_final(eng):
    M, dev = eng.total, eng.dev; MP = 64 if M <= 64 else 128; assert M <= 128
    sel = torch.empty(MP, dtype=torch.int32, device=dev); kt = _get_tree()
    kt['select'][(eng.NCP // 64,)](eng.c_scores, sel, M, NCP=eng.NCP, num_warps=BW, PDL=PDL, launch_pdl=PDL)
    L = lambda: torch.empty(M, dtype=torch.long, device=dev)
    ids, par, pos, lim = L(), L(), L(), L(); A = torch.empty(M, eng.NAT, dtype=torch.int32, device=dev); dpt = torch.empty(M, dtype=torch.int32, device=dev)
    kt['final'][(1,)](sel, eng.c_tok, eng.parents, eng.root, eng.n, ids, par, A, pos, lim, dpt, M, TK=eng.tk, MP=MP, NAT=eng.NAT, NCH=(eng.AMAX if ACC2 else eng.NAT), num_warps=BW, PDL=PDL, launch_pdl=PDL)
    return ids, par, A, pos, lim, dpt


def _ngram_mask(logits, tok_hist, ids, A, dpt, n, n0):
    M, NV = logits.shape
    _get_tree()['ngram_mask'][(M,)](logits, tok_hist, ids, A, dpt, n, n0, NV, NAT=A.shape[1], BLOCK=256, num_warps=4, PDL=PDL, launch_pdl=PDL)


def _dflash_ctx_write(kv, kn_all, cs, pos, wslots, KV, eps):
    R, L, _, KVH, D = kv.shape; SL = KV.shape[3]; dev = kv.device
    if isinstance(wslots, slice):
        key = (wslots.start, wslots.stop, str(dev))
        if key not in _SLOTS: _SLOTS[key] = torch.arange(wslots.start, wslots.stop, device=dev)
        wslots = _SLOTS[key]
    _get_tree()['dflash_ctx'][(R, L, KVH)](kv.contiguous(), kn_all.contiguous(), cs, pos.contiguous(), wslots.contiguous(),
                                           KV[0], KV[1], float(eps), L=L, KVH=KVH, SL=SL, D=D, HALF=D // 2, num_warps=1, PDL=PDL, launch_pdl=PDL)


def _accept(eng, ids, par, A, dpt, tgt, out, lg=None, thr=None, seen=None, rep_pen=1.0):
    t, e, M = eng.t, eng.e, eng.total; rx = lg is not None; use_thr = rx and (thr is not None)
    pen = seen is not None and float(rep_pen) > 1.0
    ng = getattr(eng, 'no_rep_ng', 0) > 0
    _get_tree()['accept'][(1,)](ids, par, A, dpt, tgt, eng.st, eng.path, eng.dst, out, eng.accT, eng.st2, eng.dpos, eng.wsl, eng.lastidx, eng.elim, eng.epos,
                                M, t.SCR, t.trash, e.SCR, e.trash, lg if rx else tgt, thr if use_thr else tgt, seen if pen else tgt, eng.tok_hist,
                                lg.shape[1] if rx else 0, float(eng.relax) if (rx and not use_thr) else 0.0, float(rep_pen),
                                MP=64 if M <= 64 else 128, NAT=eng.NAT, AMAX=eng.AMAX, TK=eng.tk, DEPTH=eng.depth, KP=16,
                                RELAX=rx, THR=use_thr, PEN=pen, NG=ng, GATH=bool(ACC2), num_warps=BW, PDL=PDL, launch_pdl=PDL)
