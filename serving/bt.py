"""Baseten-style additions (2026-11-14), adapted to the multi-user EAGLE-tree engine.

1. Adaptive draft depth decided ON THE GPU (DeepSeek-Ultrafast picks its draft length with a CUDA-graph conditional node driven by a
   confidence head). Here the confidence is the tree's own cumulative log-probability, which never increases along a path. After
   draft level i, a user still gains from level i+1 only if its best frontier score beats its current (M-1)-th best candidate:
   otherwise no child of the frontier can enter tree_final's top M-1 and the drafted tree is IDENTICAL without the remaining levels.
   One Triton kernel per level writes a continue flag; the next level is captured inside a CUDA-graph IF node on that flag
   (torch.cuda.CUDAGraph.begin_capture_to_if_node), nested level by level. gap > 0 stops earlier (tree may change; the target still
   verifies every token, so exact acceptance stays exact).
2. Host one round behind (live.LiveServer.run): the next round is launched before the previous round's tokens are read.
"""
import torch

_K = None
CUR = None          # the CUDAGraph being captured (multi.MultiEngine.capture)
GAP = 0.0          # 0 = lossless stop; > 0 stops while the frontier is within GAP nats of entering the selection


def _kern():
    global _K
    if _K is not None: return _K
    import triton
    import triton.language as tl

    @triton.jit
    def k_cont(cs_ptr, sc_ptr, act_ptr, pred_ptr, stat_ptr, U, NCP, K, gap, LVL,
               TK: tl.constexpr, TKP: tl.constexpr, BN: tl.constexpr, UP: tl.constexpr):
        """pred = 1 if some active user u has fewer than K candidates scoring above (max frontier score of u) - gap."""
        ou = tl.arange(0, UP); uv = ou < U
        ok = tl.arange(0, TKP)
        fr = tl.load(sc_ptr + ou[:, None] * TK + ok[None, :], mask=uv[:, None] & (ok < TK)[None, :], other=-1e30)
        fm = tl.max(fr, axis=1) - gap                                           # [UP]
        oc = tl.arange(0, BN)
        cnt = tl.zeros([UP], tl.int32)
        for c0 in range(0, NCP, BN):
            cm = (c0 + oc) < NCP
            s = tl.load(cs_ptr + ou[:, None] * NCP + (c0 + oc)[None, :], mask=uv[:, None] & cm[None, :], other=float('-inf'))
            cnt += tl.sum((s > fm[:, None]).to(tl.int32), axis=1)
        act = tl.load(act_ptr + ou, mask=uv, other=0)
        need = (cnt < K) & (act != 0) & uv
        p = tl.max(need.to(tl.int32), axis=0)
        tl.store(pred_ptr, p.to(tl.int1))
        tl.atomic_add(stat_ptr + LVL, p)

    _K = dict(cont=k_cont)
    return _K


def cont_flag(eng, sc, lvl):
    """continue flag for draft level lvl (eng.bt_pred[lvl], bool scalar on the GPU); sc = frontier scores [U * tk]."""
    U, tk = eng.U, eng.tk; UP = 1; TKP = 1
    while UP < U: UP *= 2
    while TKP < tk: TKP *= 2
    p = eng.bt_pred[lvl:lvl + 1]
    if eng.dev.type == 'cuda':
        _kern()['cont'][(1,)](eng.c_scores, sc, eng.amask, p, eng.bt_stat, U, eng.NCP, eng.total - 1, float(eng.bt_gap), lvl,
                              TK=tk, TKP=TKP, BN=128, UP=UP, num_warps=4)
    else:          # reference (CPU tests)
        cs = eng.c_scores.view(U, -1); fm = sc.view(U, tk).float().max(1).values - float(eng.bt_gap)
        cnt = (cs > fm[:, None]).sum(1); need = (cnt < eng.total - 1) & (eng.amask != 0)
        p.fill_(bool(need.any())); eng.bt_stat[lvl] += int(bool(need.any()))
    return p


class Levels:
    """nested IF nodes inside a CUDA-graph capture; eager mode evaluates the flag on the host."""
    def __init__(self):
        self.n = 0; self.cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing(); self.g = CUR
        assert not self.cap or self.g is not None, 'capture through MultiEngine.capture'
    def enter(self, p):
        if self.cap:
            self.g.begin_capture_to_if_node(p); self.n += 1; return True
        return bool(int(p.item()))
    def close(self):
        for _ in range(self.n): self.g.end_capture_to_conditional_node()
        self.n = 0


def setup(eng, start=2, gap=None):
    """turn adaptive depth on for a MultiEngine (before capture). Levels < start always run."""
    dev = eng.dev
    eng.bt_on = True; eng.bt_start = max(1, int(start)); eng.bt_gap = GAP if gap is None else float(gap)
    eng.bt_pred = torch.zeros(eng.depth + 1, dtype=torch.bool, device=dev)          # torch's IF node reads a bool scalar
    eng.bt_stat = torch.zeros(eng.depth + 1, dtype=torch.int32, device=dev)
    if not hasattr(eng, 'amask') or eng.amask is None: eng.amask = torch.ones(eng.U, dtype=torch.int32, device=dev)
    eng.bt_reset = eng.tk + eng.bt_start * eng.tk * eng.tk          # candidate columns of the levels that may be skipped
    return eng
