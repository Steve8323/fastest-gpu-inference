"""multi: U concurrent users sharing every kernel launch of one solo round (EAGLE-3 head drafter, greedy).

Slot layout (target and drafter caches, no batch axis): scratch slots [0, SCR) are shared — user u's rows of a pass occupy a
contiguous block (target tree: [u*M, (u+1)*M); drafter level i: [u*DW + i*tk, ..)); user u's committed position p lives at slot
SCR + u*CAP + p. Every pass (drafter catch-up rows, drafter tree levels, target verify) runs ONCE over the rows of all users;
attention visibility is per row (limit + per-row base slot), tree growth / selection / acceptance run as one kernel launch with
one program per user. Reference (torch) bookkeeping = the single-user reference ops applied to per-user views, so the batched
logic is the single-user logic by construction; the fused kernels (fast.py) are checked against it."""
import math
import time
import types
import torch
import solo as S


PBUCKETS = (64, 128, 192, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096)      # <= 25-33% padding (50% only below 192)


class Prefiller:
    """Prompt prefill of ONE user as a CUDA graph per prompt-length bucket (2026-11-13). An eager prefill is ~450 kernel launches
    from Python, ~22 ms whatever the prompt length (65..2,000 tokens), and it stalls every other user of the GPU; replayed as
    a graph the launches cost microseconds. A prompt of N tokens runs in the smallest bucket B >= N: rows N..B-1 are padding
    (later positions: no real row sees them; their cache entries sit past the prompt and are overwritten as the answer grows).
    Only the last prompt row's logits are computed. One Prefiller serves every tier's engine (it touches only the two caches)."""

    def __init__(self, target, eagle, feat_layers, CAP, buckets=PBUCKETS, ban_tokens=()):
        self.t, self.e, self.fl, self.CAP = target, eagle, feat_layers, CAP; self.dev = target.dev; self.ban_t = tuple(int(x) for x in ban_tokens)
        self.buckets = tuple(b for b in sorted(buckets) if b <= CAP); self.g = {}; self.capture_s = {}

    def _make(self, B):
        t, e, dev = self.t, self.e, self.dev; z = lambda *s_: torch.zeros(*s_, dtype=torch.long, device=dev)
        b = types.SimpleNamespace(B=B, ids=z(B), pos=torch.arange(B, device=dev), wsl=z(B), base=z(B), last=z(1), root=z(1), ar=torch.arange(B, device=dev), ban=torch.zeros(1, dtype=torch.int32, device=dev),
                                  flast=torch.zeros(1, len(self.fl) * t.HS, dtype=t.dt, device=dev))
        if e is not None: b.p1 = torch.arange(B - 1, device=dev); b.ewsl = z(B - 1); b.ebase = z(B - 1)

        def fn():
            logits, feats = t.fwd(b.ids, b.pos, b.wsl, (b.pos, None, t.SCR, 0, False, b.base, B, 1), None, feats=self.fl, last=b.last)
            S.BANCTX = (b.ban, 1, self.ban_t)
            try: b.root.copy_(S.OPS.pick(logits, b.last, None).reshape(1))
            finally: S.BANCTX = None
            if e is not None:
                f3 = feats.permute(1, 0, 2).reshape(B, -1)
                e.layer(b.ids[1:].contiguous(), e.hid(f3[:-1]), b.p1, b.ewsl, (b.p1, None, e.SCR, 0, False, b.ebase, B - 1, 1), None)
                b.flast.copy_(f3.index_select(0, b.last))
        b.fn = fn
        return b

    def _load(self, b, u, x, N, tb=None):
        tb = (self.t.SCR + u * self.CAP) if tb is None else int(tb)
        b.ids[:N] = x; b.wsl.copy_(b.ar + tb); b.base.fill_(tb); b.last.fill_(N - 1)
        if self.e is not None: eb = self.e.SCR + u * self.CAP; b.ewsl.copy_(b.ar[:b.B - 1] + eb); b.ebase.fill_(eb)

    def bucket(self, N):
        """the bucket a prompt of N tokens belongs to (captured or not); None: longer than every bucket."""
        return next((x for x in self.buckets if x >= N), None)

    @torch.no_grad()
    def capture(self, buckets=None, warm=1, u=0, tb=None):
        """compile + capture the graphs. User slot u's cache region is scribbled on: use a slot with no live prompt (slot 0 before any
        prompt is loaded, or the slot that is about to be prefilled)."""
        for B in (buckets or self.buckets):
            if B in self.g or B > self.CAP: continue
            t0 = time.time(); b = self._make(B); self._load(b, u, torch.ones(B, dtype=torch.long, device=self.dev), B, tb)
            if self.dev.type != 'cuda': b.run = b.fn
            else:
                for _ in range(warm): b.fn()
                torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g): b.fn()
                torch.cuda.synchronize(); b.run = g.replay; b.graph = g
            self.g[B] = b; self.capture_s[B] = round(time.time() - t0, 2)
        return self

    def run(self, u, ids, ban=False, tb=None):
        """-> (root [1], last row's features [1, 3 HS]) or None when no captured bucket fits (the caller prefills eagerly).
        ban: the first generated token is never one of ban_tokens."""
        N = len(ids); B = next((x for x in self.buckets if x >= N and x in self.g), None)
        if B is None or N < 2: return None
        b = self.g[B]; self._load(b, u, torch.tensor(ids, device=self.dev), N, tb); b.ban.fill_(1 if ban else 0); b.run(); self.n_runs = getattr(self, 'n_runs', 0) + 1
        return b.root, b.flast


class SuffixPrefiller(Prefiller):
    """Prefiller for the END of a prompt whose first p0 positions are already in the user's caches (KV reuse across chat turns,
    2026-11-14). Same graphs as Prefiller but positions / cache slots start at p0, loaded per call; captured with NVIDIA's native
    context kernel off (it assumes keys == rows): the Triton attention reads every committed key up to each row's position."""

    def _load(self, b, u, x, N, tb=None, p0=0):
        tb = (self.t.SCR + u * self.CAP) if tb is None else int(tb); p0 = int(p0)
        b.ids[:N] = x; b.pos.copy_(b.ar + p0); b.wsl.copy_(b.ar + tb + p0); b.base.fill_(tb); b.last.fill_(N - 1)
        if self.e is not None:
            eb = self.e.SCR + u * self.CAP; b.p1.copy_(b.ar[:b.B - 1] + p0); b.ewsl.copy_(b.ar[:b.B - 1] + eb + p0); b.ebase.fill_(eb)

    @torch.no_grad()
    def capture(self, buckets=None, warm=1, u=0, tb=None):
        import fast
        pn = fast.PF_NATIVE; fast.PF_NATIVE = False
        try: return super().capture(buckets, warm, u, tb)
        finally: fast.PF_NATIVE = pn

    def run(self, u, ids, ban=False, tb=None, p0=0):
        N = len(ids); B = next((x for x in self.buckets if x >= N and x in self.g), None)
        if B is None or N < 2: return None
        b = self.g[B]; self._load(b, u, torch.tensor(ids, device=self.dev), N, tb, p0); b.ban.fill_(1 if ban else 0); b.run(); self.n_runs = getattr(self, 'n_runs', 0) + 1
        return b.root, b.flast


class MultiEngine(S.Engine):
    def __init__(self, target, eagle, U, total=16, depth=6, top_k=4, CAP=None, relax=None, amax=None, lam=None, tbase0=None):
        t, e = target, eagle; dev = t.dev
        self.t, self.e, self.dev, self.U = t, e, dev, U
        self.total, self.depth, self.tk = total, depth, top_k; M, tk = total, top_k
        # amax: per-user state rows (>= depth + 2). live.LiveServer gives every tier the same value so that tiers with different
        # depths share one per-user state shape; rows past depth + 2 are never accepted and stay padding.
        self.AMAX = int(amax) if amax else depth + 2; AM = self.AMAX; self.DW = depth * tk; assert depth + 2 <= AM <= 16
        self.relax = relax                      # None = exact greedy acceptance; float = LOSSY logit-gap acceptance
        self.lam = lam                          # with relax: path score = tokens - lam * (sum of its logit gaps) (solo.TorchOps.accept); None / 0 = longest path
        self.samp = None; self.RPL = 1; self.hook = None
        self.fuse = S.FUSE_DEFAULT              # fused round (as solo.Engine.fuse): gathers / bias / first top-k inside kernels, merged head
                                                # (Eagle.mq_on), features written by the norm kernel, cache commit + feature copy as two kernels
        escr = e.SCR if e is not None else t.SCR
        self.CAP = CAP or ((t.S - 1 - max(t.SCR, escr)) // U // 128 * 128); CAPu = self.CAP
        # tbase0 (pooled target cache, live.LiveServer): every user's positions start at that slot until set_base() gives the user its own region;
        # the head's cache keeps one fixed region of CAP positions per user slot.
        assert U * M <= t.SCR and (tbase0 is not None or t.SCR + U * CAPu + 1 <= t.S), (U, M, t.SCR, CAPu, t.S)
        if e is not None:
            assert isinstance(e, S.Eagle) and U * self.DW <= e.SCR and e.SCR + U * CAPu + 1 <= e.S, (U, self.DW, e.SCR, CAPu, e.S)
            assert tk + depth * tk * tk >= M - 1 and tk <= 16 and M <= 128
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=dev)
        ar = lambda n_: torch.arange(n_, device=dev)
        self.st, self.st2 = z(U, 3), z(U, 3)        # per user: [committed positions n, next token (root), rows accepted last round]
        self.outs = z(U, AM + 1)                    # per user: [count, tokens...]
        self.NA, self.NAT = (8 if depth <= 8 else 16), 16; assert depth <= self.NA and depth + 2 <= self.NAT
        self.NC = tk + depth * tk * tk; self.NCP = -(-self.NC // 64) * 64
        self.c_scores = torch.full((U, self.NCP), float('-inf'), device=dev); self.c_tok = z(U, self.NCP); self.parents = z(U, 1 + depth * tk)
        self.path, self.dst, self.dpos, self.wsl, self.lastidx = z(U * AM), z(U * AM), z(U * AM), z(U * AM), z(U)
        self.elim = z(U * tk); self.epos = z(depth, U * tk)
        self.accT = z(U * AM)
        self.feat_layers = t.feat_layers
        self.accF = z(U * AM, len(self.feat_layers) * t.HS, dt=t.dt)
        self.arU = ar(U); self.zero1 = z(1)
        self.tbase = (t.SCR + CAPu * ar(U)) if tbase0 is None else torch.full((U,), int(tbase0), dtype=torch.long, device=dev)
        self.tbase1 = self.tbase; self.tbaseM = self.tbase.repeat_interleave(M).contiguous()
        self.tb_host = [int(x) for x in self.tbase.tolist()]; self.cap_host = [CAPu] * U          # host copies: base slot and positions of each user's region
        self.A1 = ar(U).int()[:, None].contiguous()
        if e is not None:
            eb = e.SCR + CAPu * ar(U)
            self.ebaseA = eb.repeat_interleave(AM).contiguous(); self.ebaseK = eb.repeat_interleave(tk).contiguous()
            self.A0 = torch.full((U * tk, self.NA), -1, dtype=torch.int32, device=dev)
            self.A0[:, 0] = (ar(U)[:, None] * self.DW + ar(tk)[None, :]).reshape(-1).int()
            self.lslots = [(ar(U)[:, None] * self.DW + i * tk + ar(tk)[None, :]).reshape(-1).contiguous() for i in range(depth)]
            self.arKU = ar(tk).repeat(U).contiguous(); self.urepK = ar(U).repeat_interleave(tk).contiguous()
        self.slotsM = ar(U * M)
        self.ref = S.TorchOps()
        # per-user views for the reference bookkeeping (the single-user reference ops write through them)
        self.uv = []
        for u in range(U):
            v = types.SimpleNamespace(tk=tk, depth=depth, total=M, NAT=self.NAT, NA=self.NA, AMAX=AM, dev=dev, zero1=self.zero1, relax=relax, lam=lam,
                                      c_scores=self.c_scores[u], c_tok=self.c_tok[u], parents=self.parents[u], st=self.st[u], st2=self.st2[u],
                                      n=self.st[u, 0:1], root=self.st[u, 1:2], path=self.path[u * AM:(u + 1) * AM], dst=self.dst[u * AM:(u + 1) * AM],
                                      accT=self.accT[u * AM:(u + 1) * AM], dpos=self.dpos[u * AM:(u + 1) * AM], wsl=self.wsl[u * AM:(u + 1) * AM],
                                      lastidx=self.lastidx[u:u + 1], elim=self.elim[u * tk:(u + 1) * tk], epos=self.epos[:, u * tk:(u + 1) * tk],
                                      t=types.SimpleNamespace(SCR=self.tb_host[u], trash=t.trash),
                                      e=types.SimpleNamespace(SCR=(e.SCR if e is not None else 0) + u * CAPu, trash=(e.trash if e is not None else 0)))
            self.uv.append(v)
        self.graphs = {}; self.pf = None        # pf: a Prefiller (graph-captured prompt prefill); None = eager prefill
        self.hyb = None                         # enable_hyb(): the committed context is scanned by NVIDIA's native decode kernel (GPU only)
        # "don't stop" mode: users with ban[u] = 1 never draft or emit a token of ban_tokens (set_ban_tokens); zero cost when unused
        self.ban = torch.zeros(U, dtype=torch.int32, device=dev); self.ban_t = (); self.ban_d = ()

    def capture(self, name, fn, warm=2):
        """solo.Engine.capture, plus: the graph object is published to bt.CUR while capturing (its IF nodes are methods of the graph)."""
        if not getattr(self, 'bt_on', False) or self.dev.type != 'cuda': return super().capture(name, fn, warm)
        import bt
        st = self.save()
        for _ in range(warm): fn()
        torch.cuda.synchronize(); self.load(st)
        g = torch.cuda.CUDAGraph(); bt.CUR = g
        try:
            with torch.cuda.graph(g): fn()
        finally: bt.CUR = None
        torch.cuda.synchronize(); self.load(st)
        self.graphs[name] = g.replay; self.bt_graph = g

    def enable_hyb(self, maxseq=None, pages=None):
        """hybrid tree verification (fast.HYB): buffers for NVIDIA's native decode kernel. Every user needs at least `total` committed positions."""
        t = self.t; dev = self.dev; U, M = self.U, self.total; npg = int(pages or -(-self.CAP // 128)); NPg = (t.S - 1) // 128
        if not hasattr(t, '_hyb_ws'): t._hyb_ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
        self.hyb = dict(q=torch.empty(U * M, t.H, t.D, dtype=(t.KV.dtype if t.KV is not None and t.KV.dtype == torch.float8_e4m3fn else t.dt), device=dev), o=torch.empty(U * M, t.H, t.D, dtype=t.dt, device=dev),
                        l=torch.empty(U * M, t.H, dtype=torch.float32, device=dev), seq=torch.zeros(U, dtype=torch.int32, device=dev),
                        bt=torch.zeros(U, npg, dtype=torch.int32, device=dev), ws=t._hyb_ws, maxseq=int(maxseq or self.CAP), npg=npg, NPg=NPg)
        ar = torch.arange(npg, device=dev)
        for u in range(U): self.hyb['bt'][u] = (self.tb_host[u] // 128 + ar).clamp(max=NPg - 1).int()
        return self

    def set_base(self, u, base, cap):
        """user slot u's positions now live at target-cache slots [base, base + cap)."""
        if self.tb_host[u] == int(base) and self.cap_host[u] == int(cap): return
        if getattr(self, 'hyb', None) is not None:
            assert int(base) % 128 == 0; h = self.hyb; h['bt'][u] = (int(base) // 128 + torch.arange(h['npg'], device=self.dev)).clamp(max=h['NPg'] - 1).int()
        M = self.total; self.tbase[u] = int(base); self.tbaseM[u * M:(u + 1) * M] = int(base)
        self.tb_host[u] = int(base); self.cap_host[u] = int(cap); self.uv[u].t.SCR = int(base)

    def set_ban_tokens(self, toks):
        """the tokens removed from the vocabulary of flagged users: ids in the target vocabulary and their columns in the draft vocabulary."""
        self.ban_t = tuple(int(x) for x in toks)[:4]; e = self.e
        if e is not None:
            full = torch.arange(e.d2t.shape[0], device=e.d2t.device) + e.d2t
            self.ban_d = tuple(int(i) for x in self.ban_t for i in torch.nonzero(full == x).flatten().tolist())[:4]
        return self

    def _bctx(self, rdiv, target):
        cols = self.ban_t if target else self.ban_d
        return (self.ban, rdiv, cols) if cols else None

    def _state(self):
        return (self.st, self.st2, self.outs, self.accT, self.accF, self.c_scores, self.c_tok, self.parents, self.path, self.dst,
                self.dpos, self.wsl, self.lastidx, self.elim, self.epos)

    def _fused(self):
        return getattr(S.OPS, 'fused_tree', False) and S.OPS.name == 'fast'

    # ---- prompt of one user ------------------------------------------------------------------------
    @torch.no_grad()
    def prefill_user(self, u, ids, ban=False):
        """fills user u's caches with the prompt and sets its state (root = first generated token). Returns prompt logits."""
        t, e, AM, tk = self.t, self.e, self.AMAX, self.tk; N = len(ids); dev = self.dev; assert N + 8 < self.cap_host[u], (N, self.cap_host[u])
        self.ban[u] = 1 if ban else 0
        r = self.pf.run(u, ids, ban, tb=self.tb_host[u]) if self.pf is not None else None
        if r is not None:           # graph path: the caches are filled; set this engine's per-user state (same values as below)
            root, flast = r
            self.st[u, 0] = N; self.st[u, 1] = root[0]; self.st[u, 2] = 1
            if e is not None:
                eb = e.SCR + u * self.CAP; a0 = u * AM
                self.accF[a0:a0 + AM] = 0; self.accF[a0] = flast[0]; self.accT[a0:a0 + AM] = root
                self.dpos[a0:a0 + AM] = N - 1; self.wsl[a0:a0 + AM] = e.trash; self.wsl[a0] = eb + N - 1; self.lastidx[u] = a0
                self.elim[u * tk:(u + 1) * tk] = N - 1
                self.epos[:, u * tk:(u + 1) * tk] = (N + torch.arange(self.depth, device=dev))[:, None]
            return None
        x = torch.tensor(ids, device=dev); pos = torch.arange(N, device=dev); tb = self.tb_host[u]
        spec = (pos, None, t.SCR, 0, False, torch.full((N,), tb, dtype=torch.long, device=dev), N, 1)
        logits, feats = t.fwd(x, pos, slice(tb, tb + N), spec, None, feats=self.feat_layers, last=pos[-1:])      # last row's logits only (the vocabulary GEMM over every prompt row was 8 GB at 32K)
        S.BANCTX = (self.ban[u:u + 1], 1, self.ban_t) if (ban and self.ban_t) else None
        try: root = S.OPS.pick(logits[-1:], pos[-1:], None).reshape(1)
        finally: S.BANCTX = None
        self.st[u, 0] = N; self.st[u, 1] = root[0]; self.st[u, 2] = 1
        if e is not None:
            f3 = feats.permute(1, 0, 2).reshape(N, -1); eb = e.SCR + u * self.CAP; a0 = u * AM
            if N > 1:
                p1 = pos[:-1].contiguous()
                e.layer(x[1:], e.hid(f3[:-1]), p1, slice(eb, eb + N - 1), (p1, None, e.SCR, 0, False, torch.full((N - 1,), eb, dtype=torch.long, device=dev), N - 1, 1), None)
            self.accF[a0:a0 + AM] = 0; self.accF[a0] = f3[-1]; self.accT[a0:a0 + AM] = root
            self.dpos[a0:a0 + AM] = N - 1; self.wsl[a0:a0 + AM] = e.trash; self.wsl[a0] = eb + N - 1; self.lastidx[u] = a0
            self.elim[u * tk:(u + 1) * tk] = N - 1
            self.epos[:, u * tk:(u + 1) * tk] = (N + torch.arange(self.depth, device=dev))[:, None]
        return logits

    def prefill_user_at(self, u, ids, p0, ban=False, spf=None):
        """user u's caches already hold positions [0, p0) of ids (target: its block; head: its slot region): prefill ids[p0:] only and
        set the per-user state exactly as prefill_user does. spf: a SuffixPrefiller (graph per suffix bucket); None or no bucket = eager."""
        t, e, AM, tk = self.t, self.e, self.AMAX, self.tk; N = len(ids); dev = self.dev; p0 = int(p0)
        assert 1 <= p0 <= N - 2 and N + 8 < self.cap_host[u], (p0, N, self.cap_host[u])
        self.ban[u] = 1 if ban else 0; tb = self.tb_host[u]; eb = e.SCR + u * self.CAP
        r = None
        if spf is not None:
            B = next((x for x in spf.buckets if x >= N - p0 and x in spf.g), None)
            if B is not None and p0 + B + 8 < self.cap_host[u]: r = spf.run(u, ids[p0:], ban, tb=tb, p0=p0)
        if r is not None: root, flast = r; root = root.reshape(1); flast = flast[0]
        else:
            import fast
            pn = fast.PF_NATIVE; fast.PF_NATIVE = False
            try:
                R = N - p0; x = torch.tensor(ids[p0:], device=dev); pos = torch.arange(p0, N, device=dev)
                spec = (pos, None, t.SCR, 0, False, torch.full((R,), tb, dtype=torch.long, device=dev), R, 1)
                logits, feats = t.fwd(x, pos, slice(tb + p0, tb + N), spec, None, feats=self.feat_layers, last=torch.tensor([R - 1], device=dev))
                S.BANCTX = (self.ban[u:u + 1], 1, self.ban_t) if (ban and self.ban_t) else None
                try: root = S.OPS.pick(logits[-1:], pos[-1:], None).reshape(1)
                finally: S.BANCTX = None
                f3 = feats.permute(1, 0, 2).reshape(R, -1); p1 = pos[:-1].contiguous()
                e.layer(x[1:], e.hid(f3[:-1]), p1, slice(eb + p0, eb + N - 1), (p1, None, e.SCR, 0, False, torch.full((R - 1,), eb, dtype=torch.long, device=dev), R - 1, 1), None)
                flast = f3[-1]
            finally: fast.PF_NATIVE = pn
        self.st[u, 0] = N; self.st[u, 1] = root[0]; self.st[u, 2] = 1; a0 = u * AM
        self.accF[a0:a0 + AM] = 0; self.accF[a0] = flast; self.accT[a0:a0 + AM] = root
        self.dpos[a0:a0 + AM] = N - 1; self.wsl[a0:a0 + AM] = e.trash; self.wsl[a0] = eb + N - 1; self.lastidx[u] = a0
        self.elim[u * tk:(u + 1) * tk] = N - 1
        self.epos[:, u * tk:(u + 1) * tk] = (N + torch.arange(self.depth, device=dev))[:, None]
        return r is not None

    # ---- one plain step for every user ---------------------------------------------------------------
    def plain_step(self):
        t, U = self.t, self.U
        n = self.st[:, 0].contiguous(); root = self.st[:, 1].contiguous()
        logits = t.fwd(root, n, self.arU, (n - 1, self.A1, t.SCR, 0, True, self.tbase1, 1, 1), None)
        S.BANCTX = self._bctx(1, True)
        try: new = S.OPS.pick(logits, n, None)
        finally: S.BANCTX = None
        t.KV[:, :, :, self.tbase1 + n] = t.KV[:, :, :, self.arU]
        self.outs[:, 0] = 1; self.outs[:, 1] = root
        self.st[:, 0] = n + 1; self.st[:, 1] = new

    # ---- bookkeeping: one kernel launch for all users, or the single-user reference per user ---------------
    def tree_step(self, val, tok, sc, csi, A, i):
        if self._fused():
            import fast
            return fast._tree_step(val, tok, sc, csi, A, self, i)
        tk, U, DW = self.tk, self.U, self.DW; res = []
        for u in range(U):
            s = slice(u * tk, (u + 1) * tk); Al = A[s].clone(); Al[Al >= 0] -= u * DW
            res.append(self.ref.tree_step(val[s], tok[s], sc[s], csi[s], Al, self.uv[u], i))
        if res[0] is None: return None
        cat = lambda k, f=(lambda x, u: x): torch.cat([f(r[k], u) for u, r in enumerate(res)])
        return (cat(0), cat(1), cat(2, lambda x, u: x + u * tk), cat(3), cat(4, lambda x, u: torch.where(x >= 0, x + u * DW, x)))

    def tree_final(self):
        if self._fused():
            import fast
            return fast._tree_final(self)
        M = self.total; res = [self.ref.tree_final(v) for v in self.uv]
        cat = lambda k: torch.cat([r[k] for r in res])
        return cat(0), cat(1), torch.cat([r[2] + u * M for u, r in enumerate(res)]), cat(3), cat(4), cat(5)

    def accept(self, ids, par, A, dpt, tgt, lg):
        if self._fused():
            import fast
            return fast._accept(self, ids, par, A, dpt, tgt, self.outs, lg if self.relax is not None else None)
        M, AM = self.total, self.AMAX
        for u, v in enumerate(self.uv):
            s = slice(u * M, (u + 1) * M)
            self.ref.accept(v, ids[s], par[s], A[s] - u * M, dpt[s], tgt[s], self.outs[u], lg[s] if self.relax is not None else None)
            cnt = int(self.outs[u, 0])
            v.path[:cnt] += u * M; v.lastidx.add_(u * AM)

    # ---- one speculative round for every user --------------------------------------------------------
    def _draft_fused(self):
        """solo.Engine's fused draft loop for U users: fc bias inside the input kernel, first top-k of every user straight into the
        candidate tables, merged head (q/k/v of a tree row = token table + extra columns of the parent's LM GEMM)."""
        e, tk, depth, AM = self.e, self.tk, self.depth, self.AMAX
        mq = bool(getattr(e, 'mq_on', False)) and e.lmq is not None and S.FUSEQ and S.CAL is None and getattr(S.OPS, 'mq_ok', False)
        nv = e.NVd if mq else None
        lg, out = e.rows(self.accT, None, self.dpos, self.wsl, (self.dpos, None, e.SCR, 0, False, self.ebaseA, AM, self.DW),
                         hsrc=(e.fc.mm(e.fc.q(self.accF)), None, False, e.fc_b, None), mq=mq)
        S.BANCTX = self._bctx(1, False)
        try: S.OPS.head_topk_at(lg, self.lastidx, e.d2t, tk, self.c_scores, self.c_tok, nv, ost=self.NCP)
        finally: S.BANCTX = None
        nxt = (self.c_scores[:, :tk].reshape(-1), self.arKU, None, self.c_tok[:, :tk].reshape(-1), self.A0)
        bt_on = getattr(self, 'bt_on', False)
        if bt_on:
            import bt
            self.c_scores[:, self.bt_reset:].fill_(float('-inf')); lv = bt.Levels()          # levels that may be skipped leave no stale candidates
        try:
            for i in range(depth):
                sc, csi, oi, tk_tok, A = nxt
                if bt_on and i >= self.bt_start and not lv.enter(bt.cont_flag(self, sc, i)): break
                if i == 0: hs = (out, self.lastidx, tk, None, lg) if mq else (out, self.lastidx[self.urepK], False, None, None)
                else: hs = (out, oi, False, None, lg if mq else None)
                lg, out = e.rows(tk_tok, None, self.epos[i], self.lslots[i], (self.elim, A, e.SCR, 0, True, self.ebaseK, tk, self.DW), hsrc=hs, mq=mq)
                S.BANCTX = self._bctx(tk, False)
                try: val, tok = S.OPS.head_topk(lg, e.d2t, tk, None, None, nv)
                finally: S.BANCTX = None
                nxt = self.tree_step(val, tok, sc, csi, A, i)
        finally:
            if bt_on: lv.close()
        return self.tree_final()

    def draft(self):
        e, tk, depth, AM = self.e, self.tk, self.depth, self.AMAX
        if self.fuse and isinstance(e, S.Eagle): return self._draft_fused()
        lg, out = e.rows(self.accT, e.hid(self.accF), self.dpos, self.wsl, (self.dpos, None, e.SCR, 0, False, self.ebaseA, AM, self.DW))
        S.BANCTX = self._bctx(1, False)
        try: val, tok = S.OPS.head_topk(lg[self.lastidx], e.d2t, tk, None, None)             # [U, tk]
        finally: S.BANCTX = None
        self.c_scores[:, :tk] = val; self.c_tok[:, :tk] = tok
        nxt = (val.reshape(-1), self.arKU, None, tok.reshape(-1), self.A0)
        hid = out[self.lastidx[self.urepK]]
        for i in range(depth):
            sc, csi, oi, tk_tok, A = nxt
            if i > 0: hid = out[oi]
            lg, out = e.rows(tk_tok, hid, self.epos[i], self.lslots[i], (self.elim, A, e.SCR, 0, True, self.ebaseK, tk, self.DW))
            S.BANCTX = self._bctx(tk, False)
            try: val, tok = S.OPS.head_topk(lg, e.d2t, tk, None, None)
            finally: S.BANCTX = None
            nxt = self.tree_step(val, tok, sc, csi, A, i)
        return self.tree_final()

    def verify(self, ids, par, A, pos, lim, dpt):
        t, M, U = self.t, self.total, self.U
        if self.hyb is not None:
            import fast
            self.hyb['seq'].copy_(self.st[:, 0].clamp(min=M)); fast.HYB = self.hyb          # committed length of every user, read by the native kernel in each layer (>= M: its row i reads n - (M-1-i) keys; LiveServer only runs this engine when every live chat has that many; idle slots read finite filler)
        try: logits, feats = t.fwd(ids, pos, slice(0, U * M), (lim, A, t.SCR, 0, False, self.tbaseM, M, M), None, feats=self.feat_layers, fcopy=self.fuse)
        finally:
            if self.hyb is not None: fast.HYB = None
        S.BANCTX = self._bctx(M, True)
        try: tgt = S.OPS.pick(logits, pos, None)
        finally: S.BANCTX = None
        self.accept(ids, par, A, dpt, tgt, logits)
        if self.fuse: S.OPS.commit(self, feats); return
        t.KV[:, :, :, self.dst] = t.KV[:, :, :, self.path]
        self.accF.copy_(feats[:, self.path].permute(1, 0, 2).reshape(U * self.AMAX, -1))
        self.st.copy_(self.st2)

    @torch.no_grad()
    def hyb_check(self, variants=((True, True),), dbg=True):
        """one drafted tree, verified on identical state by the plain kernel (twice: repeatability) and by the hybrid path. Returns logit
        differences vs the plain kernel and, with dbg, per-layer attention outputs of user 0 against a float32 torch reference."""
        import fast
        t, M, U = self.t, self.total, self.U; ids, par, A, pos, lim, dpt = self.draft(); spec = (lim, A, t.SCR, 0, False, self.tbaseM, M, M)
        def run(h):
            if h is not None: h['seq'].copy_(self.st[:, 0].clamp(min=M))
            fast.HYB = h
            try: r = t.fwd(ids, pos, slice(0, U * M), spec, None, feats=self.feat_layers, fcopy=self.fuse)[0].float().clone()
            finally: fast.HYB = None
            torch.cuda.synchronize(); return r
        def cmp(a, b):
            d = (a - b).abs(); return dict(rel=round(float(d.mean() / a.abs().mean()), 5), max_abs=round(float(d.max()), 3), top1_same=round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 4))
        a = run(None); out = dict(rows=int(a.shape[0]), n=[int(x) for x in self.st[:, 0].tolist()][:4], logit_scale=round(float(a.abs().mean()), 3), plain_again=cmp(a, run(None)))
        q0, p0, fq = fast.HYB_Q_EARLY, fast.HYB_NV_PDL, S.FUSEQ
        try:
            for early, nvp in variants:
                fast.HYB_Q_EARLY, fast.HYB_NV_PDL = bool(early), bool(nvp); out[f'early{int(early)}_nvpdl{int(nvp)}'] = cmp(a, run(self.hyb))
            if dbg:
                fast.HYB_Q_EARLY, fast.HYB_NV_PDL = q0, p0; S.FUSEQ = False; self.hyb['dbg'] = []; b = run(self.hyb); dl = self.hyb.pop('dbg', None) or []
                out['unfused_quant_hyb_vs_plain'] = cmp(a, b); out['layers'] = {str(k): dl[k] for k in sorted({0, 1, len(dl) // 2, len(dl) - 1}) if k < len(dl)}
                if dl: out['worst'] = {k: max(max(x[k]) if isinstance(x[k], list) else x[k] for x in dl) for k in ('plain_vs_ref', 'hyb_vs_ref', 'hyb_vs_nvpartial_plus_torch_tail', 'torch_split_vs_ref', 'nv_out_vs_ref', 'nv_lse_err')}
        finally: fast.HYB_Q_EARLY, fast.HYB_NV_PDL, S.FUSEQ = q0, p0, fq; self.hyb.pop('dbg', None)
        return out

    @torch.no_grad()
    def hyb_pair(self, rounds=100):
        """paired comparison on identical state: eager rounds that commit the plain kernel's result; every drafted tree is also verified by the
        hybrid path and by a control (the plain kernel with its context keys split in two partial sums = another summation order). Returns the
        accepted tokens per round each verifier would give (one torch implementation of the acceptance rule for all three) and logit differences."""
        import fast
        t, M, U = self.t, self.total, self.U; hyb = self.hyb; dev = self.dev; uoff = torch.arange(U, device=dev) * M; cap, lam = self.relax, self.lam
        def count(ids, par, A, dpt, lg, pos):
            S.BANCTX = self._bctx(M, True)
            try: tgt = S.OPS.pick(lg, pos, None)
            finally: S.BANCTX = None
            rows_ = (par.view(U, M) + uoff[:, None]).reshape(-1); lgf = lg.float(); tp = tgt[rows_]
            gap = (lgf[rows_, tp] - lgf[rows_, ids]).clamp(min=0).view(U, M).clone(); gap[:, 0] = 0
            an = (A.long() - uoff.repeat_interleave(M)[:, None]).view(U, M, -1).clamp(0, M - 1)
            g = torch.gather(gap[:, None, :].expand(-1, M, -1), 2, an); d = dpt.view(U, M).float()
            val = torch.where(g.amax(-1) <= (cap if cap is not None else 0.0), d - (lam or 0.0) * g.sum(-1), torch.full_like(d, -1e9)); val[:, 0] = 0.0
            return 1 + d.gather(1, val.argmax(1)[:, None])[:, 0]
        r = dict(rounds=0, users=U, tok_plain=0.0, tok_hyb=0.0, tok_ctl=0.0, tok_engine=0.0, rel_hyb=0.0, rel_ctl=0.0, top1_hyb=0.0, top1_ctl=0.0, same_count_hyb=0.0, same_count_ctl=0.0)
        self.hyb = None; orig = self.accept; box = {}
        def acc_(ids, par, A, dpt, tgt, lg): box['lp'] = lg.float().clone(); box['cp'] = count(ids, par, A, dpt, lg, box['pos']); return orig(ids, par, A, dpt, tgt, lg)
        self.accept = acc_
        try:
            for _ in range(rounds):
                if int(self.st[:, 0].max()) + 3 * (self.AMAX + 2) + 8 > min(self.cap_host): break
                d = self.draft(); ids, par, A, pos, lim, dpt = d; spec = (lim, A, t.SCR, 0, False, self.tbaseM, M, M); box['pos'] = pos; alt = []
                for kind in ('hyb', 'ctl'):
                    sk = fast.SPLITK
                    if kind == 'hyb': hyb['seq'].copy_(self.st[:, 0].clamp(min=M)); fast.HYB = hyb
                    else: fast.SPLITK = 2
                    try: lg = t.fwd(ids, pos, slice(0, U * M), spec, None, feats=self.feat_layers, fcopy=self.fuse)[0].float().clone()
                    finally: fast.HYB = None; fast.SPLITK = sk
                    alt.append((lg, count(ids, par, A, dpt, lg, pos)))
                self.verify(*d); lp, cp = box['lp'], box['cp']; r['rounds'] += 1; r['tok_plain'] += float(cp.sum()); r['tok_engine'] += float(self.outs[:, 0].sum())
                for kind, (lg, c) in zip(('hyb', 'ctl'), alt):
                    r['tok_' + kind] += float(c.sum()); r['rel_' + kind] += float((lg - lp).abs().mean() / lp.abs().mean()); r['top1_' + kind] += float((lg.argmax(-1) == lp.argmax(-1)).float().mean())
                    r['same_count_' + kind] += float((c == cp).float().mean())
        finally: self.accept = orig; self.hyb = hyb
        n = max(1, r['rounds'])
        return {k: (round(v / n / (U if k.startswith('tok_') else 1), 4) if k not in ('rounds', 'users') else v) for k, v in r.items()}

    def round(self):
        d = self.draft()
        if self.hook is not None: d = self.hook(d)
        self.verify(*d)

    # ---- serving loop: continuous batching over a queue of prompts ---------------------------------------
    @torch.no_grad()
    def serve(self, jobs, max_new, eos, mode='spec'):
        """jobs: list of prompts (token-id lists). Every user slot takes the next queued job as soon as its current one ends.
        Returns (tokens per job, info per job, stats). 'steady' = the rounds during which all U slots held a live job."""
        U, AM = self.U, self.AMAX; pc = time.perf_counter
        sync = torch.cuda.synchronize if self.dev.type == 'cuda' else (lambda: None)
        step = self.graphs[mode]; assert len(jobs) >= U
        queue = list(range(len(jobs))); cur = [None] * U; toks = [[] for _ in jobs]; info = [dict() for _ in jobs]
        idle_n = [0] * U; idle_r = [0] * U; self.cur = cur
        stt = dict(prefill_s=0.0, gen_s=0.0, tokens=0, rounds=0, steady_s=0.0, steady_tokens=0, steady_rounds=0, prefills=0, refill_s=0.0)

        def start(u, first):
            j = queue.pop(0); t0 = pc(); self.prefill_user(u, jobs[j]); sync(); dt = pc() - t0
            stt['prefill_s'] += dt; stt['prefills'] += 1
            if not first: stt['refill_s'] += dt
            cur[u] = j; info[j].update(user=u, prompt=len(jobs[j]), prefill_s=dt, rounds=0, start_round=stt['rounds'], gen_s=0.0)
        for u in range(U): start(u, True)
        steady = True
        while any(c is not None for c in cur):
            t0 = pc(); step(); o = self.outs.tolist(); dt = pc() - t0
            stt['rounds'] += 1; stt['gen_s'] += dt; got = 0; fin = []
            full = all(c is not None for c in cur)
            for u in range(U):
                j = cur[u]
                if j is None:
                    idle_r[u] += 1
                    if idle_r[u] % 8 == 0: self.st[u, 0] = idle_n[u]         # an idle slot re-decodes from its last prompt; output discarded
                    continue
                info[j]['rounds'] += 1; info[j]['gen_s'] += dt
                lim = self.CAP - len(jobs[j]) - 2 * (AM + 2) - 8
                for tk_ in o[u][1:1 + o[u][0]]:
                    toks[j].append(tk_); got += 1
                    if tk_ in eos or len(toks[j]) >= max_new or len(toks[j]) >= lim: fin.append(u); break
            stt['tokens'] += got
            if steady and full: stt['steady_s'] += dt; stt['steady_tokens'] += got; stt['steady_rounds'] += 1
            for u in fin:
                j = cur[u]; info[j]['n'] = len(toks[j]); cur[u] = None
                if queue: start(u, False)
                else:
                    steady = False; idle_n[u] = len(jobs[j]); idle_r[u] = 0; self.st[u, 0] = idle_n[u]
        sync()
        return toks, info, stt
