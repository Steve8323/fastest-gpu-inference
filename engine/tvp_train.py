"""Baseten Labs TVP-anneal (arXiv:2611.00588, Aaryam Sharma, Nov 2026) vs matched KL divergence
fine-tuning of off-the-shelf z-lab DFlash on strictly disjoint held-out poetry/literary self-rollouts.
Zero overlap with the 12 test poems (POETRY_PROMPTS) or 6 poetry_1k test prompts."""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# 48 strictly disjoint training prompts (none of the 12 test topics/forms or 6 Gutenberg test books!)
DISJOINT_POETRY_TRAIN_PROMPTS = [
    'Write a 36-line poem in rhyming couplets about a nineteenth-century apothecary sorting dried herbs by candlelight during an autumn thunderstorm.',
    'Compose a 36-line blank-verse poem spoken by a mountain shepherd guiding sheep down a high pass as the first October snow falls.',
    'Write a 36-line lyrical poem in quatrains about a ruined stone aqueduct crossing an olive valley at dusk.',
    'Compose a 36-line free-verse meditation on an empty wooden concert hall the morning after a symphony, focusing on dust motes and rosin.',
    'Write a 36-line narrative poem in alternating rhymes about a silver-smith forging an astrolabe for a desert caravan.',
    'Compose a 36-line pantoum about a paper-maker drying sheets of linen pulp beside a frozen millstream.',
    'Write a 36-line poem in tercets describing wild horses crossing a mist-covered salt marsh at first light.',
    'Compose a 36-line ode to an antique brass sextant resting in a harbor museum case, remembering Cape Horn.',
    'Write a 36-line poem in iambic tetrameter about an orchard keeper grafting apple scions before a spring frost.',
    'Compose a 36-line elegy for a collapsed wooden covered bridge washed downstream after a heavy thaw.',
    'Write a 36-line poem in rhymed quintains about a medieval bell-founder pouring molten bronze in a torchlit pit.',
    'Compose a 36-line free-verse poem tracing a single river barge loaded with coal moving through locks at midnight.',
    'Write a 36-line ballad about a map-seller in a cobbled port alley who trades in charts of sunken reefs.',
    'Compose a 36-line dramatic monologue in blank verse by a retired glassblower describing the heat of the glory hole.',
    'Write a 36-line poem in couplets about frost fern patterns spreading across a farmhouse parlor window at dawn.',
    'Compose a 36-line pastoral poem set in a terraced vineyard after the October harvest, smelling of crushed skins and oak.',
    'Write a 36-line lyrical poem about migrating cranes crossing a red canyon beneath a waxing crescent moon.',
    'Compose a 36-line poem in four-line stanzas about an old stone printing press whose lead type still smells of linseed ink.',
    'Write a 36-line free-verse poem about tidal pools revealed at dead low water along a granite cove.',
    'Compose a 36-line poem in Sapphic-inspired stanzas about a caravan resting beside a palm oasis under desert stars.',
    'Write a 36-line narrative poem about a violin luthier tapping spruce soundboards in a quiet alpine workshop.',
    'Compose a 36-line poem in rhyming tercets about a coal-fired mountain locomotive climbing through pine fog.',
    'Write a 36-line ode to a centuries-old stone cistern collecting summer rain beneath a sunlit courtyard.',
    'Compose a 36-line elegiac poem about an abandoned marble quarry filled with clear turquoise rainwater.',
    'Write a 36-line poem in alternating tetrameter and trimeter about a night watchman making rounds through a snowy timber yard.',
    'Compose a 36-line free-verse poem about the silence of an archive library as rain taps against high leaded windows.',
    'Write a 36-line ballad about a weaver working indigo wool on a handloom while winter storms rattle the shutters.',
    'Compose a 36-line poem in heroic couplets reflecting on a sundial overgrown with thyme in a walled monastic garden.',
    'Write a 36-line lyrical poem about fishermen mending tarred nets beneath harbor floodlights before sunrise.',
    'Compose a 36-line dramatic monologue by an archaeological surveyor unearthing mosaic tiles in dry red clay.',
    'Write a 36-line poem in quatrains about autumn bonfires burning chestnut husks along a misty hillside lane.',
    'Compose a 36-line free-verse poem watching a thunderstorm roll across wheat fields from a wooden porch.',
    'Write a 36-line poem in rhyming stanzas about a beekeeper inspecting wooden hives in a meadow of wild clover.',
    'Compose a 36-line ode to a weathered dry-stone pasture wall meandering across windswept limestone hills.',
    'Write a 36-line poem in tercets about an icebreaker hull groaning through pack ice under pale arctic twilight.',
    'Compose a 36-line lyrical poem about a potter centering wet stoneware clay on a kick-wheel in a sunlit barn.',
    'Write a 36-line narrative poem about a courier riding through flooded fens to deliver a sealed parchment treaty.',
    'Compose a 36-line free-verse poem about swallows skimming over a millpond as evening shadows lengthen.',
    'Write a 36-line poem in metered stanzas about a bookbinder sewing linen signatures and gilding leather spines.',
    'Compose a 36-line elegy for a great elm tree felled by lightning on a village green.',
    'Write a 36-line poem in couplets about a snowbound mountain inn where travelers warm cider beside peat embers.',
    'Compose a 36-line ode to a copper weathervane turning lazily above a shingled barn roof in March wind.',
    'Write a 36-line poem in quatrains about wild blackberries ripening along a disused railway embankment.',
    'Compose a 36-line dramatic monologue by a stone mason carving gargoyles high on scaffolding above river mist.',
    'Write a 36-line free-verse poem about cedar smoke rising from a lakeside cabin chimney at twilight.',
    'Write a 36-line ballad about a pearl diver descending into green lagoons before the monsoon arrives.',
    'Compose a 36-line lyrical poem about wind chimes made of porcelain hanging beneath eaves in a summer squall.',
    'Write a 36-line poem in rhyming stanzas about an old ferryman poling a flatboat through reeds at break of day.',
]


def tvp_token_loss(draft_logits, target_logits, beta: float, temp: float = 1.0):
    """Exact Baseten Labs TVP loss (arXiv:2611.00588, Aaryam Sharma, Nov 2026):
      L_TVP(p, q; beta) = (1 / beta) * sum_v p(v) * (1 - min(1, q(v) / p(v))^beta)
      - beta -> 0+: sum_{q < p} p(v) * log(p(v) / q(v))  (coverage-oriented, no vanishing gradient)
      - beta = 1  : 1 - sum_v min(p(v), q(v)) = TV(p, q) (exact acceptance-rate maximization)
      - derivative on undercovered v (q < p) scales standard TV by (p(v)/q(v))^(1 - beta)."""
    lp = F.log_softmax(target_logits.float() / temp, dim=-1)
    lq = F.log_softmax(draft_logits.float() / temp, dim=-1)
    p = lp.exp()
    r = (lq - lp).clamp(max=0.0)                      # log(min(1, q/p)) <= 0
    if beta <= 1e-4:
        loss = (p * (-r)).sum(dim=-1)
    else:
        loss = (p * (-torch.expm1(beta * r)) / beta).sum(dim=-1)
    with torch.no_grad():
        tv_acc = torch.minimum(p, lq.exp()).sum(dim=-1)
    return loss, tv_acc


def kl_token_loss(draft_logits, target_logits, temp: float = 1.0):
    """Matched forward KL divergence baseline: KL(p || q) = sum_v p(v) * (log p(v) - log q(v))."""
    lp = F.log_softmax(target_logits.float() / temp, dim=-1)
    lq = F.log_softmax(draft_logits.float() / temp, dim=-1)
    p = lp.exp()
    loss = (p * (lp - lq)).sum(dim=-1)
    with torch.no_grad():
        tv_acc = torch.minimum(p, lq.exp()).sum(dim=-1)
    return loss, tv_acc


def _rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _rope(x, cos, sin):
    # x: [..., D], cos/sin: [..., D//2]
    h = x.shape[-1] // 2
    xf = x.float()
    a, b = xf[..., :h], xf[..., h:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


class TrainableDFlash(nn.Module):
    """Autograd-ready PyTorch module wrapping z-lab DFlash weights for exact block-tiled TVP / KL fine-tuning.
    Embed and target LM head remain frozen (identical to DFlash / TVP paper)."""

    def __init__(self, cfg, sd, embed_w, lm_w, dev):
        super().__init__()
        self.L = cfg['num_hidden_layers']
        self.H = cfg['num_attention_heads']
        self.KVH = cfg['num_key_value_heads']
        self.HS = cfg['hidden_size']
        self.D = cfg.get('head_dim') or self.HS // self.H
        self.G = self.H // self.KVH
        self.eps = cfg['rms_norm_eps']
        self.B = cfg['block_size']
        self.mask_id = cfg['dflash_config']['mask_token_id']
        self.feat_layers = tuple(i + 1 for i in cfg['dflash_config']['target_layer_ids'])
        self.rope_theta = cfg.get('rope_theta', 10000.0)
        self.register_buffer('embed_w', embed_w.detach().to(dev, torch.bfloat16))
        self.register_buffer('lm_w', lm_w.detach().to(dev, torch.bfloat16))
        P = lambda k: nn.Parameter(sd[k].detach().clone().to(dev, torch.bfloat16))
        self.fc_w = P('fc.weight')
        self.hn_w = P('hidden_norm.weight')
        self.norm_w = P('norm.weight')
        self.layers = nn.ModuleList()
        for i in range(self.L):
            p = f'layers.{i}.'
            m = nn.Module()
            m.ln1 = P(p + 'input_layernorm.weight')
            m.ln2 = P(p + 'post_attention_layernorm.weight')
            m.qn = P(p + 'self_attn.q_norm.weight')
            m.kn = P(p + 'self_attn.k_norm.weight')
            m.q = P(p + 'self_attn.q_proj.weight')
            m.k = P(p + 'self_attn.k_proj.weight')
            m.v = P(p + 'self_attn.v_proj.weight')
            m.o = P(p + 'self_attn.o_proj.weight')
            m.gate = P(p + 'mlp.gate_proj.weight')
            m.up = P(p + 'mlp.up_proj.weight')
            m.down = P(p + 'mlp.down_proj.weight')
            self.layers.append(m)

    def to_sd(self):
        """Export updated weights back into original DFlash state_dict format for S.DFlash inference."""
        out = {
            'fc.weight': self.fc_w.detach().cpu(),
            'hidden_norm.weight': self.hn_w.detach().cpu(),
            'norm.weight': self.norm_w.detach().cpu(),
        }
        for i, m in enumerate(self.layers):
            p = f'layers.{i}.'
            out[p + 'input_layernorm.weight'] = m.ln1.detach().cpu()
            out[p + 'post_attention_layernorm.weight'] = m.ln2.detach().cpu()
            out[p + 'self_attn.q_norm.weight'] = m.qn.detach().cpu()
            out[p + 'self_attn.k_norm.weight'] = m.kn.detach().cpu()
            out[p + 'self_attn.q_proj.weight'] = m.q.detach().cpu()
            out[p + 'self_attn.k_proj.weight'] = m.k.detach().cpu()
            out[p + 'self_attn.v_proj.weight'] = m.v.detach().cpu()
            out[p + 'self_attn.o_proj.weight'] = m.o.detach().cpu()
            out[p + 'mlp.gate_proj.weight'] = m.gate.detach().cpu()
            out[p + 'mlp.up_proj.weight'] = m.up.detach().cpu()
            out[p + 'mlp.down_proj.weight'] = m.down.detach().cpu()
        return out

    def forward_blocks(self, seq_ids, seq_feats, block_starts, cs):
        """Exact parallel block-tiled DFlash forward pass on ONE sequence:
          seq_ids: [N] long (prompt + generated tokens)
          seq_feats: [N, nfeat * HS] bf16 (target hidden features at every position)
          block_starts: [NB] long (anchor positions t_0; each block predicts t_0+1 .. t_0+B-1)
          cs: [max_pos, D] fp32 RoPE cos/sin table
        Returns draft_logits: [NB, B-1, V] bf16."""
        N = seq_ids.shape[0]
        NB = block_starts.shape[0]
        B, L, H, KVH, D, G = self.B, self.L, self.H, self.KVH, self.D, self.G
        dev = seq_ids.device

        # 1. Project context features for all N sequence positions once
        tg = _rmsnorm(F.linear(seq_feats, self.fc_w), self.hn_w, self.eps)  # [N, HS]
        arB = torch.arange(B, device=dev)
        b_pos = block_starts[:, None] + arB[None, :]                        # [NB, B]
        b_toks = torch.full((NB, B), self.mask_id, dtype=torch.long, device=dev)
        b_toks[:, 0] = seq_ids[block_starts]
        h = F.embedding(b_toks.reshape(-1), self.embed_w)                   # [NB*B, HS]

        # Precompute RoPE cos/sin for context [0..N-1] and block positions
        half = D // 2
        c_ctx = cs[:N]; cos_c, sin_c = c_ctx[:, None, :half], c_ctx[:, None, half:]
        c_blk = cs[b_pos.reshape(-1)]; cos_b, sin_b = c_blk[:, None, :half], c_blk[:, None, half:]

        # Exact attention mask [NB*B, N + NB*B]:
        # Row (b, j) sees context positions c < block_starts[b], AND its own block's B positions (b, 0..B-1).
        row_blk = torch.arange(NB, device=dev)[:, None].expand(NB, B).reshape(-1)
        vis_ctx = torch.arange(N, device=dev)[None, :] < block_starts[row_blk][:, None]
        vis_blk = row_blk[:, None] == row_blk[None, :]
        attn_mask = torch.cat([vis_ctx, vis_blk], dim=1)                    # [NB*B, N + NB*B] bool

        Q_len = NB * B
        for m in self.layers:
            xn = _rmsnorm(h, m.ln1, self.eps)
            # Context K/V
            kc = _rope(_rmsnorm(F.linear(tg, m.k).view(N, KVH, D), m.kn, self.eps), cos_c, sin_c)
            vc = F.linear(tg, m.v).view(N, KVH, D)
            # Block Q/K/V
            qb = _rope(_rmsnorm(F.linear(xn, m.q).view(Q_len, H, D), m.qn, self.eps), cos_b, sin_b)
            kb = _rope(_rmsnorm(F.linear(xn, m.k).view(Q_len, KVH, D), m.kn, self.eps), cos_b, sin_b)
            vb = F.linear(xn, m.v).view(Q_len, KVH, D)
            # Concatenate context + block K/V and repeat KV heads for GQA
            K_all = torch.cat([kc, kb], dim=0).transpose(0, 1).repeat_interleave(G, dim=0)  # [H, N+Q, D]
            V_all = torch.cat([vc, vb], dim=0).transpose(0, 1).repeat_interleave(G, dim=0)
            Q_all = qb.transpose(0, 1)                                                      # [H, Q, D]
            ao = F.scaled_dot_product_attention(Q_all.unsqueeze(0), K_all.unsqueeze(0), V_all.unsqueeze(0),
                                                attn_mask=attn_mask.unsqueeze(0).unsqueeze(0))
            ao = ao.squeeze(0).transpose(0, 1).reshape(Q_len, H * D)
            h = h + F.linear(ao, m.o)
            x2 = _rmsnorm(h, m.ln2, self.eps)
            h = h + F.linear(F.silu(F.linear(x2, m.gate)) * F.linear(x2, m.up), m.down)

        # Keep only the B-1 masked positions per block (drop anchor slot 0)
        h_pred = h.view(NB, B, self.HS)[:, 1:, :]                           # [NB, B-1, HS]
        h_out = _rmsnorm(h_pred, self.norm_w, self.eps)
        return F.linear(h_out, self.lm_w)                                   # [NB, B-1, V]


def finetune_dflash(cfg, base_sd, target_bf16, train_rollouts, dev, mode='tvp', steps=180, lr=1.5e-4, temp=1.0, seed=0):
    """Fine-tune z-lab DFlash on cached target self-rollouts using either:
      - mode='tvp' : Baseten Labs TVP-anneal (arXiv:2611.00588, beta linearly annealed 0 -> 1 over first 80% of steps,
                     position-weighted by detached EAL survival probabilities)
      - mode='kl'  : Matched forward KL divergence baseline (same data, steps, LR, optimizer, batching)
    Returns (updated_sd, metrics_dict)."""
    import solo as S
    torch.manual_seed(seed)
    t0 = time.time()
    model = TrainableDFlash(cfg, base_sd, target_bf16.embed, target_bf16.lm.w, dev)
    cs = S.rope_cs(model.D, model.rope_theta, 2048).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    B = model.B; L_pos = B - 1
    n_seq = len(train_rollouts)
    log_hist = []

    for step in range(steps):
        # Cosine LR decay with 10-step linear warmup
        if step < 10:
            lr_s = lr * (step + 1) / 10.0
        else:
            prog = (step - 10) / max(1, steps - 10)
            lr_s = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg['lr'] = lr_s

        # TVP-anneal schedule: beta linearly annealed 0 -> 1 over first 80% of training steps (arXiv:2611.00588)
        beta = min(1.0, step / max(1.0, 0.8 * steps))

        opt.zero_grad(set_to_none=True)
        # Accumulate over 2 sequences per step (~60-70 blocks = ~600 token positions per step)
        tot_loss_v = 0.0; tot_acc_v = 0.0; tot_eal_v = 0.0
        for b_idx in range(2):
            rec = train_rollouts[(step * 2 + b_idx) % n_seq]
            seq_ids = rec['ids']          # [N] long on GPU
            seq_feats = rec['feats']      # [N, 5*HS] bf16 on GPU
            seq_logits = rec['logits']    # [N, V] bf16 on GPU (target logits[t] predicts token t+1)
            n_p = rec['prompt_len']
            N = seq_ids.shape[0]
            # Random offset in [0, B-1] so every position gets trained across epochs (exact DFlash/TVP training!)
            off = int(torch.randint(0, B, (1,)).item())
            starts = torch.arange(max(1, n_p - 1) + off, N - B, B, device=dev)
            if len(starts) == 0:
                continue
            d_lg = model.forward_blocks(seq_ids, seq_feats, starts, cs)     # [NB, B-1, V]
            # Target logits for block anchor t_0 predicting t_0+1..t_0+B-1 are seq_logits[t_0 .. t_0+B-2]
            t_idx = starts[:, None] + torch.arange(L_pos, device=dev)[None, :]
            t_lg = seq_logits[t_idx]                                        # [NB, B-1, V]
            if mode == 'tvp':
                tok_loss, tv_acc = tvp_token_loss(d_lg, t_lg, beta=beta, temp=temp)
                # EAL-inspired position weights (detached, softened power 0.5 to prevent prefix-product starvation)
                with torch.no_grad():
                    a_mean = tv_acc.mean(dim=0).clamp(min=0.2, max=0.99)    # [B-1]
                    # Survival prefix weights for EAL: w_i = sum_{k>=i} prod_{j<=k, j!=i} alpha_j
                    # Softened via sqrt to avoid starving late block positions (arXiv:2611.00588)
                    a_soft = a_mean.pow(0.5)
                    surv = torch.cumprod(a_soft, dim=0)                     # [B-1]
                    w_pos = torch.flip(torch.cumsum(torch.flip(surv, [0]), dim=0), [0]) / a_soft
                    w_pos = w_pos / w_pos.mean()
                loss = (tok_loss * w_pos[None, :]).mean() / 2.0
            else:
                tok_loss, tv_acc = kl_token_loss(d_lg, t_lg, temp=temp)
                loss = tok_loss.mean() / 2.0
            loss.backward()
            tot_loss_v += float(loss.detach())
            with torch.no_grad():
                am = tv_acc.mean(dim=0)
                tot_acc_v += float(am.mean()) / 2.0
                tot_eal_v += float(1.0 + torch.cumprod(am, dim=0).sum()) / 2.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (0, steps // 4, steps // 2, (3 * steps) // 4, steps - 1):
            log_hist.append(dict(step=step, beta=round(beta, 3), loss=round(tot_loss_v, 4),
                                 tv_acc=round(tot_acc_v, 4), eal=round(tot_eal_v, 3)))

    secs = round(time.time() - t0, 1)
    return model.to_sd(), dict(mode=mode, steps=steps, lr=lr, temp=temp, secs=secs, hist=log_hist)


class TrainablePard(nn.Module):
    """Autograd-ready PyTorch module wrapping AMD PARD-2 (16-layer parallel Llama-3.2-1B, K=16) for exact block-tiled
    Baseten TVP-anneal (arXiv:2611.00588) vs matched KL fine-tuning. Embed / tied LM head remain frozen."""

    def __init__(self, cfg, sd, proj_w, n_target_layers, dev, K=16):
        super().__init__()
        self.cfg = cfg; self.K = K; self.K1 = K - 1
        self.L = cfg['num_hidden_layers']
        self.H = cfg['num_attention_heads']
        self.KVH = cfg['num_key_value_heads']
        self.HS = cfg['hidden_size']
        self.D = self.HS // self.H
        self.G = self.H // self.KVH
        self.eps = cfg['rms_norm_eps']
        self.pard_token = int(cfg['pard_token'])
        self.scale = float(cfg.get('pard2_scale', 1.0))

        # Exact same feature layer ordering and proj_w permutation as solo.Pard.__init__
        tl = cfg['pard2_target_layers']; assert tl[0] == -1
        idx = [n_target_layers + 1 + i for i in tl[1:]]
        order = sorted(range(len(idx)), key=lambda j: idx[j])
        self.order = order
        self.feat_layers = tuple(idx[j] for j in order) + ('final',)
        HT = proj_w.shape[1] // len(tl); self.HT = HT
        blocks = [proj_w[:, (1 + j) * HT:(2 + j) * HT] for j in order] + [proj_w[:, :HT]]
        W_proj = (torch.cat(blocks, 1).float() * self.scale).to(dev, torch.float32)

        self.register_buffer('embed_w', sd['model.embed_tokens.weight'].detach().clone().to(dev, torch.bfloat16))
        self.proj_w = nn.Parameter(W_proj)
        # FP32 master weights for stable AdamW updates; forward runs in BF16 via autocast
        P = lambda k: nn.Parameter(sd[k].detach().clone().to(dev, torch.float32))
        self.norm_w = P('model.norm.weight')
        self.layers = nn.ModuleList()
        for i in range(self.L):
            p = f'model.layers.{i}.'
            m = nn.Module()
            m.ln1 = P(p + 'input_layernorm.weight')
            m.ln2 = P(p + 'post_attention_layernorm.weight')
            m.q = P(p + 'self_attn.q_proj.weight')
            m.k = P(p + 'self_attn.k_proj.weight')
            m.v = P(p + 'self_attn.v_proj.weight')
            m.o = P(p + 'self_attn.o_proj.weight')
            m.gate = P(p + 'mlp.gate_proj.weight')
            m.up = P(p + 'mlp.up_proj.weight')
            m.down = P(p + 'mlp.down_proj.weight')
            self.layers.append(m)

    def to_sd(self):
        """Export updated weights back into (sd, raw_proj_w) in bfloat16 matching solo.Pard.__init__."""
        out = {
            'model.embed_tokens.weight': self.embed_w.detach().to(torch.bfloat16).cpu(),
            'model.norm.weight': self.norm_w.detach().to(torch.bfloat16).cpu(),
        }
        for i, m in enumerate(self.layers):
            p = f'model.layers.{i}.'
            out[p + 'input_layernorm.weight'] = m.ln1.detach().to(torch.bfloat16).cpu()
            out[p + 'post_attention_layernorm.weight'] = m.ln2.detach().to(torch.bfloat16).cpu()
            out[p + 'self_attn.q_proj.weight'] = m.q.detach().to(torch.bfloat16).cpu()
            out[p + 'self_attn.k_proj.weight'] = m.k.detach().to(torch.bfloat16).cpu()
            out[p + 'self_attn.v_proj.weight'] = m.v.detach().to(torch.bfloat16).cpu()
            out[p + 'self_attn.o_proj.weight'] = m.o.detach().to(torch.bfloat16).cpu()
            out[p + 'mlp.gate_proj.weight'] = m.gate.detach().to(torch.bfloat16).cpu()
            out[p + 'mlp.up_proj.weight'] = m.up.detach().to(torch.bfloat16).cpu()
            out[p + 'mlp.down_proj.weight'] = m.down.detach().to(torch.bfloat16).cpu()
        # Invert permutation + pard2_scale on proj_w
        W = (self.proj_w.detach().float() / self.scale).cpu()
        n_tl = len(self.order) + 1; HT = self.HT
        raw_blocks = [None] * n_tl
        raw_blocks[0] = W[:, (n_tl - 1) * HT:n_tl * HT]
        for k_pos, orig_j in enumerate(self.order):
            raw_blocks[1 + orig_j] = W[:, k_pos * HT:(k_pos + 1) * HT]
        raw_proj = torch.cat(raw_blocks, 1).to(torch.bfloat16)
        return out, raw_proj

    def forward_blocks(self, seq_ids, seq_feats, block_starts, cs):
        """Exact parallel block-tiled PARD-2 forward pass on ONE sequence:
          seq_ids: [N] long
          seq_feats: [N, nfeat * HS] bf16 (in self.feat_layers order)
          block_starts: [NB] long (anchor position t0 >= 1; predicts t0+1 .. t0+K)
          cs: [max_pos, D] fp32 RoPE cos/sin table
        Returns draft_logits: [NB, K, V] bf16 (slot 0 from anchor t0 -> predicts t0+1; slots 1..K-1 from pard rows -> t0+2..t0+K)."""
        N = seq_ids.shape[0]; NB = block_starts.shape[0]
        K1, H, KVH, D, G = self.K1, self.H, self.KVH, self.D, self.G
        dev = seq_ids.device

        # 1. Context rows [0 .. N-1]: h0[0] = embed(seq[0]), h0[p] = embed(seq[p]) + proj(f[p-1]) for p >= 1
        dt_w = torch.bfloat16 if dev.type == 'cuda' else self.proj_w.dtype
        pf_all = F.linear(seq_feats.to(dt_w), self.proj_w.to(dt_w))          # [N, HS]
        h_ctx = F.embedding(seq_ids, self.embed_w.to(dt_w))
        if N > 1:
            h_ctx = h_ctx + torch.cat([torch.zeros_like(pf_all[:1]), pf_all[:-1]], dim=0)

        # 2. Pard rows [NB * K1]: block b at anchor t0 reuses pf_all[t0 - 1] with pard_token embedding, at RoPE pos t0 + 1 + j
        arK1 = torch.arange(K1, device=dev)
        p_pos = (block_starts[:, None] + 1 + arK1[None, :]).reshape(-1)      # [NB * K1]
        p_tok = torch.full((NB * K1,), self.pard_token, dtype=torch.long, device=dev)
        h_pard = F.embedding(p_tok, self.embed_w.to(dt_w)) + pf_all[block_starts - 1][:, None, :].expand(NB, K1, -1).reshape(-1, self.HS)

        h = torch.cat([h_ctx, h_pard], dim=0)                                # [N + NB*K1, HS]
        Q_tot = N + NB * K1
        pos_all = torch.cat([torch.arange(N, device=dev), p_pos], dim=0)
        half = D // 2
        c_all = cs[pos_all]; cos_a, sin_a = c_all[:, None, :half], c_all[:, None, half:]

        # Exact attention mask [Q_tot, Q_tot]:
        # - Context row r in [0..N-1] attends causally to context c <= r (never to pard rows)
        # - Pard row (b, j) attends to context c <= block_starts[b] AND pard rows (b, 0..j)
        arN = torch.arange(N, device=dev)
        cc = arN[:, None] >= arN[None, :]                                    # [N, N]
        cp = torch.zeros((N, NB * K1), dtype=torch.bool, device=dev)
        row_b = torch.arange(NB, device=dev)[:, None].expand(NB, K1).reshape(-1)
        row_j = arK1[None, :].expand(NB, K1).reshape(-1)
        pc = arN[None, :] <= block_starts[row_b][:, None]                    # [NB*K1, N]
        pp = (row_b[:, None] == row_b[None, :]) & (row_j[None, :] <= row_j[:, None])
        attn_mask = torch.cat([torch.cat([cc, cp], dim=1), torch.cat([pc, pp], dim=1)], dim=0)

        for m in self.layers:
            xn = _rmsnorm(h, m.ln1.to(dt_w), self.eps)
            q = _rope(F.linear(xn, m.q.to(dt_w)).view(Q_tot, H, D), cos_a, sin_a).transpose(0, 1)
            k = _rope(F.linear(xn, m.k.to(dt_w)).view(Q_tot, KVH, D), cos_a, sin_a).transpose(0, 1).repeat_interleave(G, dim=0)
            v = F.linear(xn, m.v.to(dt_w)).view(Q_tot, KVH, D).transpose(0, 1).repeat_interleave(G, dim=0)
            ao = F.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                                                attn_mask=attn_mask.unsqueeze(0).unsqueeze(0))
            ao = ao.squeeze(0).transpose(0, 1).reshape(Q_tot, H * D)
            h = h + F.linear(ao, m.o.to(dt_w))
            x2 = _rmsnorm(h, m.ln2.to(dt_w), self.eps)
            h = h + F.linear(F.silu(F.linear(x2, m.gate.to(dt_w))) * F.linear(x2, m.up.to(dt_w)), m.down.to(dt_w))

        # Gather anchor rows (block_starts) + pard rows -> [NB, K, HS]
        h_anc = h[block_starts].unsqueeze(1)                                 # [NB, 1, HS]
        h_prd = h[N:].view(NB, K1, self.HS)                                  # [NB, K-1, HS]
        h_pred = torch.cat([h_anc, h_prd], dim=1)                            # [NB, K, HS]
        return F.linear(_rmsnorm(h_pred, self.norm_w.to(dt_w), self.eps), self.embed_w.to(dt_w))


def _eval_pard_val(model, val_rollouts, cs, dev, K, temp=1.0):
    """Evaluate expected acceptance length (EAL) and greedy top-1 match on held-out disjoint validation rollouts."""
    with torch.no_grad():
        tv_sum = torch.zeros(K, device=dev)
        t1_sum = torch.zeros(K, device=dev)
        n_blk = 0
        for rec in val_rollouts:
            seq_ids, seq_feats, seq_logits = rec['ids'], rec['feats'], rec['logits']
            n_p = rec['prompt_len']; N = seq_ids.shape[0]
            starts = torch.arange(max(1, n_p), N - K, K, device=dev)
            if len(starts) == 0:
                continue
            d_lg = model.forward_blocks(seq_ids, seq_feats, starts, cs)      # [NB, K, V]
            t_idx = starts[:, None] + torch.arange(K, device=dev)[None, :]
            t_lg = seq_logits[t_idx]                                         # [NB, K, V]
            p = F.softmax(t_lg.float() / temp, dim=-1)
            q = F.softmax(d_lg.float() / temp, dim=-1)
            tv = torch.minimum(p, q).sum(dim=-1)                             # [NB, K]
            t1 = (d_lg.argmax(dim=-1) == t_lg.argmax(dim=-1)).float()        # [NB, K]
            tv_sum += tv.sum(dim=0)
            t1_sum += t1.sum(dim=0)
            n_blk += int(starts.shape[0])
        if n_blk == 0:
            return dict(val_tv=0.0, val_eal=1.0, val_t1=0.0, val_geal=1.0)
        am = tv_sum / n_blk
        g1 = t1_sum / n_blk
        return dict(
            val_tv=round(float(am.mean()), 4),
            val_eal=round(float(1.0 + torch.cumprod(am, dim=0).sum()), 3),
            val_t1=round(float(g1[:4].mean()), 4),
            val_geal=round(float(1.0 + torch.cumprod(g1, dim=0).sum()), 3),
        )


def finetune_pard(cfg, base_sd, base_proj_w, n_target_layers, train_rollouts, dev,
                  mode='tvp', steps=72, lr=1.5e-5, temp=1.0, K=10, batch_seqs=4,
                  val_rollouts=None, seed=0):
    """Fine-tune AMD PARD-2 (parallel Llama-3.2-1B) on cached BF16 Llama-3.1-8B self-rollouts using:
      - mode='tvp' : Baseten Labs TVP-anneal (arXiv:2611.00588, beta: 0 -> 1 over first 80% of steps + EAL pos weights)
      - mode='kl'  : Matched forward KL divergence baseline (with standard 0.8^k position decay)
    Uses FP32 master weights + BF16 forward compute + optional held-out validation best-checkpoint selection.
    Returns ((updated_sd, updated_proj_w), metrics_dict)."""
    import solo as S
    torch.manual_seed(seed)
    t0 = time.time()
    model = TrainablePard(cfg, base_sd, base_proj_w, n_target_layers, dev, K=K)
    cs = S.rope_cs(model.D, cfg.get('rope_theta', 10000.0), 2048, cfg.get('rope_scaling')).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    n_seq = len(train_rollouts)
    kl_w = (0.8 ** torch.arange(K, device=dev, dtype=torch.float32))
    kl_w = kl_w / kl_w.mean()
    log_hist = []
    val_evals = []
    best_score = -1.0
    best_step = -1
    best_export = None

    if val_rollouts:
        v0 = _eval_pard_val(model, val_rollouts, cs, dev, K, temp=temp)
        val_evals.append(dict(step=0, **v0))
        best_score = v0['val_eal'] + 0.5 * v0['val_geal']
        best_step = 0
        best_export = model.to_sd()

    warmup = min(10, max(2, steps // 7))
    eval_steps = {max(1, steps // 3), max(2, (2 * steps) // 3), steps - 1}

    for step in range(steps):
        if step < warmup:
            lr_s = lr * (step + 1) / float(warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_s = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg['lr'] = lr_s
        beta = min(1.0, step / max(1.0, 0.8 * steps))

        opt.zero_grad(set_to_none=True)
        tot_loss_v = 0.0; tot_acc_v = 0.0; tot_eal_v = 0.0; used_b = 0
        for b_idx in range(batch_seqs):
            rec = train_rollouts[(step * batch_seqs + b_idx) % n_seq]
            seq_ids = rec['ids']
            seq_feats = rec['feats']
            seq_logits = rec['logits']
            n_p = rec['prompt_len']; N = seq_ids.shape[0]
            off = int(torch.randint(0, K, (1,)).item())
            starts = torch.arange(max(1, n_p) + off, N - K, K, device=dev)
            if len(starts) == 0:
                continue
            d_lg = model.forward_blocks(seq_ids, seq_feats, starts, cs)      # [NB, K, V]
            t_idx = starts[:, None] + torch.arange(K, device=dev)[None, :]
            t_lg = seq_logits[t_idx]                                         # [NB, K, V]
            if mode == 'tvp':
                tok_loss, tv_acc = tvp_token_loss(d_lg, t_lg, beta=beta, temp=temp)
                with torch.no_grad():
                    a_mean = tv_acc.mean(dim=0).clamp(min=0.2, max=0.99)
                    a_soft = a_mean.pow(0.5)
                    surv = torch.cumprod(a_soft, dim=0)
                    w_pos = torch.flip(torch.cumsum(torch.flip(surv, [0]), dim=0), [0]) / a_soft
                    w_pos = w_pos / w_pos.mean()
                loss = (tok_loss * w_pos[None, :]).mean() / float(batch_seqs)
            else:
                tok_loss, tv_acc = kl_token_loss(d_lg, t_lg, temp=temp)
                loss = (tok_loss * kl_w[None, :]).mean() / float(batch_seqs)
            loss.backward()
            tot_loss_v += float(loss.detach())
            used_b += 1
            with torch.no_grad():
                am = tv_acc.mean(dim=0)
                tot_acc_v += float(am.mean())
                tot_eal_v += float(1.0 + torch.cumprod(am, dim=0).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        if used_b > 0 and step in (0, steps // 3, (2 * steps) // 3, steps - 1):
            log_hist.append(dict(step=step, beta=round(beta, 3), loss=round(tot_loss_v, 4),
                                 tv_acc=round(tot_acc_v / used_b, 4), eal=round(tot_eal_v / used_b, 3)))
        if val_rollouts and step in eval_steps:
            vs = _eval_pard_val(model, val_rollouts, cs, dev, K, temp=temp)
            val_evals.append(dict(step=step + 1, **vs))
            sc = vs['val_eal'] + 0.5 * vs['val_geal']
            if sc > best_score:
                best_score = sc
                best_step = step + 1
                best_export = model.to_sd()

    secs = round(time.time() - t0, 1)
    out_pair = best_export if best_export is not None else model.to_sd()
    return out_pair, dict(mode=mode, steps=steps, lr=lr, temp=temp, K_tr=K, batch_seqs=batch_seqs,
                          best_step=best_step, secs=secs, hist=log_hist, val=val_evals)

