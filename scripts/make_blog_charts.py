"""Generate publication-grade dark-theme figures (#060A10 bg, #3FAE74 forest green)
matching Black Forest's visual aesthetic for leaflabs.vercel.app.
All numbers are strictly verified from measured B300 runs and public Artificial Analysis / paper benchmarks."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
OUT = str(Path(__file__).resolve().parent.parent / 'img')
os.makedirs(OUT, exist_ok=True)

BG = '#060A10'
PANEL = '#0B121B'
GRID = '#162230'
INK = '#E3E9E4'
INK2 = '#9AA7A0'
INK3 = '#6E7D76'
GREEN = '#3FAE74'
GREEN_HI = '#5CE09B'
GREEN_DK = '#276F4A'
VIOLET = '#8C87F0'
BLUE = '#5BB2E6'
CORAL = '#E07A6A'
AMBER = '#E5B85B'
GRAY = '#64707A'

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'axes.edgecolor': GRID,
    'axes.labelcolor': INK2,
    'xtick.color': INK2,
    'ytick.color': INK,
    'text.color': INK,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.7,
    'grid.alpha': 0.85,
    'savefig.facecolor': BG,
    'savefig.edgecolor': BG,
})

def style_ax(ax, grid_axis='x'):
    ax.set_facecolor(BG)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID)
    ax.spines['bottom'].set_color(GRID)
    ax.grid(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75, alpha=0.85)
    ax.set_axisbelow(True)


def fig_speed_vs_wafer():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), gridspec_kw={'width_ratios': [1.32, 1.0]})
    fig.subplots_adjust(left=0.22, right=0.96, top=0.79, bottom=0.15, wspace=0.26)

    fig.text(0.04, 0.925, 'Single-User Llama 3.1 8B Decode Speed on One Commodity GPU',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.875, 'Measured decode throughput on 1x NVIDIA B300 vs. dedicated wafer-scale and custom ASIC inference systems (Artificial Analysis).',
             fontsize=10.5, color=INK2)

    labels = [
        'Leaf Labs (1K/1K)\n1x B300 · Quality-Matched',
        'Leaf Labs (Mixed)\n1x B300 · Quality-Matched',
        'Poetry Raw Greedy\n1x B300 · DFlash + Typical',
        'Poetry Raw Greedy\n1x B300 · Llama-1B PARD-2',
        'Leaf Labs (Exact)\n1x B300 · Zero Margin',
        'Cerebras CS-3\n46,225 mm² Wafer Chip',
        'Poetry Non-Repetitive\n1x B300 · DFlash + Cascade + NG5',
        'SambaNova\nCustom RDU ASIC',
        'NVFP4 Plain\n1x B300 · No Drafting',
        'Groq\nCustom LPU ASIC',
        'BF16 Plain (1K/1K)\n1x B300 · Standard Decode',
        'NVIDIA H200\nStandard Cloud Baseline',
    ][::-1]
    vals = [2621, 2496, 2446, 2376, 2024, 1936, 1816, 916, 614, 609, 283, 230][::-1]
    cols = [GREEN_HI, GREEN, BLUE, BLUE, GREEN_DK, AMBER, '#449DD1', GRAY, '#4A5560', GRAY, CORAL, '#4A5560'][::-1]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, height=0.66, color=cols, edgecolor='none', zorder=3)
    style_ax(ax1, 'x')
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax1.set_xlim(0, 3150)
    ax1.set_xlabel('Output Tokens per Second (tok/s, Single User)', fontsize=9.8, color=INK2, labelpad=8)
    ax1.set_title('A. Sustained Single-User Throughput', fontsize=11.5, fontweight='semibold', color=INK, pad=10, loc='left')
    ax1.axvline(1936, color=AMBER, linestyle='--', linewidth=1.1, alpha=0.75, zorder=2)

    for b, v in zip(bars, vals):
        weight = 'bold' if v >= 1936 else 'normal'
        txt_col = INK if v >= 1800 else INK2
        ax1.text(v + 38, b.get_y() + b.get_height() / 2, f'{v:,}',
                 va='center', ha='left', fontsize=8.8, fontweight=weight, color=txt_col)

    t_labels = ['H200', 'B300\nBF16', 'Groq\nLPU', 'Samba-\nNova', 'Cerebras\nWSE-3', 'Poetry\nNG5', 'Leaf Labs\n1x B300']
    t_toks = [230, 283, 609, 916, 1936, 1816, 2621]
    t_secs = [1000.0 / x for x in t_toks]
    t_cols = ['#4A5560', CORAL, GRAY, GRAY, AMBER, BLUE, GREEN_HI]

    x2 = np.arange(len(t_labels))
    b2 = ax2.bar(x2, t_secs, width=0.56, color=t_cols, zorder=3)
    style_ax(ax2, 'y')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_labels, fontsize=8.4, color=INK2)
    ax2.set_ylim(0, 5.1)
    ax2.set_ylabel('Seconds per 1,000 Output Tokens (Lower is Faster)', fontsize=9.5, color=INK2)
    ax2.set_title('B. Wall-Clock Time for 1,000 Tokens', fontsize=11.5, fontweight='semibold', color=INK, pad=10, loc='left')

    for b, s in zip(b2, t_secs):
        ax2.text(b.get_x() + b.get_width() / 2, s + 0.11, f'{s:.2f}s',
                 ha='center', va='bottom', fontsize=8.8, fontweight='bold' if s < 0.6 else 'normal',
                 color=GREEN_HI if s < 0.45 else INK)

    ax2.text(0.97, 0.88,
             '9.3x faster than BF16\n1.35x faster than WSE-3\non ~29x less silicon area',
             transform=ax2.transAxes, ha='right', va='top', fontsize=8.8, color=INK,
             bbox=dict(boxstyle='round,pad=0.55', facecolor=PANEL, edgecolor=GREEN_DK, linewidth=1.1))

    fig.text(0.04, 0.025, 'Leaf Labs · Llama-3.1-8B-Instruct on 1x NVIDIA B300 (Dec 2026) · Third-party baselines: Artificial Analysis · Poetry: 12 unseen forms, 512 tokens',
             fontsize=8.2, color=INK3)
    fig.savefig(os.path.join(OUT, 'speed-vs-wafer.png'), dpi=220)
    plt.close(fig)


def fig_tile_cliff():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.16, wspace=0.22)

    fig.text(0.04, 0.92, 'The B300 64-Row MMA Tile Cliff',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.865, 'Verification round time stays nearly flat through M = 64 tree nodes, then jumps +0.83 ms at M = 96/128—turning larger trees into net slowdowns.',
             fontsize=10.3, color=INK2)

    df_M = [10, 24, 32, 48, 64, 96, 128]
    df_ms = [2.10, 2.21, 2.22, 2.27, 2.33, 3.07, 3.20]
    p_M = [32, 48, 64, 96, 128]
    p_ms = [2.56, 2.65, 2.73, 3.56, 3.70]

    ax1.axvspan(64, 136, color=CORAL, alpha=0.09, zorder=1)
    ax1.axvline(64, color=CORAL, linestyle='--', linewidth=1.2, alpha=0.85, zorder=2)

    ax1.plot(df_M, df_ms, '-o', color=GREEN, linewidth=2.4, markersize=6.5, label='DFlash (5-layer block diffusion)', zorder=4)
    ax1.plot(p_M, p_ms, '-s', color=VIOLET, linewidth=2.4, markersize=6.5, label='PARD-2 (16-layer parallel Llama-1B)', zorder=4)
    style_ax(ax1, 'y')
    ax1.set_xticks([10, 24, 32, 48, 64, 96, 128])
    ax1.set_xlim(4, 136)
    ax1.set_ylim(1.75, 4.18)
    ax1.set_xlabel('Verification Tree Size M (Draft Nodes Verified in Parallel)', fontsize=9.8, color=INK2, labelpad=8)
    ax1.set_ylabel('Measured Round Latency (ms / round)', fontsize=9.8, color=INK2)
    ax1.set_title('A. Round Latency vs. Tree Budget M', fontsize=11.5, fontweight='semibold', color=INK, pad=10, loc='left')
    ax1.legend(loc='upper left', frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.8)

    ax1.annotate('+0.74 to +0.83 ms\ntile wave cliff', xy=(96, 3.07), xytext=(80, 2.32),
                 color=CORAL, fontsize=8.6, fontweight='bold', ha='left',
                 arrowprops=dict(arrowstyle='->', color=CORAL, lw=1.2))
    ax1.text(35, 1.88, 'Single 64-row MMA tile\n(optimal zone)', ha='center', fontsize=8.5, color=GREEN)
    ax1.text(102, 1.88, 'Two MMA tiles\n(2x verify cost)', ha='center', fontsize=8.5, color=CORAL)

    ax2.axvspan(64, 136, color=CORAL, alpha=0.09, zorder=1)
    ax2.axvline(64, color=CORAL, linestyle='--', linewidth=1.2, alpha=0.85, zorder=2)

    df_t_M = [64, 96, 128]
    df_t_s = [1815.7, 1412.1, 1370.5]
    p_t_M = [48, 64, 96, 128]
    p_t_s = [1656.2, 1671.0, 1325.7, 1304.4]

    ax2.plot(df_t_M, df_t_s, '-o', color=GREEN, linewidth=2.4, markersize=7, label='DFlash + Cascade 0.45 (ng5)', zorder=4)
    ax2.plot(p_t_M, p_t_s, '-s', color=VIOLET, linewidth=2.4, markersize=7, label='Llama-1B PARD-2 + Min-p 0.05 (ng5)', zorder=4)
    style_ax(ax2, 'y')
    ax2.set_xticks([48, 64, 96, 128])
    ax2.set_xlim(42, 136)
    ax2.set_ylim(1160, 2120)
    ax2.set_xlabel('Verification Tree Size M', fontsize=9.8, color=INK2, labelpad=8)
    ax2.set_ylabel('Net Non-Repetitive Poetry Speed (tok/s)', fontsize=9.8, color=INK2)
    ax2.set_title('B. Net Speed Drops Past M = 64 Despite Higher tok/r', fontsize=11.5, fontweight='semibold', color=INK, pad=10, loc='left')
    ax2.legend(loc='lower left', frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.5)

    ax2.annotate('Peak: 1,816 tok/s\n(4.23 tok/r @ 2.33 ms)', xy=(64, 1815.7), xytext=(72, 1925),
                 color=GREEN_HI, fontsize=8.5, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=GREEN_HI, lw=1.1))
    ax2.annotate('4.39 tok/r @ 3.20 ms\n= 1,371 tok/s (-25%)', xy=(128, 1370.5), xytext=(94, 1595),
                 color=INK2, fontsize=8.3,
                 arrowprops=dict(arrowstyle='->', color=INK2, lw=1.0))

    fig.text(0.04, 0.025, 'Leaf Labs · 1x NVIDIA B300 · Measured end-to-end CUDA-graph round latencies on 12 unseen poetry prompts (max_new=512)',
             fontsize=8.2, color=INK3)
    fig.savefig(os.path.join(OUT, 'b300-tile-cliff.png'), dpi=220)
    plt.close(fig)


def fig_poetry_pareto():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.16, wspace=0.23)

    fig.text(0.04, 0.92, 'High-Entropy Poetry: Speed, Perplexity, and the Repetition Trap',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.865, '12 diverse poetic forms (sonnet, villanelle, sestina, ghazal, terza rima, haiku, ode, elegy; 512 tokens) scored teacher-forced by BF16 Llama-3.1-8B.',
             fontsize=10.1, color=INK2)

    ng_pts = [
        ('BF16 Plain (ng5)', 298.9, 1.67, CORAL, 'D', (10, -14), False),
        ('NVFP4 Plain (ng5)', 610.9, 2.00, GRAY, 'o', (10, -15), False),
        ('PARD-2 Strict (ng5)', 1231.8, 2.00, VIOLET, 's', (-42, 14), False),
        ('DFlash Strict (ng5)', 1337.8, 2.02, GREEN_DK, '^', (10, -15), False),
        ('DFlash Cascade (rp=1.12)', 1595.0, 2.37, BLUE, 'o', (-122, 10), False),
        ('DFlash Min-p (rp=1.12)', 1805.8, 2.32, GREEN_HI, '*', (-128, -22), True),
        ('DFlash M=64 Cascade (ng5)', 1815.7, 2.63, GREEN, 'o', (-142, 8), True),
        ('DFlash M=128 Min-p (ng5)', 1521.2, 3.05, '#7A8A99', 'X', (-130, 8), False),
        ('PARD-2 M=96 Min-p (ng5)', 1325.7, 3.15, '#7A8A99', 'X', (-125, -18), False),
    ]
    for name, spd, ppl, col, mk, off, hi in ng_pts:
        sz = 150 if mk == '*' else 65
        ax1.scatter(spd, ppl, c=col, marker=mk, s=sz, zorder=4, edgecolors=BG, linewidths=0.6)
        ax1.annotate(name, (spd, ppl), xytext=off, textcoords='offset points',
                     fontsize=8.1, fontweight='bold' if hi else 'normal',
                     color=INK if col in (GREEN, GREEN_HI, VIOLET, CORAL) else INK2)
    ax1.plot([298.9, 610.9, 1337.8, 1805.8, 1815.7], [1.67, 2.00, 2.02, 2.32, 2.63],
             color=GREEN, linestyle=':', linewidth=1.2, alpha=0.65, zorder=2)
    style_ax(ax1, 'both')
    ax1.set_xlim(180, 2020)
    ax1.set_ylim(1.42, 3.45)
    ax1.invert_yaxis()
    ax1.set_xlabel('Measured Speed on 12 Unseen Poems (tok/s, Higher is Better)', fontsize=9.4, color=INK2, labelpad=8)
    ax1.set_ylabel('BF16 Teacher-Forced Perplexity (Lower / Up is Better)', fontsize=9.4, color=INK2)
    ax1.set_title('A. Non-Repetitive Poetry Frontier (rep4 <= 0.13)', fontsize=11.3, fontweight='semibold', color=INK, pad=10, loc='left')

    # Panel B with clean arrows and zero overlaps
    raw_pts = [
        ('BF16 Plain (raw)', 301.3, 14.9, CORAL, 'D', (420, 17.0), False),
        ('FP4 Plain (raw)', 613.8, 25.1, GRAY, 'o', (720, 27.5), False),
        ('PARD-2 Strict', 1543.6, 31.1, VIOLET, 's', (1100, 35.0), False),
        ('DFlash Strict', 1596.8, 28.2, GREEN_DK, '^', (1710, 24.5), False),
        ('DFlash Cascade 0.25', 2120.6, 40.6, BLUE, 'o', (1470, 42.5), False),
        ('Nebius EAGLE-3 Typ', 2278.0, 46.3, AMBER, 'p', (1480, 48.0), False),
        ('PARD-2 M=64 Min-p', 2375.5, 48.4, VIOLET, 's', (1680, 53.5), True),
        ('DFlash M=48 Typical', 2445.5, 43.5, GREEN_HI, '*', (1980, 34.5), True),
        ('PARD-2 Typ (ng5)', 1674.0, 9.1, VIOLET, 'o', (1140, 6.2), False),
        ('DFlash M=64 Cas (ng5)', 1815.7, 9.1, GREEN, 'o', (1720, 14.2), True),
        ('BF16 (ng5)', 298.9, 3.4, CORAL, 'o', (430, 3.0), False),
    ]
    ax2.axhspan(0.0, 14.0, color=GREEN, alpha=0.07, zorder=1)
    ax2.axhspan(30.0, 60.0, color=CORAL, alpha=0.07, zorder=1)
    for name, spd, r4, col, mk, xy_t, hi in raw_pts:
        sz = 150 if mk == '*' else 62
        ax2.scatter(spd, r4, c=col, marker=mk, s=sz, zorder=4, edgecolors=BG, linewidths=0.6)
        ax2.annotate(name, (spd, r4), xytext=xy_t, textcoords='data',
                     fontsize=8.0, fontweight='bold' if hi else 'normal',
                     color=INK if col in (GREEN, GREEN_HI, VIOLET, CORAL) else INK2,
                     arrowprops=dict(arrowstyle='-', color=INK3, lw=0.7, shrinkA=2, shrinkB=4))
    style_ax(ax2, 'both')
    ax2.set_xlim(180, 2680)
    ax2.set_ylim(0, 60)
    ax2.set_xlabel('Measured Speed on 12 Unseen Poems (tok/s)', fontsize=9.4, color=INK2, labelpad=8)
    ax2.set_ylabel('4-Gram Repetition Rate rep4 (%)', fontsize=9.4, color=INK2)
    ax2.set_title('B. Why Raw Greedy Benchmarks Flatter SpecDec on Poetry', fontsize=11.3, fontweight='semibold', color=INK, pad=10, loc='left')
    ax2.text(2620, 3.2, 'Clean poetry (ng5 / rp)', ha='right', fontsize=8.4, color=GREEN)
    ax2.text(2620, 56.5, 'Stanza-loop zone (raw greedy)', ha='right', fontsize=8.4, color=CORAL)

    fig.text(0.04, 0.025, 'Leaf Labs · 1x NVIDIA B300 · rep4 = fraction of duplicate 4-grams across 512 generated tokens · Higher rep4 inflates draft acceptance on looped lines',
             fontsize=8.2, color=INK3)
    fig.savefig(os.path.join(OUT, 'poetry-pareto.png'), dpi=220)
    plt.close(fig)


def fig_tvp_vs_kl():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.16, wspace=0.22)

    fig.text(0.04, 0.92, 'Baseten TVP-Anneal vs. Matched KL on Parallel Llama-1B (PARD-2)',
             fontsize=16.5, fontweight='bold', color=INK)
    fig.text(0.04, 0.865, 'Controlled fine-tuning on 36 train + 4 held-out validation poetry rollouts (11,116 tokens, 72 steps, FP32 master weights, ~15s on B300).',
             fontsize=10.1, color=INK2)

    steps = [0, 25, 49, 72]
    kl_tv = [0.2158, 0.1429, 0.1622, 0.1690]
    tvp_tv = [0.2158, 0.1787, 0.2084, 0.2227]
    kl_eal = [2.046, 1.479, 1.582, 1.649]
    tvp_eal = [2.046, 1.589, 1.699, 1.756]
    tvpg_eal = [2.147, 1.585, 1.607, 1.686]

    ax1.axhline(0.2158, color=INK3, linestyle='--', linewidth=1.0, alpha=0.8, label='Pretrained PARD-2 (step 0)')
    ax1.plot(steps, tvp_tv, '-o', color=GREEN_HI, linewidth=2.5, markersize=7, label='TVP-anneal (T=1.0, beta 0 -> 1)')
    ax1.plot(steps, kl_tv, '-s', color=CORAL, linewidth=2.2, markersize=6.5, label='Matched Forward KL (0.8^k decay)')
    style_ax(ax1, 'y')
    ax1.set_xticks(steps)
    ax1.set_xlim(-3, 77)
    ax1.set_ylim(0.11, 0.258)
    ax1.set_xlabel('Optimizer Step (Batch = 4 Sequences)', fontsize=9.6, color=INK2, labelpad=8)
    ax1.set_ylabel('Held-Out Mean TV Overlap (K = 10 positions)', fontsize=9.6, color=INK2)
    ax1.set_title('A. Held-Out Unseen Poems: TV Overlap (+31.8% vs KL)', fontsize=11.3, fontweight='semibold', color=INK, pad=10, loc='left')
    ax1.legend(loc='lower right', frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.5)
    ax1.annotate('0.2227 (+31.8% vs KL;\nbeats step-0 0.2158)', xy=(72, 0.2227), xytext=(33, 0.234),
                 color=GREEN_HI, fontsize=8.5, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=GREEN_HI, lw=1.1))
    ax1.text(72, 0.1745, '0.1690', ha='center', color=CORAL, fontsize=8.6, fontweight='bold')

    ax2.axhline(2.046, color=INK3, linestyle='--', linewidth=1.0, alpha=0.8, label='Pretrained PARD-2 EAL (step 0)')
    ax2.plot(steps, tvp_eal, '-o', color=GREEN_HI, linewidth=2.5, markersize=7, label='TVP-anneal (T=1.0)')
    ax2.plot(steps, tvpg_eal, '-^', color=VIOLET, linewidth=2.0, markersize=6.5, label='TVP-anneal (T=0.5 greedy-focused)')
    ax2.plot(steps, kl_eal, '-s', color=CORAL, linewidth=2.2, markersize=6.5, label='Matched Forward KL')
    style_ax(ax2, 'y')
    ax2.set_xticks(steps)
    ax2.set_xlim(-3, 77)
    ax2.set_ylim(1.18, 2.32)
    ax2.set_xlabel('Optimizer Step (Batch = 4 Sequences)', fontsize=9.6, color=INK2, labelpad=8)
    ax2.set_ylabel('Held-Out Expected Acceptance Length (1D Chain EAL)', fontsize=9.6, color=INK2)
    ax2.set_title('B. Held-Out Chain EAL: Why 11K Tokens Underfit 1B Params', fontsize=11.3, fontweight='semibold', color=INK, pad=10, loc='left')
    ax2.legend(loc='lower right', frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.4)
    ax2.text(0.55, 0.90, 'Full 1.0B-param update on 11K tokens (~90K params/tok)\nperturbs pretrained basin; early stopping retains step 0',
             transform=ax2.transAxes, ha='center', va='top', fontsize=8.3, color=INK2,
             bbox=dict(boxstyle='round,pad=0.45', facecolor=PANEL, edgecolor=GRID))

    fig.text(0.04, 0.025, 'Leaf Labs · Exact TVP loss (arXiv:2611.00588) · Zero overlap between 36 train, 4 val, and 12 test poetry prompts',
             fontsize=8.2, color=INK3)
    fig.savefig(os.path.join(OUT, 'tvp-vs-kl.png'), dpi=220)
    plt.close(fig)


def fig_impact_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.16, wspace=0.25)

    fig.text(0.04, 0.92, 'The Magnitude of 10x Single-User Speed on Commodity Silicon',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.865, 'Serial reasoning budget inside a 5-second human turn, and throughput per unit silicon area.',
             fontsize=10.3, color=INK2)

    sys_l = ['H200\nStandard', 'B300\nBF16', 'Groq\nLPU', 'SambaNova\nRDU', 'Cerebras\nWSE-3', '1x B300\nLeaf Labs']
    tok_5s = [230 * 5, 283 * 5, 609 * 5, 916 * 5, 1936 * 5, 2621 * 5]
    c_a = ['#4A5560', CORAL, GRAY, GRAY, AMBER, GREEN_HI]

    x = np.arange(len(sys_l))
    b1 = ax1.bar(x, tok_5s, width=0.58, color=c_a, zorder=3)
    style_ax(ax1, 'y')
    ax1.set_xticks(x)
    ax1.set_xticklabels(sys_l, fontsize=8.5, color=INK2)
    ax1.set_ylim(0, 15400)
    ax1.set_ylabel('Serial Reasoning Tokens in 5 Seconds', fontsize=9.6, color=INK2)
    ax1.set_title('A. Serial Reasoning Budget per 5-Second Turn', fontsize=11.4, fontweight='semibold', color=INK, pad=10, loc='left')
    ax1.axhline(10000, color=BLUE, linestyle='--', linewidth=1.0, alpha=0.7, zorder=2)
    ax1.text(0.15, 10280, 'Full 10K-token reasoning trace inside 5s', fontsize=8.3, color=BLUE)

    for b, v in zip(b1, tok_5s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 260, f'{v:,}',
                 ha='center', va='bottom', fontsize=8.7,
                 fontweight='bold' if v > 10000 else 'normal',
                 color=GREEN_HI if v > 10000 else INK)

    areas = [46225, 1600, 1600, 1600]
    spds = [1936, 283, 1816, 2621]
    lbls = [
        ('Cerebras WSE-3\n46,225 mm² wafer\n1,936 tok/s', AMBER, (-138, -28)),
        ('B300 BF16 Plain\n~1,600 mm² GPU · 283 tok/s', CORAL, (12, -6)),
        ('B300 Poetry (NG5)\n~1,600 mm² GPU · 1,816 tok/s', BLUE, (12, -10)),
        ('Leaf Labs (1K/1K)\n~1,600 mm² GPU · 2,621 tok/s', GREEN_HI, (12, 10)),
    ]
    ax2.set_xscale('log')
    for ar, sp, (lb, col, off) in zip(areas, spds, lbls):
        sz = 190 if col == GREEN_HI else (220 if col == AMBER else 95)
        mk = '*' if col == GREEN_HI else 'o'
        ax2.scatter(ar, sp, s=sz, c=col, marker=mk, zorder=4, edgecolors=BG, linewidths=0.8)
        ax2.annotate(lb, (ar, sp), xytext=off, textcoords='offset points',
                     fontsize=8.4, fontweight='bold' if col in (GREEN_HI, AMBER) else 'normal',
                     color=col if col in (GREEN_HI, AMBER) else INK2)
    ax2.annotate('', xy=(1850, 2550), xytext=(41000, 1990),
                 arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.5, ls='--'))
    ax2.text(9800, 2390, '~29x less silicon,\n1.35x faster', ha='center', fontsize=8.8, fontweight='bold', color=GREEN)
    style_ax(ax2, 'both')
    ax2.set_xlim(900, 80000)
    ax2.set_ylim(0, 3250)
    ax2.set_xlabel('Processor Silicon Area (mm², Log Scale)', fontsize=9.6, color=INK2, labelpad=8)
    ax2.set_ylabel('Single-User Llama 3.1 8B Speed (tok/s)', fontsize=9.6, color=INK2)
    ax2.set_title('B. Throughput vs. Silicon Area (GPU vs. Wafer)', fontsize=11.4, fontweight='semibold', color=INK, pad=10, loc='left')

    fig.text(0.04, 0.025, 'Leaf Labs · WSE-3 silicon area: 46,225 mm² (Cerebras spec); NVIDIA Blackwell dual-reticle GPU package: ~1,600 mm² total die area',
             fontsize=8.2, color=INK3)
    fig.savefig(os.path.join(OUT, 'impact-scaling.png'), dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    fig_speed_vs_wafer()
    fig_tile_cliff()
    fig_poetry_pareto()
    fig_tvp_vs_kl()
    fig_impact_scaling()
    print('Regenerated 5 polished charts in', OUT)
