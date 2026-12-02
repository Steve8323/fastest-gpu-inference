from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / 'img'
OUT.mkdir(parents=True, exist_ok=True)

BG = '#060A10'
PANEL = '#0B131C'
GRID = '#162230'
INK = '#E6ECE7'
INK2 = '#9AA7A0'
INK3 = '#687770'
GREEN = '#3FAE74'
GREEN_DK = '#276F4A'
AMBER = '#E5B85B'
CORAL = '#E07A6A'
SLATE = '#5E6E7D'
BLUE = '#5BB2E6'

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'text.color': INK,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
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


def make_headline_chart():
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=240)
    fig.subplots_adjust(left=0.25, right=0.93, top=0.80, bottom=0.17)

    fig.text(0.04, 0.915, 'Single-User Llama 3.1 8B Decode Speed',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.855, 'Tokens per second on 1× NVIDIA B300 compared against standard 1× B300 and dedicated inference hardware.',
             fontsize=10.5, color=INK2)

    labels = [
        'Leaf Labs (1× B300)',
        'Cerebras WSE-3 (wafer)',
        'SambaNova RDU',
        'Groq LPU',
        'NVIDIA B300 (1×)',
        'NVIDIA H200 (1×)',
    ][::-1]
    vals = [2621, 1936, 916, 609, 283, 230][::-1]
    cols = [GREEN, AMBER, SLATE, SLATE, CORAL, '#475563'][::-1]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.56, color=cols, edgecolor='none', zorder=3)
    style_ax(ax, 'x')
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax.tick_params(axis='x', colors=INK2, labelsize=9.8)
    ax.set_xlim(0, 3450)
    ax.set_xlabel('Output Tokens per Second (single user, higher is faster)', fontsize=10.2, color=INK2, labelpad=9)
    ax.axvline(283, color=CORAL, linestyle=':', linewidth=1.0, alpha=0.55, zorder=2)

    for b, v, lbl in zip(bars, vals, labels):
        is_leaf = 'Leaf Labs' in lbl
        is_b300 = lbl == 'NVIDIA B300 (1×)'
        txt = f'{v:,} tok/s  (9.3× vs 1× B300)' if is_leaf else (f'{v:,} tok/s  (1.0× baseline)' if is_b300 else f'{v:,} tok/s')
        ax.text(v + 42, b.get_y() + b.get_height() / 2, txt,
                va='center', ha='left',
                fontsize=10.2 if is_leaf else 9.6,
                fontweight='bold' if is_leaf else 'normal',
                color=GREEN if is_leaf else (CORAL if is_b300 else INK2))

    fig.text(0.04, 0.03, 'Leaf Labs & 1× B300: Llama-3.1-8B-Instruct (1K in / 1K out, Dec 2026) · Cerebras, SambaNova, Groq, H200: Artificial Analysis',
             fontsize=8.5, color=INK3)
    fig.savefig(OUT / 'speed-vs-wafer.png', dpi=240, facecolor=BG)
    plt.close(fig)


def make_ladder_chart():
    fig, ax = plt.subplots(figsize=(12.2, 5.1), dpi=240)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.22)

    fig.text(0.04, 0.915, 'How the 9.3× Speedup Adds Up on One B300',
             fontsize=17, fontweight='bold', color=INK)
    fig.text(0.04, 0.855, 'Cumulative Llama 3.1 8B single-user throughput (tok/s) as each optimization layer is stacked on the same GPU.',
             fontsize=10.5, color=INK2)

    stages = [
        '1× B300\n(baseline)',
        '+ NVFP4-GPTQ\n& Fused Kernels',
        '+ Parallel Draft\nStrict (Poetry)',
        '+ M=64 Tree &\nCascade (Poetry)',
        '+ Full Exact\nStack (Mixed)',
        '+ Quality-Matched\nStack (1K/1K)',
    ]
    vals = [283, 554, 1338, 1816, 2024, 2621]
    mults = ['1.0×', '2.0×', '4.7×', '6.4×', '7.2×', '9.3×']
    cols = [CORAL, SLATE, BLUE, '#3D97C9', GREEN_DK, GREEN]

    x = np.arange(len(stages))
    bars = ax.bar(x, vals, width=0.54, color=cols, zorder=3)
    style_ax(ax, 'y')
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.4, color=INK)
    ax.tick_params(axis='y', colors=INK2, labelsize=9.6)
    ax.set_ylim(0, 3100)
    ax.set_ylabel('Tokens per Second (tok/s)', fontsize=10.2, color=INK2, labelpad=8)
    ax.axhline(1936, color=AMBER, linestyle='--', linewidth=1.1, alpha=0.75, zorder=2)
    ax.text(0.05, 1995, 'Cerebras WSE-3 wafer chip (1,936 tok/s)', fontsize=9.0, color=AMBER, ha='left', va='bottom')

    for b, v, m in zip(bars, vals, mults):
        hi = v >= 2600
        ax.text(b.get_x() + b.get_width() / 2, v + 55, f'{v:,}\n({m})',
                ha='center', va='bottom', fontsize=9.5,
                fontweight='bold' if hi else 'semibold',
                color=GREEN if hi else INK,
                bbox=dict(facecolor=BG, edgecolor='none', pad=1.8), zorder=4)

    fig.text(0.04, 0.03, 'All bars measured end-to-end on 1× NVIDIA B300 (Llama-3.1-8B-Instruct). Poetry bars use non-repetitive 5-gram blocking (rep4 ≤ 0.13).',
             fontsize=8.5, color=INK3)
    fig.savefig(OUT / 'speedup-ladder.png', dpi=240, facecolor=BG)
    plt.close(fig)


make_headline_chart()
make_ladder_chart()
print('Generated speed-vs-wafer.png and speedup-ladder.png')
