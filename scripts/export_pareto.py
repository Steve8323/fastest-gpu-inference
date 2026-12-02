#!/usr/bin/env python3
"""Export all 3 Pareto levers (Concurrency, Context Length, Perplexity) across successful,
unverified SOTA, dominated, and failed/OOM runs to CSV, JSON, JSONL, Markdown, and adaptive
Light/Dark publication charts for GitHub.

Usage:
  python3 scripts/export_pareto.py --format all
  python3 scripts/export_pareto.py --format csv
  python3 scripts/export_pareto.py --format charts
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = REPO / "benchmarks" / "frontiers.json"
DEFAULT_EXPORTS = REPO / "benchmarks" / "exports"
DEFAULT_IMG = REPO / "img"

THEMES = {
    "dark": {
        "fig_bg": "#0D1117",
        "ax_bg": "#11161F",
        "grid": "#21262D",
        "spine": "#30363D",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "emerald": "#3FAE74",
        "emerald_fill": "#3FAE74",
        "amber": "#E5B85B",
        "blue": "#58A6FF",
        "red": "#F85149",
        "dom_edge": "#8B949E",
        "dom_face": "#0D1117",
        "box_bg": "#161B22",
    },
    "light": {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#F6F8FA",
        "grid": "#D8DEE4",
        "spine": "#AFB8C1",
        "text": "#1F2328",
        "muted": "#57606A",
        "emerald": "#1A7F37",
        "emerald_fill": "#2DA44E",
        "amber": "#B87A00",
        "blue": "#0969DA",
        "red": "#CF222E",
        "dom_edge": "#6E7781",
        "dom_face": "#FFFFFF",
        "box_bg": "#FFFFFF",
    },
}

CSV_FIELDS = [
    "run_id",
    "frontier",
    "lever",
    "outcome",
    "label",
    "users",
    "context_k",
    "bf16_ppl",
    "bf16_dev_pct",
    "per_user_tok_s",
    "agg_tok_s",
    "ms_per_round",
    "tok_per_round",
    "rep4",
    "nuc90",
    "bf16_H_mean",
    "peak_vram_gb",
    "kv_dtype",
    "mode",
    "tree_M",
    "cookie",
    "author",
    "date",
    "source",
    "notes",
]


def _lever_for(fname: str) -> str:
    if fname.startswith("concurrency"):
        return "concurrency"
    if fname.startswith("fidelity"):
        return "perplexity"
    if fname.startswith("context"):
        return "context_length"
    return fname


def flatten_ledger(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten every entry across all frontiers (verified SOTA, unverified SOTA, dominated, failed/OOM)."""
    rows: list[dict[str, Any]] = []
    for fname, spec in ledger.get("frontiers", {}).items():
        lever = _lever_for(fname)
        x_key = spec["x"]["key"]
        y_key = spec["y"]["key"]
        buckets = [
            ("verified_sota", spec.get("active", [])),
            ("unverified_sota", spec.get("unverified", [])),
            ("dominated", spec.get("dominated", [])),
            ("failed", spec.get("failed", [])),
        ]
        for default_outcome, entries in buckets:
            for e in entries:
                outcome = e.get("outcome", default_outcome)
                users = e.get("users")
                context_k = e.get("context_k")
                bf16_ppl = e.get("bf16_ppl")
                bf16_dev_pct = e.get("bf16_dev_pct")
                per_user = e.get("per_user_tok_s")
                agg = e.get("agg_tok_s")

                # Infer coordinates from frontier axes when not duplicated as explicit keys
                if x_key == "per_user_tok_s" and per_user is None:
                    per_user = e.get("x")
                if y_key == "agg_tok_s" and agg is None:
                    agg = e.get("y")
                if x_key == "bf16_ppl" and bf16_ppl is None:
                    bf16_ppl = e.get("x")
                if x_key == "bf16_dev_pct" and bf16_dev_pct is None:
                    bf16_dev_pct = e.get("x")
                if x_key == "context_k" and context_k is None:
                    context_k = e.get("x")
                if y_key in ("tok_s", "per_user_tok_s", "decode_tok_s") and per_user is None:
                    per_user = e.get("y")

                if users is None:
                    if fname == "context_16u":
                        users = 16
                    elif fname == "context_64u":
                        users = 64
                    elif fname in ("fidelity_poetry", "fidelity_1k", "context_1u", "entropy"):
                        users = 1
                if context_k is None and fname in ("concurrency", "fidelity_1k"):
                    context_k = 1
                if agg is None and per_user is not None and users is not None:
                    agg = round(float(per_user) * float(users), 1)
                if bf16_dev_pct is None and e.get("bf16_top1") is not None:
                    bf16_dev_pct = round((1.0 - float(e["bf16_top1"])) * 100.0, 2)

                rows.append(
                    {
                        "run_id": e.get("id", ""),
                        "frontier": fname,
                        "lever": lever,
                        "outcome": outcome,
                        "label": e.get("label", ""),
                        "users": users,
                        "context_k": context_k,
                        "bf16_ppl": bf16_ppl,
                        "bf16_dev_pct": bf16_dev_pct,
                        "per_user_tok_s": per_user,
                        "agg_tok_s": agg,
                        "ms_per_round": e.get("ms_per_round"),
                        "tok_per_round": e.get("tok_per_round"),
                        "rep4": e.get("rep4"),
                        "nuc90": e.get("nuc90"),
                        "bf16_H_mean": e.get("bf16_H_mean"),
                        "peak_vram_gb": e.get("peak_vram_gb"),
                        "kv_dtype": e.get("kv_dtype"),
                        "mode": e.get("mode"),
                        "tree_M": e.get("M"),
                        "cookie": "yes" if outcome in ("verified_sota", "unverified_sota") else "no",
                        "author": e.get("author", ""),
                        "date": e.get("date", ""),
                        "source": e.get("source", ""),
                        "notes": e.get("notes", ""),
                    }
                )
    return rows


def export_tabular(rows: list[dict[str, Any]], ledger: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV
    csv_path = out_dir / "pareto_all_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})

    # 2. JSONL
    jsonl_path = out_dir / "pareto_all_runs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # 3. Structured JSON summary
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    summary = {
        "benchmark": ledger.get("benchmark"),
        "target_model": ledger.get("target_model"),
        "hardware": ledger.get("hardware"),
        "counts_by_outcome": counts,
        "total_records": len(rows),
        "records": rows,
    }
    (out_dir / "pareto_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Markdown report
    lines = [
        f"# {ledger.get('benchmark')} — Full 3-Lever Export Report",
        "",
        f"- **Model:** `{ledger.get('target_model')}`",
        f"- **Hardware:** `{ledger.get('hardware')}`",
        f"- **Total logged runs:** `{len(rows)}` (`verified_sota`: {counts.get('verified_sota', 0)}, "
        f"`unverified_sota`: {counts.get('unverified_sota', 0)}, `dominated`: {counts.get('dominated', 0)}, "
        f"`failed`/`oom`: {sum(v for k, v in counts.items() if k not in ('verified_sota', 'unverified_sota', 'dominated'))})",
        "",
    ]
    for fname, spec in ledger.get("frontiers", {}).items():
        frows = [r for r in rows if r["frontier"] == fname]
        if not frows:
            continue
        lines.append(f"## `{fname}` — {spec['title']}")
        lines.append("")
        lines.append(
            "| Outcome | ID | Users | Context (K) | BF16 PPL | Per-User tok/s | Agg tok/s | `rep4` | VRAM (GB) | Notes |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in frows:
            badge = {
                "verified_sota": "VERIFIED SOTA",
                "unverified_sota": "UNVERIFIED SOTA",
                "dominated": "dominated",
                "oom": "OOM",
                "failed_gate": "FAILED GATE",
                "failed": "FAILED",
            }.get(r["outcome"], r["outcome"])
            fmt = lambda v, d=1: "—" if v is None else (f"{v:,.{d}f}" if isinstance(v, float) else f"{v:,}")
            lines.append(
                f"| {badge} | `{r['run_id']}` | {fmt(r['users'], 0)} | {fmt(r['context_k'], 0)} | "
                f"{fmt(r['bf16_ppl'], 2)} | {fmt(r['per_user_tok_s'], 1)} | {fmt(r['agg_tok_s'], 0)} | "
                f"{fmt(r['rep4'], 3)} | {fmt(r['peak_vram_gb'], 1)} | {r['notes']} |"
            )
        lines.append("")
    (out_dir / "PARETO_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _style_axes(ax, th: dict[str, str], is_3d: bool = False) -> None:
    ax.set_facecolor(th["ax_bg"])
    if is_3d:
        ax.xaxis.pane.set_facecolor(th["ax_bg"])
        ax.yaxis.pane.set_facecolor(th["ax_bg"])
        ax.zaxis.pane.set_facecolor(th["ax_bg"])
        ax.xaxis.pane.set_edgecolor(th["spine"])
        ax.yaxis.pane.set_edgecolor(th["spine"])
        ax.zaxis.pane.set_edgecolor(th["spine"])
        ax.tick_params(colors=th["muted"], labelsize=8)
    else:
        ax.grid(True, color=th["grid"], linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color(th["spine"])
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(colors=th["muted"], labelsize=9)


def _plot_concurrency(ax, spec: dict[str, Any], th: dict[str, str], compact: bool = False) -> None:
    _style_axes(ax, th)
    active = sorted(spec.get("active", []), key=lambda p: float(p["x"]))
    unv = spec.get("unverified", [])
    dom = spec.get("dominated", [])
    fail = spec.get("failed", [])

    if active:
        xs = [float(p["x"]) for p in active]
        ys = [float(p["y"]) / 1000.0 for p in active]
        ax.plot(xs, ys, color=th["emerald"], linewidth=2.4, zorder=4, label="Verified SOTA interpolation")
        y_top = max(ys) * 1.24
        # Shade "beat interpolation -> cookie" target region above the polyline
        ax.fill_between(xs, ys, [y_top] * len(xs), color=th["emerald_fill"], alpha=0.09, zorder=1)
        ax.scatter(xs, ys, s=56 if not compact else 38, color=th["emerald"], edgecolors=th["fig_bg"], linewidths=1.3, zorder=5)

        if not compact:
            # Explicit non-overlapping offsets per user tier
            conc_offsets = {
                512: (8, 6, "left"),
                256: (10, 1, "left"),
                128: (10, 4, "left"),
                64: (10, 4, "left"),
                32: (10, 4, "left"),
                16: (10, 4, "left"),
                8: (8, 7, "left"),
                4: (8, 7, "left"),
                1: (8, 4, "left"),
            }
            for p in active:
                u = p.get("users")
                if u in conc_offsets:
                    lbl = f"{u}u ({p['y']/1000:.1f}k)" if u >= 16 else f"{u}u ({int(p['x']):,}/u)"
                    dx, dy, ha = conc_offsets[u]
                    ax.annotate(
                        lbl,
                        (float(p["x"]), float(p["y"]) / 1000.0),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=8,
                        color=th["text"],
                        ha=ha,
                    )

    if unv:
        ax.scatter(
            [float(p["x"]) for p in unv],
            [float(p["y"]) / 1000.0 for p in unv],
            marker="D",
            s=52,
            color=th["blue"],
            edgecolors=th["fig_bg"],
            linewidths=1.2,
            zorder=6,
            label="Unverified SOTA (pending)",
        )
    if dom:
        ax.scatter(
            [float(p["x"]) for p in dom],
            [float(p["y"]) / 1000.0 for p in dom],
            s=30 if not compact else 22,
            facecolors=th["dom_face"],
            edgecolors=th["dom_edge"],
            linewidths=1.2,
            zorder=3,
            label="Dominated / below curve",
        )
    if fail:
        fx = [float(p.get("x") or 0) for p in fail]
        fy = [float(p.get("y") or 0) / 1000.0 for p in fail]
        ax.scatter(fx, fy, marker="x", s=54, color=th["red"], linewidths=1.8, zorder=6, label="Failed / OOM wall")
        if not compact:
            ax.annotate(
                "2,560u / 3,072u OOM (268 GB)",
                (fx[0], fy[0]),
                xytext=(10, 6),
                textcoords="offset points",
                fontsize=7.5,
                color=th["red"],
                fontweight="bold",
            )

    ax.set_xlabel("Per-User Decode Speed (tok/s/user)", color=th["text"], fontsize=9 if not compact else 8)
    ax.set_ylabel("Aggregate Throughput (k tok/s)", color=th["text"], fontsize=9 if not compact else 8)
    if active:
        ax.set_xlim(left=-80, right=max(float(p["x"]) for p in active) * 1.18)
        ax.set_ylim(bottom=-2.0, top=max(float(p["y"]) for p in active) / 1000.0 * 1.24)
    if not compact:
        ax.text(
            0.98, 0.95, "Beat shaded envelope -> earn a cookie + SOTA",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, fontweight="bold", color=th["emerald"],
        )


def _plot_fidelity(ax, spec: dict[str, Any], th: dict[str, str], compact: bool = False) -> None:
    _style_axes(ax, th)
    active = sorted(spec.get("active", []), key=lambda p: float(p["x"]))
    unv = spec.get("unverified", [])
    dom = spec.get("dominated", [])
    fail = spec.get("failed", [])

    if active:
        xs = [float(p["x"]) for p in active]
        ys = [float(p["y"]) for p in active]
        y_top = max(ys + [float(p["y"]) for p in fail]) * 1.16 if (ys or fail) else 2500
        ax.plot(xs, ys, color=th["emerald"], linewidth=2.4, zorder=4, label="Verified SOTA interpolation")
        ax.fill_between(xs, ys, [y_top] * len(xs), color=th["emerald_fill"], alpha=0.09, zorder=1)
        ax.scatter(xs, ys, s=56 if not compact else 38, color=th["emerald"], edgecolors=th["fig_bg"], linewidths=1.3, zorder=5)

        if not compact:
            fid_offsets = {
                "bf16-ng5": (8, -3, "left"),
                "pard-strict": (-8, 3, "right"),
                "dflash-strict": (8, -11, "left"),
                "dflash-minp": (-8, 8, "right"),
                "dflash-cas64": (-8, -13, "right"),
                "fid-bf16-plain": (8, -4, "left"),
                "fid-nvfp4-plain": (8, -10, "left"),
                "fid-spec-strict": (-8, 5, "right"),
                "fid-spec-m05": (-8, 8, "right"),
                "fid-spec-m10": (8, -12, "left"),
                "fid-spec-path": (6, -14, "left"),
                "fid-spec-m20": (-8, 9, "right"),
                "fid-spec-m35": (-8, -14, "right"),
            }
            for i, p in enumerate(active):
                lbl = p.get("short_label") or p["label"].split("(")[0].strip()
                dx, dy, ha = fid_offsets.get(p["id"], (6, 6, "left"))
                ax.annotate(
                    lbl,
                    (float(p["x"]), float(p["y"])),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8,
                    color=th["text"],
                    ha=ha,
                )

    if unv:
        ax.scatter(
            [float(p["x"]) for p in unv],
            [float(p["y"]) for p in unv],
            marker="D",
            s=52,
            color=th["blue"],
            edgecolors=th["fig_bg"],
            linewidths=1.2,
            zorder=6,
            label="Unverified SOTA",
        )
    if dom:
        ax.scatter(
            [float(p["x"]) for p in dom],
            [float(p["y"]) for p in dom],
            s=32 if not compact else 22,
            facecolors=th["dom_face"],
            edgecolors=th["dom_edge"],
            linewidths=1.2,
            zorder=3,
            label="Dominated",
        )
    if fail:
        fx = [float(p["x"]) for p in fail if p.get("x") is not None and p.get("y") is not None]
        fy = [float(p["y"]) for p in fail if p.get("x") is not None and p.get("y") is not None]
        if fx:
            ax.scatter(fx, fy, marker="x", s=56, color=th["red"], linewidths=1.9, zorder=6, label="Failed gate (rep4 > 0.13 / nuc90 < 0.95)")
            if not compact:
                ax.annotate(
                    "Loop-inflated (rep4 > 0.13)\nDISQUALIFIED",
                    (fx[0], fy[0]),
                    xytext=(8, -6),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=th["red"],
                    fontweight="bold",
                )

    ax.set_xlabel(spec["x"]["label"], color=th["text"], fontsize=9 if not compact else 8)
    ax.set_ylabel("Single-User Decode Speed (tok/s)", color=th["text"], fontsize=9 if not compact else 8)
    ax.set_ylim(bottom=0)
    if not compact:
        ax.text(
            0.03, 0.95, "Push up & left -> earn a cookie + SOTA",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, fontweight="bold", color=th["emerald"],
        )


def _plot_context(ax, ledger: dict[str, Any], th: dict[str, str], compact: bool = False) -> None:
    _style_axes(ax, th)
    series = [
        ("context_1u", "1 user (ftl1 + FP8 KV)", th["emerald"]),
        ("context_16u", "16 users (per user)", th["amber"]),
        ("context_64u", "64 users (per user)", th["blue"]),
    ]
    all_y = []
    dom_labeled = False
    fail_labeled = False
    for fname, label, color in series:
        spec = ledger["frontiers"].get(fname)
        if not spec:
            continue
        active = sorted(spec.get("active", []), key=lambda p: float(p["x"]))
        if active:
            xs = [math.log2(float(p["x"])) for p in active]
            ys = [float(p["y"]) for p in active]
            all_y.extend(ys)
            ax.plot(xs, ys, color=color, linewidth=2.3, zorder=4, label=label)
            ax.scatter(xs, ys, s=48 if not compact else 32, color=color, edgecolors=th["fig_bg"], linewidths=1.2, zorder=5)
            if fname == "context_1u":
                ax.fill_between(xs, ys, [max(ys) * 1.18] * len(xs), color=th["emerald_fill"], alpha=0.07, zorder=1)
        dom = spec.get("dominated", [])
        if dom:
            ax.scatter(
                [math.log2(float(p["x"])) for p in dom],
                [float(p["y"]) for p in dom],
                s=26,
                facecolors=th["dom_face"],
                edgecolors=th["dom_edge"],
                linewidths=1.1,
                zorder=3,
                label=(None if (dom_labeled or compact) else "Dominated run"),
            )
            dom_labeled = True
        fail = spec.get("failed", [])
        for fp in fail:
            if fp.get("x"):
                fx = math.log2(float(fp["x"]))
                fy = float(fp.get("y") or 40)
                ax.scatter(
                    [fx], [fy], marker="x", s=58, color=th["red"], linewidths=2.0, zorder=6,
                    label=(None if (fail_labeled or compact) else "Failed gate / OOM"),
                )
                fail_labeled = True
                if not compact:
                    ax.annotate(
                        fp.get("short_label") or "OOM",
                        (fx, fy),
                        xytext=(-6, 8),
                        textcoords="offset points",
                        fontsize=7.5,
                        color=th["red"],
                        fontweight="bold",
                        ha="right",
                    )

    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax.set_xticks([math.log2(t) for t in ticks])
    ax.set_xticklabels([f"{t}K" for t in ticks])
    ax.set_xlabel("Committed Context Length (log₂ tokens)", color=th["text"], fontsize=9 if not compact else 8)
    ax.set_ylabel("Per-User Speed (tok/s/user)", color=th["text"], fontsize=9 if not compact else 8)
    ax.set_ylim(bottom=0, top=(max(all_y) * 1.18 if all_y else 2700))
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=th["box_bg"],
        edgecolor=th["spine"],
        labelcolor=th["text"],
        fontsize=8 if not compact else 7.2,
    )


def generate_charts(ledger: dict[str, Any], rows: list[dict[str, Any]], img_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    img_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for mode, th in THEMES.items():
        # 1. Hero 3-Lever Dashboard + 3D Map
        fig = plt.figure(figsize=(15.5, 8.9), dpi=180, facecolor=th["fig_bg"])
        gs = GridSpec(3, 2, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.44, left=0.05, right=0.97, top=0.86, bottom=0.07)

        fig.suptitle(
            "Llama 3.1 8B Inference Pareto Benchmark — 3 Primary Levers (1× NVIDIA B300)",
            color=th["text"],
            fontsize=14,
            fontweight="bold",
            y=0.968,
        )
        fig.text(
            0.5,
            0.93,
            "Verified SOTA frontier (green) vs. Dominated runs (hollow) vs. Failed gates / VRAM OOM (red ×) — Push beyond interpolation to earn a cookie",
            color=th["muted"],
            fontsize=9.5,
            ha="center",
        )

        # Left panel: 3D view of Users x Context x Aggregate Throughput (with PPL / Outcome color-coded)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        _style_axes(ax3d, th, is_3d=True)

        pts_sota = [
            r for r in rows
            if r["outcome"] == "verified_sota"
            and r["users"] and r["context_k"] and r["agg_tok_s"]
            and r["lever"] in ("concurrency", "context_length", "perplexity")
        ]
        pts_dom = [
            r for r in rows
            if r["outcome"] == "dominated"
            and r["users"] and r["context_k"] and r["agg_tok_s"]
        ]
        pts_fail = [
            r for r in rows
            if r["outcome"] in ("failed", "failed_gate", "oom")
            and r["users"] and r["context_k"]
        ]

        if pts_sota:
            ux = [math.log2(float(r["users"])) for r in pts_sota]
            cy = [math.log2(float(r["context_k"])) for r in pts_sota]
            az = [float(r["agg_tok_s"]) / 1000.0 for r in pts_sota]
            ax3d.scatter(ux, cy, az, s=64, c=th["emerald"], edgecolors=th["fig_bg"], linewidths=0.9, depthshade=False, label="Verified SOTA (reaches frontier)", zorder=5)

            # Draw 3D frontier ribs along fixed context (1K) and fixed user counts (1u, 16u, 64u)
            for cond_fn, col in [
                (lambda r: r["frontier"] == "concurrency", th["emerald"]),
                (lambda r: r["frontier"] == "context_1u", th["emerald"]),
                (lambda r: r["frontier"] == "context_16u", th["amber"]),
                (lambda r: r["frontier"] == "context_64u", th["blue"]),
            ]:
                rib = [r for r in pts_sota if cond_fn(r)]
                if len(rib) >= 2:
                    rib.sort(key=lambda r: (float(r["users"]), float(r["context_k"])))
                    ax3d.plot(
                        [math.log2(float(r["users"])) for r in rib],
                        [math.log2(float(r["context_k"])) for r in rib],
                        [float(r["agg_tok_s"]) / 1000.0 for r in rib],
                        color=col,
                        linewidth=2.0,
                        alpha=0.9,
                    )

        if pts_dom:
            ax3d.scatter(
                [math.log2(float(r["users"])) for r in pts_dom],
                [math.log2(float(r["context_k"])) for r in pts_dom],
                [float(r["agg_tok_s"]) / 1000.0 for r in pts_dom],
                s=34,
                facecolors="none",
                edgecolors=th["dom_edge"],
                linewidths=1.2,
                depthshade=False,
                label="Dominated (reached, beaten)",
            )

        if pts_fail:
            ax3d.scatter(
                [math.log2(float(r["users"])) for r in pts_fail],
                [math.log2(float(r["context_k"])) for r in pts_fail],
                [float(r["agg_tok_s"] or 0.0) / 1000.0 for r in pts_fail],
                marker="x",
                s=64,
                color=th["red"],
                linewidths=1.8,
                depthshade=False,
                label="Failed gate / OOM wall",
            )

        u_ticks = [1, 4, 16, 64, 256, 1024]
        c_ticks = [1, 4, 16, 64, 128]
        ax3d.set_xticks([math.log2(u) for u in u_ticks])
        ax3d.set_xticklabels([str(u) for u in u_ticks])
        ax3d.set_yticks([math.log2(c) for c in c_ticks])
        ax3d.set_yticklabels([f"{c}K" for c in c_ticks])
        ax3d.set_xlabel("Concurrent Users (log₂ U)", color=th["text"], fontsize=9, labelpad=8)
        ax3d.set_ylabel("Context Length (log₂ K)", color=th["text"], fontsize=9, labelpad=8)
        ax3d.set_zlabel("Aggregate Throughput (k tok/s)", color=th["text"], fontsize=9, labelpad=6)
        ax3d.set_title("3D Operating Surface: Users × Context × Throughput", color=th["text"], fontsize=10.5, pad=4)
        ax3d.view_init(elev=22, azim=-52)
        ax3d.legend(
            loc="upper left",
            frameon=True,
            facecolor=th["box_bg"],
            edgecolor=th["spine"],
            labelcolor=th["text"],
            fontsize=8,
        )

        # Right column: 3 crisp 2D lever curves
        ax1 = fig.add_subplot(gs[0, 1])
        _plot_concurrency(ax1, ledger["frontiers"]["concurrency"], th, compact=True)
        ax1.set_title("Lever 1 · Concurrency (1 → 2,048 Users)", color=th["text"], fontsize=9.8, loc="left")

        ax2 = fig.add_subplot(gs[1, 1])
        _plot_fidelity(ax2, ledger["frontiers"]["fidelity_poetry"], th, compact=True)
        ax2.set_title("Lever 2 · Perplexity vs. Speed (rep4 ≤ 0.13)", color=th["text"], fontsize=9.8, loc="left")

        ax3 = fig.add_subplot(gs[2, 1])
        _plot_context(ax3, ledger, th, compact=True)
        ax3.set_title("Lever 3 · Context Length (1K → 128K)", color=th["text"], fontsize=9.8, loc="left")

        p3d = img_dir / f"pareto-3d-frontier-{mode}.png"
        fig.savefig(p3d, facecolor=th["fig_bg"])
        plt.close(fig)
        generated.append(p3d)

        # 2. Standalone Concurrency chart
        fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=180, facecolor=th["fig_bg"])
        _plot_concurrency(ax, ledger["frontiers"]["concurrency"], th, compact=False)
        ax.set_title(
            "Lever 1 · Concurrency Pareto Frontier (1× NVIDIA B300, ~1K Context)",
            color=th["text"],
            fontsize=11.5,
            fontweight="bold",
            loc="left",
            pad=10,
        )
        ax.legend(
            loc="upper right",
            bbox_to_anchor=(0.985, 0.88),
            frameon=True,
            facecolor=th["box_bg"],
            edgecolor=th["spine"],
            labelcolor=th["text"],
            fontsize=8.5,
        )
        fig.tight_layout()
        pc = img_dir / f"pareto-concurrency-{mode}.png"
        fig.savefig(pc, facecolor=th["fig_bg"])
        plt.close(fig)
        generated.append(pc)

        # 3. Standalone Fidelity / Perplexity chart (Poetry + 1K/1K side by side)
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180, facecolor=th["fig_bg"])
        _plot_fidelity(axl, ledger["frontiers"]["fidelity_poetry"], th, compact=False)
        axl.set_title("Lever 2A · High-Entropy Poetry (12 Unseen Forms)", color=th["text"], fontsize=10.8, fontweight="bold", loc="left", pad=8)
        axl.legend(loc="lower right", frameon=True, facecolor=th["box_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8)

        _plot_fidelity(axr, ledger["frontiers"]["fidelity_1k"], th, compact=False)
        axr.set_title("Lever 2B · 1K/1K Paired BF16 Deviation Sweep", color=th["text"], fontsize=10.8, fontweight="bold", loc="left", pad=8)
        axr.legend(loc="lower right", frameon=True, facecolor=th["box_bg"], edgecolor=th["spine"], labelcolor=th["text"], fontsize=8)
        fig.tight_layout()
        pf = img_dir / f"pareto-fidelity-{mode}.png"
        fig.savefig(pf, facecolor=th["fig_bg"])
        plt.close(fig)
        generated.append(pf)

        # 4. Standalone Context Length chart
        fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=180, facecolor=th["fig_bg"])
        _plot_context(ax, ledger, th, compact=False)
        ax.set_title(
            "Lever 3 · Context Length Frontier (1K → 128K across U = 1, 16, 64 on 1× B300)",
            color=th["text"],
            fontsize=11.2,
            fontweight="bold",
            loc="left",
            pad=10,
        )
        fig.tight_layout()
        px = img_dir / f"pareto-context-{mode}.png"
        fig.savefig(px, facecolor=th["fig_bg"])
        plt.close(fig)
        generated.append(px)

    return generated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export all 3 Pareto levers (successful, unverified, dominated, failed/OOM) and generate adaptive Light/Dark charts."
    )
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="Path to benchmarks/frontiers.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EXPORTS, help="Directory for CSV/JSON/JSONL/MD exports")
    parser.add_argument("--img-dir", type=Path, default=DEFAULT_IMG, help="Directory for PNG charts")
    parser.add_argument(
        "--format",
        choices=("all", "csv", "json", "jsonl", "md", "charts"),
        default="all",
        help="What to export (default: all)",
    )
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    rows = flatten_ledger(ledger)

    if args.format in ("all", "csv", "json", "jsonl", "md"):
        export_tabular(rows, ledger, args.out_dir)
        print(f"Exported {len(rows)} records to {args.out_dir}/ (CSV, JSONL, JSON, PARETO_REPORT.md)")

    if args.format in ("all", "charts"):
        paths = generate_charts(ledger, rows, args.img_dir)
        print(f"Generated {len(paths)} adaptive Light/Dark charts in {args.img_dir}/:")
        for p in paths:
            print(f"  - {p.relative_to(REPO)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
