#!/usr/bin/env python3
"""Automated Pareto-dominance & interpolation-envelope checker for the Llama 8B Inference Pareto Benchmark.

Rules:
  1. Quality gates must pass (e.g. rep4 <= 0.13, nuc90 >= 0.95 where configured).
  2. Candidate (x', y') must not be Pareto-dominated or tied by any active frontier entry.
  3. If x' falls inside the x-span of the active frontier, y' must strictly exceed the
     piecewise-linear interpolation of the curve (linear in x, or linear in log2(x) for
     context-length curves). Pushing past the interpolated envelope — or extending the
     frontier into a new outer regime — earns a cookie and qualifies for immediate
     [UNVERIFIED SOTA] placement (modeled after Modded-NanoGPT) pending independent
     1x NVIDIA B300 reproduction.

Usage:
  python3 scripts/check_pareto.py --validate
  python3 scripts/check_pareto.py --list
  python3 scripts/check_pareto.py --frontier concurrency --x 1500 --y 24000 --rep4 0.08
  python3 scripts/check_pareto.py --frontier fidelity_poetry --x 2.15 --y 1650 --rep4 0.09 --nuc90 0.96
  python3 scripts/check_pareto.py --frontier context_1u --x 16 --y 1700 --rep4 0.07
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_LEDGER = Path(__file__).resolve().parent.parent / "benchmarks" / "frontiers.json"
EPS = 1e-9


def transform_x(x: float, scale: str) -> float:
    if scale == "log2":
        if x <= 0:
            raise ValueError(f"log2 scale requires x > 0, got {x}")
        return math.log2(x)
    return float(x)


def is_better_or_equal(a: float, b: float, direction: str) -> bool:
    if direction == "max":
        return a >= b - EPS
    if direction == "min":
        return a <= b + EPS
    raise ValueError(f"Unsupported direction: {direction!r}")


def is_strictly_better(a: float, b: float, direction: str) -> bool:
    if direction == "max":
        return a > b + EPS
    if direction == "min":
        return a < b - EPS
    raise ValueError(f"Unsupported direction: {direction!r}")


def dominates(
    a_x: float, a_y: float, b_x: float, b_y: float, x_dir: str, y_dir: str
) -> bool:
    """Return True iff point A Pareto-dominates point B (at least as good on both axes, strictly better on >= 1)."""
    return (
        is_better_or_equal(a_x, b_x, x_dir)
        and is_better_or_equal(a_y, b_y, y_dir)
        and (is_strictly_better(a_x, b_x, x_dir) or is_strictly_better(a_y, b_y, y_dir))
    )


def equal_point(a_x: float, a_y: float, b_x: float, b_y: float) -> bool:
    return math.isclose(a_x, b_x, abs_tol=EPS) and math.isclose(a_y, b_y, abs_tol=EPS)


def interpolate_frontier(
    active: list[dict[str, Any]], x_val: float, x_scale: str = "linear"
) -> tuple[float | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Compute piecewise-linear interpolation y_interp(x_val) along the sorted active frontier.

    Returns (y_interp, left_anchor, right_anchor), or (None, None, None) if x_val lies
    strictly outside the [min_x, max_x] span of the active frontier (or fewer than 2 anchors).
    """
    if len(active) < 2:
        return None, None, None

    pts = sorted(active, key=lambda p: transform_x(float(p["x"]), x_scale))
    u = transform_x(x_val, x_scale)
    u_min = transform_x(float(pts[0]["x"]), x_scale)
    u_max = transform_x(float(pts[-1]["x"]), x_scale)
    if u < u_min - EPS or u > u_max + EPS:
        return None, None, None

    for left, right in zip(pts[:-1], pts[1:]):
        ul = transform_x(float(left["x"]), x_scale)
        ur = transform_x(float(right["x"]), x_scale)
        if ul - EPS <= u <= ur + EPS:
            if math.isclose(ul, ur, abs_tol=EPS):
                return float(right["y"]), left, right
            t = (u - ul) / (ur - ul)
            y_interp = float(left["y"]) + t * (float(right["y"]) - float(left["y"]))
            return y_interp, left, right

    return None, None, None


def check_gates(
    gates: dict[str, Any], rep4: float | None, nuc90: float | None
) -> list[str]:
    errors: list[str] = []
    if "rep4_max" in gates and rep4 is not None:
        if rep4 > float(gates["rep4_max"]) + EPS:
            errors.append(
                f"Disqualified by anti-loop gate: rep4={rep4:.4f} > {gates['rep4_max']}"
            )
    if "nuc90_min" in gates and nuc90 is not None:
        if nuc90 < float(gates["nuc90_min"]) - EPS:
            errors.append(
                f"Disqualified by nucleus quality gate: nuc90={nuc90:.4f} < {gates['nuc90_min']}"
            )
    return errors


def validate_ledger(ledger: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    frontiers = ledger.get("frontiers", {})
    if not frontiers:
        return ["No frontiers defined in ledger."]

    for fname, spec in frontiers.items():
        x_dir = spec["x"]["direction"]
        y_dir = spec["y"]["direction"]
        gates = spec.get("gates", {})
        active = spec.get("active", [])
        unverified = spec.get("unverified", [])
        dominated = spec.get("dominated", [])
        failed = spec.get("failed", [])

        seen_ids: set[str] = set()
        for entry in active + unverified + dominated + failed:
            eid = entry["id"]
            if eid in seen_ids:
                errors.append(f"[{fname}] Duplicate entry id: {eid}")
            seen_ids.add(eid)

        # Verify every active (verified SOTA) point passes gates and is non-dominated
        for i, a in enumerate(active):
            gate_errs = check_gates(gates, a.get("rep4"), a.get("nuc90"))
            for err in gate_errs:
                errors.append(f"[{fname}] Active entry {a['id']}: {err}")

            for j, b in enumerate(active):
                if i == j:
                    continue
                if equal_point(a["x"], a["y"], b["x"], b["y"]):
                    errors.append(
                        f"[{fname}] Duplicate active coordinates: {a['id']} and {b['id']} ({a['x']}, {a['y']})"
                    )
                elif dominates(b["x"], b["y"], a["x"], a["y"], x_dir, y_dir):
                    errors.append(
                        f"[{fname}] Active entry {a['id']} ({a['x']}, {a['y']}) is dominated by active entry {b['id']} ({b['x']}, {b['y']})"
                    )

        # Verify every unverified SOTA entry actually passes gates and beats active frontier
        for u in unverified:
            gate_errs = check_gates(gates, u.get("rep4"), u.get("nuc90"))
            for err in gate_errs:
                errors.append(f"[{fname}] Unverified SOTA {u['id']}: {err}")
            for a in active:
                if dominates(a["x"], a["y"], u["x"], u["y"], x_dir, y_dir) or equal_point(
                    a["x"], a["y"], u["x"], u["y"]
                ):
                    errors.append(
                        f"[{fname}] Unverified SOTA {u['id']} ({u['x']}, {u['y']}) is dominated or tied by verified {a['id']}."
                    )

        # Verify every archived dominated point is either dominated by an active point
        # or falls strictly on/below the interpolated active curve.
        x_scale = spec["x"].get("scale", "linear")
        for d in dominated:
            is_dom = any(
                dominates(a["x"], a["y"], d["x"], d["y"], x_dir, y_dir)
                or equal_point(a["x"], a["y"], d["x"], d["y"])
                for a in active
            )
            if not is_dom:
                y_interp, _, _ = interpolate_frontier(active, float(d["x"]), x_scale)
                below_interp = y_interp is not None and not is_strictly_better(
                    float(d["y"]), y_interp, y_dir
                )
                if not below_interp:
                    errors.append(
                        f"[{fname}] Archived entry {d['id']} ({d['x']}, {d['y']}) is NOT dominated by or below the interpolated active frontier."
                    )

    return errors


def evaluate_candidate(
    ledger: dict[str, Any],
    frontier_name: str,
    x: float,
    y: float,
    rep4: float | None,
    nuc90: float | None,
    include_unverified: bool = False,
) -> int:
    frontiers = ledger.get("frontiers", {})
    if frontier_name not in frontiers:
        valid = ", ".join(sorted(frontiers.keys()))
        print(f"ERROR: Unknown frontier {frontier_name!r}. Valid frontiers: {valid}", file=sys.stderr)
        return 2

    spec = frontiers[frontier_name]
    x_dir = spec["x"]["direction"]
    y_dir = spec["y"]["direction"]
    x_scale = spec["x"].get("scale", "linear")
    gates = spec.get("gates", {})
    active = list(spec.get("active", []))
    if include_unverified:
        active = active + list(spec.get("unverified", []))

    print(f"Frontier : {frontier_name} — {spec['title']}")
    print(f"Axes     : x={spec['x']['key']} ({x_dir}, {x_scale}), y={spec['y']['key']} ({y_dir})")
    print(f"Candidate: x={x}, y={y}", end="")
    if rep4 is not None:
        print(f", rep4={rep4}", end="")
    if nuc90 is not None:
        print(f", nuc90={nuc90}", end="")
    print()

    gate_errs = check_gates(gates, rep4, nuc90)
    if gate_errs:
        for err in gate_errs:
            print(f"REJECT   : {err}")
        return 1

    if "rep4_max" in gates and rep4 is None:
        print(f"NOTE     : --rep4 not supplied; PR submission requires verified rep4 <= {gates['rep4_max']}.")
    if "nuc90_min" in gates and nuc90 is None:
        print(f"NOTE     : --nuc90 not supplied; PR submission requires verified nuc90 >= {gates['nuc90_min']}.")

    dominated_by = [
        a
        for a in active
        if dominates(a["x"], a["y"], x, y, x_dir, y_dir)
        or equal_point(a["x"], a["y"], x, y)
    ]
    if dominated_by:
        blockers = ", ".join(f"{a['id']} ({a['x']}, {a['y']})" for a in dominated_by)
        print(f"REJECT   : Candidate does NOT push the {frontier_name} frontier.")
        print(f"           Dominated or tied by: {blockers}")
        return 1

    # Check against the piecewise-linear interpolation of the active curve
    y_interp, left, right = interpolate_frontier(active, x, x_scale)
    if y_interp is not None:
        delta = (y - y_interp) if y_dir == "max" else (y_interp - y)
        pct = (delta / max(abs(y_interp), EPS)) * 100.0
        seg = f"{left['id']} ({left['x']}, {left['y']}) -> {right['id']} ({right['x']}, {right['y']})"
        print(f"Interp   : y_interp({x}) = {y_interp:.2f} along [{seg}]")
        if not is_strictly_better(y, y_interp, y_dir):
            print(
                f"REJECT   : Candidate lies on or below the interpolated frontier "
                f"(margin {delta:+.2f}, {pct:+.2f}%)."
            )
            return 1
        print(f"Margin   : +{delta:.2f} (+{pct:.2f}%) strictly beyond the interpolated curve!")

    displaced = [a for a in active if dominates(x, y, a["x"], a["y"], x_dir, y_dir)]
    print(f"ACCEPT   : 🍪 COOKIE EARNED — Candidate pushes beyond the {frontier_name} frontier!")
    print("           Eligible for immediate [UNVERIFIED SOTA] listing (Modded-NanoGPT style)")
    print("           pending independent 1x NVIDIA B300 reproduction.")
    if not active:
        print("           Claims the first verified anchor on an open frontier.")
    elif displaced:
        moved = ", ".join(f"{a['id']} ({a['x']}, {a['y']})" for a in displaced)
        print(f"           Strictly dominates and archives: {moved}")
    elif y_interp is None:
        print("           Extends the frontier into an unclaimed outer operating regime.")
    return 0


def list_frontiers(ledger: dict[str, Any]) -> None:
    print(f"{ledger['benchmark']} ({ledger['target_model']} · {ledger['hardware']})\n")
    for fname, spec in ledger["frontiers"].items():
        x_spec, y_spec = spec["x"], spec["y"]
        n_act = len(spec.get("active", []))
        n_unv = len(spec.get("unverified", []))
        n_dom = len(spec.get("dominated", []))
        n_fail = len(spec.get("failed", []))
        print(f"- {fname}: {spec['title']}")
        print(
            f"    x = {x_spec['key']} ({x_spec['direction']}, {x_spec.get('scale', 'linear')}), "
            f"y = {y_spec['key']} ({y_spec['direction']})"
        )
        print(
            f"    verified SOTA: {n_act} | unverified SOTA: {n_unv} | "
            f"dominated: {n_dom} | failed/OOM: {n_fail}"
        )
        for a in spec.get("active", []):
            print(f"      [VERIFIED]   {a['id']:22s}  x={a['x']:<8}  y={a['y']:<8}  ({a['label']})")
        for u in spec.get("unverified", []):
            print(f"      [UNVERIFIED] {u['id']:22s}  x={u['x']:<8}  y={u['y']:<8}  ({u['label']})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate or test submissions against the Llama 8B Inference Pareto Benchmark."
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=DEFAULT_LEDGER,
        help="Path to frontiers.json (default: benchmarks/frontiers.json)",
    )
    parser.add_argument("--validate", action="store_true", help="Validate ledger integrity and Pareto monotonicity.")
    parser.add_argument("--list", action="store_true", help="List all frontiers, active SOTA, and unverified SOTA.")
    parser.add_argument("--frontier", type=str, help="Frontier key to test a candidate point against.")
    parser.add_argument("--x", type=float, help="Candidate x-axis coordinate.")
    parser.add_argument("--y", type=float, help="Candidate y-axis coordinate.")
    parser.add_argument("--rep4", type=float, default=None, help="Measured 4-gram repetition rate.")
    parser.add_argument("--nuc90", type=float, default=None, help="Measured BF16 top-90% nucleus probability mass.")
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Also test against pending [UNVERIFIED SOTA] entries.",
    )
    args = parser.parse_args()

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))

    if args.list:
        list_frontiers(ledger)
        return 0

    if args.validate:
        errors = validate_ledger(ledger)
        if errors:
            print("LEDGER VALIDATION FAILED:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        total_active = sum(len(s.get("active", [])) for s in ledger["frontiers"].values())
        total_unv = sum(len(s.get("unverified", [])) for s in ledger["frontiers"].values())
        total_dom = sum(len(s.get("dominated", [])) for s in ledger["frontiers"].values())
        total_fail = sum(len(s.get("failed", [])) for s in ledger["frontiers"].values())
        print(
            f"OK: {len(ledger['frontiers'])} frontiers valid "
            f"({total_active} verified SOTA, {total_unv} unverified SOTA, "
            f"{total_dom} dominated, {total_fail} failed/OOM)."
        )
        return 0

    if args.frontier is not None:
        if args.x is None or args.y is None:
            parser.error("--frontier requires both --x and --y.")
        return evaluate_candidate(
            ledger,
            args.frontier,
            args.x,
            args.y,
            args.rep4,
            args.nuc90,
            include_unverified=args.include_unverified,
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
