"""Consistency scrutiny of a result season (RFC P1, §4.4).

Turns work-precision curves into a textual audit: per (problem, dim) it
reports truncation/floor-limited cells and the cross-library agreement on the
floor (a physical-consistency check — independent libraries must agree on a
model-error floor), the fastest entry at each accuracy level (read off the
curves, never targeted), cold/warm compile ratios, and tolerance-insensitive
entries (curves that do not respond to the swept tolerance — a solver-quality
flag, e.g. qutip-jax F-2026-06-14-1).

Nothing here is a verdict; it is the operator's pre-publication sanity pass.

Usage: uv run python analysis/scrutiny.py [--season 2026.pilot]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from analysis.wp import (
    FLAT_RANGE,
    TRUNCATION_FLOOR_MIN,
    WPCurve,
    build_curves,
    floor_of,
    load_season,
    min_error,
)
from harness.protocol_config import load_protocol

# Per-entry checkpoint mechanism (mirrors each adapter's declared capability,
# RFC §4.2 / F-2026-06-15-1). Forward runs also carry it in the cell's
# solver_stats; this map annotates seasons recorded before that field existed.
CHECKPOINT_MECHANISM = {
    "qutip-cpu": "interpolation",
    "dynamiqs-cpu": "dense_output",
    "dynamiqs-cuda": "dense_output",
    "qutip_jax-cpu": "point_to_point",
    "qutip_jax-cuda": "point_to_point",
    "quantumtoolbox_jl-cpu": "dense_output",
    "quantumtoolbox_jl-cuda": "dense_output",
    "cudaq-cuda": "point_to_point",
}


@dataclass(frozen=True)
class PanelKey:
    problem: str
    variant: str
    dims: tuple[tuple[str, int], ...]
    tier: str

    def label(self) -> str:
        d = ", ".join(f"{k}={v}" for k, v in self.dims) or "fixed"
        return f"{self.problem}/{self.variant} [{d}] @ {self.tier}"


def _panel_key(c: WPCurve) -> PanelKey:
    return PanelKey(c.problem, c.variant, tuple(sorted(c.dim_cell.items())), c.tier)


def _point_to_level(curve: WPCurve, level: float):
    """Cheapest point (by warm median) that reaches error <= level, or None."""
    achieving = [p for p in curve.points if p.error <= level]
    return min(achieving, key=lambda p: p.warm_median_s) if achieving else None


def _disjoint(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """True if two CIs do not overlap (a statistically distinguishable gap)."""
    return a[1] < b[0] or b[1] < a[0]


def report(curves: list[WPCurve], levels: dict[str, float]) -> str:
    panels: dict[PanelKey, list[WPCurve]] = {}
    for c in curves:
        panels.setdefault(_panel_key(c), []).append(c)

    out: list[str] = []
    for key in sorted(panels, key=lambda k: (k.problem, tuple(k.dims), k.tier)):
        group = sorted(panels[key], key=lambda c: c.entry)
        out.append(f"\n=== {key.label()}  ({len(group)} entries)")

        # Floor analysis: is the cell solver-limited or floor-limited?
        floor, is_truncation = floor_of(group)
        if floor is not None:
            kind = "TRUNCATION" if is_truncation else "float64"
            spread = max(min_error(c) for c in group) / floor
            out.append(
                f"  floor-limited ({kind}): floor={floor:.3e}; "
                f"cross-library spread {spread:.2f}x "
                f"({'AGREE' if spread < 1.05 else 'DISAGREE — investigate'})"
            )
            if is_truncation:
                unreachable = [n for n, lv in sorted(levels.items()) if lv < floor]
                out.append(
                    f"    -> truncation-invalid at/below {floor:.1e}; "
                    f"levels unreachable: {unreachable or 'none'}"
                )
        else:
            best = min(min_error(c) for c in group)
            out.append(f"  solver-limited: best error {best:.3e} (float64 regime)")

        # Per-level leader (warm), read off the curves, with a 95% bootstrap CI
        # and whether the lead is statistically distinguishable from runner-up.
        for name, lv in sorted(levels.items(), key=lambda kv: -kv[1]):
            reached = [(c.entry, p) for c in group if (p := _point_to_level(c, lv)) is not None]
            if not reached:
                out.append(f"  {name} ({lv:.0e}): unreached by all entries")
                continue
            reached.sort(key=lambda ep: ep[1].warm_median_s)
            leader, lp = reached[0]
            verdict = ""
            if len(reached) > 1:
                runner, rp = reached[1]
                verdict = (
                    "  (distinguishable from runner-up)"
                    if _disjoint(lp.warm_ci, rp.warm_ci)
                    else f"  (NOT distinguishable from {runner}: CIs overlap)"
                )
            others = ", ".join(f"{e}={p.warm_median_s:.3g}s" for e, p in reached[1:])
            out.append(
                f"  {name} ({lv:.0e}): leader {leader} {lp.warm_median_s:.3g}s "
                f"[95% CI {lp.warm_ci[0]:.3g}-{lp.warm_ci[1]:.3g}]{verdict}"
                + (f"  | {others}" if others else "")
            )

        # Per-entry flags.
        best_warm = min((p.warm_median_s for c in group for p in c.points), default=float("inf"))
        # Error each entry achieves at the LOOSEST swept tolerance, and the
        # panel median there — an entry far below the median is over-solving
        # (ignoring the loose tolerance), the qutip-jax signature.
        loosest = {c.entry: max(c.points, key=lambda p: p.rtol).error for c in group}
        med_loose = sorted(loosest.values())[len(loosest) // 2]
        for c in group:
            cold = max((p.cold_median_s for p in c.points), default=0.0)
            warm = max((p.warm_median_s for p in c.points), default=0.0)
            ratio = (warm / cold) if cold else 0.0
            flags = []
            if med_loose > 0 and loosest[c.entry] < 0.01 * med_loose:
                flags.append(
                    f"OVER-SOLVES at loose tol (err {loosest[c.entry]:.1e} vs "
                    f"panel median {med_loose:.1e} — ignores requested tolerance)"
                )
            # Weak caching only when warm fails to shed cold's cost AND the
            # entry is a genuine slow outlier (a large solve legitimately keeps
            # warm/cold high without any caching failure).
            if ratio > 0.5 and warm > 5 * best_warm:
                flags.append(f"WEAK warm caching (warm {warm:.2g}s ≈ cold {cold:.2g}s)")
            mech = CHECKPOINT_MECHANISM.get(c.entry)
            if mech == "point_to_point":
                flags.append("point_to_point (timing scales with checkpoint grid, RFC §4.2)")
            if flags:
                out.append(f"    [{c.entry}] " + "; ".join(flags))
    return "\n".join(out)


def hardware_axis(curves: list[WPCurve]) -> str:
    """Cross-tier warm-time ratio per (problem, dim, entry) at the tightest
    tolerance (P2 hardware axis): identical software, identical accuracy,
    different tier — the consumer-vs-datacenter signal vendors don't publish."""
    by_cell: dict[tuple, dict[str, WPCurve]] = {}
    for c in curves:
        cell = (c.problem, c.variant, tuple(sorted(c.dim_cell.items())), c.entry)
        by_cell.setdefault(cell, {})[c.tier] = c
    tiers = sorted({c.tier for c in curves})
    if len(tiers) < 2:
        return ""
    fast, slow = "T-D", "T-C"  # datacenter vs consumer (RFC §4.5)
    if not ({fast, slow} <= set(tiers)):
        fast, slow = tiers[-1], tiers[0]
    out = [f"\n=== HARDWARE AXIS: {slow} -> {fast} warm speedup (tightest tol, same accuracy)"]
    rows: dict[str, list[tuple[int, float, float, float]]] = {}
    for (problem, _variant, dims, entry), per_tier in by_cell.items():
        if fast not in per_tier or slow not in per_tier:
            continue
        n = dict(dims).get("N", 0)
        tf, ts = per_tier[fast].tightest(), per_tier[slow].tightest()
        if tf.warm_median_s <= 0:
            continue
        rows.setdefault(f"{problem} {entry}", []).append(
            (n, ts.warm_median_s, tf.warm_median_s, ts.warm_median_s / tf.warm_median_s)
        )
    for label in sorted(rows):
        for n, s, f, ratio in sorted(rows[label]):
            ncol = f"N={n}" if n else "dim fixed"
            out.append(f"  {label:28} {ncol:>9}: {s:8.2f}s -> {f:7.2f}s  = {ratio:5.1f}x")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--season", default="2026.pilot")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    records = load_season(args.results_dir, args.season)
    curves = build_curves(records)
    if not curves:
        print(f"no curves in {args.results_dir}/{args.season}")
        return 1
    levels = load_protocol().accuracy_levels
    divisions = sorted({c.division for c in curves})
    official = divisions == ["closed"] or divisions == ["open"] or divisions == ["closed", "open"]
    banner = (
        "OFFICIAL season"
        if official
        else f"*** NOT OFFICIAL — division={'/'.join(divisions)} "
        "(dev shakedown: anchor-only, partial ladder, single host; not for publication claims) ***"
    )
    stats = load_protocol().statistics
    header = (
        f"LindBench consistency scrutiny — season {args.season}, "
        f"{len(records)} cells, {len(curves)} curves\n{banner}\n"
        f"flat-range threshold {FLAT_RANGE:g}x; truncation floor cutoff {TRUNCATION_FLOOR_MIN:g}\n"
        f"CIs: {stats.confidence:.0%} percentile bootstrap. Variance taxonomy — warm CI = "
        "within-process precision; cold CI = cross-process (JIT-inclusive); cross-host "
        "reproducibility is the §7.7 audit."
    )
    text = header + "\n" + report(curves, levels) + "\n" + hardware_axis(curves) + "\n"
    print(text)
    out = args.out or args.results_dir / args.season / "plots" / f"scrutiny_{args.season}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
