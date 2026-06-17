"""Work-precision plots (RFC P1, §4.4-4.6).

One panel per (problem, variant, dim cell); entries are series. Warm medians
are the headline (solid, filled markers); cold medians co-published (dotted,
hollow) — RFC §4.6. Named accuracy levels L1/L2/L3 are vertical guides, read
off the curves never targeted. Floor-limited cells (Fock truncation, RFC
§4.4.4) shade the unreachable-accuracy region instead of hiding the cell.

For Fock-sweep problems a second figure plots the achieved-error floor vs
cutoff N (truncation convergence) — the physical check that the model error
falls with N until it meets the float64 ceiling.

Usage: uv run python analysis/plot_wp.py [--season 2026.pilot] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from analysis.wp import (
    WPCurve,
    build_curves,
    curves_to_jsonable,
    floor_of,
    load_season,
)
from harness.protocol_config import load_protocol

# Color by library (cpu/cuda variants share a hue); marker per entry.
ENTRY_STYLE = {
    "qutip-cpu": {"color": "#1f77b4", "marker": "o"},
    "qutip_jax-cpu": {"color": "#9467bd", "marker": "D"},
    "qutip_jax-cuda": {"color": "#9467bd", "marker": "D"},
    "dynamiqs-cpu": {"color": "#d62728", "marker": "s"},
    "dynamiqs-cuda": {"color": "#d62728", "marker": "s"},
    "quantumtoolbox_jl-cpu": {"color": "#2ca02c", "marker": "^"},
    "quantumtoolbox_jl-cuda": {"color": "#2ca02c", "marker": "^"},
    "cudaq-cuda": {"color": "#ff7f0e", "marker": "v"},
}
_FALLBACK = {"color": "gray", "marker": "x"}

ERR_FLOOR, ERR_CEIL = 1e-15, 2.0  # x-axis clamp (achieved error)


def style(entry: str) -> dict:
    return ENTRY_STYLE.get(entry, _FALLBACK)


def _panels(curves: list[WPCurve]) -> list[tuple]:
    return sorted({(c.problem, c.variant, tuple(sorted(c.dim_cell.items()))) for c in curves})


def plot_work_precision(
    curves: list[WPCurve], levels: dict[str, float], out_png: Path, note: str
) -> None:
    panels = _panels(curves)
    ncol = min(3, len(panels))
    nrow = (len(panels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.8 * nrow), squeeze=False)
    flat_axes = [ax for row in axes for ax in row]

    for ax, (problem, variant, dims) in zip(flat_axes, panels, strict=False):
        dim_cell = dict(dims)
        group = sorted(
            (
                c
                for c in curves
                if (c.problem, c.variant, tuple(sorted(c.dim_cell.items())))
                == (problem, variant, dims)
            ),
            key=lambda c: c.entry,
        )
        for curve in group:
            st = style(curve.entry)
            err = [min(max(p.error, ERR_FLOOR), ERR_CEIL) for p in curve.points]
            warm = [p.warm_median_s for p in curve.points]
            # 95% bootstrap CI on the warm median as asymmetric y-error bars.
            ylo = [max(p.warm_median_s - p.warm_ci[0], 0.0) for p in curve.points]
            yhi = [max(p.warm_ci[1] - p.warm_median_s, 0.0) for p in curve.points]
            ax.errorbar(
                err,
                warm,
                yerr=[ylo, yhi],
                linestyle="-",
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=st["color"],
                capsize=2,
                elinewidth=0.8,
                label=curve.entry,
            )
            ax.plot(
                err,
                [p.cold_median_s for p in curve.points],
                linestyle=":",
                alpha=0.5,
                color=st["color"],
                marker=st["marker"],
                markerfacecolor="none",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        for name, level in levels.items():
            ax.axvline(level, color="0.75", lw=0.8, zorder=0)
            ax.annotate(
                name,
                xy=(level, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(2, -10),
                textcoords="offset points",
                fontsize=8,
                color="0.45",
            )

        floor, is_truncation = floor_of(group)
        if floor is not None and is_truncation:
            ax.axvspan(ERR_FLOOR, floor, color="orange", alpha=0.12, zorder=0)
            ax.annotate(
                f"truncation floor {floor:.1e}\n(model error; not solver, RFC §4.4.4)",
                xy=(floor, 0.04),
                xycoords=("data", "axes fraction"),
                xytext=(5, 0),
                textcoords="offset points",
                fontsize=7,
                color="darkorange",
            )

        dims_label = ", ".join(f"{k}={v}" for k, v in dim_cell.items()) or "dim fixed"
        ax.set_title(f"{problem} ({variant}; {dims_label})", fontsize=10)
        ax.set_xlabel("achieved error ε  (normalized RMSE, max over observables)")
        ax.set_xlim(ERR_CEIL, ERR_FLOOR)  # inverted: accuracy improves to the right
        ax.grid(True, which="both", alpha=0.25)
    for ax in flat_axes[len(panels) :]:
        ax.set_visible(False)
    for r in range(nrow):
        axes[r][0].set_ylabel("solve wall time [s]")

    handles = [
        Line2D([], [], color=style(e)["color"], marker=style(e)["marker"], label=e)
        for e in sorted({c.entry for c in curves})
    ]
    handles += [
        Line2D([], [], color="0.3", ls="-", marker="", label="warm median"),
        Line2D([], [], color="0.3", ls=":", marker="", label="cold median"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(6, len(handles)),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(f"LindBench work-precision — {note}", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    print(f"[write] {out_png}")


def plot_truncation_convergence(curves: list[WPCurve], out_png: Path, note: str) -> None:
    """Achieved-error floor vs Fock cutoff N at the tightest tolerance, per
    (problem, entry). The floor should fall with N until the float64 ceiling."""
    sweeps: dict[tuple[str, str], dict[int, float]] = {}
    for c in curves:
        if list(c.dim_cell) != ["N"]:
            continue
        tight = min(c.points, key=lambda p: p.rtol)  # tightest-tolerance point
        sweeps.setdefault((c.problem, c.entry), {})[c.dim_cell["N"]] = tight.error
    if not sweeps:
        return
    problems = sorted({p for p, _ in sweeps})
    fig, axes = plt.subplots(1, len(problems), figsize=(6.2 * len(problems), 4.8), squeeze=False)
    for ax, problem in zip(axes[0], problems, strict=True):
        for (prob, entry), byN in sorted(sweeps.items()):
            if prob != problem:
                continue
            st = style(entry)
            Ns = sorted(byN)
            ax.loglog(
                Ns,
                [max(byN[n], ERR_FLOOR) for n in Ns],
                label=entry,
                markerfacecolor=st["color"],
                **st,
            )
        ax.set_title(f"{problem}: truncation convergence (tightest tol)", fontsize=10)
        ax.set_xlabel("Fock cutoff N")
        ax.set_ylabel("achieved error ε at tightest tolerance")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"LindBench truncation convergence — {note}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    print(f"[write] {out_png}")


def plot_hardware_axis(curves: list[WPCurve], out_png: Path, note: str) -> None:
    """Warm solve time vs Fock cutoff N, both tiers per library, at the
    tightest tolerance (identical software + accuracy, different hardware).
    Datacenter (T-D) solid, consumer (T-C) dashed; the gap is the FP64 axis."""
    sweeps: dict[tuple[str, str, str], dict[int, tuple[float, float, float]]] = {}
    for c in curves:
        if list(c.dim_cell) != ["N"]:
            continue
        p = c.tightest()
        sweeps.setdefault((c.problem, c.entry, c.tier), {})[c.dim_cell["N"]] = (
            p.warm_median_s,
            p.warm_ci[0],
            p.warm_ci[1],
        )
    if not sweeps:
        return
    problems = sorted({p for p, _, _ in sweeps})
    tiers = sorted({t for _, _, t in sweeps})
    fast = "T-D" if "T-D" in tiers else tiers[-1]  # solid = datacenter
    fig, axes = plt.subplots(1, len(problems), figsize=(6.5 * len(problems), 5.0), squeeze=False)
    for ax, problem in zip(axes[0], problems, strict=True):
        for (prob, entry, tier), byN in sorted(sweeps.items()):
            if prob != problem:
                continue
            st = style(entry)
            Ns = sorted(byN)
            med = [byN[n][0] for n in Ns]
            ylo = [max(byN[n][0] - byN[n][1], 0.0) for n in Ns]
            yhi = [max(byN[n][2] - byN[n][0], 0.0) for n in Ns]
            ax.errorbar(
                Ns,
                med,
                yerr=[ylo, yhi],
                linestyle="-" if tier == fast else "--",
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=st["color"] if tier == fast else "none",
                alpha=1.0 if tier == fast else 0.6,
                capsize=2,
                elinewidth=0.8,
                label=f"{entry} [{tier}]",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{problem}: warm solve time vs cutoff (tightest tol)", fontsize=10)
        ax.set_xlabel("Fock cutoff N")
        ax.set_ylabel("warm solve wall time [s]")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(
        f"LindBench hardware axis — {note}  (solid={fast} datacenter, dashed=consumer; "
        "gap widens with FP64 work)",
        fontsize=11,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    print(f"[write] {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--season", default="2026.pilot")
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args()

    records = load_season(args.results_dir, args.season)
    curves = build_curves(records)
    if not curves:
        print(f"no curves in {args.results_dir}/{args.season}")
        return 1
    plot_dir = args.results_dir / args.season / "plots"
    out_json = plot_dir / f"wp_{args.season}.curves.json"
    tiers = sorted({c.tier for c in curves})
    first = plot_dir / f"wp_{args.season}_{tiers[0]}.png"
    if first.exists() and not args.force:
        print(f"{first} exists; pass --force to regenerate")
        return 1

    levels = load_protocol().accuracy_levels
    # Non-official unless every cell is a closed/open submission (RFC §6.2): the
    # division marks shakedown data, independent of tier naming.
    divisions = {c.division for c in curves}
    dev = (
        bool(divisions - {"closed", "open"})
        or args.season.startswith("dev")
        or any(t.endswith("-dev") for t in tiers)
    )
    # One work-precision + truncation figure per tier (RFC §4.6 keeps warm and
    # cold co-published; mixing tiers in one panel would quadruple the lines).
    for tier in tiers:
        tier_curves = [c for c in curves if c.tier == tier]
        note = f"season={args.season}, tier={tier}, {sum(len(c.points) for c in tier_curves)} cells"
        if dev:
            note += " — DEV, not official"
        plot_work_precision(tier_curves, levels, plot_dir / f"wp_{args.season}_{tier}.png", note)
        plot_truncation_convergence(
            tier_curves, plot_dir / f"truncation_{args.season}_{tier}.png", note
        )
    # One cross-tier hardware-axis figure (the consumer-vs-datacenter signal).
    if len(tiers) >= 2:
        plot_hardware_axis(
            curves, plot_dir / f"hardware_{args.season}.png", f"season={args.season}"
        )
    out_json.write_text(json.dumps(curves_to_jsonable(curves), indent=2))
    print(f"[write] {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
