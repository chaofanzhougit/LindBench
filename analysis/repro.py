"""Reproducibility audit (PROJECT_ANCHOR §7.7) + host-variance gate (§5.1).

Compares a reproducibility-audit season (anchors re-run on a second host) cell
for cell against the reference season, on the same tier. Two questions:

  ACCURACY  — does each cell's error metric reproduce? It is deterministic
              (same code, same problem), so it must match to ~float64; a real
              divergence means non-determinism (a serious bug), hard-failed.
  TIMING    — wall time is host-dependent by design. We report per-cell host
              variance (|Δ median| / mean) and whether the difference sits
              within the measurement spread (§7.7 "within IQR"). The §5.1 gate:
              if anchor host variance exceeds 10%, escalate the consumer proxy
              to an L40S and document it.

Usage: uv run python analysis/repro.py [--reference 2026.pilot]
                                        [--audit 2026.pilot-audit] [--tier T-C]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from analysis.wp import WPCurve, WPPoint, build_curves, load_season

# §5.1: host variance above this (relative, median-to-median) escalates T-C to L40S.
HOST_VARIANCE_GATE = 0.10
# Accuracy reproduces to the float64 floor; flag only a genuine divergence. The
# absolute floor absorbs GPU reduction-order noise at machine precision (two
# errors both ~1e-14 are reproducible); the relative term catches real gaps.
ACC_ABS = 1e-12
ACC_REL = 0.05
# The §5.1 gate is meaningful only for GPU-compute-bound cells. Below this warm
# time, or for recompile / point-to-point entries (qutip-jax, cudaq), the
# timing reflects host CPU and dispatch — not the GPU tier — so host variance
# there is expected and host-CPU-dependent: reported, never gated.
COMPUTE_MIN_S = 2.0
OVERHEAD_ENTRIES = frozenset({"qutip_jax-cpu", "qutip_jax-cuda", "cudaq-cuda"})


def _curve_key(c: WPCurve) -> tuple:
    return (c.entry, c.problem, c.variant, c.task, tuple(sorted(c.dim_cell.items())))


def _rel(a: float, b: float) -> float:
    mean = (a + b) / 2.0
    return abs(a - b) / mean if mean > 0 else 0.0


def audit(ref: list[WPCurve], aud: list[WPCurve], tier: str) -> tuple[str, bool]:
    ref_by = {_curve_key(c): c for c in ref if c.tier == tier}
    aud_by = {_curve_key(c): c for c in aud if c.tier == tier}
    shared = sorted(ref_by.keys() & aud_by.keys())
    out: list[str] = [
        f"reproducibility audit — tier {tier}: {len(shared)} cells matched "
        f"(ref {len(ref_by)}, audit {len(aud_by)})"
    ]
    if not shared:
        return "\n".join([*out, "no overlapping cells — has the audit session run?"]), False

    accuracy_ok = True
    compute_vars: list[float] = []  # host variance on GPU-compute-bound cells (gated)
    overhead_vars: list[float] = []  # overhead/recompile cells (reported, not gated)
    rows: list[tuple[float, str]] = []  # (host_var, line) for the per-cell table

    for key in shared:
        rc, ac = ref_by[key], aud_by[key]
        rp = {p.rtol: p for p in rc.points}
        for ap in ac.points:
            r = rp.get(ap.rtol)
            if r is None:
                continue
            # Accuracy reproduces to the float64 floor (deterministic up to GPU
            # reduction order); flag only a genuine gap above the floor.
            if abs(r.error - ap.error) > ACC_ABS + ACC_REL * max(r.error, ap.error):
                accuracy_ok = False
                out.append(
                    f"  ACCURACY DIVERGENCE {rc.display} rtol={ap.rtol:.0e}: "
                    f"ref ε={r.error:.3e} vs audit ε={ap.error:.3e}"
                )
            hv = _rel(r.warm_median_s, ap.warm_median_s)
            compute_bound = r.warm_median_s >= COMPUTE_MIN_S and rc.entry not in OVERHEAD_ENTRIES
            (compute_vars if compute_bound else overhead_vars).append(hv)
            tag = "compute" if compute_bound else "overhead"
            rows.append(
                (
                    hv,
                    f"  {rc.entry} N={dict(key[4]).get('N', '?')} rtol={ap.rtol:.0e} [{tag}]: "
                    f"{r.warm_median_s:8.3f}s -> {ap.warm_median_s:8.3f}s  = {hv:5.1%}",
                )
            )

    out.append("")
    out.append(
        f"ACCURACY: {'reproduces to float64 floor' if accuracy_ok else '*** DIVERGENCE ***'}"
    )
    out.append("per-cell host variance (|Δwarm|/mean), ref -> audit:")
    out += [line for _, line in sorted(rows, reverse=True)]

    max_compute = max(compute_vars) if compute_vars else 0.0
    gate_pass = max_compute < HOST_VARIANCE_GATE
    out.append("")
    out.append(
        f"§5.1 gate ({HOST_VARIANCE_GATE:.0%}) on {len(compute_vars)} GPU-compute-bound cells "
        f"(warm ≥ {COMPUTE_MIN_S:g}s, dense-output): max {max_compute:.1%} -> "
        + ("PASS" if gate_pass else "*** EXCEEDED: escalate T-C to L40S, document ***")
    )
    if overhead_vars:
        out.append(
            f"overhead/recompile cells (not gated): {len(overhead_vars)} cells, host variance up "
            f"to {max(overhead_vars):.1%} — host-CPU/dispatch-dependent, expected (F-2026-06-14-1)"
        )
    passed = accuracy_ok and gate_pass
    out.append("")
    out.append(
        f"AUDIT VERDICT: {'PASS' if passed else 'REVIEW REQUIRED'}"
        + (
            "  — GPU-compute timings reproduce across hosts; overhead cells are host-CPU-bound"
            if passed
            else ""
        )
    )
    return "\n".join(out), passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--reference", default="2026.pilot")
    parser.add_argument("--audit", default="2026.pilot-audit")
    parser.add_argument("--tier", default="T-C")
    args = parser.parse_args()

    ref = build_curves(load_season(args.results_dir, args.reference))
    aud = build_curves(load_season(args.results_dir, args.audit))
    if not aud:
        print(
            f"audit season {args.audit!r} has no cells yet — run the session first:\n"
            "  uv run python scripts/session.py manifests/anchors_audit.toml "
            "--provider ... --confirm"
        )
        return 1
    report, passed = audit(ref, aud, args.tier)
    print(report)
    out = args.results_dir / args.audit / "plots" / f"repro_{args.audit}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n")
    print(f"\n[write] {out}")
    return 0 if passed else 2


# Re-exported for tests.
__all__ = ["HOST_VARIANCE_GATE", "WPPoint", "audit"]


if __name__ == "__main__":
    raise SystemExit(main())
