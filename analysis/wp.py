"""Work-precision curve assembly from result cells (RFC §4.4.5, P1).

A curve is the set of (achieved error, time) points swept over the tolerance
ladder for one (entry, problem, variant, cell, task). Cells without an error
metric (no ground truth yet) are excluded; nothing is interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harness.protocol_config import load_protocol
from harness.results_io import load_cell
from harness.schema import CellRecord
from harness.stats import bootstrap_median_ci


@dataclass(frozen=True)
class WPPoint:
    rtol: float
    error: float
    warm_median_s: float
    warm_iqr_s: float
    cold_median_s: float
    overhead_median_s: float
    n_warm: int
    n_cold: int
    thermal_flag: bool
    # Percentile-bootstrap CIs on the medians (RFC §4.6): warm CI is
    # within-process precision, cold CI is cross-process variance.
    warm_ci: tuple[float, float] = (float("nan"), float("nan"))
    cold_ci: tuple[float, float] = (float("nan"), float("nan"))


@dataclass(frozen=True)
class WPCurve:
    entry: str
    problem: str
    variant: str
    task: str
    dim_cell: dict[str, int]
    tier: str
    division: str
    points: tuple[WPPoint, ...]  # sorted loose -> tight tolerance

    @property
    def key(self) -> str:
        dims = "-".join(f"{k}{v}" for k, v in sorted(self.dim_cell.items())) or "fixed"
        return f"{self.problem}/{self.variant}/{dims}/{self.task}/{self.entry}@{self.tier}"

    @property
    def display(self) -> str:
        """Entry label disambiguated by tier (a season may hold both)."""
        return f"{self.entry} [{self.tier}]"

    def tightest(self) -> WPPoint:
        return min(self.points, key=lambda p: p.rtol)


def load_season(results_dir: Path, season: str) -> list[CellRecord]:
    """All result cells under a season. Non-cell artifacts (telemetry logs,
    host fingerprints, plot sidecars) live in their own subdirs and are
    skipped — only per-entry cell JSON is a CellRecord."""
    season_dir = results_dir / season
    if not season_dir.exists():
        return []
    skip_dirs = {"telemetry", "plots"}
    return [
        load_cell(p)
        for p in sorted(season_dir.rglob("*.json"))
        if not (skip_dirs & set(p.relative_to(season_dir).parts))
    ]


def build_curves(records: list[CellRecord]) -> list[WPCurve]:
    stats = load_protocol().statistics
    ci_kw = {
        "confidence": stats.confidence,
        "resamples": stats.bootstrap_resamples,
        "seed": stats.bootstrap_seed,
    }
    groups: dict[tuple, list[CellRecord]] = {}
    for record in records:
        if record.error_metric_value is None:
            continue
        key = (
            record.entry,
            record.problem,
            record.variant,
            record.task,
            tuple(sorted(record.dim_cell.items())),
            record.tier,
            record.division,
        )
        groups.setdefault(key, []).append(record)

    curves: list[WPCurve] = []
    for (entry, problem, variant, task, dims, tier, division), cells in sorted(groups.items()):
        cells.sort(key=lambda r: -r.tolerance.get("rtol", 0.0))
        points = tuple(
            WPPoint(
                rtol=c.tolerance.get("rtol", 0.0),
                error=float(c.error_metric_value or 0.0),
                warm_median_s=c.warm_median_s,
                warm_iqr_s=c.warm_iqr_s,
                cold_median_s=c.cold_median_s,
                overhead_median_s=c.overhead_median_s,
                n_warm=c.n_warm,
                n_cold=c.n_cold,
                thermal_flag=c.thermal_flag,
                warm_ci=bootstrap_median_ci(c.audit.warm_raw_s, **ci_kw),
                cold_ci=bootstrap_median_ci(c.audit.cold_raw_s, **ci_kw),
            )
            for c in cells
        )
        curves.append(
            WPCurve(
                entry=entry,
                problem=problem,
                variant=variant,
                task=task,
                dim_cell=dict(dims),
                tier=tier,
                division=division,
                points=points,
            )
        )
    return curves


# A cell is "floor-limited" (truncation or float64 ceiling) when even the most
# tolerance-responsive entry barely moves over the swept ladder; a floor well
# above the float64 ceiling is a model (Fock-truncation) error (RFC §4.4.4).
FLAT_RANGE = 30.0
TRUNCATION_FLOOR_MIN = 1e-12


def err_range(curve: WPCurve) -> float:
    errs = [p.error for p in curve.points if p.error > 0]
    return (max(errs) / min(errs)) if errs else 1.0


def min_error(curve: WPCurve) -> float:
    return min((p.error for p in curve.points if p.error > 0), default=float("nan"))


def floor_of(curves: list[WPCurve]) -> tuple[float | None, bool]:
    """(floor, is_truncation) for a panel of same-cell curves, or (None, False)
    when solver-limited. Floor-limited = no entry's error responds to the swept
    tolerance; truncation = that shared floor sits above the float64 ceiling."""
    if not curves:
        return None, False
    if max(err_range(c) for c in curves) >= FLAT_RANGE:
        return None, False
    floor = min(min_error(c) for c in curves)
    return floor, floor > TRUNCATION_FLOOR_MIN


def curves_to_jsonable(curves: list[WPCurve]) -> list[dict]:
    return [
        {
            "entry": c.entry,
            "problem": c.problem,
            "variant": c.variant,
            "task": c.task,
            "dim_cell": c.dim_cell,
            "tier": c.tier,
            "division": c.division,
            "points": [vars(p) for p in c.points],
        }
        for c in curves
    ]
