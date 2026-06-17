"""Repeat statistics and run-hygiene policies (RFC §4.6, PROJECT_ANCHOR §7.5).

Median/IQR uses linear-interpolation quantiles (numpy default); that choice is
part of the protocol and pinned by tests. Repeat counts and thermal-discard
policy come from protocol.toml, never from literals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from harness.protocol_config import RepeatPolicy


@dataclass(frozen=True)
class Summary:
    n: int
    median: float
    q1: float
    q3: float

    @property
    def iqr(self) -> float:
        return self.q3 - self.q1


def summarize(samples: Sequence[float]) -> Summary:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"need a non-empty 1-d sample array, got shape {x.shape}")
    q1, med, q3 = (float(q) for q in np.quantile(x, [0.25, 0.5, 0.75], method="linear"))
    return Summary(n=int(x.size), median=med, q1=q1, q3=q3)


def bootstrap_median_ci(
    samples: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Distribution-free (percentile-bootstrap) confidence interval for the
    median (RFC §4.6). Deterministic given `seed`, so reported CIs are
    reproducible. n == 1 returns a degenerate CI at the point itself (one
    repeat carries no spread — honest, not zero-width by fiat); n == 0 -> NaN.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return (float("nan"), float("nan"))
    if x.size == 1:
        return (float(x[0]), float(x[0]))
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(x, size=(resamples, x.size), replace=True), axis=1)
    alpha = 1.0 - confidence
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear")
    return (float(lo), float(hi))


def required_cold_repeats(policy: RepeatPolicy) -> int:
    return policy.n_cold_min


def required_warm_repeats(estimated_median_s: float, policy: RepeatPolicy) -> int:
    """RFC §4.6: n >= 7 warm repeats, n >= 15 for sub-100 ms cells."""
    if estimated_median_s < policy.fast_threshold_s:
        return policy.n_warm_fast
    return policy.n_warm_min


@dataclass(frozen=True)
class ThermalFilter:
    """Indices of repeats kept/discarded by the thermal-throttle policy (RFC §4.6:
    throttled runs are discarded and rerun, never silently averaged in)."""

    kept: list[int]
    discarded: list[int]

    @property
    def all_discarded(self) -> bool:
        return not self.kept


def filter_throttled(throttle_flags: Sequence[bool]) -> ThermalFilter:
    kept = [i for i, flagged in enumerate(throttle_flags) if not flagged]
    discarded = [i for i, flagged in enumerate(throttle_flags) if flagged]
    return ThermalFilter(kept=kept, discarded=discarded)


def overhead_acceptable(
    overhead_s: float, smallest_cell_s: float, overhead_fraction_max: float
) -> bool:
    """PROJECT_ANCHOR §7.4(c): harness overhead must stay below the configured
    fraction of the smallest reported cell — otherwise it must be co-reported."""
    return overhead_s < overhead_fraction_max * smallest_cell_s
