"""Normative error metrics (RFC §4.4.2-4.4.4) and acceptance gates.

These functions ARE the measurement semantics: any change is a protocol
change (major version, RFC §6.2). Scales s_k are the normative per-observable
denominators from the problem specs; thresholds come from protocol.toml.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

ObservableSeries = Mapping[str, ArrayLike]


@dataclass(frozen=True)
class MetricResult:
    value: float
    per_observable: dict[str, float]


@dataclass(frozen=True)
class AgreementCert:
    """Outcome of the dual-framework reference acceptance gate (RFC §4.4.1)."""

    metric_value: float
    threshold: float
    passed: bool
    finding: str | None


@dataclass(frozen=True)
class TruncationCert:
    """Outcome of the Fock-cutoff validity gate (RFC §4.4.4)."""

    shift: float
    limit: float
    valid: bool


def _aligned(
    obs: ObservableSeries, ref: ObservableSeries, scales: Mapping[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    if set(obs) != set(ref):
        raise ValueError(f"observable sets differ: {sorted(obs)} vs {sorted(ref)}")
    missing = set(obs) - set(scales)
    if missing:
        raise ValueError(f"missing normative scales for {sorted(missing)}")
    out: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for name in obs:
        a = np.asarray(obs[name], dtype=np.float64)
        b = np.asarray(ref[name], dtype=np.float64)
        if a.shape != b.shape or a.ndim != 1 or a.size == 0:
            raise ValueError(f"{name}: shapes {a.shape} vs {b.shape} unusable")
        s = float(scales[name])
        if s <= 0:
            raise ValueError(f"{name}: scale must be positive, got {s}")
        out[name] = (a, b, s)
    return out


def normalized_rmse(
    obs: ObservableSeries, ref: ObservableSeries, scales: Mapping[str, float]
) -> MetricResult:
    """RFC §4.4.2: eps = max_k sqrt(mean_t |<O_k(t)> - ref|^2) / s_k."""
    per: dict[str, float] = {}
    for name, (a, b, s) in _aligned(obs, ref, scales).items():
        per[name] = float(np.sqrt(np.mean((a - b) ** 2)) / s)
    return MetricResult(value=max(per.values()), per_observable=per)


def trajectory_total_error(
    ensemble_final: ObservableSeries,
    ref_final: Mapping[str, float],
    scales: Mapping[str, float],
) -> MetricResult:
    """RFC §4.4.3: eps_traj = max_k (|mean - ref| + 2 sigma_hat/sqrt(n)) / s_k,
    on final-time ensemble samples; ensemble statistics only, never paths."""
    if set(ensemble_final) != set(ref_final):
        raise ValueError("observable sets differ between ensemble and reference")
    per: dict[str, float] = {}
    for name, samples in ensemble_final.items():
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 1 or x.size < 2:
            raise ValueError(f"{name}: need >= 2 trajectory samples, got shape {x.shape}")
        s = float(scales[name])
        if s <= 0:
            raise ValueError(f"{name}: scale must be positive, got {s}")
        bias = abs(float(np.mean(x)) - float(ref_final[name]))
        sigma = float(np.std(x, ddof=1))
        per[name] = (bias + 2 * sigma / np.sqrt(x.size)) / s
    return MetricResult(value=max(per.values()), per_observable=per)


def reference_agreement(
    ref_a: ObservableSeries,
    ref_b: ObservableSeries,
    scales: Mapping[str, float],
    threshold: float,
    context: str = "",
) -> AgreementCert:
    """RFC §4.4.1 acceptance gate: two independently computed references are
    accepted only if they agree to `threshold` in the §4.4.2 metric.
    Disagreement is a finding — published, and it blocks that cell."""
    value = normalized_rmse(ref_a, ref_b, scales).value
    passed = value <= threshold
    finding = None
    if not passed:
        finding = (
            f"reference disagreement{f' [{context}]' if context else ''}: "
            f"metric {value:.3e} exceeds acceptance threshold {threshold:.1e}; "
            f"cell blocked pending investigation (RFC §4.4.1)"
        )
    return AgreementCert(metric_value=value, threshold=threshold, passed=passed, finding=finding)


def truncation_validity(
    ref_at_n: ObservableSeries,
    ref_at_2n: ObservableSeries,
    scales: Mapping[str, float],
    eps_target: float,
    safety_factor: float,
) -> TruncationCert:
    """RFC §4.4.4: a cutoff-N cell is valid only if the N -> 2N reference shift
    moves the metric by less than eps_target / safety_factor."""
    shift = normalized_rmse(ref_at_n, ref_at_2n, scales).value
    limit = eps_target / safety_factor
    return TruncationCert(shift=shift, limit=limit, valid=shift < limit)
