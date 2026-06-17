"""Metric meta-tests (PROJECT_ANCHOR §7.2): the error metric vs hand-computed
cases, scale-normalization correctness, the trajectory metric on synthetic
ensembles with known moments, and the acceptance/truncation gates."""

import math

import numpy as np
import pytest

from harness.metrics import (
    normalized_rmse,
    reference_agreement,
    trajectory_total_error,
    truncation_validity,
)
from harness.protocol_config import load_protocol

CFG = load_protocol()


def test_normalized_rmse_hand_computed() -> None:
    # rms of (1, 2) deviations = sqrt((1 + 4)/2) = sqrt(2.5); scale 2 halves it.
    result = normalized_rmse({"a": [1.0, 2.0]}, {"a": [0.0, 0.0]}, {"a": 2.0})
    assert result.value == pytest.approx(math.sqrt(2.5) / 2)
    assert result.per_observable == {"a": pytest.approx(math.sqrt(2.5) / 2)}


def test_normalized_rmse_takes_max_over_observables() -> None:
    obs = {"small": [0.1, 0.1], "big": [1.0, 1.0]}
    ref = {"small": [0.0, 0.0], "big": [0.0, 0.0]}
    result = normalized_rmse(obs, ref, {"small": 1.0, "big": 1.0})
    assert result.value == pytest.approx(1.0)
    assert result.per_observable["small"] == pytest.approx(0.1)


def test_scale_normalization_is_linear() -> None:
    obs, ref = {"a": [3.0, 4.0]}, {"a": [0.0, 0.0]}
    base = normalized_rmse(obs, ref, {"a": 1.0}).value
    halved = normalized_rmse(obs, ref, {"a": 2.0}).value
    assert halved == pytest.approx(base / 2)


def test_zero_error_is_zero() -> None:
    series = {"a": np.linspace(0, 1, 11)}
    assert normalized_rmse(series, series, {"a": 5.0}).value == 0.0


def test_metric_rejects_malformed_input() -> None:
    with pytest.raises(ValueError, match="observable sets differ"):
        normalized_rmse({"a": [1.0]}, {"b": [1.0]}, {"a": 1.0})
    with pytest.raises(ValueError, match="shapes"):
        normalized_rmse({"a": [1.0, 2.0]}, {"a": [1.0]}, {"a": 1.0})
    with pytest.raises(ValueError, match="scale must be positive"):
        normalized_rmse({"a": [1.0]}, {"a": [0.0]}, {"a": 0.0})
    with pytest.raises(ValueError, match="missing normative scales"):
        normalized_rmse({"a": [1.0]}, {"a": [0.0]}, {})


def test_trajectory_metric_on_synthetic_ensemble_with_known_moments() -> None:
    """Deterministic synthetic ensemble: mean = ref + bias and sample std are
    exact by construction, so the expected metric value is exact."""
    n, bias, spread, ref, scale = 100, 0.05, 0.3, 1.7, 2.0
    samples = np.full(n, ref + bias)
    samples[: n // 2] += spread
    samples[n // 2 :] -= spread
    sigma_hat = math.sqrt(n * spread**2 / (n - 1))  # ddof=1 on a +/-spread ensemble
    expected = (bias + 2 * sigma_hat / math.sqrt(n)) / scale
    result = trajectory_total_error({"o": samples}, {"o": ref}, {"o": scale})
    assert result.value == pytest.approx(expected, rel=1e-12)


def test_trajectory_metric_takes_max_and_validates() -> None:
    good = np.array([1.0, 1.0, 1.0, 1.0])
    bad = np.array([0.0, 2.0, 4.0, 6.0])
    result = trajectory_total_error(
        {"good": good, "bad": bad}, {"good": 1.0, "bad": 1.0}, {"good": 1.0, "bad": 1.0}
    )
    assert result.value == result.per_observable["bad"] > result.per_observable["good"]
    with pytest.raises(ValueError, match="trajectory samples"):
        trajectory_total_error({"o": np.array([1.0])}, {"o": 1.0}, {"o": 1.0})


def test_reference_agreement_gate() -> None:
    threshold = CFG.reference.agreement_threshold
    grid = np.linspace(0, 1, 21)
    ref_a = {"n": grid}
    agreeing = {"n": grid + threshold / 10}
    disagreeing = {"n": grid + threshold * 10}
    scales = {"n": 1.0}

    cert = reference_agreement(ref_a, agreeing, scales, threshold, context="S1 N=20 T1")
    assert cert.passed and cert.finding is None
    assert cert.metric_value == pytest.approx(threshold / 10)

    cert = reference_agreement(ref_a, disagreeing, scales, threshold, context="S1 N=20 T1")
    assert not cert.passed
    assert cert.finding is not None
    assert "S1 N=20 T1" in cert.finding and "blocked" in cert.finding


def test_truncation_validity_gate() -> None:
    factor = CFG.reference.truncation_safety_factor
    eps_target = 1e-6
    grid = np.zeros(11)
    ok = truncation_validity(
        {"n": grid}, {"n": grid + eps_target / (2 * factor)}, {"n": 1.0}, eps_target, factor
    )
    assert ok.valid and ok.shift < ok.limit
    bad = truncation_validity({"n": grid}, {"n": grid + eps_target}, {"n": 1.0}, eps_target, factor)
    assert not bad.valid
