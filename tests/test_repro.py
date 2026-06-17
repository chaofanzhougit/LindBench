"""Reproducibility-audit comparison logic (PROJECT_ANCHOR §7.7, §5.1)."""

from analysis.repro import HOST_VARIANCE_GATE, audit
from analysis.wp import WPCurve, WPPoint


def _point(rtol: float, error: float, warm: float, iqr: float = 0.0) -> WPPoint:
    return WPPoint(
        rtol=rtol,
        error=error,
        warm_median_s=warm,
        warm_iqr_s=iqr,
        cold_median_s=warm * 2,
        overhead_median_s=0.0,
        n_warm=7,
        n_cold=3,
        thermal_flag=False,
        warm_ci=(warm * 0.99, warm * 1.01),
        cold_ci=(warm * 1.98, warm * 2.02),
    )


def _curve(points: list[WPPoint], entry: str = "dynamiqs-cuda") -> WPCurve:
    return WPCurve(
        entry=entry,
        problem="A2",
        variant="lindblad",
        task="T1",
        dim_cell={"N": 256},
        tier="T-C",
        division="dev",
        points=tuple(points),
    )


def test_identical_hosts_pass() -> None:
    # warm >= 2s + dense-output entry -> compute-bound (gated).
    ref = [_curve([_point(1e-9, 5e-13, 5.000)])]
    aud = [_curve([_point(1e-9, 5e-13, 5.010)])]  # 0.2% host variance
    report, passed = audit(ref, aud, "T-C")
    assert passed
    assert "PASS" in report


def test_host_variance_within_gate_passes() -> None:
    ref = [_curve([_point(1e-9, 5e-13, 5.00)])]
    aud = [_curve([_point(1e-9, 5e-13, 5.40)])]  # 8% < 10% gate, compute-bound
    _, passed = audit(ref, aud, "T-C")
    assert passed


def test_host_variance_exceeding_gate_flags() -> None:
    ref = [_curve([_point(1e-9, 5e-13, 5.00)])]
    aud = [_curve([_point(1e-9, 5e-13, 6.50)])]  # 30% > gate, compute-bound
    report, passed = audit(ref, aud, "T-C")
    assert not passed
    assert "EXCEEDED" in report and "L40S" in report


def test_overhead_cell_high_variance_not_gated() -> None:
    # Sub-2s cell -> overhead: large host variance must NOT fail the verdict.
    ref = [_curve([_point(1e-9, 5e-13, 0.50)])]
    aud = [_curve([_point(1e-9, 5e-13, 0.80)])]  # 46% but overhead
    report, passed = audit(ref, aud, "T-C")
    assert passed
    assert "not gated" in report


def test_float64_floor_accuracy_not_flagged() -> None:
    # Two errors both at the float64 floor differing in the last digit reproduce.
    ref = [_curve([_point(1e-11, 1.763e-14, 5.0)])]
    aud = [_curve([_point(1e-11, 1.760e-14, 5.0)])]
    report, passed = audit(ref, aud, "T-C")
    assert passed and "reproduces to float64 floor" in report


def test_accuracy_divergence_is_hard_failure() -> None:
    ref = [_curve([_point(1e-9, 5e-13, 1.0)])]
    aud = [_curve([_point(1e-9, 9e-3, 1.0)])]  # error must reproduce; this doesn't
    report, passed = audit(ref, aud, "T-C")
    assert not passed
    assert "ACCURACY DIVERGENCE" in report


def test_no_overlap_reports_clearly() -> None:
    ref = [_curve([_point(1e-9, 5e-13, 1.0)])]
    report, passed = audit(ref, [], "T-C")
    assert not passed
    assert "no overlapping cells" in report


def test_gate_constant_is_ten_percent() -> None:
    assert HOST_VARIANCE_GATE == 0.10
