"""Analysis-layer tests: curve grouping/ordering and a headless plot smoke."""

from pathlib import Path

from analysis.plot_wp import plot_work_precision
from analysis.wp import build_curves
from harness.schema import CellRecord, HarnessAudit


def _record(entry: str, problem: str, rtol: float, error: float, warm: float) -> CellRecord:
    return CellRecord(
        problem=problem,
        dim_cell={"N": 16} if problem != "A1" else {},
        variant="default",
        task="T1",
        division="dev",
        tier="T-CPU-dev",
        dtype="complex128",
        entry=entry,
        protocol_version="0.1.0",
        season="dev",
        tolerance={"rtol": rtol, "atol": rtol},
        error_metric_value=error,
        warm_median_s=warm,
        warm_iqr_s=warm / 100,
        cold_median_s=warm * 3,
        setup_s=0.01,
        compile_s=None,
        overhead_median_s=0.001,
        peak_host_mem_MB=100.0,
        peak_device_mem_MB=None,
        n_warm=5,
        n_cold=1,
        thermal_flag=False,
        gpu_clock_log_ref=None,
        container_digest=None,
        timestamp="2026-06-11T00:00:00+00:00",
        audit=HarnessAudit(
            cold_raw_s=[warm * 3],
            warm_raw_s=[warm] * 5,
            warm_discarded_s=[],
            warmup_s=warm * 1.5,
            overhead_raw_s=[0.001] * 6,
            cold_pids=[1],
            cold_cache_busters=["x"],
            warm_call_indices=[2, 3, 4, 5, 6],
            checksums=["c"] * 6,
            adapter_env={},
        ),
        observables=None,
    )


def test_build_curves_groups_and_orders() -> None:
    records = [
        _record("qutip-cpu", "A1", 1e-6, 1e-7, 0.02),
        _record("qutip-cpu", "A1", 1e-4, 1e-5, 0.01),  # looser tolerance first after sort
        _record("dynamiqs-cpu", "A1", 1e-4, 2e-5, 0.05),
        _record("qutip-cpu", "A2", 1e-4, 1e-5, 0.50),
    ]
    records.append(
        _record("qutip-cpu", "A1", 1e-8, None, 0.04)  # type: ignore[arg-type]
    )
    curves = build_curves(records)
    keys = {c.key for c in curves}
    assert len(curves) == 3
    assert any("A1" in k and "qutip-cpu" in k for k in keys)
    a1_qutip = next(c for c in curves if c.problem == "A1" and c.entry == "qutip-cpu")
    assert [p.rtol for p in a1_qutip.points] == [1e-4, 1e-6]  # loose -> tight, None dropped
    assert a1_qutip.points[0].error == 1e-5


def test_plot_smoke(tmp_path: Path) -> None:
    records = [
        _record("qutip-cpu", "A1", 1e-4, 1e-5, 0.01),
        _record("qutip-cpu", "A1", 1e-6, 1e-7, 0.02),
        _record("dynamiqs-cpu", "A1", 1e-4, 3e-5, 0.05),
    ]
    curves = build_curves(records)
    out = tmp_path / "wp.png"
    plot_work_precision(curves, {"L1": 1e-3, "L2": 1e-6, "L3": 1e-9}, out, "unit test")
    assert out.exists() and out.stat().st_size > 10_000
