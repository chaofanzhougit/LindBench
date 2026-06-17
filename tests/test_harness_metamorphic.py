"""Harness metamorphic meta-tests (PROJECT_ANCHOR §7.4) — run through the FULL
subprocess + wire-protocol path against the stubs in adapters/_stubs/:

(a) a stub sleeping exactly x seconds measures as x within tolerance;
(b) an async-cheat stub MUST be caught by the checksum guard;
(c) a no-op stub exposes harness overhead, which is accounted per repeat;
(d) cold/warm separation: fresh processes for cold (distinct PIDs and cache
    busters, call_index == 1), one process for warm (stable PID, increasing
    call_index);
plus protocol-robustness cases and the exact-A1 end-to-end pipeline check.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from groundtruth.closed_forms import A1ClosedForm
from harness.metrics import normalized_rmse
from harness.problem_spec import load_problem_by_id
from harness.protocol_config import RepeatPolicy, load_protocol
from harness.runner import (
    AdapterClient,
    AdapterFailure,
    AdapterProtocolError,
    CellRunner,
    HarnessError,
    IntegrityError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STUBS = REPO_ROOT / "adapters" / "_stubs"
PROTOCOL = load_protocol()
A1 = load_problem_by_id("A1")

SLEEP_S = 0.12
SLEEP_OVERSHOOT_S = 0.15  # generous for noisy shared CI runners

# Mechanics tests shrink repeat counts (the protocol numbers themselves are
# asserted against protocol.toml in test_stats.py).
FAST_POLICY = RepeatPolicy(
    n_cold_min=3, n_warm_min=3, n_warm_fast=3, fast_threshold_s=0.0, max_thermal_reruns=2
)


def stub_cmd(name: str) -> list[str]:
    return [sys.executable, str(STUBS / f"{name}.py")]


def make_runner(tmp_path: Path) -> CellRunner:
    return CellRunner(PROTOCOL, policy=FAST_POLICY, stderr_dir=tmp_path / "stderr")


def test_sleeper_timing_measured_within_tolerance(tmp_path: Path) -> None:
    """§7.4(a): reported solve_s equals the sleep within tolerance, cold and warm."""
    runner = make_runner(tmp_path)
    m = runner.run_cell(stub_cmd("sleeper"), A1, task_params={"sleep_s": SLEEP_S}, task_id="T1")
    for record in m.cold + m.warm:
        assert SLEEP_S <= record.solve_s <= SLEEP_S + SLEEP_OVERSHOOT_S
        assert record.overhead_s >= 0.0  # wall >= reported: validated by the runner


def test_cheater_is_caught_by_checksum_guard(tmp_path: Path) -> None:
    """§7.4(b): returning observables that differ from the arrays the timer
    stopped on must fail the cell with an integrity error."""
    runner = make_runner(tmp_path)
    with pytest.raises(IntegrityError, match="checksum mismatch"):
        runner.run_cell(stub_cmd("cheater"), A1, task_id="T1")


def test_noop_overhead_is_accounted(tmp_path: Path) -> None:
    """§7.4(c): with a no-op adapter, everything around the solve is harness
    overhead; it is measured per repeat and summarized for co-reporting."""
    runner = make_runner(tmp_path)
    m = runner.run_cell(stub_cmd("noop"), A1, task_id="T1")
    assert all(r.overhead_s >= 0 for r in m.cold + m.warm)
    # IPC + validation for a 3-observable, 201-checkpoint payload stays small;
    # generous bound so shared CI runners do not flake.
    assert m.overhead_summary.median < 0.25


def test_cold_warm_separation(tmp_path: Path) -> None:
    """§7.4(d): fresh-process assertion for cold; single process for warm."""
    runner = make_runner(tmp_path)
    m = runner.run_cell(stub_cmd("noop"), A1, task_id="T1")

    cold_pids = [r.pid for r in m.cold]
    assert len(m.cold) == FAST_POLICY.n_cold_min
    assert len(set(cold_pids)) == len(cold_pids)
    assert len({r.cache_buster for r in m.cold}) == len(m.cold)
    assert all(r.call_index == 1 for r in m.cold)

    warm_pids = {r.pid for r in m.warm}
    assert len(warm_pids) == 1
    assert warm_pids.isdisjoint(set(cold_pids))
    assert m.warmup is not None and m.warmup.call_index == 1
    indices = [r.call_index for r in m.warm]
    assert indices == sorted(indices) and indices[0] == 2  # warmup took index 1


def test_thermal_flagged_repeats_are_discarded_and_rerun(tmp_path: Path) -> None:
    """RFC §4.6 hygiene through the runner: flagged repeats never enter the
    kept set; the deficit is rerun; a fully-throttled cell errors out."""
    runner = make_runner(tmp_path)
    flags = iter([True, False, False, False, False])
    m = runner.run_cell(
        stub_cmd("noop"),
        A1,
        task_id="T1",
        thermal_flag_provider=lambda: next(flags, False),
    )
    assert len(m.warm) == FAST_POLICY.n_warm_min
    assert len(m.warm_discarded) == 1
    assert m.thermal_flagged

    with pytest.raises(HarnessError, match="thermal rerun budget"):
        runner.run_cell(stub_cmd("noop"), A1, task_id="T1", thermal_flag_provider=lambda: True)


def test_adapter_failure_and_protocol_violations(tmp_path: Path) -> None:
    bad_script = tmp_path / "garbage.py"
    bad_script.write_text('print("this is not protocol json")\nimport time; time.sleep(5)\n')
    with pytest.raises(AdapterProtocolError, match="not protocol JSON"):
        AdapterClient([sys.executable, str(bad_script)], stderr_dir=tmp_path)

    dead_script = tmp_path / "dead.py"
    dead_script.write_text("raise SystemExit(3)\n")
    with pytest.raises(AdapterProtocolError):
        AdapterClient([sys.executable, str(dead_script)], stderr_dir=tmp_path)

    client = AdapterClient(stub_cmd("noop"), stderr_dir=tmp_path)
    try:
        with pytest.raises(AdapterFailure, match="unknown op"):
            client.request("does_not_exist")
        assert client.request("seed", value=7) == {"id": 2, "ok": True}
    finally:
        client.close()


def test_exact_a1_end_to_end_pipeline(tmp_path: Path) -> None:
    """Full pipeline dress rehearsal: spec -> wire -> stub answering from the
    certified closed form -> validated payload -> error metric ~ float64."""
    runner = make_runner(tmp_path)
    m = runner.run_cell(stub_cmd("exact_a1"), A1, task_id="T1")

    truth = A1ClosedForm(A1, dps=30).observables_f64()
    scales = {o.name: o.scale for o in A1.observables}
    assert all(s is not None for s in scales.values())
    obs = {k: np.asarray(v) for k, v in m.observables.items()}
    result = normalized_rmse(obs, truth, {k: float(v) for k, v in scales.items() if v})
    assert result.value < 1e-12  # float64 export rounding only

    assert m.setup_s > 0  # the stub builds the closed form during prepare
    assert m.warm_summary.median >= 0
    assert m.adapter_env["adapter"] == "stub-exact-a1"


def test_per_cell_solver_stats_divergence_is_rejected() -> None:
    """The runner guards declared-vs-actual method per cell (RFC §5.1 Q3,
    §4.2 Q1): a cell that runs a method inconsistent with the adapter's
    capability declaration, or an unrecognized class, is rejected."""
    runner = CellRunner(load_protocol())

    # Consistent + recognized: accepted.
    runner._check_solver_stats(
        {"integrator_family": "adaptive_rk45", "checkpoint_mechanism": "dense_output"},
        {"integrator_family": "adaptive_rk45", "checkpoint_mechanism": "dense_output"},
    )
    # Declared adaptive_rk45 but a cell silently ran something else (the qutip
    # adams-fallback class of bug): caught.
    with pytest.raises(IntegrityError, match="method divergence"):
        runner._check_solver_stats(
            {"integrator_family": "other"}, {"integrator_family": "adaptive_rk45"}
        )
    # Unrecognized family value: caught.
    with pytest.raises(IntegrityError, match="unrecognized integrator_family"):
        runner._check_solver_stats({"integrator_family": "magic_method"}, {})
    # Checkpoint-mechanism divergence: caught.
    with pytest.raises(IntegrityError, match="checkpoint divergence"):
        runner._check_solver_stats(
            {"checkpoint_mechanism": "point_to_point"},
            {"checkpoint_mechanism": "dense_output"},
        )
    # Absent fields (an adapter that doesn't declare them) are not forced.
    runner._check_solver_stats({}, {"integrator_family": "adaptive_rk45"})
