"""Result schema and append-only storage tests (PROJECT_ANCHOR §5.2.4, §9)."""

import sys
from pathlib import Path

import pytest

from harness.problem_spec import load_problem_by_id
from harness.protocol_config import RepeatPolicy, load_protocol
from harness.results_io import cell_id, cell_path, load_cell, write_cell
from harness.runner import CellRunner
from harness.schema import CellRecord

REPO_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = load_protocol()

FAST_POLICY = RepeatPolicy(
    n_cold_min=3, n_warm_min=3, n_warm_fast=3, fast_threshold_s=0.0, max_thermal_reruns=2
)


@pytest.fixture(scope="module")
def record(tmp_path_factory: pytest.TempPathFactory) -> CellRecord:
    runner = CellRunner(PROTOCOL, policy=FAST_POLICY, stderr_dir=tmp_path_factory.mktemp("stderr"))
    measurement = runner.run_cell(
        [sys.executable, str(REPO_ROOT / "adapters" / "_stubs" / "noop.py")],
        load_problem_by_id("A1"),
        task_id="T1",
    )
    return CellRecord.from_measurement(
        measurement,
        entry="stub-noop",
        division="dev",
        tier="T-CPU",
        season="dev",
        protocol_version=PROTOCOL.protocol.version,
        timestamp="2026-06-11T00:00:00+00:00",
    )


def test_record_carries_summary_and_raw_audit(record: CellRecord) -> None:
    assert record.n_cold == FAST_POLICY.n_cold_min
    assert record.n_warm == FAST_POLICY.n_warm_min
    assert record.warm_median_s >= 0
    assert len(record.audit.warm_raw_s) == record.n_warm
    assert len(record.audit.cold_raw_s) == record.n_cold
    assert record.audit.warmup_s is not None
    assert len(record.audit.checksums) == record.n_cold + record.n_warm
    assert record.observables is not None
    assert record.protocol_version == PROTOCOL.protocol.version


def test_record_json_round_trip(record: CellRecord) -> None:
    again = CellRecord.model_validate_json(record.model_dump_json())
    assert again == record


def test_write_is_atomic_idempotent_and_append_only(record: CellRecord, tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    first = write_cell(results_dir, record)
    assert first.written
    assert first.path.exists()
    assert first.path == cell_path(results_dir, record)
    assert cell_id(record) in first.path.name

    # Same cell again: idempotent skip, file untouched (append-only).
    before = first.path.read_text()
    second = write_cell(results_dir, record)
    assert not second.written
    assert second.path == first.path
    assert first.path.read_text() == before

    loaded = load_cell(first.path)
    assert loaded == record

    # No leftover temp files from the atomic write.
    assert list(results_dir.rglob("*.tmp")) == []


def test_cell_identity_distinguishes_cells(record: CellRecord) -> None:
    other = record.model_copy(update={"tolerance": {"rtol": 1e-6, "atol": 1e-6}})
    assert cell_id(other) != cell_id(record)
    same = record.model_copy(update={"warm_median_s": 99.0})  # results don't change identity
    assert cell_id(same) == cell_id(record)
