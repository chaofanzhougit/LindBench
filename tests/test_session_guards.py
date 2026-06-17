"""Session machinery guards: cost ledger, dry-run certificate gate, budget
stop, and the dry-run CPU-equivalence swap. CPU-only; the only subprocess use
is `git` against throwaway repos (no cloud, no GPU, PROJECT_ANCHOR §9)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from harness.cost_ledger import (
    HARD_STOP_USD,
    LedgerEntry,
    append_entry,
    ledger_path,
    load_entries,
    total_spend,
)
from harness.dryrun import (
    DryRunCertificate,
    DryRunError,
    check_certificate,
    git_commit,
    git_dirty,
    write_certificate,
)
from harness.manifest import Manifest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_manifest() -> Manifest:
    return Manifest.model_validate(
        {
            "manifest": {
                "name": "t",
                "season": "test",
                "division": "dev",
                "tier": "T-smoke",
                "device": "cuda",
                "est_hours": 2.0,
            },
            "cells": [
                {"entry": "dynamiqs", "problem": "A1", "variant": "default"},
                {"entry": "cudaq", "problem": "A1", "variant": "default"},
            ],
        }
    )


def entry(cost: float, *, notes: str = "") -> LedgerEntry:
    return LedgerEntry(
        started_utc="2026-06-11T00:00:00+00:00",
        ended_utc="2026-06-11T01:00:00+00:00",
        provider="ssh",
        gpu="RTX4090",
        instance="x",
        price_usd_per_hour=cost,
        hours=1.0,
        cost_usd=cost,
        manifest="t",
        manifest_hash="abc",
        season="test",
        notes=notes,
    )


class TestCostLedger:
    def test_append_and_total(self, tmp_path: Path) -> None:
        assert total_spend(tmp_path) == 0.0
        append_entry(tmp_path, entry(10.0))
        append_entry(tmp_path, entry(2.5, notes="second"))
        loaded = load_entries(tmp_path)
        assert [e.cost_usd for e in loaded] == [10.0, 2.5]
        assert loaded[1].notes == "second"
        assert total_spend(tmp_path) == 12.5

    def test_append_only_growth(self, tmp_path: Path) -> None:
        append_entry(tmp_path, entry(1.0))
        first = ledger_path(tmp_path).read_text()
        append_entry(tmp_path, entry(2.0))
        assert ledger_path(tmp_path).read_text().startswith(first)


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "code.py").write_text("x = 1\n")
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    return repo


def make_cert(repo: Path, manifest: Manifest, *, failed: int = 0) -> DryRunCertificate:
    return DryRunCertificate(
        manifest_name=manifest.manifest.name,
        manifest_hash=manifest.hash(),
        commit=git_commit(repo),
        dirty=git_dirty(repo),
        completed_utc="2026-06-11T00:00:00+00:00",
        cells_total=2,
        cells_measured=2 - failed,
        cells_skipped=0,
        cells_ns=0,
        cells_failed=failed,
    )


def _commit_all(repo: Path, message: str) -> None:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", message],
        cwd=repo,
        check=True,
    )


class TestDryRunGate:
    def test_missing_certificate_refused(self, git_repo: Path) -> None:
        with pytest.raises(DryRunError, match="no dry-run certificate"):
            check_certificate(git_repo / "results", make_manifest(), git_repo)

    def test_pass_at_same_commit_with_committed_results(self, git_repo: Path) -> None:
        manifest = make_manifest()
        write_certificate(git_repo / "results", make_cert(git_repo, manifest))
        _commit_all(git_repo, "dry-run artifacts")  # only results/ changed
        cert = check_certificate(git_repo / "results", manifest, git_repo)
        assert cert.cells_failed == 0

    def test_dirty_tree_refused(self, git_repo: Path) -> None:
        manifest = make_manifest()
        write_certificate(git_repo / "results", make_cert(git_repo, manifest))
        (git_repo / "code.py").write_text("x = 9\n")  # uncommitted CODE change
        with pytest.raises(DryRunError, match="dirty"):
            check_certificate(git_repo / "results", manifest, git_repo)

    def test_failed_dry_run_refused(self, git_repo: Path) -> None:
        manifest = make_manifest()
        write_certificate(git_repo / "results", make_cert(git_repo, manifest, failed=1))
        _commit_all(git_repo, "artifacts")
        with pytest.raises(DryRunError, match="failed cells"):
            check_certificate(git_repo / "results", manifest, git_repo)

    def test_code_change_since_certificate_refused(self, git_repo: Path) -> None:
        manifest = make_manifest()
        write_certificate(git_repo / "results", make_cert(git_repo, manifest))
        (git_repo / "code.py").write_text("x = 2\n")
        _commit_all(git_repo, "code change after dry-run")
        with pytest.raises(DryRunError, match="code changed"):
            check_certificate(git_repo / "results", manifest, git_repo)

    def test_manifest_edit_invalidates_certificate(self, git_repo: Path) -> None:
        manifest = make_manifest()
        write_certificate(git_repo / "results", make_cert(git_repo, manifest))
        _commit_all(git_repo, "artifacts")
        edited = make_manifest()
        edited.manifest.est_hours = 99.0
        with pytest.raises(DryRunError, match="no dry-run certificate"):
            check_certificate(git_repo / "results", edited, git_repo)


class TestSessionCostGate:
    def test_hard_stop_refused(self, tmp_path: Path) -> None:
        session = _load_script("session")
        append_entry(tmp_path, entry(HARD_STOP_USD - 1.0))
        args = type("A", (), {"price_per_hour": 1.0})()  # est 2h x $1 crosses the stop
        with pytest.raises(SystemExit, match="hard stop"):
            session.cost_gate(make_manifest(), args, tmp_path)

    def test_estimate_under_budget_passes(self, tmp_path: Path) -> None:
        session = _load_script("session")
        args = type("A", (), {"price_per_hour": 2.0})()
        assert session.cost_gate(make_manifest(), args, tmp_path) == 4.0


class TestDryRunSwap:
    def test_cpu_equivalents(self) -> None:
        run_manifest = _load_script("run_manifest")
        from harness.protocol_config import load_protocol

        cells = make_manifest().expand(load_protocol())
        swapped = [run_manifest.to_cpu_equivalent(c) for c in cells]
        by_key = {c.entry_key: s for c, s in zip(cells, swapped, strict=True)}
        dyn = by_key["dynamiqs"]
        assert dyn is not None and dyn.device == "cpu" and dyn.entry == "dynamiqs-cpu"
        assert by_key["cudaq"] is None  # GPU-only: N/S in dry-runs, smoke-gated


def test_untracked_results_do_not_count_as_dirty(git_repo: Path) -> None:
    (git_repo / "results" / "season").mkdir(parents=True)
    (git_repo / "results" / "season" / "cell.json").write_text("{}")
    assert not git_dirty(git_repo)
    (git_repo / "code.py").write_text("x = 3\n")
    assert git_dirty(git_repo)
