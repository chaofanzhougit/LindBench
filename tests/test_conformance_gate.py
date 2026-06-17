"""Conformance-gate logic tests (PROJECT_ANCHOR §7.3) — stub-based, so the
gate machinery itself is CI-covered with zero benchmarked libraries:
a correct adapter (exact-anchors stub) must pass; incomplete or dishonest
adapters must fail with the right check."""

import sys
from pathlib import Path

from harness.conformance import run_conformance
from harness.protocol_config import load_protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
STUBS = REPO_ROOT / "adapters" / "_stubs"
PROTOCOL = load_protocol()


def stub_cmd(name: str) -> list[str]:
    return [sys.executable, str(STUBS / f"{name}.py")]


def test_exact_anchors_stub_passes_the_gate(tmp_path: Path) -> None:
    report = run_conformance(stub_cmd("exact_anchors"), PROTOCOL, stderr_dir=tmp_path)
    assert report.passed, report.summary()
    names = [c.name for c in report.checks]
    assert any("A1 accuracy" in n for n in names)
    assert any("A2 accuracy" in n for n in names)
    skip = next(c for c in report.checks if c.name == "T3 determinism")
    assert "N/S" in skip.detail  # undeclared capability: skipped, never faked


def test_gate_rejects_adapter_without_anchor_coverage(tmp_path: Path) -> None:
    report = run_conformance(stub_cmd("exact_a1"), PROTOCOL, stderr_dir=tmp_path)
    assert not report.passed
    failed = next(c for c in report.checks if not c.passed)
    assert failed.name == "anchors declared"


def test_gate_rejects_undeclared_capabilities(tmp_path: Path) -> None:
    report = run_conformance(stub_cmd("sleeper"), PROTOCOL, stderr_dir=tmp_path)
    assert not report.passed  # sleeper declares problems=['*'], not real anchors
