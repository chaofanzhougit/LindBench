"""Real-adapter conformance (PROJECT_ANCHOR §7.3) against the pinned
per-adapter environments. Marked `adapters`: deselected by default (the
default suite must run with no library envs present), run explicitly with
`pytest -m adapters` after syncing envs/.
"""

import sys
from pathlib import Path

import pytest

from harness.conformance import run_conformance
from harness.entries import REGISTRY, adapter_command
from harness.protocol_config import load_protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = load_protocol()

# Every registry entry with a CPU path; cudaq (cuda-only) is smoke-gated
# on a rented box instead (§5.2.1) — no GPU usage in tests (§9).
CPU_ENTRIES = sorted(key for key, spec in REGISTRY.items() if spec.supports("cpu"))


@pytest.mark.adapters
@pytest.mark.parametrize("entry", CPU_ENTRIES)
def test_adapter_passes_conformance_gate(entry: str, tmp_path: Path) -> None:
    cmd = adapter_command(entry, "cpu")
    if cmd is None:
        pytest.skip(f"{entry} environment not provisioned (sync envs/{entry} first)")
    report = run_conformance(cmd, PROTOCOL, stderr_dir=tmp_path)
    sys.stderr.write(report.summary() + "\n")
    assert report.passed, report.summary()
