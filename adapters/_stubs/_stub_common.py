"""Shared plumbing for the metamorphic stubs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Stubs are run as plain scripts; make them work without an installed package
# even if the harness forgot to set PYTHONPATH.
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def observable_template(problem: dict[str, Any]) -> tuple[list[str], int]:
    """Observable names and checkpoint count straight from the raw spec dict."""
    names = [obs["name"] for obs in problem["observables"]]
    n_checkpoints = int(problem["checkpoints"]["n"])
    return names, n_checkpoints
