"""Environment smoke tests: the dev environment itself is the first thing under test.

Guards the PROJECT_ANCHOR §9 stack (Python 3.12, mpmath/pydantic/numpy,
pytest+Hypothesis) and the §6 repository invariants that other documents
reference by path.
"""

import sys
from pathlib import Path

import mpmath
import numpy
import pydantic
from hypothesis import given
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_python_version_pinned() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_core_stack_importable() -> None:
    assert mpmath.mp is not None
    assert int(numpy.__version__.split(".")[0]) >= 2
    assert int(pydantic.VERSION.split(".")[0]) >= 2


def test_repo_layout() -> None:
    # Core code/data paths the harness and tests depend on. Project-management
    # docs (PROJECT_ANCHOR.md, CLAUDE.md, the rfc/ protocol) live only in the
    # private development repo and are intentionally absent from the public
    # export; results/ is created at runtime.
    for relpath in [
        "problems",
        "groundtruth/references",
        "adapters/_contract",
        "harness",
        "envs",
        "analysis",
        "scripts",
    ]:
        assert (REPO_ROOT / relpath).exists(), f"missing: {relpath}"


@given(st.integers(min_value=-(10**18), max_value=10**18))
def test_hypothesis_drives_mpmath(n: int) -> None:
    # End-to-end check that property-based testing works against the
    # high-precision library the ground-truth module will be built on.
    with mpmath.workdps(50):
        assert mpmath.mpf(n) + mpmath.mpf(-n) == 0
