"""Exact-anchors stub: answers A1 AND A2 from the certified closed forms.

Lets the §7.3 conformance gate be exercised end-to-end in CI with zero
benchmarked libraries installed: a correct adapter implementation must pass
the gate, and this stub is correct by construction.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.timing import timed_call, timed_solve
from groundtruth.closed_forms import A1ClosedForm, A2ClosedForm
from harness.problem_spec import ProblemSpec

EXPORT_DPS = 25


class ExactAnchorsAdapter(StdioAdapter):
    name = "stub-exact-anchors"
    library = "groundtruth"
    library_version = "0"

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, dict[str, np.ndarray]] = {}

    def library_versions(self) -> dict[str, str]:
        return {"numpy": np.__version__}

    def capabilities(self) -> dict[str, Any]:
        return {**super().capabilities(), "problems": ["A1", "A2"], "tasks": ["T1"]}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = dict(request["problem"])
        variant = request.get("variant")

        def build() -> dict[str, np.ndarray]:
            spec = ProblemSpec.model_validate({**raw, "raw": raw})
            if spec.meta.id == "A1":
                return A1ClosedForm(spec, dps=EXPORT_DPS).observables_f64()
            if spec.meta.id == "A2":
                return A2ClosedForm(spec, dps=EXPORT_DPS, variant=variant).observables_f64()
            raise ValueError(f"undeclared problem {spec.meta.id}")

        observables, setup_s = timed_call(build)
        handle = f"h{len(self.handles)}"
        self.handles[handle] = observables
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        cached = self.handles[request["handle"]]
        timed = timed_solve(lambda: cached)
        return self.solve_payload(
            solve_s=timed.solve_s, observables=timed.observables, checksum=timed.checksum
        )


if __name__ == "__main__":
    ExactAnchorsAdapter().serve()
