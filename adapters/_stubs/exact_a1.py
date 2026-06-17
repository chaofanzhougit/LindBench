"""Exact-A1 stub: answers solve requests with the certified closed form.

End-to-end pipeline check: run the full harness path against this stub and the
error metric vs ground truth must be at float64 rounding level. Imports the
groundtruth package (this stub runs in the harness venv; real adapters never
import it).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.timing import timed_call, timed_solve
from groundtruth.closed_forms import A1ClosedForm
from harness.problem_spec import ProblemSpec

EXPORT_DPS = 25  # comfortably below float64 export rounding


class ExactA1Adapter(StdioAdapter):
    name = "stub-exact-a1"
    library = "groundtruth"
    library_version = "0"

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, dict[str, np.ndarray]] = {}

    def library_versions(self) -> dict[str, str]:
        return {"numpy": np.__version__}

    def capabilities(self) -> dict[str, Any]:
        return {**super().capabilities(), "problems": ["A1"], "tasks": ["T1"]}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = dict(request["problem"])

        def build() -> dict[str, np.ndarray]:
            spec = ProblemSpec.model_validate({**raw, "raw": raw})
            return A1ClosedForm(spec, dps=EXPORT_DPS).observables_f64()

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
    ExactA1Adapter().serve()
