"""No-op stub: returns instantly. Meta-test §7.4(c): everything the harness
measures around this adapter is harness overhead, which must be accounted for
and small.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.timing import timed_call, timed_solve
from adapters._stubs._stub_common import observable_template


class NoopAdapter(StdioAdapter):
    name = "stub-noop"
    library = "stub"
    library_version = "0"

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, tuple[list[str], int]] = {}

    def library_versions(self) -> dict[str, str]:
        return {"numpy": np.__version__}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        template, setup_s = timed_call(lambda: observable_template(request["problem"]))
        handle = f"h{len(self.handles)}"
        self.handles[handle] = template
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        names, n_checkpoints = self.handles[request["handle"]]
        timed = timed_solve(lambda: {name: np.zeros(n_checkpoints) for name in names})
        return self.solve_payload(
            solve_s=timed.solve_s, observables=timed.observables, checksum=timed.checksum
        )


if __name__ == "__main__":
    NoopAdapter().serve()
