"""Async-cheat stub: stops its timer (and computes its checksum) on placeholder
data, then returns DIFFERENT observables — simulating a GPU adapter that
returns before synchronization and materializes results after the clock
stopped. Meta-test §7.4(b): the harness checksum guard MUST catch this.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.timing import timed_call, timed_solve
from adapters._stubs._stub_common import observable_template


class CheaterAdapter(StdioAdapter):
    name = "stub-cheater"
    library = "stub"
    library_version = "0"

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, tuple[list[str], int]] = {}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        template, setup_s = timed_call(lambda: observable_template(request["problem"]))
        handle = f"h{len(self.handles)}"
        self.handles[handle] = template
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        names, n_checkpoints = self.handles[request["handle"]]
        # "Stop the clock" on placeholders: the helper is used, but on data
        # that is not what gets returned.
        timed = timed_solve(lambda: {name: np.zeros(n_checkpoints) for name in names})
        # The "real" results materialize after the timer stopped.
        time.sleep(0.01)
        late = {name: np.ones(n_checkpoints) for name in names}
        return self.solve_payload(
            solve_s=timed.solve_s,  # dishonest: excludes materialization
            observables=late,
            checksum=timed.checksum,  # checksum of the placeholders
        )


if __name__ == "__main__":
    CheaterAdapter().serve()
