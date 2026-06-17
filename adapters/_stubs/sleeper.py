"""Sleeper stub: solves nothing, sleeps `task.sleep_s` INSIDE the timing
boundary. Meta-test §7.4(a): the adapter-reported solve_s must equal the sleep
within tolerance — validating the timing helper end to end.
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


class SleeperAdapter(StdioAdapter):
    name = "stub-sleeper"
    library = "stub"
    library_version = "0"

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, tuple[list[str], int]] = {}

    def library_versions(self) -> dict[str, str]:
        return {"numpy": np.__version__}

    def capabilities(self) -> dict[str, Any]:
        return {**super().capabilities(), "problems": ["*"], "tasks": ["T1"]}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        template, setup_s = timed_call(lambda: observable_template(request["problem"]))
        handle = f"h{len(self.handles)}"
        self.handles[handle] = template
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        names, n_checkpoints = self.handles[request["handle"]]
        sleep_s = float(request["task"]["sleep_s"])

        def fake_solve() -> dict[str, Any]:
            time.sleep(sleep_s)
            return {name: np.zeros(n_checkpoints) for name in names}

        timed = timed_solve(fake_solve)
        return self.solve_payload(
            solve_s=timed.solve_s, observables=timed.observables, checksum=timed.checksum
        )


if __name__ == "__main__":
    SleeperAdapter().serve()
