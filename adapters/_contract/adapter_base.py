"""Stdio adapter base: the serve loop implementing PROTOCOL.md framing.

Adapters subclass `StdioAdapter`, override the `op_*` handlers, and call
`serve()`. Stdlib + numpy only.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tomllib
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from adapters._contract.checksum import CHECKSUM_ALGO
from adapters._contract.timing import peak_host_mb


def repo_root() -> Path:
    env = os.environ.get("LINDBENCH_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def contract_version() -> str:
    with (repo_root() / "problems" / "protocol.toml").open("rb") as fh:
        return str(tomllib.load(fh)["protocol"]["contract_version"])


class StdioAdapter:
    """Lockstep JSON-lines server over stdio (PROTOCOL.md §1-3)."""

    name = "unnamed-adapter"
    library = "none"
    library_version = "0"

    def __init__(self) -> None:
        self.call_index = 0
        self.seed_value: int | None = None
        self._protocol_out: Any = None

    # -- wire plumbing --------------------------------------------------------

    def log(self, message: str) -> None:
        print(f"[{self.name}] {message}", file=sys.stderr, flush=True)

    def _emit(self, obj: dict[str, Any]) -> None:
        stream = self._protocol_out or sys.stdout
        stream.write(json.dumps(obj) + "\n")
        stream.flush()

    def _reserve_protocol_channel(self) -> None:
        """Keep stdout-the-fd for the protocol and divert fd 1 to stderr, so
        library prints and progress bars (Python or C level) cannot corrupt
        the framing (PROTOCOL.md §1)."""
        self._protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w")
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def env_capture(self) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "libs": self.library_versions(),
            "cache_buster": os.environ.get("LINDBENCH_CACHE_BUSTER", ""),
        }

    def library_versions(self) -> dict[str, str]:
        return {}

    def serve(self) -> None:
        self._reserve_protocol_channel()
        self._emit(
            {
                "type": "hello",
                "contract_version": contract_version(),
                "adapter": self.name,
                "library": self.library,
                "library_version": self.library_version,
                **self.env_capture(),
            }
        )
        for line in sys.stdin:
            if not line.strip():
                continue
            rid: Any = None
            try:
                request = json.loads(line)
                rid = request.get("id")
                op = request["op"]
                handler = getattr(self, f"op_{op}", None)
                if handler is None:
                    raise ValueError(f"unknown op {op!r}")
                self._emit({"id": rid, "ok": True, **handler(request)})
                if op == "shutdown":
                    return
            except Exception as exc:  # protocol boundary: report, keep serving
                traceback.print_exc(file=sys.stderr)
                self._emit(
                    {
                        "id": rid,
                        "ok": False,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                )

    # -- default handlers ------------------------------------------------------

    def op_capabilities(self, request: dict[str, Any]) -> dict[str, Any]:
        return {"capabilities": self.capabilities()}

    def op_seed(self, request: dict[str, Any]) -> dict[str, Any]:
        self.seed_value = int(request["value"])
        return {}

    def op_shutdown(self, request: dict[str, Any]) -> dict[str, Any]:
        return {}

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def capabilities(self) -> dict[str, Any]:
        # integrator_family / checkpoint_mechanism are declared (RFC §5.1 Q3,
        # §4.2 Q1) and gate-checked against problems/protocol.toml; real
        # adapters MUST override these to their actual method and mechanism.
        return {
            "problems": [],
            "tasks": [],
            "devices": ["cpu"],
            "dtypes": ["complex128"],
            "batching": "none",
            "gradient_modes": [],
            "integrator_family": "adaptive_rk45",
            "checkpoint_mechanism": "dense_output",
        }

    # -- payload assembly ------------------------------------------------------

    def solve_payload(
        self,
        *,
        solve_s: float,
        observables: dict[str, Any],
        checksum: str,
        device_mb: float | None = None,
        solver_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.call_index += 1
        return {
            "payload": {
                "solve_s": solve_s,
                "observables": {k: np.asarray(v).tolist() for k, v in observables.items()},
                "checksum": {"algo": CHECKSUM_ALGO, "value": checksum},
                "peak_mem": {"host_mb": peak_host_mb(), "device_mb": device_mb},
                "env": self.env_capture(),
                "call_index": self.call_index,
                "solver_stats": solver_stats or {},
            }
        }
