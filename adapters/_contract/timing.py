"""The shared timing helper — the ONLY place solve timing may be implemented
(PROJECT_ANCHOR §9; boundary semantics RFC §4.6, PROTOCOL.md §3.3).

`timed_solve` realizes: start -> solve invocation; stop -> after device sync
and host materialization of every observable as a standard float64 array. The
checksum is computed from exactly the arrays that the timer stopped on.
"""

from __future__ import annotations

import resource
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from adapters._contract.checksum import canonicalize_observables, observables_checksum


@dataclass(frozen=True)
class TimedSolve:
    observables: dict[str, np.ndarray]
    solve_s: float
    checksum: str


def timed_solve(
    solve_fn: Callable[[], Mapping[str, Any]],
    *,
    sync_fn: Callable[[], None] | None = None,
) -> TimedSolve:
    """Run a solve inside the normative timing boundary.

    `solve_fn` invokes the library solve and returns observables in whatever
    (possibly device-resident, possibly lazy) form the library produces;
    `sync_fn` performs the mandatory device synchronization for GPU backends
    (None on CPU). Canonicalization to host float64 arrays happens BEFORE the
    timer stops — materialization cost is part of solve time by definition.
    """
    t_start = time.perf_counter_ns()
    raw = solve_fn()
    if sync_fn is not None:
        sync_fn()
    observables = canonicalize_observables(raw)
    t_stop = time.perf_counter_ns()
    return TimedSolve(
        observables=observables,
        solve_s=(t_stop - t_start) / 1e9,
        checksum=observables_checksum(observables),
    )


def timed_call(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Time a setup/compile step (prepare-phase accounting, PROTOCOL.md §3.2)."""
    t_start = time.perf_counter_ns()
    result = fn()
    t_stop = time.perf_counter_ns()
    return result, (t_stop - t_start) / 1e9


def peak_host_mb() -> float:
    """Peak RSS of this process in MiB (ru_maxrss: bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
