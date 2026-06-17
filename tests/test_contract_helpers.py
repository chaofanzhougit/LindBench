"""Contract-helper unit tests: timing boundary behaviour and the canonical
checksum (PROTOCOL.md §3.3, §6). Full through-the-harness metamorphic tests
live in test_harness_metamorphic.py.
"""

import time

import numpy as np

from adapters._contract.adapter_base import contract_version
from adapters._contract.checksum import canonicalize_observables, observables_checksum
from adapters._contract.timing import peak_host_mb, timed_call, timed_solve
from harness.protocol_config import load_protocol

SLEEP_S = 0.08
# Generous: shared CI runners overshoot sleeps; never undershoots below the ask.
OVERSHOOT_TOLERANCE_S = 0.10


def test_timed_solve_measures_work_inside_the_boundary() -> None:
    def solve() -> dict[str, list[float]]:
        time.sleep(SLEEP_S)
        return {"o": [1.0, 2.0]}

    result = timed_solve(solve)
    assert SLEEP_S <= result.solve_s <= SLEEP_S + OVERSHOOT_TOLERANCE_S
    assert result.checksum == observables_checksum(result.observables)


def test_timed_solve_includes_sync_and_materialization() -> None:
    events: list[str] = []

    def solve() -> dict[str, list[float]]:
        events.append("solve")
        return {"o": [0.0]}

    def sync() -> None:
        events.append("sync")
        time.sleep(SLEEP_S)

    result = timed_solve(solve, sync_fn=sync)
    assert events == ["solve", "sync"]
    assert result.solve_s >= SLEEP_S  # sync time is inside the boundary


def test_canonicalization_forces_float64_host_arrays() -> None:
    obs = canonicalize_observables({"a": [1, 2, 3], "b": np.array([0.5, 0.25], np.float32)})
    assert all(v.dtype == np.float64 and v.flags["C_CONTIGUOUS"] for v in obs.values())


def test_checksum_is_order_insensitive_and_content_sensitive() -> None:
    base = {"x": np.arange(3.0), "y": np.ones(2)}
    permuted = {"y": np.ones(2), "x": np.arange(3.0)}
    assert observables_checksum(base) == observables_checksum(permuted)

    tweaked = {"x": np.arange(3.0), "y": np.nextafter(np.ones(2), 2.0)}
    assert observables_checksum(base) != observables_checksum(tweaked)

    renamed = {"x2": np.arange(3.0), "y": np.ones(2)}
    assert observables_checksum(base) != observables_checksum(renamed)


def test_checksum_distinguishes_shape() -> None:
    flat = {"o": np.array([1.0, 2.0, 3.0, 4.0])}
    square = {"o": np.array([[1.0, 2.0], [3.0, 4.0]])}
    assert observables_checksum(flat) != observables_checksum(square)


def test_timed_call_returns_result_and_duration() -> None:
    value, seconds = timed_call(lambda: 42)
    assert value == 42
    assert seconds >= 0


def test_peak_host_mb_is_sane() -> None:
    mb = peak_host_mb()
    assert 1.0 < mb < 1_000_000.0


def test_contract_version_matches_protocol_toml() -> None:
    assert contract_version() == load_protocol().protocol.contract_version
