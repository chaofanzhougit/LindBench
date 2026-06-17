"""Matrix runner: adapter subprocess orchestration and payload validation.

The harness's role is to validate and orchestrate, never to measure solver
time: solve_s always comes from the adapter's contract helper, and the only
harness-side clock use is the overhead audit (wall around the IPC exchange
minus reported solve time) — PROJECT_ANCHOR §6.4, §7.4(c).

Cold/warm semantics (RFC §4.6): cold = first call in a fresh process, one
process per cold repeat; warm = repeats after the first call within one
process. Fresh-process assertions: per-spawn cache-buster echo plus pairwise
distinct PIDs across cold repeats (§7.4d). The checksum guard re-verifies
every payload (§6.4).
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from adapters._contract.checksum import observables_checksum
from harness.problem_spec import ProblemSpec
from harness.protocol_config import ProtocolConfig, RepeatPolicy
from harness.stats import Summary, filter_throttled, required_warm_repeats, summarize

REPO_ROOT = Path(__file__).resolve().parent.parent

# The wall clock may resolve slightly below the child's own timer; anything
# beyond this slack means the adapter reported more solve time than elapsed.
_OVERHEAD_SLACK_S = 1e-4


class HarnessError(Exception):
    """Base class for runner failures."""


class AdapterProtocolError(HarnessError):
    """The adapter violated the wire protocol (framing, ids, hello)."""


class AdapterFailure(HarnessError):
    """The adapter answered ok=false or died."""


class IntegrityError(HarnessError):
    """A measurement cannot be trusted: checksum mismatch, stale process,
    impossible timing. The cell is rejected and the entry flagged."""


class _Checksum(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algo: str
    value: str


class _PeakMem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    host_mb: float
    device_mb: float | None


class _EnvCapture(BaseModel):
    model_config = ConfigDict(extra="allow")
    pid: int
    cache_buster: str


class SolvePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    solve_s: float
    observables: dict[str, list[float]]
    checksum: _Checksum
    peak_mem: _PeakMem
    env: _EnvCapture
    call_index: int
    solver_stats: dict[str, Any] = {}


class _LineChannel:
    """Newline-delimited reads from a pipe fd with a deadline."""

    def __init__(self, fd: int):
        self.fd = fd
        self.buffer = b""

    def readline(self, timeout_s: float) -> bytes:
        deadline = time.monotonic() + timeout_s
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no protocol line within {timeout_s}s")
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(self.fd, 65536)
            if not chunk:
                raise EOFError("adapter closed stdout")
            self.buffer += chunk
        line, _, self.buffer = self.buffer.partition(b"\n")
        return line


class AdapterClient:
    """One adapter subprocess speaking PROTOCOL.md, lockstep."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        timeout_s: float = 300.0,
        # Generous: Julia/JAX adapter startup on weak rented CPUs can take
        # minutes; the handshake is not a timed quantity (RFC §4.6).
        hello_timeout_s: float = 300.0,
        stderr_dir: Path | None = None,
    ):
        self.cmd = list(cmd)
        self.timeout_s = timeout_s
        self.token = uuid.uuid4().hex
        self._request_id = 0
        stderr_base = stderr_dir or Path(os.environ.get("TMPDIR", "/tmp"))
        stderr_base.mkdir(parents=True, exist_ok=True)
        self.stderr_path = stderr_base / f"adapter-{self.token}.stderr.log"
        env = {
            **os.environ,
            "LINDBENCH_CACHE_BUSTER": self.token,
            "LINDBENCH_ROOT": str(REPO_ROOT),
            "PYTHONPATH": str(REPO_ROOT),
        }
        self._stderr_handle = self.stderr_path.open("wb")
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_handle,
            env=env,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        self._channel = _LineChannel(self.proc.stdout.fileno())
        self.hello = self._handshake(hello_timeout_s)
        self.pid = int(self.hello["pid"])

    def _handshake(self, timeout_s: float) -> dict[str, Any]:
        hello = self._read_message(timeout_s)
        if hello.get("type") != "hello":
            raise AdapterProtocolError(f"expected hello, got {hello!r}{self._stderr_hint()}")
        if hello.get("cache_buster") != self.token:
            raise IntegrityError(
                "cache-buster echo mismatch: adapter is not the process the harness "
                f"spawned (fresh-process assertion, §7.4d){self._stderr_hint()}"
            )
        return hello

    def _read_message(self, timeout_s: float) -> dict[str, Any]:
        try:
            line = self._channel.readline(timeout_s)
        except (TimeoutError, EOFError) as exc:
            raise AdapterProtocolError(f"{exc}{self._stderr_hint()}") from exc
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdapterProtocolError(
                f"stdout is not protocol JSON: {line[:120]!r}{self._stderr_hint()}"
            ) from exc
        if not isinstance(message, dict):
            raise AdapterProtocolError(f"protocol message must be an object: {message!r}")
        return message

    def request(self, op: str, *, timeout_s: float | None = None, **params: Any) -> dict[str, Any]:
        assert self.proc.stdin is not None
        self._request_id += 1
        rid = self._request_id
        payload = json.dumps({"op": op, "id": rid, **params})
        try:
            self.proc.stdin.write(payload.encode() + b"\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError) as exc:
            raise AdapterFailure(f"adapter died before {op!r}{self._stderr_hint()}") from exc
        response = self._read_message(timeout_s or self.timeout_s)
        if response.get("id") != rid:
            raise AdapterProtocolError(f"response id {response.get('id')} != request id {rid}")
        if not response.get("ok"):
            error = response.get("error", {})
            raise AdapterFailure(
                f"{op} failed: {error.get('type', '?')}: {error.get('message', '?')}"
            )
        return response

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.request("shutdown", timeout_s=5.0)
            except HarnessError:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self._stderr_handle.close()

    def _stderr_hint(self) -> str:
        try:
            self._stderr_handle.flush()
            tail = self.stderr_path.read_text(errors="replace")[-800:]
        except OSError:
            return ""
        return f"\n--- adapter stderr tail ---\n{tail}" if tail.strip() else ""

    def __enter__(self) -> AdapterClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@dataclass(frozen=True)
class RepeatRecord:
    solve_s: float
    overhead_s: float
    checksum: str
    pid: int
    call_index: int
    cache_buster: str
    peak_host_mb: float
    peak_device_mb: float | None
    solver_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class CellMeasurement:
    problem_id: str
    cell: dict[str, int]
    variant: str
    task_id: str
    tolerance: dict[str, float]
    dtype: str
    device: str
    cold: list[RepeatRecord] = field(default_factory=list)
    warm: list[RepeatRecord] = field(default_factory=list)
    warm_discarded: list[RepeatRecord] = field(default_factory=list)
    warmup: RepeatRecord | None = None
    setup_s: float = 0.0
    compile_s: float | None = None
    observables: dict[str, list[float]] = field(default_factory=dict)
    adapter_env: dict[str, Any] = field(default_factory=dict)

    @property
    def warm_summary(self) -> Summary:
        return summarize([r.solve_s for r in self.warm])

    @property
    def cold_summary(self) -> Summary:
        return summarize([r.solve_s for r in self.cold])

    @property
    def overhead_summary(self) -> Summary:
        return summarize([r.overhead_s for r in self.cold + self.warm])

    @property
    def thermal_flagged(self) -> bool:
        return bool(self.warm_discarded)

    @property
    def solver_stats(self) -> dict[str, Any]:
        """Declared method/mechanism for this cell (constant across repeats)."""
        return self.warmup.solver_stats if self.warmup else {}


class CellRunner:
    """Runs one (problem, cell, variant, task, tolerance) cell to protocol."""

    def __init__(
        self,
        protocol: ProtocolConfig,
        *,
        policy: RepeatPolicy | None = None,
        adapter_timeout_s: float = 300.0,
        stderr_dir: Path | None = None,
    ):
        self.protocol = protocol
        self.policy = policy or protocol.repeats
        self.adapter_timeout_s = adapter_timeout_s
        self.stderr_dir = stderr_dir

    # -- payload validation ----------------------------------------------------

    def _check_solver_stats(self, stats: dict[str, Any], declared: dict[str, str]) -> None:
        """Per-cell method integrity (RFC §5.1 Q3, §4.2 Q1): the method the
        cell actually ran (solver_stats) must be a recognized class and must
        match what the adapter declared in capabilities. Closes the gap where
        a closed-division entry declares adaptive_rk45 but a cell silently runs
        something else (e.g. a multistep fallback)."""
        me = self.protocol.method_equivalence
        recognized_family = {*me.accepted, me.annotated_fallback, "other"}
        fam = stats.get("integrator_family")
        if fam is not None:
            if fam not in recognized_family:
                raise IntegrityError(f"unrecognized integrator_family {fam!r} in solver_stats")
            want = declared.get("integrator_family")
            if want and fam != want:
                raise IntegrityError(
                    f"per-cell method divergence: ran integrator_family {fam!r} but the "
                    f"adapter declared {want!r} (capability vs behaviour, RFC §5.1)"
                )
        mech = stats.get("checkpoint_mechanism")
        if mech is not None:
            if mech not in self.protocol.observables.checkpoint_mechanisms:
                raise IntegrityError(f"unrecognized checkpoint_mechanism {mech!r} in solver_stats")
            want = declared.get("checkpoint_mechanism")
            if want and mech != want:
                raise IntegrityError(
                    f"per-cell checkpoint divergence: ran {mech!r} but the adapter "
                    f"declared {want!r} (RFC §4.2)"
                )

    def _validated_solve(
        self,
        client: AdapterClient,
        handle: str,
        *,
        tolerance: dict[str, float],
        task: dict[str, Any],
        call_index: int,
        expected_names: set[str],
        expected_len: int,
        declared_solver: dict[str, str],
    ) -> tuple[RepeatRecord, dict[str, list[float]]]:
        wall_start = time.perf_counter()
        response = client.request(
            "solve", handle=handle, tolerance=tolerance, task=task, call_index=call_index
        )
        wall_s = time.perf_counter() - wall_start
        payload = SolvePayload.model_validate(response["payload"])

        if payload.checksum.algo != self.protocol.checksum.algo:
            raise IntegrityError(
                f"unknown checksum algo {payload.checksum.algo!r} "
                f"(expected {self.protocol.checksum.algo})"
            )
        recomputed = observables_checksum(payload.observables)
        if recomputed != payload.checksum.value:
            raise IntegrityError(
                "checksum mismatch: returned observables are not the arrays the "
                "timer stopped on (async early-return guard, PROTOCOL.md §3.3) "
                f"[adapter {client.hello.get('adapter')}]"
            )
        if set(payload.observables) != expected_names:
            raise IntegrityError(
                f"observable set {sorted(payload.observables)} != spec {sorted(expected_names)}"
            )
        for name, series in payload.observables.items():
            if len(series) != expected_len:
                raise IntegrityError(f"{name}: {len(series)} values != {expected_len} checkpoints")
        if payload.env.cache_buster != client.token:
            raise IntegrityError("cache-buster echo mismatch in solve payload")
        if payload.env.pid != client.pid:
            raise IntegrityError("payload pid differs from handshake pid")
        if payload.call_index != call_index:
            raise IntegrityError(
                f"call_index {payload.call_index} != expected {call_index} "
                "(state leaked across what should be isolated calls?)"
            )
        overhead_s = wall_s - payload.solve_s
        if overhead_s < -_OVERHEAD_SLACK_S:
            raise IntegrityError(
                f"adapter reported solve_s {payload.solve_s:.6f}s exceeding harness "
                f"wall time {wall_s:.6f}s — impossible timing"
            )
        record = RepeatRecord(
            solve_s=payload.solve_s,
            overhead_s=max(overhead_s, 0.0),
            checksum=payload.checksum.value,
            pid=payload.env.pid,
            call_index=payload.call_index,
            cache_buster=payload.env.cache_buster,
            peak_host_mb=payload.peak_mem.host_mb,
            peak_device_mb=payload.peak_mem.device_mb,
            solver_stats=dict(payload.solver_stats),
        )
        self._check_solver_stats(payload.solver_stats, declared_solver)
        return record, payload.observables

    @staticmethod
    def _declared_solver(client: AdapterClient) -> dict[str, str]:
        caps = client.request("capabilities")["capabilities"]
        return {
            k: caps[k]
            for k in ("integrator_family", "checkpoint_mechanism")
            if isinstance(caps.get(k), str)
        }

    # -- cell orchestration ------------------------------------------------------

    def run_cell(
        self,
        adapter_cmd: Sequence[str],
        spec: ProblemSpec,
        *,
        cell: dict[str, int] | None = None,
        variant: str | None = None,
        task_id: str = "T1",
        task_params: dict[str, Any] | None = None,
        tolerance: dict[str, float] | None = None,
        dtype: str = "complex128",
        device: str = "cpu",
        seed: int | None = None,
        thermal_flag_provider: Callable[[], bool] | None = None,
    ) -> CellMeasurement:
        cell = dict(cell or {})
        variant = variant or spec.default_variant
        task = dict(task_params or {})
        tolerance = dict(tolerance or {"rtol": 1e-8, "atol": 1e-8})
        expected_names = {o.name for o in spec.observables}
        expected_len = spec.checkpoints.n
        prepare_args = {
            "problem": spec.raw,
            "cell": cell,
            "variant": variant,
            "dtype": dtype,
            "device": device,
            "task_id": task_id,
        }
        measurement = CellMeasurement(
            problem_id=spec.meta.id,
            cell=cell,
            variant=variant,
            task_id=task_id,
            tolerance=tolerance,
            dtype=dtype,
            device=device,
        )

        # Cold repeats: one fresh process each (RFC §4.6).
        for _ in range(self.policy.n_cold_min):
            with self._spawn(adapter_cmd) as client:
                declared_solver = self._declared_solver(client)
                prep = client.request("prepare", **prepare_args)
                if seed is not None:
                    client.request("seed", value=seed)
                record, _ = self._validated_solve(
                    client,
                    prep["handle"],
                    tolerance=tolerance,
                    task=task,
                    call_index=1,
                    expected_names=expected_names,
                    expected_len=expected_len,
                    declared_solver=declared_solver,
                )
                measurement.cold.append(record)
        self._assert_fresh_processes(measurement.cold)

        # Warm repeats: one process; the first call is the discarded warmup.
        with self._spawn(adapter_cmd) as client:
            declared_solver = self._declared_solver(client)
            prep = client.request("prepare", **prepare_args)
            measurement.setup_s = float(prep["setup_s"])
            compile_s = prep.get("compile_s")
            measurement.compile_s = None if compile_s is None else float(compile_s)
            measurement.adapter_env = dict(client.hello)
            if seed is not None:
                client.request("seed", value=seed)

            call_index = 1
            warmup, observables = self._validated_solve(
                client,
                prep["handle"],
                tolerance=tolerance,
                task=task,
                call_index=call_index,
                expected_names=expected_names,
                expected_len=expected_len,
                declared_solver=declared_solver,
            )
            measurement.warmup = warmup
            measurement.observables = observables

            n_target = required_warm_repeats(warmup.solve_s, self.policy)
            rerun_budget = self.policy.max_thermal_reruns * n_target
            attempts = 0
            while len(measurement.warm) < n_target:
                if attempts > n_target + rerun_budget:
                    raise HarnessError(
                        f"thermal rerun budget exhausted: {len(measurement.warm_discarded)} "
                        f"of {attempts} warm repeats throttled (RFC §4.6 hygiene)"
                    )
                attempts += 1
                call_index += 1
                record, observables = self._validated_solve(
                    client,
                    prep["handle"],
                    tolerance=tolerance,
                    task=task,
                    call_index=call_index,
                    expected_names=expected_names,
                    expected_len=expected_len,
                    declared_solver=declared_solver,
                )
                flagged = thermal_flag_provider() if thermal_flag_provider else False
                kept = filter_throttled([flagged]).kept
                if kept:
                    measurement.warm.append(record)
                    measurement.observables = observables
                else:
                    measurement.warm_discarded.append(record)
                # Re-evaluate the repeat policy against the live median (a cell
                # estimated slow can turn out sub-100 ms, requiring n=15).
                if len(measurement.warm) >= 2:
                    n_target = max(
                        n_target,
                        required_warm_repeats(measurement.warm_summary.median, self.policy),
                    )
                    rerun_budget = self.policy.max_thermal_reruns * n_target

            if {r.pid for r in measurement.warm} != {client.pid}:
                raise IntegrityError("warm repeats crossed process boundaries")

        return measurement

    def _spawn(self, adapter_cmd: Sequence[str]) -> AdapterClient:
        return AdapterClient(
            adapter_cmd, timeout_s=self.adapter_timeout_s, stderr_dir=self.stderr_dir
        )

    @staticmethod
    def _assert_fresh_processes(cold: list[RepeatRecord]) -> None:
        pids = [r.pid for r in cold]
        tokens = [r.cache_buster for r in cold]
        if len(set(pids)) != len(pids) or len(set(tokens)) != len(tokens):
            raise IntegrityError(
                "cold repeats are not process-isolated: duplicate pid or cache buster "
                f"(pids={pids}) — fresh-process assertion §7.4d"
            )
        for record in cold:
            if record.call_index != 1:
                raise IntegrityError("a cold repeat was not the first call in its process")
