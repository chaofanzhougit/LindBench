"""GPU telemetry: host fingerprint and 1 Hz clock/thermal/power logging.

Implements RFC §4.5/§4.6 hygiene and the PROJECT_ANCHOR §5.1 rented-host
mitigation: every official GPU run records the host fingerprint (GPU UUID,
VBIOS, power limit, driver) and a 1 Hz sample log; thermally-flagged repeats
are discarded and rerun by the CellRunner via `consume_thermal_flag`.

Everything that touches `nvidia-smi` is isolated behind subprocess calls so
the parsing logic stays testable on machines without a GPU (tests feed
synthetic CSV — no GPU usage in tests, §9).
"""

from __future__ import annotations

import csv
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

FINGERPRINT_FIELDS = (
    "index",
    "uuid",
    "name",
    "driver_version",
    "vbios_version",
    "power.limit",
    "memory.total",
    "pcie.link.gen.current",
    "pcie.link.width.current",
)

SAMPLE_FIELDS = (
    "timestamp",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "utilization.gpu",
    "memory.used",
)

# Field names were renamed upstream (clocks_throttle_reasons -> clocks_event_reasons);
# probe which set the installed driver speaks.
THROTTLE_FIELD_SETS = (
    (
        "clocks_event_reasons.hw_thermal_slowdown",
        "clocks_event_reasons.sw_thermal_slowdown",
    ),
    (
        "clocks_throttle_reasons.hw_thermal_slowdown",
        "clocks_throttle_reasons.sw_thermal_slowdown",
    ),
)


def parse_csv_row(line: str, fields: tuple[str, ...]) -> dict[str, str]:
    """One `nvidia-smi --format=csv,noheader` line -> {field: value}."""
    values = [v.strip() for v in line.strip().split(", ")]
    if len(values) != len(fields):
        raise ValueError(f"expected {len(fields)} fields, got {len(values)}: {line!r}")
    return dict(zip(fields, values, strict=True))


def is_throttled(sample: dict[str, str], throttle_fields: tuple[str, str]) -> bool:
    """True if any thermal-slowdown reason is active in this sample."""
    return any(sample.get(f, "").strip() == "Active" for f in throttle_fields)


def _query(fields: tuple[str, ...], smi: str = "nvidia-smi") -> list[str]:
    out = subprocess.run(
        [smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line.strip()]


def nvml_available(smi: str = "nvidia-smi") -> bool:
    """Provider requirement (§5.1): NVML must be exposed or the host is
    disqualified for official runs."""
    try:
        return bool(_query(("uuid",), smi))
    except (OSError, subprocess.SubprocessError):
        return False


def host_fingerprint(smi: str = "nvidia-smi") -> list[dict[str, str]]:
    """Per-GPU identity records for results metadata (§5.1 mitigation)."""
    return [parse_csv_row(line, FINGERPRINT_FIELDS) for line in _query(FINGERPRINT_FIELDS, smi)]


def detect_throttle_fields(smi: str = "nvidia-smi") -> tuple[str, str]:
    for candidate in THROTTLE_FIELD_SETS:
        try:
            _query(candidate, smi)
            return candidate
        except (OSError, subprocess.SubprocessError):
            continue
    raise RuntimeError(
        "nvidia-smi exposes no thermal-slowdown query fields; "
        "host fails the §5.1 provider requirement for official runs"
    )


@dataclass
class TelemetrySnapshot:
    n_samples: int
    n_throttled: int


class GpuTelemetry:
    """Background 1 Hz sampler writing a CSV log next to the results.

    `consume_thermal_flag()` reports whether any throttled sample arrived
    since the previous call — the shape CellRunner's thermal_flag_provider
    expects (one call per warm repeat).
    """

    def __init__(self, log_path: Path, *, interval_s: float = 1.0, smi: str = "nvidia-smi"):
        self.log_path = log_path
        self.interval_s = interval_s
        self.smi = smi
        self.throttle_fields = detect_throttle_fields(smi)
        self._fields = SAMPLE_FIELDS + self.throttle_fields
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._n_samples = 0
        self._n_throttled = 0
        self._consumed_throttled = 0

    def _run(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if fh.tell() == 0:
                writer.writerow(self._fields)
            while not self._stop.wait(self.interval_s):
                try:
                    lines = _query(self._fields, self.smi)
                except (OSError, subprocess.SubprocessError):
                    continue  # transient NVML hiccup; the gap is visible in the log
                throttled = False
                for line in lines:
                    sample = parse_csv_row(line, self._fields)
                    writer.writerow([sample[f] for f in self._fields])
                    throttled = throttled or is_throttled(sample, self.throttle_fields)
                fh.flush()
                with self._lock:
                    self._n_samples += 1
                    if throttled:
                        self._n_throttled += 1

    def start(self) -> GpuTelemetry:
        self._thread = threading.Thread(target=self._run, name="gpu-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> TelemetrySnapshot:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 15)
        with self._lock:
            return TelemetrySnapshot(self._n_samples, self._n_throttled)

    def consume_thermal_flag(self) -> bool:
        with self._lock:
            new = self._n_throttled - self._consumed_throttled
            self._consumed_throttled = self._n_throttled
            return new > 0

    def __enter__(self) -> GpuTelemetry:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def idle_between_cells(seconds: float, *, tier: str) -> None:
    """RFC §4.6 hygiene: >= 60 s idle between GPU cells on consumer tiers."""
    if tier.startswith("T-C"):
        time.sleep(seconds)
