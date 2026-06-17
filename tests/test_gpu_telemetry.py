"""GPU telemetry: parsing, throttle detection, and the sampler loop against a
stub nvidia-smi (no GPU in tests, PROJECT_ANCHOR §9)."""

import csv
import stat
import time
from pathlib import Path

import pytest

from harness.gpu_telemetry import (
    FINGERPRINT_FIELDS,
    GpuTelemetry,
    host_fingerprint,
    is_throttled,
    nvml_available,
    parse_csv_row,
)

THROTTLE_FIELDS = (
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.sw_thermal_slowdown",
)


def test_parse_csv_row_roundtrip() -> None:
    line = (
        "0, GPU-abc, NVIDIA H100 80GB HBM3, 565.57.01, 96.00.99.00.01, 700.00 W, 81559 MiB, 5, 16"
    )
    row = parse_csv_row(line, FINGERPRINT_FIELDS)
    assert row["uuid"] == "GPU-abc"
    assert row["power.limit"] == "700.00 W"
    assert row["pcie.link.width.current"] == "16"


def test_parse_csv_row_arity_mismatch() -> None:
    with pytest.raises(ValueError, match="expected"):
        parse_csv_row("a, b", FINGERPRINT_FIELDS)


def test_is_throttled() -> None:
    assert not is_throttled({f: "Not Active" for f in THROTTLE_FIELDS}, THROTTLE_FIELDS)
    assert is_throttled(
        {THROTTLE_FIELDS[0]: "Active", THROTTLE_FIELDS[1]: "Not Active"}, THROTTLE_FIELDS
    )


def make_stub_smi(tmp_path: Path, throttle_file: Path) -> str:
    """A fake nvidia-smi answering --query-gpu with one synthetic value per
    requested field; throttle fields echo the state file."""
    script = tmp_path / "nvidia-smi"
    script.write_text(
        "#!/bin/bash\n"
        'query="${1#--query-gpu=}"\n'
        f'state=$(cat "{throttle_file}")\n'
        'IFS=, read -ra fields <<< "$query"\n'
        'line=""\n'
        'for f in "${fields[@]}"; do\n'
        '  case "$f" in *slowdown*) v="$state";; *) v="1234";; esac\n'
        '  if [ -z "$line" ]; then line="$v"; else line="$line, $v"; fi\n'
        "done\n"
        'echo "$line"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


@pytest.fixture
def stub_smi(tmp_path: Path) -> tuple[str, Path]:
    throttle_file = tmp_path / "throttle_state"
    throttle_file.write_text("Not Active")
    return make_stub_smi(tmp_path, throttle_file), throttle_file


def test_stub_fingerprint_and_nvml(stub_smi: tuple[str, Path]) -> None:
    smi, _ = stub_smi
    assert nvml_available(smi)
    fingerprint = host_fingerprint(smi)
    assert len(fingerprint) == 1
    assert fingerprint[0]["uuid"] == "1234"


def test_nvml_unavailable_without_binary() -> None:
    assert not nvml_available("/nonexistent/nvidia-smi")


def test_sampler_logs_and_flags_throttle(stub_smi: tuple[str, Path], tmp_path: Path) -> None:
    smi, throttle_file = stub_smi
    log = tmp_path / "gpu.csv"
    telemetry = GpuTelemetry(log, interval_s=0.05, smi=smi).start()
    try:
        time.sleep(0.4)
        assert not telemetry.consume_thermal_flag()  # nothing throttled yet
        throttle_file.write_text("Active")
        time.sleep(0.4)
        assert telemetry.consume_thermal_flag()  # new throttled samples seen
        throttle_file.write_text("Not Active")
        telemetry.consume_thermal_flag()  # reset watermark
        time.sleep(0.3)
        assert not telemetry.consume_thermal_flag()
    finally:
        snapshot = telemetry.stop()
    assert snapshot.n_samples > 3
    assert 0 < snapshot.n_throttled < snapshot.n_samples
    with log.open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0][0] == "timestamp"
    assert len(rows) - 1 == snapshot.n_samples


def test_telemetry_requires_throttle_fields(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="provider requirement"):
        GpuTelemetry(tmp_path / "x.csv", smi="/nonexistent/nvidia-smi")
