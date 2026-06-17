"""Execute a session manifest on the current machine.

This is the single measurement executor: the local CPU dry-run, the rented
smoke run, and the official GPU session all run this script — session.py
merely provisions a host and invokes it there (PROJECT_ANCHOR §5.2.3).

Resumable and idempotent: every cell is identity-addressed and skipped if its
artifact exists (§5.2.4). GPU cells require NVML (host fingerprint + 1 Hz
telemetry, §5.1); thermally-flagged warm repeats are discarded and rerun by
the CellRunner (RFC §4.6).

`--dry-run` is the §5.2.5 gate: GPU cells are swapped to CPU-mode equivalents
(entries with no CPU path are recorded N/S), a reduced repeat policy applies,
and a certificate bound to (manifest hash, commit) is written for session.py
to verify. Dry-run cells are tagged so they can never be mistaken for
measurements.

Usage: uv run python scripts/run_manifest.py manifests/smoke.toml [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.dryrun import DryRunCertificate, git_commit, git_dirty, write_certificate
from harness.entries import REGISTRY, adapter_command, entry_name
from harness.gpu_telemetry import GpuTelemetry, host_fingerprint, nvml_available
from harness.manifest import ExpandedCell, Manifest, load_manifest
from harness.metrics import normalized_rmse
from harness.problem_spec import load_problem_by_id
from harness.protocol_config import RepeatPolicy, load_protocol
from harness.results_io import cell_identity_path, write_cell
from harness.runner import CellRunner, HarnessError
from harness.schema import CellRecord
from harness.truth import truth_and_scales

# Correctness-only repeats for dry-runs and smoke (never official statistics).
QUICK_POLICY = RepeatPolicy(
    n_cold_min=1, n_warm_min=2, n_warm_fast=2, fast_threshold_s=0.0, max_thermal_reruns=3
)

DRYRUN_TIER = "T-CPU-dry"


def to_cpu_equivalent(cell: ExpandedCell) -> ExpandedCell | None:
    """§5.2.5: the dry-run swaps GPU entries for CPU-mode equivalents;
    GPU-only entries have none and are recorded N/S."""
    if cell.device == "cpu":
        return cell
    if not REGISTRY[cell.entry_key].supports("cpu"):
        return None
    return cell.model_copy(update={"device": "cpu", "entry": entry_name(cell.entry_key, "cpu")})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="reduced repeat policy (smoke; implied by --dry-run); never official",
    )
    parser.add_argument("--adapter-timeout", type=float, default=3600.0)
    args = parser.parse_args()

    manifest: Manifest = load_manifest(args.manifest)
    protocol = load_protocol()
    cells = manifest.expand(protocol)
    meta = manifest.manifest

    season, tier, division = meta.season, meta.tier, meta.division
    n_ns = 0
    if args.dry_run:
        season, tier, division = f"{meta.season}-dryrun", DRYRUN_TIER, "dev"
        swapped: list[ExpandedCell] = []
        for cell in cells:
            cpu_cell = to_cpu_equivalent(cell)
            if cpu_cell is None:
                n_ns += 1
                print(f"[n/s ] {cell.entry} {cell.problem}{cell.cell}: no CPU path; smoke-gated")
            else:
                swapped.append(cpu_cell)
        cells = swapped

    needs_gpu = any(c.device == "cuda" for c in cells)
    telemetry: GpuTelemetry | None = None
    gpu_log_ref: str | None = None
    if needs_gpu:
        if not nvml_available():
            print("FATAL: cuda cells in manifest but nvidia-smi/NVML unavailable (§5.1)")
            return 2
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        session_dir = args.results_dir / season / "telemetry"
        session_dir.mkdir(parents=True, exist_ok=True)
        fingerprint_path = session_dir / f"host-{stamp}.json"
        import json

        fingerprint_path.write_text(json.dumps(host_fingerprint(), indent=2))
        log_path = session_dir / f"gpu-{stamp}.csv"
        gpu_log_ref = str(log_path.relative_to(args.results_dir))
        telemetry = GpuTelemetry(log_path, interval_s=protocol.hygiene.telemetry_interval_s).start()
        print(f"telemetry: {gpu_log_ref} (fingerprint {fingerprint_path.name})")

    policy = QUICK_POLICY if (args.quick or args.dry_run) else protocol.repeats
    runner = CellRunner(protocol, policy=policy, adapter_timeout_s=args.adapter_timeout)
    thermal_provider = telemetry.consume_thermal_flag if telemetry else None

    done = failed = skipped = 0
    t_start = time.perf_counter()
    try:
        for cell in cells:
            tag = f"{cell.entry} {cell.problem}{cell.cell or ''} rtol={cell.tolerance['rtol']:.0e}"
            path = cell_identity_path(
                args.results_dir,
                season=season,
                entry=cell.entry,
                division=division,
                tier=tier,
                dtype="complex128",
                problem=cell.problem,
                variant=cell.variant,
                task=cell.task,
                dim_cell=cell.cell,
                tolerance=cell.tolerance,
            )
            if path.exists():
                skipped += 1
                print(f"[skip] {tag}")
                continue
            cmd = adapter_command(cell.entry_key, cell.device, REPO_ROOT)
            if cmd is None:
                failed += 1
                print(f"[FAIL] {tag}: environment not provisioned (envs/{cell.entry_key})")
                continue
            spec = load_problem_by_id(cell.problem)
            t_cell = time.perf_counter()
            try:
                measurement = runner.run_cell(
                    cmd,
                    spec,
                    cell=cell.cell,
                    variant=cell.variant,
                    task_id=cell.task,
                    tolerance=cell.tolerance,
                    device=cell.device,
                    thermal_flag_provider=thermal_provider if cell.device == "cuda" else None,
                )
            except HarnessError as exc:
                failed += 1
                print(f"[FAIL] {tag}: {exc}")
                continue
            try:
                truth, scales = truth_and_scales(cell.problem, cell.cell, cell.variant, cell.task)
                error = normalized_rmse(measurement.observables, truth, scales).value
            except (FileNotFoundError, KeyError, ValueError) as exc:
                error = None
                print(f"[warn] {tag}: no certified truth for this cell ({exc})")
            record = CellRecord.from_measurement(
                measurement,
                entry=cell.entry,
                division=division,
                tier=tier,
                season=season,
                protocol_version=protocol.protocol.version,
                error_metric_value=error,
                gpu_clock_log_ref=gpu_log_ref if cell.device == "cuda" else None,
            )
            result = write_cell(args.results_dir, record)
            done += 1
            eps = "n/a" if error is None else f"{error:.3e}"
            print(
                f"[cell] {tag}: eps={eps} warm={record.warm_median_s:.4f}s "
                f"cold={record.cold_median_s:.4f}s ({time.perf_counter() - t_cell:.1f}s)"
                f" -> {result.path.name}"
            )
            if cell.device == "cuda":
                # RFC §4.6 hygiene: consumer thermals need idle between cells.
                if tier.startswith("T-C"):
                    time.sleep(protocol.hygiene.gpu_idle_between_cells_s)
    finally:
        if telemetry is not None:
            snap = telemetry.stop()
            print(f"telemetry: {snap.n_samples} samples, {snap.n_throttled} throttled")

    minutes = (time.perf_counter() - t_start) / 60
    print(
        f"manifest {meta.name} [{'dry-run' if args.dry_run else tier}] finished in "
        f"{minutes:.1f} min: {done} measured, {skipped} skipped, {n_ns} n/s, {failed} failed"
    )

    if args.dry_run:
        cert = DryRunCertificate(
            manifest_name=meta.name,
            manifest_hash=manifest.hash(),
            commit=git_commit(REPO_ROOT),
            dirty=git_dirty(REPO_ROOT),
            completed_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            cells_total=len(cells) + n_ns,
            cells_measured=done,
            cells_skipped=skipped,
            cells_ns=n_ns,
            cells_failed=failed,
        )
        path = write_certificate(args.results_dir, cert)
        status = "INVALID (dirty tree)" if cert.dirty else ("FAILED" if failed else "PASS")
        print(f"dry-run certificate: {path.name} [{status}]")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
