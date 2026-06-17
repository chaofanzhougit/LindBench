"""Phase-2 dev work-precision sweep on local CPU (PROJECT_ANCHOR §8 phase 2).

T-CPU **dev** numbers: local machine, reduced repeat policy, division="dev",
season="dev" — explicitly NOT official (official CPU numbers come from one
fixed rented instance, anchor §5.1). The point is the first real end-to-end
work-precision curves for A1 / A2(N=128) / S1(N=20) across the three
conformant adapters.

CPU-only, local, no cloud (no --confirm needed per §9). Resumable: completed
cells are skipped by identity before anything runs (§5.2.4).

Usage: uv run python scripts/dev_curves.py [--entries qutip dynamiqs quantumtoolbox_jl]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.entries import adapter_command
from harness.metrics import normalized_rmse
from harness.problem_spec import load_problem_by_id
from harness.protocol_config import RepeatPolicy, load_protocol
from harness.results_io import cell_identity_path, write_cell
from harness.runner import CellRunner, HarnessError
from harness.schema import CellRecord
from harness.truth import truth_and_scales

DIVISION, TIER, SEASON, DTYPE = "dev", "T-CPU-dev", "dev", "complex128"

# Reduced for dev wall-clock; official seasons use protocol.toml [repeats].
DEV_POLICY = RepeatPolicy(
    n_cold_min=1, n_warm_min=5, n_warm_fast=7, fast_threshold_s=0.1, max_thermal_reruns=3
)

TARGETS = (
    ("A1", {}, "default"),
    ("A2", {"N": 128}, "lindblad"),
    ("S1", {"N": 20}, "rotating"),
)

ENTRY_NAMES = {
    "qutip": "qutip-cpu",
    "dynamiqs": "dynamiqs-cpu",
    "quantumtoolbox_jl": "quantumtoolbox_jl-cpu",
}


def adapter_cmd(entry: str) -> list[str]:
    cmd = adapter_command(entry, "cpu")
    if cmd is None:
        raise RuntimeError(f"{entry} environment not provisioned (see envs/README.md)")
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries", nargs="+", default=list(ENTRY_NAMES))
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    protocol = load_protocol()
    ladder = protocol.tolerance_ladder.values
    runner = CellRunner(protocol, policy=DEV_POLICY, adapter_timeout_s=1800.0)
    total = len(args.entries) * len(TARGETS) * len(ladder)
    print(
        f"dev sweep: {len(args.entries)} entries x {len(TARGETS)} problems x "
        f"{len(ladder)} tolerances = {total} cells (completed cells skipped)"
    )

    done = failed = skipped = 0
    t_sweep = time.perf_counter()
    for entry in args.entries:
        entry_name = ENTRY_NAMES[entry]
        cmd = adapter_cmd(entry)
        for problem_id, cell, variant in TARGETS:
            spec = load_problem_by_id(problem_id)
            truth, scales = truth_and_scales(problem_id, cell, variant)
            for tol in ladder:
                tolerance = {"rtol": tol, "atol": tol}
                path = cell_identity_path(
                    args.results_dir,
                    season=SEASON,
                    entry=entry_name,
                    division=DIVISION,
                    tier=TIER,
                    dtype=DTYPE,
                    problem=problem_id,
                    variant=variant,
                    task="T1",
                    dim_cell=cell,
                    tolerance=tolerance,
                )
                tag = f"{entry_name} {problem_id}{cell or ''} rtol={tol:.0e}"
                if path.exists():
                    skipped += 1
                    print(f"[skip] {tag}")
                    continue
                t_cell = time.perf_counter()
                try:
                    measurement = runner.run_cell(
                        cmd, spec, cell=cell, variant=variant, tolerance=tolerance
                    )
                except HarnessError as exc:
                    failed += 1
                    print(f"[FAIL] {tag}: {exc}")
                    continue
                error = normalized_rmse(measurement.observables, truth, scales).value
                record = CellRecord.from_measurement(
                    measurement,
                    entry=entry_name,
                    division=DIVISION,
                    tier=TIER,
                    season=SEASON,
                    protocol_version=protocol.protocol.version,
                    error_metric_value=error,
                )
                result = write_cell(args.results_dir, record)
                done += 1
                print(
                    f"[cell] {tag}: eps={error:.3e} warm={record.warm_median_s:.4f}s "
                    f"cold={record.cold_median_s:.4f}s ({time.perf_counter() - t_cell:.1f}s)"
                    f" -> {result.path.name}"
                )
    print(
        f"sweep finished in {(time.perf_counter() - t_sweep) / 60:.1f} min: "
        f"{done} measured, {skipped} skipped, {failed} failed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
