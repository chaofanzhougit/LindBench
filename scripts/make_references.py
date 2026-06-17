"""Generate and certify dual-framework references (RFC §4.4.1, §4.4.4).

Two independent frameworks solve the same cell at rtol = atol = 1e-12; the
reference is accepted only if they agree to <= 1e-9 in the normative metric
(disagreement is a finding and blocks the cell). The published reference is
the arithmetic mean of the two; 'from_reference' scales are frozen from it
and recorded in the certificate. The N-vs-2N truncation shift (§4.4.4) is
certified alongside.

CPU-only, local, no cloud resources (hence no --confirm; PROJECT_ANCHOR §9
requires it only for scripts that can provision cloud machines). Idempotent:
existing reference files are never overwritten (results discipline).

Usage: uv run python scripts/make_references.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from harness.metrics import normalized_rmse, reference_agreement
from harness.problem_spec import load_problem_by_id
from harness.protocol_config import RepeatPolicy, load_protocol
from harness.references import REFERENCES_DIR, reference_path
from harness.runner import CellRunner

# Reference solves need correctness, not statistics.
REFERENCE_POLICY = RepeatPolicy(
    n_cold_min=1, n_warm_min=1, n_warm_fast=1, fast_threshold_s=0.0, max_thermal_reruns=1
)

PROBLEM, VARIANT, TASK = "S1", "rotating", "T1"
CELLS = ({"N": 20}, {"N": 40})  # N=40 doubles as the §4.4.4 truncation probe for N=20

FRAMEWORK_A = "qutip"
FRAMEWORK_B = "quantumtoolbox_jl"


def adapter_cmd(entry: str) -> list[str]:
    if entry == "quantumtoolbox_jl":
        julia = shutil.which("julia")
        if julia is None:
            raise RuntimeError("julia not on PATH")
        return [
            julia,
            f"--project={REPO_ROOT / 'envs' / entry}",
            "--startup-file=no",
            str(REPO_ROOT / "adapters" / entry / "adapter.jl"),
        ]
    return [
        str(REPO_ROOT / "envs" / entry / ".venv" / "bin" / "python"),
        str(REPO_ROOT / "adapters" / entry / "adapter.py"),
    ]


def solve_reference(entry: str, cell: dict[str, int], protocol) -> dict:
    spec = load_problem_by_id(PROBLEM)
    runner = CellRunner(protocol, policy=REFERENCE_POLICY, adapter_timeout_s=1800.0)
    tolerance = {"rtol": protocol.reference.rtol, "atol": protocol.reference.atol}
    measurement = runner.run_cell(
        adapter_cmd(entry), spec, cell=cell, variant=VARIANT, tolerance=tolerance
    )
    return {
        "observables": {k: list(map(float, v)) for k, v in measurement.observables.items()},
        "adapter_env": measurement.adapter_env,
        "tolerance": tolerance,
    }


def main() -> int:
    protocol = load_protocol()
    spec = load_problem_by_id(PROBLEM)
    REFERENCES_DIR.mkdir(parents=True, exist_ok=True)

    spec_scales = {o.name: o.scale for o in spec.observables}
    refs: dict[int, dict] = {}

    for cell in CELLS:
        path = reference_path(PROBLEM, VARIANT, TASK, cell)
        if path.exists():
            print(f"[skip] {path.name} exists (references are write-once)")
            refs[cell["N"]] = json.loads(path.read_text())
            continue

        print(f"[solve] {PROBLEM} {VARIANT} {cell} via {FRAMEWORK_A} ...")
        side_a = solve_reference(FRAMEWORK_A, cell, protocol)
        print(f"[solve] {PROBLEM} {VARIANT} {cell} via {FRAMEWORK_B} ...")
        side_b = solve_reference(FRAMEWORK_B, cell, protocol)

        obs_a = {k: np.asarray(v) for k, v in side_a["observables"].items()}
        obs_b = {k: np.asarray(v) for k, v in side_b["observables"].items()}

        # Provisional scales for the agreement metric: spec value where fixed,
        # max |framework A| where 'from_reference' (resolved circularity is
        # recorded in the cert).
        provisional = {
            name: (float(scale) if isinstance(scale, float) else float(np.max(np.abs(obs_a[name]))))
            for name, scale in spec_scales.items()
        }
        cert = reference_agreement(
            obs_a,
            obs_b,
            provisional,
            protocol.reference.agreement_threshold,
            context=f"{PROBLEM} {VARIANT} {TASK} {cell}",
        )
        print(
            f"[gate ] agreement metric {cert.metric_value:.3e} -> "
            f"{'ACCEPT' if cert.passed else 'BLOCKED'}"
        )
        if not cert.passed:
            print(f"[FINDING] {cert.finding}")
            print("          reference NOT written; record this in FINDINGS.md")
            return 1

        mean_ref = {k: (obs_a[k] + obs_b[k]) / 2 for k in obs_a}
        frozen = {
            name: (
                float(scale) if isinstance(scale, float) else float(np.max(np.abs(mean_ref[name])))
            )
            for name, scale in spec_scales.items()
        }

        record = {
            "problem": PROBLEM,
            "variant": VARIANT,
            "task": TASK,
            "cell": cell,
            "protocol_version": protocol.protocol.version,
            "generated": datetime.now(UTC).isoformat(timespec="seconds"),
            "observables": {k: list(map(float, v)) for k, v in mean_ref.items()},
            "scales_frozen": frozen,
            "scale_provenance": {
                name: ("spec" if isinstance(scale, float) else "from_reference(frozen here)")
                for name, scale in spec_scales.items()
            },
            "agreement": {
                "metric_value": cert.metric_value,
                "threshold": cert.threshold,
                "passed": cert.passed,
                "provisional_scales": provisional,
            },
            "frameworks": {
                FRAMEWORK_A: side_a,
                FRAMEWORK_B: side_b,
            },
            "truncation": None,  # filled for the smaller cell below
        }
        refs[cell["N"]] = record
        path.write_text(json.dumps(record, indent=2))
        print(f"[write] {path}")

    # §4.4.4 truncation certificate for N=20 against N=40.
    small, big = refs[20], refs[40]
    if small.get("truncation") is None:
        ref_small = {k: np.asarray(v) for k, v in small["observables"].items()}
        ref_big = {k: np.asarray(v) for k, v in big["observables"].items()}
        shift = normalized_rmse(ref_small, ref_big, small["scales_frozen"]).value
        factor = protocol.reference.truncation_safety_factor
        small["truncation"] = {
            "vs_cell": big["cell"],
            "shift": shift,
            "safety_factor": factor,
            "valid_for_eps_target_above": shift * factor,
        }
        reference_path(PROBLEM, VARIANT, TASK, small["cell"]).write_text(
            json.dumps(small, indent=2)
        )
        print(
            f"[trunc] N=20 vs N=40 shift {shift:.3e}: cells valid for "
            f"eps_target > {shift * factor:.3e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
