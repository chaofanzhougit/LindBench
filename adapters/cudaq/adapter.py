"""CUDA-Q Dynamics adapter (PROTOCOL.md) — cuda only, smoke-gate conformant.

CUDA-Q dynamics (cuDensityMat) has no CPU execution path, so this adapter is
the one §5.2.1 exception to local CPU conformance; its §7.3 gate runs on a
rented CUDA smoke box instead. First passing gate: 2026-06-12, RTX 3060,
cuda-quantum-cu12 0.14.2 — A1 eps=1.65e-9, A2(N=128) eps=1.44e-12 at
rtol=atol=1e-10 (< 1e-8 gate), S1(N=20) eps=2.3e-5 at rtol=1e-6 vs the
certified dual-framework reference (FINDINGS F-2026-06-12-1 status note).
Re-gate on any cudaq version bump.

Closed-division integrator: torchdiffeq Dopri5 (adaptive RK45-class) via
cudaq.dynamics.integrators — the RFC Q3 parity question for CUDA-Q's native
fixed-step RK4 stays open; we do not silently substitute a fixed-step method.

Qubit convention mapping (CONVENTIONS.md §3: basis order (e, g), sigma_z
diag(+1,-1) on e): excited state -> cudaq basis index 0, so sigma_minus
(e->g) is operators.create and sigma_plus is operators.annihilate on a
dim-2 degree. Deliberate; verified by the smoke-box gate.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cudaq
import cupy as cp
import numpy as np
from cudaq import Schedule, operators, spin

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.timing import timed_call, timed_solve

try:  # closed-division method class (adaptive RK45); torch-backed
    from cudaq.dynamics.integrators import CUDATorchDiffEqDopri5Integrator
except ImportError:  # pragma: no cover - resolved on the smoke box
    CUDATorchDiffEqDopri5Integrator = None

cudaq.set_target("dynamics")


def _sigma_minus(degree: int) -> Any:
    return operators.create(degree)  # e(|0>) -> g(|1>); see header


def _sigma_plus(degree: int) -> Any:
    return operators.annihilate(degree)


def _resolved_params(problem: dict[str, Any], variant: str) -> dict[str, float]:
    params = {k: float(v) for k, v in problem["params"].items()}
    overrides = problem.get("variants", {}).get(variant, {}).get("params", {})
    params.update({k: float(v) for k, v in overrides.items()})
    return params


def _checkpoints(problem: dict[str, Any]) -> np.ndarray:
    cp_spec = problem["checkpoints"]
    return np.linspace(float(cp_spec["t_start"]), float(cp_spec["t_end"]), int(cp_spec["n"]))


def _build_problem(problem: dict[str, Any], cell: dict[str, int], variant: str) -> dict[str, Any]:
    """Hard-dispatched native construction (constants from the spec dict only),
    mirroring the QuantumToolbox.jl adapter's approach."""
    pid = problem["meta"]["id"]
    p = _resolved_params(problem, variant)
    if pid == "A1":
        if variant != "default":
            raise ValueError(f"undeclared variant {variant} for A1 (N/S)")
        h = p["Delta"] / 2 * spin.z(0) + p["Omega"] / 2 * spin.x(0)
        c_ops = [
            math.sqrt(p["gamma1"]) * _sigma_minus(0),
            math.sqrt(p["gamma_phi"] / 2) * spin.z(0),
        ]
        e_names = ["sigma_x", "sigma_y", "sigma_z"]
        e_ops = [spin.x(0), spin.y(0), spin.z(0)]
        dims = {0: 2}
        psi0 = np.array([0.0, 1.0], dtype=np.complex128)  # |g>, e at index 0
    elif pid == "A2":
        if variant != "lindblad":
            raise ValueError(f"undeclared variant {variant} for A2 (N/S)")
        n_dim = int(cell["N"])
        a, ad, num = operators.annihilate(0), operators.create(0), operators.number(0)
        h = p["Delta"] * num + p["epsilon"] * (a + ad)
        c_ops = [math.sqrt(p["kappa"]) * a]
        e_names = ["n", "re_a", "im_a"]
        e_ops = [num, (a + ad) / 2, (a - ad) / 2j]
        dims = {0: n_dim}
        psi0 = np.zeros(n_dim, dtype=np.complex128)
        psi0[0] = 1.0
    elif pid == "S1":
        if variant != "rotating":
            raise ValueError(f"undeclared variant {variant} for S1 (N/S)")
        n_dim = int(cell["N"])
        a, ad = operators.annihilate(0), operators.create(0)
        sm, sp, sz = _sigma_minus(1), _sigma_plus(1), spin.z(1)
        delta_c = p["omega_c"] - p["omega_d"]
        delta_q = p["omega_q"] - p["omega_d"]
        h = (
            delta_c * operators.number(0)
            + delta_q / 2 * sz
            + p["g"] * (ad * sm + a * sp)
            + p["F"] * (a + ad)
        )
        c_ops = [
            math.sqrt(p["gamma"] * (1 + p["n_th"])) * a,
            math.sqrt(p["gamma"] * p["n_th"]) * ad,
            math.sqrt(p["gamma"]) * sm,
        ]
        e_names = ["n_cavity", "sigma_z"]
        e_ops = [operators.number(0), sz]
        dims = {0: n_dim, 1: 2}
        # C-order flattening: degree 0 is the slow index (np.kron order);
        # any flip would fail the S1 reference agreement on the smoke box.
        cav = np.zeros(n_dim, dtype=np.complex128)
        cav[0] = 1.0
        psi0 = np.kron(cav, np.array([1.0, 0.0], dtype=np.complex128))  # |0> ⊗ |e>
    else:
        raise ValueError(f"undeclared problem {pid} (N/S)")
    return {
        "H": h,
        "c_ops": c_ops,
        "e_names": e_names,
        "e_ops": e_ops,
        "dims": dims,
        "psi0": psi0,
        "tlist": _checkpoints(problem),
    }


def _store_expectation_flag() -> Any:
    """store_intermediate_results: bool through 0.10, enum from 0.11."""
    enum = getattr(cudaq, "IntermediateResultSave", None)
    return enum.EXPECTATION_VALUE if enum is not None else True


def _expectation_series(result: Any, e_names: list[str]) -> dict[str, np.ndarray]:
    per_time = result.expectation_values()
    series: dict[str, list[float]] = {name: [] for name in e_names}
    for values in per_time:
        for name, value in zip(e_names, values, strict=True):
            scalar = value.expectation() if hasattr(value, "expectation") else value
            series[name].append(float(np.real(scalar)))
    return {name: np.asarray(vals) for name, vals in series.items()}


class CudaqAdapter(StdioAdapter):
    library = "cudaq"
    library_version = getattr(cudaq, "__version__", "unknown")

    def __init__(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise ValueError("CUDA-Q dynamics has no CPU path (N/S); device must be cuda")
        super().__init__()
        self.device = device
        self.name = "cudaq-cuda"
        self.handles: dict[str, dict[str, Any]] = {}
        if CUDATorchDiffEqDopri5Integrator is None:
            raise RuntimeError(
                "torchdiffeq integrators unavailable: the closed-division entry "
                "requires an adaptive RK45-class method (RFC §5.1); install torch/"
                "torchdiffeq rather than falling back to fixed-step RK4 silently"
            )

    def library_versions(self) -> dict[str, str]:
        return {
            "cudaq": self.library_version,
            "cupy": cp.__version__,
            "numpy": np.__version__,
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "problems": ["A1", "A2", "S1"],
            "tasks": ["T1"],
            "variants": {"A1": ["default"], "A2": ["lindblad"], "S1": ["rotating"]},
            "devices": ["cuda"],
            "dtypes": ["complex128"],
            "batching": "native",
            "gradient_modes": [],
            # torchdiffeq Dopri5 = DP5(4) -> adaptive RK45 (in the closed-
            # division class, RFC §5.1 Q3); evolve reports observables per
            # Schedule time -> point_to_point. The native fixed-step
            # cuDensityMat path is a separate open-division entry (F-2026-06-14-2).
            "integrator_family": "adaptive_rk45",
            "checkpoint_mechanism": "point_to_point",
        }

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("dtype", "complex128") != "complex128":
            raise ValueError("cudaq-cuda entry runs the complex128 track only")
        if request.get("device", "cpu") != "cuda":
            raise ValueError("cudaq-cuda entry supports cuda only")

        def build() -> dict[str, Any]:
            built = _build_problem(
                request["problem"],
                dict(request.get("cell") or {}),
                str(request.get("variant") or request["problem"]["meta"]["default_variant"]),
            )
            # Host-to-device transfer belongs to setup_s (RFC §4.6).
            built["state"] = cudaq.State.from_data(cp.asarray(built["psi0"]))
            return built

        built, setup_s = timed_call(build)
        handle = f"h{len(self.handles)}"
        self.handles[handle] = built
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        built = self.handles[request["handle"]]
        tol = request["tolerance"]
        integrator = CUDATorchDiffEqDopri5Integrator(
            rtol=float(tol["rtol"]), atol=float(tol["atol"])
        )
        schedule = Schedule(built["tlist"], ["t"])

        def run() -> dict[str, Any]:
            result = cudaq.evolve(
                built["H"],
                built["dims"],
                schedule,
                built["state"],
                observables=built["e_ops"],
                collapse_operators=built["c_ops"],
                store_intermediate_results=_store_expectation_flag(),
                integrator=integrator,
            )
            return _expectation_series(result, built["e_names"])

        def sync() -> None:
            cp.cuda.get_current_stream().synchronize()
            cp.cuda.Device().synchronize()

        timed = timed_solve(run, sync_fn=sync)
        return self.solve_payload(
            solve_s=timed.solve_s,
            observables=timed.observables,
            checksum=timed.checksum,
            solver_stats={
                "integrator": "Dopri5(torchdiffeq, adaptive)",
                "integrator_family": "adaptive_rk45",
                "checkpoint_mechanism": "point_to_point",
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    CudaqAdapter(device=parser.parse_args().device).serve()
