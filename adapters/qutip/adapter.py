"""QuTiP 5.x CPU adapter (PROTOCOL.md).

Operators are constructed natively (qutip tensor products, sparse data
layers); the spec supplies only the recipe. Runs inside envs/qutip/.venv.
Declared capability for phase 2: A1/A2/S1 rotating-frame T1 on CPU at
complex128. Time-dependent variants are wired (QobjEvo with function
coefficients) but not declared until they are conformance-covered.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import qutip
from qutip.solver.mesolve import MESolver

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.spec_eval import (
    Recipe,
    SpecError,
    collapse_operators,
    compile_coeff,
    eval_operator_expr,
    observable_operators,
    resolve_recipe,
    static_hamiltonian,
)
from adapters._contract.timing import timed_call, timed_solve

# Closed division (RFC §5.1): adaptive RK45-class ONLY. No silent fallback to
# dop853 (order 8) or adams (multistep) — those are a different numerical-work
# class and would diverge from the declared `adaptive_rk45` family. The set
# mirrors problems/protocol.toml [method_equivalence].adaptive_rk45_methods.
RK45_METHODS = frozenset({"tsit5", "dopri5", "dp5", "dp5(4)", "rkf45", "bs5", "rk45"})
INTEGRATOR_PREFERENCE = ("tsit5",)


class QutipFactory:
    """Native qutip operator construction for the spec grammar."""

    def __init__(self, recipe: Recipe):
        self.recipe = recipe

    def _primitive(self, name: str, idx: int) -> qutip.Qobj:
        kind, dim = self.recipe.factor_kinds[idx], self.recipe.factor_dims[idx]
        if name == "qeye":
            return qutip.qeye(dim)
        if name in ("sigmax", "sigmay", "sigmaz", "sigmap", "sigmam"):
            if kind != "qubit":
                raise SpecError(f"{name}() requires a qubit factor")
            # qutip's Pauli conventions match CONVENTIONS.md §3 (verified by probe
            # and enforced by the conformance gate).
            return getattr(qutip, name)()
        if kind != "fock":
            raise SpecError(f"{name}() requires a fock factor")
        if name == "a":
            return qutip.destroy(dim)
        if name == "adag":
            return qutip.create(dim)
        if name == "num":
            return qutip.num(dim)
        if name == "parity":
            return qutip.Qobj(np.diag((-1.0) ** np.arange(dim)))
        raise SpecError(f"unknown operator {name!r}")

    def embedded(self, name: str, factor_index: int) -> qutip.Qobj:
        ops = [qutip.qeye(d) for d in self.recipe.factor_dims]
        ops[factor_index] = self._primitive(name, factor_index)
        return qutip.tensor(*ops) if len(ops) > 1 else ops[0]

    def add(self, a: qutip.Qobj, b: qutip.Qobj) -> qutip.Qobj:
        return a + b

    def scale(self, c: complex, op: qutip.Qobj) -> qutip.Qobj:
        return complex(c) * op

    def matmul(self, a: qutip.Qobj, b: qutip.Qobj) -> qutip.Qobj:
        return a * b


def _pick_integrator(requested: str | None) -> str:
    available = set(MESolver.avail_integrators())
    if requested:
        if requested not in available:
            raise ValueError(f"integrator {requested!r} not in qutip ({sorted(available)})")
        return requested
    for name in INTEGRATOR_PREFERENCE:
        if name in available:
            return name
    raise ValueError(
        "no adaptive RK45-class integrator available (closed division needs e.g. tsit5); "
        f"refusing a silent non-RK45 fallback. available: {sorted(available)}"
    )


def _integrator_family(method: str) -> str:
    """Honest family of the *actual* method (RFC §5.1); the runner cross-checks
    this against the declared capability per cell."""
    return "adaptive_rk45" if method.lower() in RK45_METHODS else "other"


class QutipAdapter(StdioAdapter):
    name = "qutip-cpu"
    library = "qutip"
    library_version = qutip.__version__

    def __init__(self) -> None:
        super().__init__()
        self.handles: dict[str, dict[str, Any]] = {}

    def library_versions(self) -> dict[str, str]:
        return {"qutip": qutip.__version__, "numpy": np.__version__}

    def capabilities(self) -> dict[str, Any]:
        return {
            "problems": ["A1", "A2", "S1"],
            "tasks": ["T1"],
            "variants": {"A1": ["default"], "A2": ["lindblad"], "S1": ["rotating"]},
            "devices": ["cpu"],
            "dtypes": ["complex128"],
            "batching": "none",
            "gradient_modes": [],
            # Closed-division method class (RFC §5.1) + checkpoint mechanism
            # (RFC §4.2): qutip prefers tsit5 (adaptive RK45) and reports e_ops
            # at tlist via the integrator's dense interpolant.
            "integrator_family": "adaptive_rk45",
            "checkpoint_mechanism": "interpolation",
        }

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("dtype", "complex128") != "complex128":
            raise ValueError("qutip-cpu entry supports complex128 only")
        if request.get("device", "cpu") != "cpu":
            raise ValueError("qutip-cpu entry supports cpu only")
        recipe = resolve_recipe(request["problem"], request.get("cell"), request.get("variant"))

        def build() -> dict[str, Any]:
            factory = QutipFactory(recipe)
            h_static = static_hamiltonian(recipe, factory)
            h: Any = h_static
            if recipe.td_terms:
                terms: list[Any] = [h_static]
                for coeff_src, op_src in recipe.td_terms:
                    op = eval_operator_expr(op_src, recipe, factory)
                    terms.append([op, compile_coeff(coeff_src, recipe)])
                h = qutip.QobjEvo(terms)
            c_ops = collapse_operators(recipe, factory)
            named_e_ops = observable_operators(recipe, factory)
            psi0 = qutip.basis(list(recipe.factor_dims), list(recipe.initial_state_indices[0]))
            return {
                "recipe": recipe,
                "H": h,
                "c_ops": c_ops,
                "e_names": [n for n, _ in named_e_ops],
                "e_ops": [op for _, op in named_e_ops],
                "psi0": psi0,
                "tlist": np.asarray(recipe.checkpoints),
            }

        built, setup_s = timed_call(build)
        handle = f"h{len(self.handles)}"
        self.handles[handle] = built
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        built = self.handles[request["handle"]]
        tol = request["tolerance"]
        integrator = _pick_integrator(request.get("task", {}).get("integrator"))
        options = {
            "method": integrator,
            "rtol": float(tol["rtol"]),
            "atol": float(tol["atol"]),
            "nsteps": 10_000_000,
            "normalize_output": False,
            "store_states": False,
            "store_final_state": False,
            "progress_bar": False,
        }

        def run() -> dict[str, Any]:
            result = qutip.mesolve(
                built["H"],
                built["psi0"],
                built["tlist"],
                c_ops=built["c_ops"],
                e_ops=built["e_ops"],
                options=options,
            )
            return {
                name: np.real(np.asarray(values))
                for name, values in zip(built["e_names"], result.expect, strict=True)
            }

        timed = timed_solve(run)
        return self.solve_payload(
            solve_s=timed.solve_s,
            observables=timed.observables,
            checksum=timed.checksum,
            solver_stats={
                "integrator": integrator,
                "integrator_family": _integrator_family(integrator),
                "checkpoint_mechanism": "interpolation",
            },
        )


if __name__ == "__main__":
    QutipAdapter().serve()
