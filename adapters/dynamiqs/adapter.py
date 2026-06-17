"""dynamiqs adapter (PROTOCOL.md), CPU and CUDA.

Native QArray construction; Tsit5 (diffrax) — the closed-division method
class exactly (RFC §5.1). Runs inside envs/dynamiqs/.venv: JAX CPU wheels
for dev, `--extra cuda` for GPU sessions. The device is an explicit argv
choice pinned to JAX's default device before any array exists, so cpu runs
on a GPU box stay honestly on CPU (P2: one variable at a time).

Precision note (FINDINGS candidate): dynamiqs 0.3.4 defaults to single
precision (JAX x64 disabled) — the complex128 track requires the explicit
`dq.set_precision("double")` below. The first solve in a fresh process pays
JIT compilation; that lands in the cold column, where it honestly belongs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dynamiqs as dq
import jax
import numpy as np

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.spec_eval import (
    Recipe,
    SpecError,
    collapse_operators,
    observable_operators,
    resolve_recipe,
    static_hamiltonian,
)
from adapters._contract.timing import timed_call, timed_solve

dq.set_precision("double")  # complex128 track (RFC §4.5); dynamiqs defaults to single

MAX_STEPS = 100_000_000


class DynamiqsFactory:
    """Native dynamiqs QArray construction for the spec grammar."""

    def __init__(self, recipe: Recipe):
        self.recipe = recipe

    def _primitive(self, name: str, idx: int) -> Any:
        kind, dim = self.recipe.factor_kinds[idx], self.recipe.factor_dims[idx]
        if name == "qeye":
            return dq.eye(dim)
        if name in ("sigmax", "sigmay", "sigmaz", "sigmap", "sigmam"):
            if kind != "qubit":
                raise SpecError(f"{name}() requires a qubit factor")
            return getattr(dq, name)()
        if kind != "fock":
            raise SpecError(f"{name}() requires a fock factor")
        if name == "a":
            return dq.destroy(dim)
        if name == "adag":
            return dq.create(dim)
        if name == "num":
            return dq.number(dim)
        if name == "parity":
            return dq.asqarray(np.diag((-1.0 + 0j) ** np.arange(dim)))
        raise SpecError(f"unknown operator {name!r}")

    def embedded(self, name: str, factor_index: int) -> Any:
        ops = [dq.eye(d) for d in self.recipe.factor_dims]
        ops[factor_index] = self._primitive(name, factor_index)
        return dq.tensor(*ops) if len(ops) > 1 else ops[0]

    def add(self, a: Any, b: Any) -> Any:
        return a + b

    def scale(self, c: complex, op: Any) -> Any:
        return complex(c) * op

    def matmul(self, a: Any, b: Any) -> Any:
        return a @ b


class DynamiqsAdapter(StdioAdapter):
    library = "dynamiqs"
    library_version = dq.__version__

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device = device
        self.name = f"dynamiqs-{device}"
        self.handles: dict[str, dict[str, Any]] = {}
        # Pin placement before any array exists. jax.devices(device) raises
        # if the backend is absent — a cuda entry can never silently fall
        # back to CPU (that would be a confounded measurement, P2).
        jax.config.update("jax_default_device", jax.devices(self.device)[0])

    def library_versions(self) -> dict[str, str]:
        return {"dynamiqs": dq.__version__, "jax": jax.__version__, "numpy": np.__version__}

    def capabilities(self) -> dict[str, Any]:
        return {
            "problems": ["A1", "A2", "S1"],
            "tasks": ["T1"],
            "variants": {"A1": ["default"], "A2": ["lindblad"], "S1": ["rotating"]},
            "devices": [self.device],
            "dtypes": ["complex128"],
            "batching": "native",
            "gradient_modes": [],
            # Tsit5 (adaptive RK45); one diffeqsolve over the span with
            # SaveAt(ts=tsave) -> dense output (RFC §5.1, §4.2).
            "integrator_family": "adaptive_rk45",
            "checkpoint_mechanism": "dense_output",
        }

    def _peak_device_mb(self) -> float | None:
        if self.device != "cuda":
            return None
        stats = jax.devices("cuda")[0].memory_stats() or {}
        peak = stats.get("peak_bytes_in_use")
        return None if peak is None else peak / (1024 * 1024)

    def op_prepare(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("dtype", "complex128") != "complex128":
            raise ValueError(f"{self.name} entry runs the complex128 track only")
        if request.get("device", "cpu") != self.device:
            raise ValueError(f"{self.name} entry was launched for device {self.device!r}")
        recipe = resolve_recipe(request["problem"], request.get("cell"), request.get("variant"))
        if recipe.td_terms:
            raise ValueError("time-dependent variants are not declared by this entry (N/S)")

        def build() -> dict[str, Any]:
            factory = DynamiqsFactory(recipe)
            h = static_hamiltonian(recipe, factory)
            c_ops = collapse_operators(recipe, factory)
            named_e_ops = observable_operators(recipe, factory)
            kets = [
                dq.basis(dim, idx)
                for dim, idx in zip(
                    recipe.factor_dims, recipe.initial_state_indices[0], strict=True
                )
            ]
            psi0 = dq.tensor(*kets) if len(kets) > 1 else kets[0]
            return {
                "H": h,
                "c_ops": c_ops,
                "e_names": [n for n, _ in named_e_ops],
                "e_ops": [op for _, op in named_e_ops],
                "psi0": psi0,
                "tsave": np.asarray(recipe.checkpoints),
            }

        built, setup_s = timed_call(build)
        handle = f"h{len(self.handles)}"
        self.handles[handle] = built
        return {"handle": handle, "setup_s": setup_s, "compile_s": None}

    def op_solve(self, request: dict[str, Any]) -> dict[str, Any]:
        built = self.handles[request["handle"]]
        tol = request["tolerance"]
        method = dq.method.Tsit5(
            rtol=float(tol["rtol"]), atol=float(tol["atol"]), max_steps=MAX_STEPS
        )
        options = dq.Options(progress_meter=None)

        def run() -> dict[str, Any]:
            result = dq.mesolve(
                built["H"],
                built["c_ops"],
                built["psi0"],
                built["tsave"],
                exp_ops=built["e_ops"],
                method=method,
                options=options,
            )
            # np.asarray blocks on JAX async dispatch: materialization (and the
            # implied sync) lands inside the timing boundary, per RFC §4.6.
            expects = np.asarray(result.expects)
            return {name: np.real(expects[i]) for i, name in enumerate(built["e_names"])}

        timed = timed_solve(run)
        return self.solve_payload(
            solve_s=timed.solve_s,
            observables=timed.observables,
            checksum=timed.checksum,
            device_mb=self._peak_device_mb(),
            solver_stats={
                "integrator": "Tsit5(diffrax)",
                "integrator_family": "adaptive_rk45",
                "checkpoint_mechanism": "dense_output",
                "jax_backend": jax.default_backend(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    DynamiqsAdapter(device=parser.parse_args().device).serve()
