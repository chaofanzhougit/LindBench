"""qutip-jax adapter (PROTOCOL.md), CPU and CUDA.

QuTiP 5 with the JAX data layer (qutip-jax) and the registered diffrax
integrator — Tsit5 + PIDController, the closed-division method class exactly
(RFC §5.1) and the same integrator stack dynamiqs uses, which makes
qutip-vs-dynamiqs on identical hardware a pure framework comparison (P2).

Upstream self-describes as pre-alpha (anchor §3.1): every workaround below is
a FINDINGS candidate. Operators are built natively with qutip and converted
to the JAX data layer; complex128 requires jax_enable_x64 before any array
exists.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import jax

jax.config.update("jax_enable_x64", True)  # complex128 track (RFC §4.5)

import diffrax
import numpy as np
import qutip
import qutip_jax

from adapters._contract.adapter_base import StdioAdapter
from adapters._contract.spec_eval import resolve_recipe
from adapters._contract.timing import timed_call, timed_solve


def _load_qutip_factory() -> type:
    """The operator factory from the sibling qutip adapter (same qutip API,
    same env family); loaded by path because adapters are not packages."""
    path = Path(__file__).resolve().parents[1] / "qutip" / "adapter.py"
    spec = importlib.util.spec_from_file_location("lindbench_qutip_cpu_adapter", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.QutipFactory


QutipFactory = _load_qutip_factory()

MAX_STEPS = 100_000_000

# JAX data layer for operators: "jaxdia" keeps the diagonal sparse structure
# (dense superoperators at A2 N>=128 would be multi-GB); falls back is not
# automatic — if conversion breaks it is a finding, not a silent downgrade.
JAX_DTYPE = "jaxdia"


class QutipJaxAdapter(StdioAdapter):
    library = "qutip-jax"
    library_version = qutip_jax.__version__

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device = device
        self.name = f"qutip_jax-{device}"
        self.handles: dict[str, dict[str, Any]] = {}
        # Pin placement before any array exists; raises if backend absent —
        # no silent CPU fallback on a GPU box (P2).
        jax.config.update("jax_default_device", jax.devices(self.device)[0])

    def library_versions(self) -> dict[str, str]:
        return {
            "qutip": qutip.__version__,
            "qutip-jax": qutip_jax.__version__,
            "jax": jax.__version__,
            "diffrax": diffrax.__version__,
            "numpy": np.__version__,
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "problems": ["A1", "A2", "S1"],
            "tasks": ["T1"],
            "variants": {"A1": ["default"], "A2": ["lindblad"], "S1": ["rotating"]},
            "devices": [self.device],
            "dtypes": ["complex128"],
            "batching": "none",
            "gradient_modes": [],
            # diffrax Tsit5 (adaptive RK45), but qutip-jax integrates
            # checkpoint-to-checkpoint with SaveAt(t1) -> point_to_point: the
            # grid caps the step, so timing scales with checkpoint count and
            # loose tolerances over-resolve (RFC §4.2, FINDINGS F-2026-06-14-1).
            "integrator_family": "adaptive_rk45",
            "checkpoint_mechanism": "point_to_point",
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
            from adapters._contract.spec_eval import (
                collapse_operators,
                observable_operators,
                static_hamiltonian,
            )

            factory = QutipFactory(recipe)
            h = static_hamiltonian(recipe, factory).to(JAX_DTYPE)
            c_ops = [op.to(JAX_DTYPE) for op in collapse_operators(recipe, factory)]
            named_e_ops = observable_operators(recipe, factory)
            psi0 = qutip.basis(list(recipe.factor_dims), list(recipe.initial_state_indices[0])).to(
                "jax"
            )
            return {
                "H": h,
                "c_ops": c_ops,
                "e_names": [n for n, _ in named_e_ops],
                "e_ops": [op.to(JAX_DTYPE) for _, op in named_e_ops],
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
        options = {
            "method": "diffrax",
            "solver": diffrax.Tsit5(),
            "stepsize_controller": diffrax.PIDController(
                rtol=float(tol["rtol"]), atol=float(tol["atol"])
            ),
            "max_steps": MAX_STEPS,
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
            # np.asarray blocks on JAX async dispatch: materialization (and
            # the implied device sync) lands inside the timing boundary.
            return {
                name: np.real(np.asarray(values))
                for name, values in zip(built["e_names"], result.expect, strict=True)
            }

        timed = timed_solve(run)
        return self.solve_payload(
            solve_s=timed.solve_s,
            observables=timed.observables,
            checksum=timed.checksum,
            device_mb=self._peak_device_mb(),
            solver_stats={
                "integrator": "diffrax Tsit5+PID (qutip-jax)",
                "integrator_family": "adaptive_rk45",
                "checkpoint_mechanism": "point_to_point",
                "data_layer": JAX_DTYPE,
                "jax_backend": jax.default_backend(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    QutipJaxAdapter(device=parser.parse_args().device).serve()
