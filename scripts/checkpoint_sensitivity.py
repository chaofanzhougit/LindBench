"""Checkpoint-density sensitivity probe (methodology Q1, RFC §4.2).

Does the protocol's fixed 201-checkpoint grid bias the timing comparison?
Libraries that report observables by dense output / interpolation pay a cost
roughly independent of checkpoint count; libraries that integrate
point-to-point pay a cost that scales with it. This script measures warm
solve time vs checkpoint count at fixed tolerance for one library, on A1
(dim-2 overhead probe) and A2 (N=128, real work), so the bias is quantified
rather than assumed.

Run per adapter env, e.g.:
  envs/dynamiqs/.venv/bin/python scripts/checkpoint_sensitivity.py dynamiqs
  envs/qutip/.venv/bin/python scripts/checkpoint_sensitivity.py qutip
  envs/qutip_jax/.venv/bin/python scripts/checkpoint_sensitivity.py qutip_jax
"""

from __future__ import annotations

import sys
import time

import numpy as np

RTOL = 1e-8
GRIDS = [3, 11, 51, 201, 501]
A1_SPAN, A2_SPAN = (0.0, 50.0), (0.0, 20.0)
A2_N = 128


def _warm_best(run, repeats: int = 4) -> float:
    run()  # warm up JIT/compile
    return min(_time_once(run) for _ in range(repeats))


def _time_once(run) -> float:
    t0 = time.perf_counter()
    run()
    return time.perf_counter() - t0


def bench_qutip(library: str) -> None:
    import qutip

    jaxq = library == "qutip_jax"
    if jaxq:
        import jax

        jax.config.update("jax_enable_x64", True)
        import diffrax
        import qutip_jax  # noqa: F401

        layer = "jaxdia"
        opts_base = {
            "method": "diffrax",
            "solver": diffrax.Tsit5(),
            "stepsize_controller": diffrax.PIDController(rtol=RTOL, atol=RTOL),
            "max_steps": 10_000_000,
        }
    else:
        layer = None
        opts_base = {"method": "adams", "rtol": RTOL, "atol": RTOL, "nsteps": 10_000_000}

    def to(op):
        return op.to(layer) if layer else op

    def ket(d, i):
        k = qutip.basis([d], [i])
        return k.to("jax") if jaxq else k

    problems = {
        "A1": (
            to(0.25 * qutip.sigmaz() + 0.5 * qutip.sigmax()),
            [to(0.1**0.5 * qutip.sigmam())],
            [to(qutip.sigmax()), to(qutip.sigmay()), to(qutip.sigmaz())],
            ket(2, 1),
            A1_SPAN,
        ),
        "A2": (
            to(0.2 * qutip.num(A2_N) + 1.5 * (qutip.destroy(A2_N) + qutip.create(A2_N))),
            [to(0.4**0.5 * qutip.destroy(A2_N))],
            [to(qutip.num(A2_N))],
            ket(A2_N, 0),
            A2_SPAN,
        ),
    }
    for name, (H, c, e, psi0, (t0, t1)) in problems.items():
        for n in GRIDS:
            tl = np.linspace(t0, t1, n)
            opts = dict(opts_base, progress_bar=False, store_states=False)

            def run(H=H, psi0=psi0, tl=tl, c=c, e=e, opts=opts):
                r = qutip.mesolve(H, psi0, tl, c_ops=c, e_ops=e, options=opts)
                np.asarray(r.expect[0])  # blocks on JAX async dispatch for jaxq

            print(f"{library:12} {name:3} n={n:4}: warm={_warm_best(run) * 1000:8.1f} ms")


def bench_dynamiqs() -> None:
    import dynamiqs as dq

    dq.set_precision("double")

    problems = {
        "A1": (
            0.25 * dq.sigmaz() + 0.5 * dq.sigmax(),
            [0.1**0.5 * dq.sigmam()],
            [dq.sigmax(), dq.sigmay(), dq.sigmaz()],
            dq.basis(2, 1),
            A1_SPAN,
        ),
        "A2": (
            0.2 * dq.number(A2_N) + 1.5 * (dq.destroy(A2_N) + dq.create(A2_N)),
            [0.4**0.5 * dq.destroy(A2_N)],
            [dq.number(A2_N)],
            dq.basis(A2_N, 0),
            A2_SPAN,
        ),
    }
    method = dq.method.Tsit5(rtol=RTOL, atol=RTOL, max_steps=100_000_000)
    options = dq.Options(progress_meter=None)
    for name, (H, c, e, psi0, (t0, t1)) in problems.items():
        for n in GRIDS:
            tsave = np.linspace(t0, t1, n)

            def run(H=H, c=c, psi0=psi0, tsave=tsave, e=e):
                res = dq.mesolve(H, c, psi0, tsave, exp_ops=e, method=method, options=options)
                np.asarray(res.expects)

            print(f"dynamiqs     {name:3} n={n:4}: warm={_warm_best(run) * 1000:8.1f} ms")


def main() -> int:
    library = sys.argv[1] if len(sys.argv) > 1 else "qutip"
    if library == "dynamiqs":
        bench_dynamiqs()
    else:
        bench_qutip(library)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
