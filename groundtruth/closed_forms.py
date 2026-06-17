"""Closed-form ground truth for the anchors A1 and A2 (RFC §4.1, §4.4.1).

Arbitrary-precision (mpmath); every numerical constant comes from the problem
spec. Certification of these formulas — independent 50-digit ODE integration,
master-equation residuals, exact-gradient cross-checks — lives in tests/
(PROJECT_ANCHOR §7.1); the formulas are trusted only because those tests pass.

A1 — the Lindblad equation for a driven, damped, dephasing qubit closes on the
Bloch vector r = (<sx>, <sy>, <sz>): rdot = A r + b with

    A = [[-(g1/2 + gphi), -Delta,           0     ],
         [ Delta,         -(g1/2 + gphi),  -Omega ],
         [ 0,              Omega,          -g1    ]],   b = (0, 0, -g1),

solved exactly by r(t) = r_inf + expm(A t) (r0 - r_inf), r_inf = -A^{-1} b.

A2 — H = Delta a†a + eps (a + a†) with collapse sqrt(kappa) a maps coherent
states to coherent states; alpha(t) obeys alphadot = -(i Delta + kappa/2) alpha
- i eps, so with alpha(0) = 0:

    alpha(t) = alpha_ss (1 - e^{-s t}),  s = i Delta + kappa/2,
    alpha_ss = -i eps / s,

giving <n> = |alpha|^2, Re<a>, Im<a>, and — since alpha is linear in eps —
the exact gradient d<n(T)>/d eps = 2 <n(T)> / eps (RFC §4.3-T5).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from groundtruth.mpshim import mp
from groundtruth.validation import mp_dm, mp_sigmax, mp_sigmay, mp_sigmaz
from harness.problem_spec import ProblemSpec

MpVal = Any  # mpmath scalars/matrices carry no type stubs

A1_OBSERVABLES = ("sigma_x", "sigma_y", "sigma_z")
A2_OBSERVABLES = ("n", "re_a", "im_a")


def mp_checkpoints(spec: ProblemSpec) -> list[MpVal]:
    """Checkpoint grid as exact mpf arithmetic on the spec endpoints."""
    cp = spec.checkpoints
    t0, t1 = mp.mpf(cp.t_start), mp.mpf(cp.t_end)
    return [t0 + (t1 - t0) * k / (cp.n - 1) for k in range(cp.n)]


def _real_vector(vec: MpVal, dps: int) -> MpVal:
    """Coerce a provably-real mp vector whose entries came back mpc-typed
    (mp.expm promotes to complex); a genuinely nonzero imaginary part is a bug."""
    guard = mp.mpf(10) ** (-(dps - 5))
    out = mp.matrix(vec.rows, 1)
    for i in range(vec.rows):
        entry = vec[i]
        if abs(mp.im(entry)) > guard * max(1, abs(mp.re(entry))):
            raise ArithmeticError(f"Bloch component {i} has imaginary part {mp.nstr(entry)}")
        out[i] = mp.re(entry)
    return out


def _effective_collapse(spec: ProblemSpec, variant: str) -> list[Any]:
    if variant not in spec.variant_names():
        raise ValueError(f"unknown variant {variant!r} for {spec.meta.id}")
    v = spec.variants.get(variant)
    if v is not None and v.collapse is not None:
        return list(v.collapse)
    return list(spec.collapse)


class A1ClosedForm:
    """Exact Bloch-vector solution for A1 at `dps` decimal digits."""

    def __init__(self, spec: ProblemSpec, dps: int):
        if spec.meta.id != "A1":
            raise ValueError("A1ClosedForm needs the A1 spec")
        names = tuple(o.name for o in spec.observables)
        if names != A1_OBSERVABLES:
            raise ValueError(f"unexpected A1 observables {names}")
        self.spec = spec
        self.dps = dps
        p = spec.params
        self.delta, self.omega = p["Delta"], p["Omega"]
        self.gamma1, self.gamma_phi = p["gamma1"], p["gamma_phi"]
        (state,) = spec.initial_states
        (self.label,) = state.labels

    def bloch_system(self) -> tuple[MpVal, MpVal]:
        """(A, b) of rdot = A r + b, at the current mp precision."""
        d, o = mp.mpf(self.delta), mp.mpf(self.omega)
        g1, gphi = mp.mpf(self.gamma1), mp.mpf(self.gamma_phi)
        t2 = g1 / 2 + gphi  # transverse decay rate
        a = mp.matrix([[-t2, -d, 0], [d, -t2, -o], [0, o, -g1]])
        b = mp.matrix([0, 0, -g1])
        return a, b

    def r0(self) -> MpVal:
        ket = mp.matrix([1, 0]) if self.label == "e" else mp.matrix([0, 1])
        rho0 = mp_dm(ket)
        comps = []
        for sigma in (mp_sigmax(), mp_sigmay(), mp_sigmaz()):
            m = sigma * rho0
            comps.append(m[0, 0] + m[1, 1])
        return mp.matrix([mp.re(c) for c in comps])

    def r(self, t: MpVal) -> MpVal:
        with mp.workdps(self.dps):
            a, b = self.bloch_system()
            r_inf = mp.lu_solve(a, -b)
            raw = r_inf + mp.expm(a * mp.mpf(t)) * (self.r0() - r_inf)
            return _real_vector(raw, self.dps)

    def rdot(self, t: MpVal) -> MpVal:
        with mp.workdps(self.dps):
            a, b = self.bloch_system()
            return a * self.r(t) + b

    def rho(self, t: MpVal) -> MpVal:
        with mp.workdps(self.dps):
            return self._pauli_combination(self.r(t), include_identity=True)

    def rhodot(self, t: MpVal) -> MpVal:
        with mp.workdps(self.dps):
            return self._pauli_combination(self.rdot(t), include_identity=False)

    @staticmethod
    def _pauli_combination(vec: MpVal, *, include_identity: bool) -> MpVal:
        out = mp.eye(2) if include_identity else mp.zeros(2, 2)
        for comp, sigma in zip(vec, (mp_sigmax(), mp_sigmay(), mp_sigmaz()), strict=True):
            out += comp * sigma
        return out / 2

    def observables(self, ts: list[MpVal] | None = None) -> dict[str, list[MpVal]]:
        with mp.workdps(self.dps):
            ts = ts if ts is not None else mp_checkpoints(self.spec)
            a, b = self.bloch_system()
            r_inf = mp.lu_solve(a, -b)
            shifted0 = self.r0() - r_inf
            out: dict[str, list[MpVal]] = {name: [] for name in A1_OBSERVABLES}
            for t in ts:
                r = _real_vector(r_inf + mp.expm(a * mp.mpf(t)) * shifted0, self.dps)
                for i, name in enumerate(A1_OBSERVABLES):
                    out[name].append(r[i])
            return out

    def observables_f64(self) -> dict[str, np.ndarray]:
        return {k: np.array([float(v) for v in vs]) for k, vs in self.observables().items()}


class A2ClosedForm:
    """Exact coherent-state solution for A2 at `dps` decimal digits."""

    def __init__(self, spec: ProblemSpec, dps: int, variant: str | None = None):
        if spec.meta.id != "A2":
            raise ValueError("A2ClosedForm needs the A2 spec")
        names = tuple(o.name for o in spec.observables)
        if names != A2_OBSERVABLES:
            raise ValueError(f"unexpected A2 observables {names}")
        self.spec = spec
        self.dps = dps
        self.variant = variant or spec.default_variant
        p = spec.params
        self.delta, self.epsilon = p["Delta"], p["epsilon"]
        # The unitary variant declares collapse = []: damping is off and the
        # kappa parameter is inert (RFC §4.3-T2).
        self.kappa = p["kappa"] if _effective_collapse(spec, self.variant) else 0.0
        (state,) = spec.initial_states
        if state.labels != ["0"]:
            raise ValueError("A2 closed form assumes the vacuum initial state")

    def _s(self) -> MpVal:
        return mp.mpc(0, 1) * mp.mpf(self.delta) + mp.mpf(self.kappa) / 2

    def alpha(self, t: MpVal) -> MpVal:
        with mp.workdps(self.dps):
            s = self._s()
            eps = mp.mpf(self.epsilon)
            if s == 0:
                return -mp.mpc(0, 1) * eps * mp.mpf(t)
            alpha_ss = -mp.mpc(0, 1) * eps / s
            return alpha_ss * (1 - mp.e ** (-s * mp.mpf(t)))

    def observables(self, ts: list[MpVal] | None = None) -> dict[str, list[MpVal]]:
        with mp.workdps(self.dps):
            ts = ts if ts is not None else mp_checkpoints(self.spec)
            out: dict[str, list[MpVal]] = {name: [] for name in A2_OBSERVABLES}
            for t in ts:
                al = self.alpha(t)
                out["n"].append(abs(al) ** 2)
                out["re_a"].append(mp.re(al))
                out["im_a"].append(mp.im(al))
            return out

    def observables_f64(self) -> dict[str, np.ndarray]:
        return {k: np.array([float(v) for v in vs]) for k, vs in self.observables().items()}

    def grad_n_wrt_epsilon(self, t: MpVal | None = None) -> MpVal:
        """Exact d<n(t)>/d epsilon; defaults to the final checkpoint (RFC §4.3-T5)."""
        with mp.workdps(self.dps):
            if t is None:
                t = mp.mpf(self.spec.checkpoints.t_end)
            if self.epsilon == 0:
                raise ValueError("gradient formula 2 n / epsilon needs epsilon != 0")
            n_t = abs(self.alpha(t)) ** 2
            return 2 * n_t / mp.mpf(self.epsilon)
