"""A1 ground-truth certification (PROJECT_ANCHOR §7.1).

Certifies the closed form along two independent axes:
1. the Bloch ODE is solved correctly — compared against mpmath's own
   Taylor-series integrator at 50 digits over the full checkpoint grid;
2. the Bloch system *is* the Lindblad equation — the analytic rhodot is
   compared against an independently constructed master-equation RHS.
Plus trajectory property tests and a convention cross-check against the
harness operator DSL (two deliberately separate constructions).
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from groundtruth.closed_forms import A1ClosedForm, mp_checkpoints
from groundtruth.mpshim import mp
from groundtruth.validation import (
    hermiticity_deviation,
    min_eigenvalue,
    mp_lindblad_rhs,
    mp_sigmam,
    mp_sigmax,
    mp_sigmaz,
    trace_deviation,
)
from harness.problem_spec import load_problem_by_id, resolve
from harness.protocol_config import load_protocol
from tests.holdout import holdout_params_strategy

SPEC = load_problem_by_id("A1")
CERT = load_protocol().certification
TRUTH = A1ClosedForm(SPEC, dps=CERT.closed_form_dps)


def _mp_operators(params: dict[str, float]) -> tuple[object, list[object]]:
    """A1 H and c_ops built independently of the harness DSL (CONVENTIONS §3-4)."""
    delta, omega = mp.mpf(params["Delta"]), mp.mpf(params["Omega"])
    g1, gphi = mp.mpf(params["gamma1"]), mp.mpf(params["gamma_phi"])
    h = delta / 2 * mp_sigmaz() + omega / 2 * mp_sigmax()
    c_ops = [mp.sqrt(g1) * mp_sigmam(), mp.sqrt(gphi / 2) * mp_sigmaz()]
    return h, c_ops


def test_closed_form_matches_independent_integration() -> None:
    """Closed form vs 50-digit Taylor integration over the full grid (<1e-30)."""
    with mp.workdps(CERT.closed_form_dps):
        a, b = TRUTH.bloch_system()
        r0 = TRUTH.r0()

        def rhs(t: object, y: list) -> list:
            return [sum(a[i, j] * y[j] for j in range(3)) + b[i] for i in range(3)]

        integrated = mp.odefun(rhs, 0, list(r0))
        worst = mp.mpf(0)
        for t in mp_checkpoints(SPEC):
            y = integrated(t)
            r = TRUTH.r(t)
            worst = max(worst, *(abs(r[i] - y[i]) for i in range(3)))
        assert worst < mp.mpf(CERT.closed_form_max_dev), f"max deviation {mp.nstr(worst)}"


def test_closed_form_satisfies_master_equation() -> None:
    """Analytic rhodot vs independently built Lindblad RHS (catches any sign or
    convention error in the Bloch-matrix derivation)."""
    with mp.workdps(CERT.closed_form_dps):
        h, c_ops = _mp_operators(SPEC.params)
        worst = mp.mpf(0)
        for t in np.linspace(0.0, SPEC.checkpoints.t_end, 11):
            lhs = TRUTH.rhodot(mp.mpf(t))
            rhs = mp_lindblad_rhs(h, c_ops, TRUTH.rho(mp.mpf(t)))
            dev = max(abs(lhs[i, j] - rhs[i, j]) for i in range(2) for j in range(2))
            worst = max(worst, dev)
        assert worst < mp.mpf(CERT.residual_max), f"max residual {mp.nstr(worst)}"


@settings(max_examples=30, deadline=None)
@given(t=st.floats(min_value=0.0, max_value=50.0, allow_nan=False))
def test_trajectory_is_physical(t: float) -> None:
    """Trace preservation, Hermiticity, positivity, observable bounds (§7.1)."""
    truth = A1ClosedForm(SPEC, dps=30)
    with mp.workdps(30):
        rho = truth.rho(mp.mpf(t))
        tol = mp.mpf(10) ** -25
        assert trace_deviation(rho) < tol
        assert hermiticity_deviation(rho) < tol
        assert min_eigenvalue(rho) > -tol
        r = truth.r(mp.mpf(t))
        assert all(abs(r[i]) <= 1 + tol for i in range(3))
        assert mp.norm(r) <= 1 + tol


def test_initial_state_and_late_time_behaviour() -> None:
    with mp.workdps(CERT.closed_form_dps):
        r_start = TRUTH.r(mp.mpf(0))
        # psi0 = |g>: r = (0, 0, -1) in the (e, g) convention.
        assert abs(r_start[0]) < 1e-45 and abs(r_start[1]) < 1e-45
        assert abs(r_start[2] + 1) < 1e-45
        # rdot(t -> inf) -> 0: the system relaxes onto the driven steady state.
        rdot_late = TRUTH.rdot(mp.mpf(10) ** 4)
        assert all(abs(rdot_late[i]) < 1e-40 for i in range(3))


def test_convention_cross_check_against_harness_dsl() -> None:
    """The DSL-built numpy operators and the independent mp construction agree."""
    rp = resolve(SPEC)
    h_mp, c_mp = _mp_operators(SPEC.params)
    np.testing.assert_allclose(rp.h_static, _to_np(h_mp), atol=1e-15)
    assert len(rp.c_ops) == len(c_mp)
    for ours, theirs in zip(rp.c_ops, c_mp, strict=True):
        np.testing.assert_allclose(ours, _to_np(theirs), atol=1e-15)


@settings(max_examples=20, deadline=None)
@given(params=holdout_params_strategy("A1"))
def test_closed_form_stable_over_holdout_ranges(params: dict[str, float]) -> None:
    """Season re-draws (RFC §6.6) stay inside the formula's domain of validity."""
    spec = SPEC.model_copy(update={"params": {**SPEC.params, **params}})
    truth = A1ClosedForm(spec, dps=30)
    with mp.workdps(30):
        for t in (mp.mpf("0.5"), mp.mpf(5), mp.mpf(50)):
            r = truth.r(t)
            assert all(mp.isfinite(r[i]) for i in range(3))
            assert mp.norm(r) <= 1 + mp.mpf(10) ** -25


def _to_np(m: object) -> np.ndarray:
    rows = m.rows  # type: ignore[attr-defined]
    cols = m.cols  # type: ignore[attr-defined]
    out = np.empty((rows, cols), dtype=np.complex128)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = complex(m[i, j])  # type: ignore[index]
    return out


def test_observables_match_spec_names_and_export() -> None:
    obs = TRUTH.observables_f64()
    assert set(obs) == {o.name for o in SPEC.observables}
    assert all(len(v) == SPEC.checkpoints.n for v in obs.values())
    sz = obs["sigma_z"]
    assert sz[0] == pytest.approx(-1.0)
    assert np.all(np.abs(sz) <= 1.0 + 1e-12)
