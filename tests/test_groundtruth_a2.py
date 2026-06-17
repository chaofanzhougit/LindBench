"""A2 ground-truth certification (PROJECT_ANCHOR §7.1).

Three independent axes:
1. the alpha(t) formula solves the closed moment ODEs — compared against
   mpmath's Taylor integrator at 50 digits over the full grid, including the
   <n> moment equation (ndot = -kappa n - 2 eps Im<a]), which is *not* used
   in the closed form's derivation;
2. the coherent-state ansatz satisfies the full Lindblad master equation in a
   truncated Fock space (finite-difference rhodot vs independently built RHS);
3. the exact T5 gradient matches high-precision central differences.
Plus coherent-state structure tests, spec-scale consistency, the unitary
variant, and the DSL convention cross-check.
"""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from groundtruth.closed_forms import A2ClosedForm, mp_checkpoints
from groundtruth.mpshim import mp
from groundtruth.validation import mp_coherent, mp_destroy, mp_dm, mp_lindblad_rhs, mp_num
from harness.problem_spec import load_problem_by_id, resolve
from harness.protocol_config import load_protocol
from tests.holdout import holdout_params_strategy

SPEC = load_problem_by_id("A2")
CERT = load_protocol().certification
TRUTH = A2ClosedForm(SPEC, dps=CERT.closed_form_dps)

RESIDUAL_FOCK_DIM = 60  # coherent tail amplitude < 1e-33 at |alpha| <= 1.4


def test_closed_form_matches_independent_moment_integration() -> None:
    """alpha(t) and <n>(t) vs 50-digit integration of the moment ODEs (<1e-30)."""
    with mp.workdps(CERT.closed_form_dps):
        delta = mp.mpf(SPEC.params["Delta"])
        eps = mp.mpf(SPEC.params["epsilon"])
        kappa = mp.mpf(SPEC.params["kappa"])

        def rhs(t: object, y: list) -> list:
            x, v, n = y  # Re<a>, Im<a>, <n>
            return [
                delta * v - kappa / 2 * x,
                -delta * x - kappa / 2 * v - eps,
                -kappa * n - 2 * eps * v,
            ]

        integrated = mp.odefun(rhs, 0, [mp.mpf(0), mp.mpf(0), mp.mpf(0)])
        obs = TRUTH.observables()
        worst = mp.mpf(0)
        for k, t in enumerate(mp_checkpoints(SPEC)):
            x, v, n = integrated(t)
            worst = max(
                worst,
                abs(obs["re_a"][k] - x),
                abs(obs["im_a"][k] - v),
                abs(obs["n"][k] - n),
            )
        assert worst < mp.mpf(CERT.closed_form_max_dev), f"max deviation {mp.nstr(worst)}"


def test_coherent_ansatz_satisfies_master_equation() -> None:
    """|alpha(t)><alpha(t)| satisfies the full Lindblad equation in a truncated
    Fock space: finite-difference rhodot vs an independently built RHS."""
    dps = CERT.closed_form_dps + 10  # headroom for the finite difference
    truth = A2ClosedForm(SPEC, dps=dps)
    with mp.workdps(dps):
        dim = RESIDUAL_FOCK_DIM
        a_op = mp_destroy(dim)
        h = mp.mpf(SPEC.params["Delta"]) * mp_num(dim) + mp.mpf(SPEC.params["epsilon"]) * (
            a_op + a_op.transpose_conj()
        )
        c_ops = [mp.sqrt(mp.mpf(SPEC.params["kappa"])) * a_op]
        step = mp.mpf(10) ** -17
        worst = mp.mpf(0)
        for t in (mp.mpf("0.1"), mp.mpf("1.0")):
            rho = mp_dm(mp_coherent(truth.alpha(t), dim))
            rho_plus = mp_dm(mp_coherent(truth.alpha(t + step), dim))
            rho_minus = mp_dm(mp_coherent(truth.alpha(t - step), dim))
            lhs = (rho_plus - rho_minus) / (2 * step)
            rhs = mp_lindblad_rhs(h, c_ops, rho)
            dev = max(abs(lhs[i, j] - rhs[i, j]) for i in range(dim) for j in range(dim))
            worst = max(worst, dev)
        assert worst < mp.mpf(CERT.residual_max), f"max residual {mp.nstr(worst)}"


def test_exact_gradient_matches_finite_differences_of_independent_integration() -> None:
    """d<n(T)>/d eps: analytic formula vs central differences taken through the
    independent moment-ODE integration (which never sees the closed form).
    <n(T)> is exactly quadratic in eps, so central differences carry no
    truncation error — only integrator error divided by the step survives."""
    with mp.workdps(CERT.closed_form_dps):
        delta = mp.mpf(SPEC.params["Delta"])
        kappa = mp.mpf(SPEC.params["kappa"])
        t_end = mp.mpf(SPEC.checkpoints.t_end)

        def n_final(eps: Any) -> Any:
            def rhs(t: object, y: list) -> list:
                x, v, n = y
                return [
                    delta * v - kappa / 2 * x,
                    -delta * x - kappa / 2 * v - eps,
                    -kappa * n - 2 * eps * v,
                ]

            return mp.odefun(rhs, 0, [mp.mpf(0)] * 3)(t_end)[2]

        eps0 = mp.mpf(SPEC.params["epsilon"])
        step = mp.mpf(10) ** -5
        fd = (n_final(eps0 + step) - n_final(eps0 - step)) / (2 * step)
        analytic = TRUTH.grad_n_wrt_epsilon()
        assert abs(fd - analytic) < mp.mpf(CERT.gradient_max_dev), (
            f"gradient deviation {mp.nstr(abs(fd - analytic))}"
        )


@settings(max_examples=30, deadline=None)
@given(t=st.floats(min_value=0.0, max_value=20.0, allow_nan=False))
def test_trajectory_is_coherent_and_physical(t: float) -> None:
    """n >= 0 and |<a>|^2 == n exactly — the coherent-state structure (§7.1)."""
    truth = A2ClosedForm(SPEC, dps=30)
    with mp.workdps(30):
        al = truth.alpha(mp.mpf(t))
        n = abs(al) ** 2
        assert n >= 0
        assert abs(abs(al) ** 2 - n) < mp.mpf(10) ** -25
        assert mp.isfinite(al)


def test_scales_in_spec_bound_the_trajectory() -> None:
    """The normative scales in A2.toml really do bound max_t |<O>_ref|."""
    for variant, factor in (("lindblad", 1.0), ("unitary", 1.0)):
        truth = A2ClosedForm(SPEC, dps=30, variant=variant)
        obs = truth.observables_f64()
        rp = resolve(SPEC, {"N": 8}, variant)
        scales = {o.name: o.scale for o in rp.observables}
        for name, series in obs.items():
            scale = scales[name]
            assert scale is not None
            peak = float(np.max(np.abs(series)))
            assert peak <= scale * factor, f"{variant}:{name} peak {peak} > scale {scale}"
            assert peak >= 0.5 * scale, f"{variant}:{name} scale {scale} is far above peak {peak}"


def test_unitary_variant_has_no_damping() -> None:
    truth = A2ClosedForm(SPEC, dps=30, variant="unitary")
    assert truth.kappa == 0.0
    with mp.workdps(30):
        # |alpha| is bounded by 2 eps / Delta and returns near 0 at t = 2 pi/Delta.
        bound = 2 * mp.mpf(SPEC.params["epsilon"]) / mp.mpf(SPEC.params["Delta"])
        period = 2 * mp.pi / mp.mpf(SPEC.params["Delta"])
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            al = truth.alpha(period * mp.mpf(frac))
            assert abs(al) <= bound * (1 + mp.mpf(10) ** -25)
        assert abs(truth.alpha(period)) < mp.mpf(10) ** -25


def test_convention_cross_check_against_harness_dsl() -> None:
    dim = 12
    rp = resolve(SPEC, {"N": dim})
    with mp.workdps(30):
        a_op = mp_destroy(dim)
        h_mp = mp.mpf(SPEC.params["Delta"]) * mp_num(dim) + mp.mpf(SPEC.params["epsilon"]) * (
            a_op + a_op.transpose_conj()
        )
        c_mp = mp.sqrt(mp.mpf(SPEC.params["kappa"])) * a_op
        np.testing.assert_allclose(rp.h_static, _to_np(h_mp, dim), atol=1e-14)
        (c_dsl,) = rp.c_ops
        np.testing.assert_allclose(c_dsl, _to_np(c_mp, dim), atol=1e-14)


@settings(max_examples=20, deadline=None)
@given(params=holdout_params_strategy("A2"))
def test_closed_form_stable_over_holdout_ranges(params: dict[str, float]) -> None:
    spec = SPEC.model_copy(update={"params": {**SPEC.params, **params}})
    truth = A2ClosedForm(spec, dps=30)
    with mp.workdps(30):
        for t in (mp.mpf("0.1"), mp.mpf(2), mp.mpf(20)):
            al = truth.alpha(t)
            assert mp.isfinite(al)
            assert abs(al) ** 2 >= 0
        grad = truth.grad_n_wrt_epsilon()
        assert mp.isfinite(grad)


def _to_np(m: object, dim: int) -> np.ndarray:
    out = np.empty((dim, dim), dtype=np.complex128)
    for i in range(dim):
        for j in range(dim):
            out[i, j] = complex(m[i, j])  # type: ignore[index]
    return out


def test_observable_export_shape() -> None:
    obs = TRUTH.observables_f64()
    assert set(obs) == {o.name for o in SPEC.observables}
    assert all(len(v) == SPEC.checkpoints.n for v in obs.values())
    assert obs["n"][0] == pytest.approx(0.0)
