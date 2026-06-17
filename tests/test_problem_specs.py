"""Spec-validity tests: problems/*.toml is the single source of truth, so the
specs themselves are under test — every declared (problem, variant) must build
into consistent physics (Hermitian H, normalized states, sane grids).

Structural validation runs at reduced Hilbert dimensions (sweep cells like
S2's (32,256,4) are far too large to dense-build in tests); the sweep cells
themselves are exercised arithmetically, not constructed.
"""

import itertools
import tomllib

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from harness.operator_dsl import DslError, OperatorContext, eval_operator
from harness.problem_spec import (
    PROBLEM_IDS,
    PROBLEMS_DIR,
    ProblemSpec,
    ResolvedProblem,
    load_all_problems,
    resolve,
)
from harness.protocol_config import load_protocol

MAX_VALIDATION_DIM = 8

SPECS = load_all_problems()


def validation_cell(spec: ProblemSpec) -> dict[str, int]:
    """Smallest sweep cell, with each axis capped so dense construction stays tiny."""
    if spec.sweep is None:
        return {}
    first = spec.cells()[0]
    return {axis: min(value, MAX_VALIDATION_DIM) for axis, value in first.items()}


def used_variants(spec: ProblemSpec) -> set[str]:
    out = {spec.default_variant}
    for task in spec.tasks.values():
        out.update(task.variants)
    return out


def all_resolved() -> list[tuple[str, str, ResolvedProblem]]:
    out = []
    for pid, spec in SPECS.items():
        for variant in sorted(used_variants(spec)):
            out.append((pid, variant, resolve(spec, validation_cell(spec), variant)))
    return out


RESOLVED = all_resolved()
RESOLVED_IDS = [f"{pid}-{variant}" for pid, variant, _ in RESOLVED]


def test_all_six_problems_load() -> None:
    assert tuple(SPECS) == PROBLEM_IDS
    for pid, spec in SPECS.items():
        assert spec.meta.id == pid
        assert spec.meta.spec_version


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_hamiltonian_is_hermitian(pid: str, variant: str, rp: ResolvedProblem) -> None:
    assert rp.h_static.shape == (rp.dim_total, rp.dim_total)
    np.testing.assert_allclose(rp.h_static, rp.h_static.conj().T, atol=1e-14)
    t_samples = np.linspace(rp.checkpoints[0], rp.checkpoints[-1], 7)
    for t in t_samples:
        h = rp.h_total(float(t))
        np.testing.assert_allclose(h, h.conj().T, atol=1e-14)


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_collapse_operators_shape(pid: str, variant: str, rp: ResolvedProblem) -> None:
    for c in rp.c_ops:
        assert c.shape == (rp.dim_total, rp.dim_total)


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_initial_states_normalized(pid: str, variant: str, rp: ResolvedProblem) -> None:
    assert rp.initial_states
    for psi in rp.initial_states:
        assert psi.shape == (rp.dim_total,)
        assert abs(np.linalg.norm(psi) - 1.0) < 1e-14


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_observables_hermitian_with_sane_scales(
    pid: str, variant: str, rp: ResolvedProblem
) -> None:
    for obs in rp.observables:
        np.testing.assert_allclose(obs.matrix, obs.matrix.conj().T, atol=1e-14)
        assert obs.scale is None or obs.scale > 0


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_checkpoint_grid_uniform_inclusive(pid: str, variant: str, rp: ResolvedProblem) -> None:
    spec = SPECS[pid]
    grid = rp.checkpoints
    assert len(grid) == spec.checkpoints.n
    assert grid[0] == spec.checkpoints.t_start
    assert grid[-1] == spec.checkpoints.t_end
    np.testing.assert_allclose(np.diff(grid), np.diff(grid)[0], rtol=1e-12)


def test_sweep_cells_match_rfc() -> None:
    assert SPECS["A2"].cells() == [{"N": n} for n in (16, 32, 64, 128, 256, 512, 1024)]
    assert SPECS["S1"].cells() == [{"N": n} for n in (20, 40, 80, 160, 320)]
    assert SPECS["S2"].cells() == [
        {"d_q": 32, "d_r": 256, "d_f": 4},
        {"d_q": 64, "d_r": 256, "d_f": 4},
    ]
    assert SPECS["S4"].cells() == [{"n_sites": n} for n in (4, 6, 8, 10, 12)]
    assert SPECS["A1"].cells() == [{}]


def test_a1_initial_state_is_ground() -> None:
    rp = resolve(SPECS["A1"])
    assert rp.factor_dims == (2,)
    # (|e>, |g>) ordering: |g> is index 1 (CONVENTIONS §3).
    np.testing.assert_array_equal(rp.initial_states[0], np.array([0, 1], dtype=complex))
    sz = next(o for o in rp.observables if o.name == "sigma_z")
    psi = rp.initial_states[0]
    assert np.real(psi.conj() @ sz.matrix @ psi) == pytest.approx(-1.0)


def test_s1_dimension_is_2n() -> None:
    rp = resolve(SPECS["S1"], {"N": 6})
    assert rp.dim_total == 12
    # |0, e>: cavity vacuum x excited qubit -> flat index 0 (e is qubit index 0).
    assert rp.initial_states[0][0] == 1.0


def test_s4_per_site_collapse_and_neel_state() -> None:
    rp = resolve(SPECS["S4"], {"n_sites": 4})
    assert len(rp.c_ops) == 4
    # |u d u d> -> indices (0,1,0,1) -> flat 0*8 + 1*4 + 0*2 + 1 = 5.
    assert rp.initial_states[0][5] == 1.0
    # Middle-site observable: site ceil(n/2) 1-based = factor index 1 for n=4.
    mid = next(o for o in rp.observables if o.name == "sigma_z_mid")
    diag = np.real(np.diag(mid.matrix))
    assert diag[0] == 1.0  # |uuuu>
    assert diag[5] == -1.0  # site index 1 is "d" in |udud>


def test_a2_unitary_variant_overrides() -> None:
    lindblad = resolve(SPECS["A2"], {"N": 8}, "lindblad")
    unitary = resolve(SPECS["A2"], {"N": 8}, "unitary")
    assert len(lindblad.c_ops) == 1
    assert len(unitary.c_ops) == 0
    n_scale = {o.name: o.scale for o in unitary.observables}
    assert n_scale["n"] == 225.0
    assert {o.name: o.scale for o in lindblad.observables}["n"] == 33.0


def test_s1_lab_variant_is_time_dependent() -> None:
    rot = resolve(SPECS["S1"], {"N": 4}, "rotating")
    lab = resolve(SPECS["S1"], {"N": 4}, "lab_td")
    assert not rot.h_td
    assert len(lab.h_td) == 2
    # At t = 0 both td coefficients equal F.
    for coeff, _ in lab.h_td:
        assert coeff(0.0) == pytest.approx(SPECS["S1"].params["F"])


@settings(max_examples=25, deadline=None)
@given(t=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False))
def test_td_hamiltonians_hermitian_at_any_time(t: float) -> None:
    for pid, variant in (("S1", "lab_td"), ("S2", "default")):
        spec = SPECS[pid]
        rp = resolve(spec, validation_cell(spec), variant)
        h = rp.h_total(t)
        np.testing.assert_allclose(h, h.conj().T, atol=1e-12)


def test_from_reference_scales_left_unfrozen() -> None:
    rp = resolve(SPECS["S3"], {"N": 8})
    scales = {o.name: o.scale for o in rp.observables}
    assert scales["n"] is None
    assert scales["parity"] == 1.0
    with pytest.raises(ValueError, match="from_reference"):
        next(o for o in rp.observables if o.name == "n").numeric_scale()


@pytest.mark.parametrize(
    "bad",
    [
        "__import__('os').system('true')",
        "(lambda: 1)()",
        "sigmaz().__class__",
        "open('x')",
        "t if t else 0",
        "[1, 2]",
        "sigmaz() + 1",
        "1 / sigmaz()",
        "sigmaz() ** 0.5",
        "unknown_param * sigmaz()",
    ],
)
def test_dsl_rejects_out_of_grammar_expressions(bad: str) -> None:
    ctx = OperatorContext(("qubit",), (2,), {"t": 0.0})
    with pytest.raises(DslError):
        eval_operator(bad, ctx)


def test_specs_round_trip_through_raw_dict() -> None:
    """The raw TOML dict (sent over the adapter wire) re-validates identically."""
    for spec in SPECS.values():
        again = ProblemSpec.model_validate({**spec.raw, "raw": spec.raw})
        assert again.model_dump(exclude={"raw"}) == spec.model_dump(exclude={"raw"})


def test_protocol_config_loads_and_is_consistent() -> None:
    cfg = load_protocol()
    ladder = cfg.tolerance_ladder.values
    assert all(a > b for a, b in itertools.pairwise(ladder))
    assert set(cfg.accuracy_levels) == {"L1", "L2", "L3"}
    levels = cfg.accuracy_levels
    assert levels["L1"] > levels["L2"] > levels["L3"]
    assert cfg.repeats.n_cold_min >= 3
    assert cfg.repeats.n_warm_min >= 7
    assert cfg.repeats.n_warm_fast >= 15
    assert cfg.reference.agreement_threshold <= 1e-9


def test_holdout_ranges_reference_real_params() -> None:
    with (PROBLEMS_DIR / "holdout_ranges.toml").open("rb") as fh:
        ranges = tomllib.load(fh)
    for pid in PROBLEM_IDS:
        assert pid in ranges, f"holdout ranges missing problem {pid}"
        for pname, bounds in ranges[pid].items():
            assert pname in SPECS[pid].params, f"{pid}: unknown param {pname!r}"
            lo, hi = bounds
            assert lo < hi
