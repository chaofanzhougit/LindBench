"""Equivalence test between the adapter-side recipe pipeline
(adapters/_contract/spec_eval.py, factory-based) and the harness-side
construction (harness/problem_spec.resolve + operator_dsl): two deliberately
independent implementations of CONVENTIONS.md must agree on every problem and
variant. The harness side is itself cross-checked against the certified
ground truth, so this transitively certifies the adapter-side resolution."""

import numpy as np
import pytest

from adapters._contract.spec_eval import (
    Recipe,
    SpecError,
    collapse_operators,
    compile_coeff,
    observable_operators,
    resolve_recipe,
    static_hamiltonian,
)
from harness.operator_dsl import OperatorContext
from tests.test_problem_specs import RESOLVED, RESOLVED_IDS, SPECS, validation_cell


class NumpyFactory:
    """Test factory backed by the harness operator catalog."""

    def __init__(self, recipe: Recipe):
        self.ctx = OperatorContext(recipe.factor_kinds, recipe.factor_dims, recipe.names)

    def embedded(self, name: str, factor_index: int) -> np.ndarray:
        return self.ctx.build(name, factor_index)

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a + b

    def scale(self, c: complex, op: np.ndarray) -> np.ndarray:
        return complex(c) * op

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b


@pytest.mark.parametrize(("pid", "variant", "rp"), RESOLVED, ids=RESOLVED_IDS)
def test_recipe_pipeline_matches_harness_resolution(pid, variant, rp) -> None:
    spec = SPECS[pid]
    recipe = resolve_recipe(spec.raw, validation_cell(spec), variant)
    factory = NumpyFactory(recipe)

    assert recipe.factor_dims == rp.factor_dims
    assert recipe.factor_kinds == rp.factor_kinds
    np.testing.assert_allclose(recipe.checkpoints, rp.checkpoints, atol=0)

    np.testing.assert_allclose(static_hamiltonian(recipe, factory), rp.h_static, atol=1e-13)

    c_native = collapse_operators(recipe, factory)
    assert len(c_native) == len(rp.c_ops)
    for ours, harness_op in zip(c_native, rp.c_ops, strict=True):
        np.testing.assert_allclose(ours, harness_op, atol=1e-13)

    named = dict(observable_operators(recipe, factory))
    for obs in rp.observables:
        np.testing.assert_allclose(named[obs.name], obs.matrix, atol=1e-13)

    assert len(recipe.td_terms) == len(rp.h_td)
    for (coeff_src, _), (harness_coeff, _) in zip(recipe.td_terms, rp.h_td, strict=True):
        coeff = compile_coeff(coeff_src, recipe)
        for t in (0.0, 0.37, 12.5):
            assert coeff(t) == pytest.approx(harness_coeff(t), abs=1e-15)

    for indices, harness_psi in zip(recipe.initial_state_indices, rp.initial_states, strict=True):
        flat = 0
        for idx, dim in zip(indices, recipe.factor_dims, strict=True):
            flat = flat * dim + idx
        expected = np.zeros(recipe.dim_total, dtype=complex)
        expected[flat] = 1.0
        np.testing.assert_array_equal(expected, harness_psi)


def test_recipe_rejects_out_of_grammar_expressions() -> None:
    recipe = resolve_recipe(SPECS["A1"].raw, {}, None)
    factory = NumpyFactory(recipe)
    from adapters._contract.spec_eval import eval_operator_expr

    for bad in ("__import__('os')", "sigmaz().__class__", "[1,2]", "sigmaz() + 1"):
        with pytest.raises(SpecError):
            eval_operator_expr(bad, recipe, factory)
