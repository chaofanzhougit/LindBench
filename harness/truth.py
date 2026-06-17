"""Ground-truth lookup for measurement scripts: anchors from certified closed
forms (no benchmarked library in the loop), S-problems from certified
dual-framework references (RFC §4.4.1)."""

from __future__ import annotations

from typing import Any

from groundtruth.closed_forms import A1ClosedForm, A2ClosedForm
from harness.problem_spec import load_problem_by_id, resolve
from harness.references import load_reference

CLOSED_FORM_DPS = 30  # far below any gate; the forms are certified to 1e-30 separately


def truth_and_scales(
    problem_id: str, cell: dict[str, int], variant: str, task: str = "T1"
) -> tuple[dict[str, Any], dict[str, float]]:
    """Reference observables (per-checkpoint float64 arrays/lists) and
    normative scales for one problem cell."""
    spec = load_problem_by_id(problem_id)
    if problem_id == "A1":
        truth = A1ClosedForm(spec, dps=CLOSED_FORM_DPS).observables_f64()
    elif problem_id == "A2":
        truth = A2ClosedForm(spec, dps=CLOSED_FORM_DPS, variant=variant).observables_f64()
    else:
        ref = load_reference(problem_id, variant, task, cell)
        return ref.observables, ref.scales
    resolved = resolve(spec, cell, variant)
    return truth, {o.name: o.numeric_scale() for o in resolved.observables}
