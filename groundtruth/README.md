# groundtruth/

Independent high-precision ground truth (mpmath; **no benchmarked library in
the import graph** — RFC §4.4.1). Deliberately does NOT reuse the harness
operator DSL: operators are constructed here independently and the meta-tests
cross-check the two constructions.

- `closed_forms.py` — A1 Bloch matrix-exponential solution; A2 coherent-state
  alpha(t) + exact gradient d<n(T)>/d epsilon. Certified by
  `tests/test_groundtruth_a{1,2}.py`: 50-digit independent ODE integration
  (<1e-30 over the full grids), master-equation residuals (<1e-30),
  gradient cross-check (<1e-25), property tests over holdout ranges.
- `validation.py` — mp operator constructions, Lindblad RHS, density-matrix
  property validators (trace/Hermiticity/positivity); reused by phase-2
  reference certification.
- `references/` — phase 2: S1–S4 dual-framework reference data + generation
  scripts + agreement certificates (accepted only on ≤1e-9 cross-agreement,
  gate implemented in `harness/metrics.py::reference_agreement`).
