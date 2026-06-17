# problems/

**Single source of truth for every numerical constant in the benchmark**
(PROJECT_ANCHOR §6, §9). No constant defined here may be duplicated in code;
changes bump the per-file spec version. Normative math: RFC §4.1.

- `A1.toml` … `S4.toml` — one declarative spec per problem: operators
  (expression recipes), parameters, dimension sweeps, checkpoint grids,
  observables + normative scales, initial states, variants, task bindings.
- `CONVENTIONS.md` — NORMATIVE: units, tensor ordering, basis conventions,
  operator catalog, expression-DSL grammar.
- `protocol.toml` — protocol-level constants: tolerance ladder, accuracy
  levels L1–L3, repeat policy, reference/certification thresholds, checksum
  algorithm id, protocol + contract versions.
- `holdout_ranges.toml` — per-season re-draw ranges (RFC §6.6; draft, Q6).

Loaded and strictly validated by `harness/problem_spec.py` (unknown keys are
errors); specs are themselves under test in `tests/test_problem_specs.py`.
