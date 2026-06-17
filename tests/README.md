# tests/

Meta-tests — "who watches the watchman" (PROJECT_ANCHOR §7). The harness's
credibility is the product; these are deliverables. **No GPU usage in tests,
ever** (§9). Thresholds come from `problems/protocol.toml`, never literals.

Phase-1 coverage (anchor §7.1–2, §7.4–5):
- `test_problem_specs.py` — the specs themselves: Hermiticity, normalization,
  grids, sweep cells vs RFC, DSL grammar enforcement.
- `test_groundtruth_a1.py` / `test_groundtruth_a2.py` — §7.1 certification:
  closed forms vs 50-digit independent integration, master-equation
  residuals, exact-gradient cross-check, physicality properties (Hypothesis,
  incl. holdout re-draw ranges), DSL/groundtruth convention cross-checks.
- `test_metrics.py` — §7.2: hand-computed metric cases, synthetic ensembles
  with known moments, agreement + truncation gates.
- `test_stats.py` — §7.5: median/IQR, repeat policy, thermal discard.
- `test_contract_helpers.py` — timing-boundary + checksum unit tests.
- `test_harness_metamorphic.py` — §7.4 through the full subprocess path:
  sleeper timing, cheat caught, overhead audit, cold/warm separation,
  thermal rerun, protocol violations, exact-A1 end-to-end.
- `test_results_io.py` — append-only atomic idempotent result cells.
- `test_environment.py` — interpreter pin, stack imports, repo layout.
