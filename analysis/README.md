# analysis/

Work-precision curve builder, plots, capability matrix, cost ledger
(PROJECT_ANCHOR §6). Consumes result cells and certificates; never measures.
Accuracy levels L1/L2/L3 are read off curves, never targeted directly (RFC
§4.4.5). No composite score, ever (RFC §6.3).

- `wp.py` — assemble work-precision curves from result cells (nothing
  interpolated; cells without certified ground truth are excluded). Shared
  floor detector `floor_of` distinguishes solver-limited cells from
  truncation/float64 floor-limited ones (RFC §4.4.4).
- `plot_wp.py` — per tier: log-log work-precision panels (warm headline, cold
  co-published, RFC §4.6; truncation-invalid regions shaded) and a
  truncation-convergence figure. Across tiers (when a season has >1): a
  hardware-axis figure — warm time vs Fock cutoff, datacenter vs consumer,
  the gap widening with FP64 work. `uv run python analysis/plot_wp.py
  --season 2026.pilot [--force]`.
- `scrutiny.py` — textual consistency audit of a season: per (cell, tier),
  the floor kind and cross-library agreement (a physical check — independent
  libraries must agree on a model-error floor), the warm leader at each
  accuracy level, and per-entry solver-quality flags (over-solving at loose
  tolerance, weak warm caching); plus a HARDWARE AXIS section with the
  per-library consumer→datacenter speedup. The operator's pre-publication
  sanity pass; never a verdict. `uv run python analysis/scrutiny.py --season 2026.pilot`.
- `repro.py` — reproducibility audit (§7.7) + host-variance gate (§5.1):
  compares an audit season against the reference season, stratifying host
  variance into GPU-compute-bound (gated) vs overhead/recompile (reported).
- `capability_matrix.py` — render the capability matrix (RFC §5.3, Appendix C)
  from each adapter's live `capabilities` declaration; entries whose env is not
  provisioned on the host are flagged, nothing hardcoded.
  `uv run python analysis/capability_matrix.py`.
