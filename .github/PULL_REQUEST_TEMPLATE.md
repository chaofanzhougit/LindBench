<!-- For a benchmark-entry submission, complete the checklist. For other PRs,
delete it and describe the change. -->

## Summary

## Benchmark-entry submission checklist (RFC §5.3)

- [ ] Adapter speaks the wire protocol (`adapters/_contract/PROTOCOL.md`);
      timing only via the shared contract helper.
- [ ] Pinned environment committed (`uv.lock` / `Manifest.toml`) and a container.
- [ ] Entry metadata file (RFC Appendix A): name, division, library + version,
      submitter, COI declaration, integrator family, dtype.
- [ ] Passes the CPU conformance gate: `uv run pytest -m adapters` green for
      this entry (A1/A2 ε < 1e-8; schema valid; capability declaration
      consistent; integrator family in the closed-division class).
- [ ] Declared capability is honest — the entry runs **every** cell it claims
      (all-or-none); unsupported features declared N/S, not faked.
- [ ] `ruff` + `pyright` clean.

## Notes
