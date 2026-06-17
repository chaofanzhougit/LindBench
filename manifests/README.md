# manifests/

Declarative session manifests (harness/manifest.py): what a measurement
session runs — entries x problems x dims x tolerances, on which device,
tagged with season/tier/division. The same file drives the local CPU
dry-run and the rented-GPU session; the §5.2.5 gate binds on the manifest
content hash, so any edit requires a fresh dry-run certificate.

- `smoke.toml` — cheap-CUDA end-to-end smoke (T-smoke, `--quick`); includes
  the cudaq smoke-conformance cells. Never reported numbers.
- `anchors_tc.toml` — consumer-tier anchors on a rented RTX 4090 (T-C).
- `anchors_td.toml` — the phase-3 DoD manifest: anchors on H100 (T-D).
- `anchors_audit.toml` — reproducibility audit (§7.7) + second host (§5.1):
  the exact `anchors_tc` cells, distinct season `2026.pilot-audit`, run on a
  **different** 4090. After the session, compare with
  `uv run python analysis/repro.py` — it reports per-cell accuracy
  reproduction, host variance, and the §5.1 10%-escalation verdict.

Workflow per manifest M:
1. `uv run python scripts/run_manifest.py manifests/M.toml --dry-run`
2. commit everything (the certificate binds to HEAD)
3. `uv run python scripts/session.py manifests/M.toml --provider ... --price-per-hour ...`
   (prints estimate; add `--confirm` to provision)
