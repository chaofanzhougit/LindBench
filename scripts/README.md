# scripts/

Operational scripts. Hard rule (PROJECT_ANCHOR §5.2, §9): any script that can
provision cloud resources prints a cost estimate and requires `--confirm`;
a GPU session may not start unless the exact manifest passed a CPU dry-run at
the code in HEAD (enforced via dry-run certificates, `harness/dryrun.py`).

- `make_references.py` — dual-framework reference generation + certification
  (RFC §4.4.1/§4.4.4): agreement gate, scale freezing, truncation certs;
  write-once into groundtruth/references/.
- `dev_curves.py` — phase-2 dev work-precision sweep (division=dev,
  tier=T-CPU-dev; explicitly not official numbers); resumable via
  identity-skipped cells.
- `run_manifest.py` — the single measurement executor: runs a
  `manifests/*.toml` on the current machine (local dry-run, rented smoke,
  official session — same code path). `--dry-run` swaps GPU cells to CPU
  equivalents and writes the §5.2.5 certificate; GPU cells get host
  fingerprint + 1 Hz telemetry + thermal discard/rerun. CPU-local use is
  free and needs no `--confirm`.
- `session.py` — one-command rented-GPU session: cost gate (`--confirm`,
  $500 hard stop), dry-run-certificate pre-flight, provision (ssh /
  vast / lambda), rsync up, `remote_bootstrap.sh`, run manifest remotely,
  rsync results back, terminate, append `results/cost_ledger.csv`.
- `remote_bootstrap.sh` — remote-host env sync (uv + pinned envs +
  juliaup when needed); invoked by session.py, idempotent.

Renting guide (providers, prices, smoke -> T-C -> T-D ladder):
**GPU_SESSIONS.md** in this directory.
