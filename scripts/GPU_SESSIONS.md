# Renting GPUs and running sessions (phase 3 runbook)

Operational guide for PROJECT_ANCHOR §5 (rental-only hardware) and §5.2
(cost engineering). Prices below are 2026-06 ballparks — **verify on the
provider page before every session**; the cost gate uses the price *you*
pass via `--price-per-hour`.

## The ladder: never skip a rung

1. **Local CPU dry-run ($0).** `run_manifest.py <manifest> --dry-run` on this
   machine. Writes the certificate session.py demands. Everything except
   cudaq cells runs here.
2. **Smoke box (~$0.10–0.40/hr).** Cheapest CUDA GPU that exposes NVML —
   Vast.ai RTX 3060/4060-class, or RunPod community A4000/T4. One purpose:
   "do the GPU envs, the four cuda adapters (incl. the cudaq conformance
   cells), telemetry, and the rsync loop run end-to-end". Run
   `manifests/smoke.toml` with `--quick`. Budget: a couple of dollars per
   attempt; expect to iterate here — that is what this rung is *for* (P6:
   a GPU session that debugs anything should be a $0.20/hr session, not an
   H100).
   **Reproducibility audit (§7.7) + second host (§5.1).** The single most
   important credibility step, and ~$2: rent a *different* verified 4090 and
   run `manifests/anchors_audit.toml` (distinct season `2026.pilot-audit`, so
   it coexists with the first run). Then
   `uv run python analysis/repro.py` reports whether the anchors reproduce
   within IQR and whether host variance stays under the §5.1 10% gate.
   Pre-flight is the same: a CPU dry-run certificate for the audit manifest
   must exist at HEAD before `session.py` will provision.

3. **T-C consumer tier (~$0.25–0.50/hr).** Vast.ai RTX 4090, verified hosts
   only. Anchor manifest; ≥2 distinct hosts per season (record fingerprints
   — the harness does this automatically).
4. **T-D datacenter tier (~$2–3.5/hr).** H100 80GB from one fixed provider —
   Lambda Cloud (`gpu_1x_h100_sxm5`-class) or RunPod secure cloud. This is
   the phase-3 definition-of-done run: `manifests/anchors_td.toml`.

## Where to rent

| Rung | Provider | Why | Gotchas |
|---|---|---|---|
| smoke, T-C | **Vast.ai** | cheapest marketplace; `vastai` CLI scriptable; per-second billing | host quality varies (that's why fingerprints + multi-host policy exist); pick `verified=true`, check `cuda_max_good >= 12.4`; some hosts block NVML queries — the harness hard-fails those, just destroy and pick another offer |
| T-D | **Lambda Cloud** | flat pricing, reliable H100, simple API, NVML always exposed | capacity can be tight; have RunPod secure as fallback (document the substitution if used) |
| any | **RunPod** | middle ground; secure vs community tiers | "serverless" products restrict NVML — disqualifying for official runs; use Pods only |

Avoid for official runs: anything serverless (Modal, Replicate, etc. —
NVML restrictions, §5.1 provider requirement) and free credits with strings
attached (§5.2.7: spend money, never receive it).

## Cookbook

```sh
# 0) once: commit, then certify the manifest on CPU
uv run python scripts/run_manifest.py manifests/smoke.toml --dry-run
git add -A && git commit -m "dry-run certificate for smoke"   # results/ is tracked

# 1) estimate only — no cloud touched, prints ledger + budget state
uv run python scripts/session.py manifests/smoke.toml \
    --provider ssh --host root@HOST --port PORT \
    --price-per-hour 0.20 --gpu RTX4090-smoke

# 2) the same command with --confirm actually runs the session
#    (sync -> bootstrap -> run -> fetch results -> ledger)

# Vast.ai, fully scripted (pip install vastai; export VAST_API_KEY=...):
vastai search offers 'gpu_name=RTX_4090 verified=true rentable=true cuda_max_good>=12.4' -o dph
uv run python scripts/session.py manifests/anchors_td.toml \
    --provider vast --offer-id OFFER --price-per-hour 0.35 --gpu RTX4090 --confirm

# Lambda H100 (export LAMBDA_API_KEY=...; ssh key uploaded in their console):
uv run python scripts/session.py manifests/anchors_td.toml \
    --provider lambda --instance-type gpu_1x_h100_pcie --region us-east-1 \
    --ssh-key-name mykey --price-per-hour 2.49 --gpu H100-80GB --confirm
```

For the **first ever** GPU session, use `--provider ssh` with a manually
rented box and `--keep-alive` off but the console open: watch one session
end-to-end before trusting the unattended path. If anything needs a shell,
that's a finding about the scripts — fix locally, re-dry-run, re-rent
(§5.2.3: a babysat GPU shell is a process failure).

## What a session leaves behind

- `results/<season>/<entry>/*.json` — per-cell records (append-only,
  identity-addressed; interrupted sessions lose ≤1 cell, re-run to resume);
- `results/<season>/telemetry/host-*.json` + `gpu-*.csv` — §5.1 fingerprint
  and 1 Hz clock/thermal/power log;
- `results/cost_ledger.csv` — one row per session (pilot ≤ $300 target,
  $500 hard stop, enforced by the cost gate);
- `results/dryrun/*.json` — certificates.

Commit all of it.

## Budget plan for phase 3 (from §5.2.6)

| Item | Est. |
|---|---|
| smoke iterations (3–5 sessions x ~1 h x ~$0.2–0.4) | $1–2 |
| cudaq adapter debugging on smoke box (expect API drift at 0.14.x) | $2–5 |
| first 4090 anchor session (~3 h x ~$0.35) | ~$1 |
| H100 anchor session, `anchors_td.toml` (~3–4 h x ~$2.5) | $8–10 |
| repeat H100 run after fixes | $8–10 |
| **phase-3 total** | **~$20–30** |

Well inside the smoke budget envelope; the $300 pilot target is dominated by
phase-4 full-matrix seasons, not phase 3.
