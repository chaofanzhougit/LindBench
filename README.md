# LindBench

**A neutral, accuracy-normalized, cross-library benchmark for open quantum
system dynamics solvers** — Schrödinger (`sesolve`), Lindblad master equation
(`mesolve`), and quantum-trajectory (`mcsolve`) time evolution.

LindBench measures one thing: **the time and memory required to reach a
specified accuracy** on specified physical problems, under disclosed
conditions — never wall-clock at default settings. The primary published
object is the **work-precision curve** (achieved error vs wall time over a
tolerance sweep) against independently certified ground truth, measured across
CPU and GPU tiers under fully pinned environments.

> Status: **methodology + harness release.** The harness, ground truth, and
> meta-test suite are complete and green on CPU. Pilot work-precision results
> (four libraries on consumer RTX 4090 and datacenter H100, with a passing
> cross-host reproducibility audit) have been produced and are explicitly
> **development-tier** (`division=dev`), not an official season. This repository
> publishes the instrument and methodology and reproduces results on CPU from
> scratch; it does not ship the pilot data.

## Why this exists

Performance claims for the new generation of GPU-accelerated, differentiable
quantum-dynamics solvers currently exist only as **self-published comparisons**:
each is produced by one library's authors, on one hardware configuration,
without accuracy normalization, as a static snapshot. Organize the published
artifacts as *(self vs cross-library)* × *(static vs continuous)* and three
quadrants are occupied; **cross-library × continuous is empty.** LindBench is
that quadrant. Its commitments: accuracy-normalized measurement; deconfounded
comparison (software, hardware, numerical method, precision, and compile time
separated, not blended); the new value propositions measured directly (batched
sweeps, gradient *correctness*, the memory-feasibility frontier); and
governance designed for acceptance (pre-registered protocol, maintainer review
before results, submitter-tuned entries, no composite score, continuous CI).

## Install

[`uv`](https://docs.astral.sh/uv/) is the only prerequisite for the harness.

```sh
uv sync                       # harness, ground truth, metrics, analysis, tests
```

Each benchmarked library lives in its own pinned, subprocess-isolated
environment under `envs/` and is synced only when you run that adapter.

## Quickstart (CPU only — no GPU required)

```sh
# 1. The meta-test suite: ground-truth certification, metric tests, harness
#    metamorphic tests, statistics. ~25 s, fully green, no GPU, no libraries.
uv run pytest

# 2. Reproduce from scratch on CPU. Provision three adapters and run their
#    conformance gates (A1/A2 vs certified closed forms, ε < 1e-8):
uv sync --project envs/qutip
uv sync --project envs/dynamiqs
uv sync --project envs/qutip_jax
uv run pytest -m adapters

# 3. Produce development-tier work-precision curves and plot them:
uv run python scripts/dev_curves.py
uv run python analysis/plot_wp.py --season dev --force     # -> results/dev/plots/

# 4. The capability matrix, generated from each adapter's live declaration:
uv run python analysis/capability_matrix.py                # -> docs/capability_matrix.md
```

GPU measurement sessions are scripted and unattended (`scripts/session.py`,
runbook in `scripts/GPU_SESSIONS.md`); nothing runs on rented GPUs until its
CPU dry-run is green.

## How it works (repository map)

| Path | Role |
|---|---|
| `problems/` | Single source of truth for every numerical constant (declarative TOML). |
| `groundtruth/` | Independent high-precision (mpmath/MPFR) closed forms + certified references. |
| `adapters/` | One subprocess adapter per library; shared wire protocol + timing contract. |
| `harness/` | Matrix runner, conformance gate, metrics, statistics, schema, manifests. |
| `analysis/` | Work-precision curves, plots, scrutiny, capability matrix, reproducibility audit. |
| `scripts/` | Reference generation, dev sweeps, scripted rented-GPU sessions. |
| `results/` | Per-cell records and figures, written at runtime (not shipped). |
| `tests/` | Meta-tests — the "who watches the watchman" suite. |

## Documentation

- **Capability matrix:** `docs/capability_matrix.md` (generated)
- **Contributing & entry submission:** `CONTRIBUTING.md`

## Citing

See `CITATION.cff`. LindBench is licensed under **Apache-2.0** (`LICENSE`);
results and reference data are intended for release under CC-BY-4.0.
