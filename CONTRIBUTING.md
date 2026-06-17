# Contributing to LindBench

LindBench is a neutral, accuracy-normalized, cross-library benchmark for open
quantum system dynamics solvers. Contributions of three kinds are especially
welcome: **benchmark entries** (a tuned implementation of an in-scope library),
**reference-implementation corrections**, and **protocol review**. The
normative rules live in the project protocol document (RFC-001); this file
covers the mechanics.

## Development setup

The harness, ground truth, metrics, and analysis live in one environment;
each adapter has its own pinned environment (subprocess isolation).

```sh
uv sync                              # harness + analysis + meta-tests
uv run pytest                        # CPU meta-test suite (no GPU, no adapters)
uv sync --project envs/qutip         # an adapter environment (per adapter)
uv run pytest -m adapters            # adapter conformance gates (CPU)
uv run ruff check . && uv run pyright
```

No test uses a GPU; correctness is established entirely on CPU.

## Submitting a benchmark entry

Entries are pull requests. An entry is **timeable** only after it passes the
CPU conformance gate (RFC §5.3, `harness/conformance.py`): A1 and A2 at tight
tolerance within ε < 1e-8 of the certified closed forms; schema validity on
every exchange; a machine-readable capability declaration consistent with
observed behaviour; and a declared integrator family in the closed-division
equivalence class. An entry must run **every** cell its declared capability
supports — selective entry into favorable cells invalidates a submission
(all-or-none). Unsupported features are recorded as **N/S**: visible, never
penalized, never interpolated.

A submission contains: the adapter, a pinned lockfile (`uv.lock` /
`Manifest.toml`), a container, and an entry metadata file (RFC Appendix A).
**All submissions are executed by the operator on the same tier hardware** —
submitters never run their own timings.

## Reporting a result challenge or bug

Any party may file a **result challenge** with a reproduction; confirmed errors
are corrected in a tagged errata release with the original preserved (RFC §6.4).
Findings worth reporting to a benchmarked library are filed upstream.

## House rules

- `problems/*.toml` is the single source of truth for every numerical constant;
  no constants in code, and changes bump the spec version.
- `results/` is append-only. Timing logic lives only in the shared contract
  helpers (`adapters/_contract/`). No GPU calls in `tests/`.
- Small reviewable commits; `ruff` + `pyright` clean.

By contributing you agree your contributions are licensed under Apache-2.0.
