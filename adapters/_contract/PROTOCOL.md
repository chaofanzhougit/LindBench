# LindBench adapter wire protocol (contract_version 0.1.0)

Normative specification of how the harness talks to adapters
(PROJECT_ANCHOR §6.4). Timing semantics implement RFC §4.6; nothing in this
document may weaken them. The version constant lives in
`problems/protocol.toml` `[protocol].contract_version`; breaking changes bump
the major version.

## 1. Process model

Each adapter runs as a **subprocess in its own environment/container**. The
harness spawns it, speaks JSON Lines over stdin/stdout, and kills it at the
end. Rationale: honest cold-start semantics (fresh process = fresh JIT), no
cross-ecosystem dependency coupling, timing isolation.

- **stdout** carries protocol messages only — one JSON object per line, UTF-8,
  `\n`-terminated, flushed after every message. Anything else on stdout is a
  protocol violation.
- **stderr** is free-form logging; the harness captures it to the cell log.
- Exactly one request is in flight at a time (strict lockstep).

The harness passes two environment variables:
- `LINDBENCH_CACHE_BUSTER` — a per-spawn random token. The adapter must echo
  it in `hello` and in every solve payload (`env.cache_buster`); adapters with
  on-disk JIT/compilation caches must incorporate it so that *cold* really
  means cold.
- `LINDBENCH_ROOT` — repository root (for locating `problems/protocol.toml`).

## 2. Handshake

On startup the adapter emits, unprompted:

```json
{"type": "hello", "contract_version": "0.1.0", "adapter": "<entry name>",
 "library": "<library>", "library_version": "<x.y.z>", "pid": 12345,
 "python": "3.12.x", "platform": "...", "cache_buster": "<echo>"}
```

The harness aborts on a major-version mismatch, a missing hello, or a
cache-buster echo that does not match what it set (fresh-process assertion,
PROJECT_ANCHOR §7.4d).

## 3. Requests and responses

Requests: `{"op": "<name>", "id": <int>, ...}`. Responses echo the id:
`{"id": <int>, "ok": true, ...}` or
`{"id": <int>, "ok": false, "error": {"type": "...", "message": "..."}}`.

### 3.1 `capabilities`
→ `{"capabilities": {"problems": [...], "tasks": [...], "variants": [...],
"devices": ["cpu", ...], "dtypes": ["complex128", ...], "batching": "native|looped|none",
"gradient_modes": [...], "integrator_family": "adaptive_rk45|fixed_rk4|other",
"checkpoint_mechanism": "dense_output|interpolation|point_to_point"}}`

The declared matrix is binding: the all-or-none rule (RFC §5.3) is enforced
against it, and the phase-2 conformance gate cross-checks it against observed
behaviour. Anything unsupported is declared away, never faked (N/S).

- `integrator_family` (RFC §5.1 Q3): the numerical-method class. The gate
  rejects a closed-division entry whose family is not in
  `problems/protocol.toml [method_equivalence].accepted` (or the annotated
  `fixed_rk4` fallback). DP5(4)/Dopri5 and Tsit5 are both `adaptive_rk45`.
- `checkpoint_mechanism` (RFC §4.2): how observables are reported at the grid —
  `dense_output`/`interpolation` (checkpoint-insensitive timing) vs
  `point_to_point` (timing scales with grid density; FINDINGS F-2026-06-15-1).
  Must be one of `[observables].checkpoint_mechanisms`.

Both are echoed per solve in `solver_stats` and persisted to the result cell,
so each measurement's declared method is auditable from the data.

### 3.2 `prepare`
`{"op": "prepare", "id": n, "problem": <raw problems/*.toml dict>,
"cell": {"N": 40}, "variant": "rotating", "dtype": "complex128",
"device": "cpu", "task_id": "T1"}`
→ `{"handle": "<opaque>", "setup_s": <float>, "compile_s": <float|null>}`

The adapter builds operators from the spec dict per problems/CONVENTIONS.md
and leaves them **resident on the target device**. `setup_s` (construction +
host-to-device transfer) and `compile_s` (JIT/trace, where separable) are
self-timed with the contract helper. After `prepare` returns, everything
except the solve itself has happened.

### 3.3 `solve`
`{"op": "solve", "id": n, "handle": "<opaque>",
"tolerance": {"rtol": 1e-8, "atol": 1e-8}, "task": {...task params...},
"call_index": <int>}`
→ `{"payload": {...}}` with payload:

```json
{"solve_s": <float>, "observables": {"<name>": [<f64 at every checkpoint>]},
 "checksum": {"algo": "sha256-obs-v1", "value": "<hex>"},
 "peak_mem": {"host_mb": <float>, "device_mb": <float|null>},
 "env": {"pid": ..., "python": ..., "platform": ..., "libs": {"<pkg>": "<ver>"},
          "cache_buster": "<echo>"},
 "call_index": <int>, "solver_stats": {...optional...}}
```

**Timing boundary (RFC §4.6, binding).** `solve_s` starts at the invocation of
the library's solve call (operators already device-resident) and stops only
after (a) mandatory device synchronization and (b) every requested checkpoint
observable is **materialized host-side as a standard float64 array**. The
adapter must produce it with the shared contract helper
(`adapters/_contract/timing.py`, or its future Julia/C++ ports) — timing logic
anywhere else violates PROJECT_ANCHOR §9. The harness validates payloads; it
never re-times across the IPC boundary (§6.4).

**Checksum guard.** The helper computes `sha256-obs-v1` (§6) over the
materialized arrays at the timing stop. The harness recomputes the checksum
from the payload observables; a mismatch marks the cell **integrity-failed**
and flags the entry. The guard kills stop-the-clock-then-materialize cheating;
returning checksum-consistent but wrong values is caught instead by the error
metric against ground truth. The pair closes both holes.

### 3.4 `seed`
`{"op": "seed", "id": n, "value": <int>}` → `{}` — fixes the trajectory RNG
(T3 determinism; RFC §4.4.3). Adapters without RNG accept and ignore it.

### 3.5 `shutdown`
→ `{}`; the adapter then exits 0. The harness escalates to SIGKILL after a
grace period.

## 4. Cold/warm orchestration

The protocol has no "cold" op: the **harness** owns the distinction.
Cold = the first `solve` in a fresh process (one process per cold repeat,
n >= protocol.toml `repeats.n_cold_min`); warm = repeats 2+ within one
process. `call_index` counts solves in-process so payloads are auditable.
Adapters must not persist state across processes except via declared library
caches salted with the cache buster.

## 5. Error semantics

- Malformed/unknown request → `ok: false`, adapter keeps serving.
- Solver failure (non-convergence, OOM) → `ok: false` with `error.type`
  `"solver"`; the harness records the cell as failed, never fabricates data.
- Process death/EOF/timeout → harness kills, logs stderr, marks the cell.

## 6. Checksum algorithm `sha256-obs-v1`

SHA-256 over the following byte stream, observables in **lexicographic name
order**: for each observable — name as UTF-8, one NUL byte, `ndim` as int64
little-endian, each dimension as int64 little-endian, then the array data as
float64 little-endian in C order. Hex digest. Reference implementation:
`adapters/_contract/checksum.py` (used by both adapter helper and harness).

## 7. Reference stubs

`adapters/_stubs/` contains protocol stubs used by the §7.4 harness
metamorphic meta-tests: `sleeper` (sleeps a requested duration inside the
timing boundary), `noop` (returns instantly; harness-overhead audit),
`cheater` (stops its timer before producing the returned observables; MUST be
caught by the checksum guard), and `exact_a1` (answers A1 from the certified
closed form; end-to-end pipeline check with known-zero error). Stubs are not
benchmark entries.
