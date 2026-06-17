# adapters/

One package per library entry; each adapter runs as a **subprocess in its own
container/env** and speaks the JSON-lines wire protocol. Adapters self-time
with the shared helpers — no timing logic anywhere else (PROJECT_ANCHOR §9).

- `_contract/` — **PROTOCOL.md** (normative wire protocol), `timing.py` (the
  RFC §4.6 boundary helper), `checksum.py` (sha256-obs-v1 guard, shared by
  adapter and harness sides), `adapter_base.py` (stdio serve loop). Stdlib +
  numpy only, importable from bare adapter environments. Julia/C++ helper
  ports arrive with their adapters.
- `_stubs/` — metamorphic-test stubs (sleeper, noop, cheater, exact_a1); not
  benchmark entries (PROTOCOL.md §7).
- `qutip/` — CPU reference entry (sparse data layers, native `tsit5`).
- `dynamiqs/` — CPU + CUDA (`--device`), JAX/diffrax Tsit5.
- `qutip_jax/` — CPU + CUDA (`--device`), QuTiP 5 JAX data layer (`jaxdia`)
  with the diffrax Tsit5+PID integrator; pre-alpha upstream — workarounds are
  FINDINGS candidates.
- `quantumtoolbox_jl/` — CPU + CUDA (`--device`); CUDA via
  QuantumToolboxCUDAExt `cu` at word_size 64, loaded only on request.
- `cudaq/` — CUDA only, **smoke-gated** (§5.2.1): conformance runs on a
  rented CUDA box, never locally; see the adapter header.
- `qiskit_dynamics/` — not yet implemented (phase 3+ candidate, anchor §3.5).

Devices are an explicit `--device cpu|cuda` argv on every adapter; entry
names are `<key>-<device>` and the launch commands live in
`harness/entries.py` (the registry the manifest runner and conformance tests
share). A cuda adapter refuses to fall back to CPU silently (P2).
