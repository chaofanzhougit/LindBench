# envs/

Per-adapter environments, hard-pinned (PROJECT_ANCHOR §6, §8 risks). Official
runs additionally wrap these in containers (phase 4); dev/CI/smoke runs use
them directly — GPU wheels (`--extra cuda`) and CUDA.jl artifacts need only
the host NVIDIA driver, which every rented CUDA image provides. Official runs
install nothing outside the pinned env (§9).

- `qutip/` — uv project + `uv.lock` (qutip 5.3.0, CPU only).
  Sync: `uv sync --project envs/qutip`.
- `dynamiqs/` — uv project + `uv.lock` (dynamiqs 0.3.4; JAX CPU wheels, CUDA
  via `--extra cuda` = `jax[cuda12]` at the same jax pin). Note: the adapter
  must call `dq.set_precision("double")` — see FINDINGS F-2026-06-11-1.
- `qutip_jax/` — uv project + `uv.lock` (qutip 5.3.0 + qutip-jax 0.1.1 +
  diffrax; `--extra cuda` as above). Pre-alpha upstream.
- `quantumtoolbox_jl/` — Julia `Project.toml` + committed `Manifest.toml`
  (QuantumToolbox 0.47.0, Julia 1.12, CUDA.jl 6.2 for the cuda path).
  Instantiate: `julia --project=envs/quantumtoolbox_jl -e 'using Pkg; Pkg.instantiate()'`.
- `cudaq/` — uv project + `uv.lock` (cudaq 0.14.2 + cupy + torch/torchdiffeq),
  linux-only: CUDA-Q has no CPU or macOS path. Synced only on rented boxes by
  `scripts/remote_bootstrap.sh`.

An adapter is *timeable* only after `pytest -m adapters` (the §7.3
conformance gate) passes against its env — except cudaq, whose gate runs on
the cheapest rented CUDA box (§5.2.1) via `manifests/smoke.toml`.
