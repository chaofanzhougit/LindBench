#!/usr/bin/env bash
# Remote-host bootstrap for rented GPU sessions (invoked by session.py).
# Installs uv (and juliaup if a Julia entry is requested), then syncs the
# pinned per-adapter environments — never anything unpinned (§5.2, §9).
# Usage: remote_bootstrap.sh <entry-key>...
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$HOME/.juliaup/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "== harness env =="
uv sync --quiet

for entry in "$@"; do
    echo "== env: $entry =="
    case "$entry" in
        quantumtoolbox_jl)
            if ! command -v julia >/dev/null; then
                curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.12
            fi
            # CUDA.functional() here forces the lazy CUDA runtime artifact
            # download NOW, not inside the first timed adapter spawn.
            julia --project="envs/$entry" --startup-file=no -e '
                using Pkg; Pkg.instantiate()
                using CUDA
                println("CUDA.jl functional: ", CUDA.functional())'
            ;;
        *)
            extra=""
            if grep -q '^cuda' "envs/$entry/pyproject.toml"; then
                extra="--extra cuda"
            fi
            # shellcheck disable=SC2086
            uv sync --quiet --project "envs/$entry" $extra
            ;;
    esac
done

echo "== GPU =="
nvidia-smi --query-gpu=uuid,name,driver_version,vbios_version,power.limit --format=csv || {
    echo "FATAL: NVML unavailable — host fails the §5.1 provider requirement" >&2
    exit 3
}
echo "bootstrap complete"
