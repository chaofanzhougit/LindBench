"""Adapter entry registry: how the harness launches each benchmark entry.

One place maps an entry key to its subprocess command for a given device
(PROJECT_ANCHOR §6.4 subprocess isolation). Adapters receive the device as
an explicit `--device` argument so the choice is visible in process listings
and stderr logs. Entry names are `<key>-<device>` (e.g. "dynamiqs-cuda").

Commands return None when the entry's pinned environment is not provisioned
on this machine — callers skip (dev) or fail loudly (sessions), never
install on the fly (§9).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class EntrySpec:
    key: str
    kind: str  # "python" | "julia"
    devices: tuple[str, ...]

    def supports(self, device: str) -> bool:
        return device in self.devices


REGISTRY: dict[str, EntrySpec] = {
    "qutip": EntrySpec("qutip", "python", ("cpu",)),
    "dynamiqs": EntrySpec("dynamiqs", "python", ("cpu", "cuda")),
    "qutip_jax": EntrySpec("qutip_jax", "python", ("cpu", "cuda")),
    "quantumtoolbox_jl": EntrySpec("quantumtoolbox_jl", "julia", ("cpu", "cuda")),
    # CUDA-Q dynamics has no CPU execution path; its correctness gate runs on
    # the cheapest CUDA smoke box instead (PROJECT_ANCHOR §5.2.1).
    "cudaq": EntrySpec("cudaq", "python", ("cuda",)),
}


def entry_name(key: str, device: str) -> str:
    return f"{key}-{device}"


def adapter_command(key: str, device: str, repo_root: Path = REPO_ROOT) -> list[str] | None:
    """Subprocess command for an entry on a device; None if not provisioned."""
    spec = REGISTRY[key]
    if not spec.supports(device):
        raise ValueError(f"entry {key!r} does not support device {device!r} (N/S)")
    if spec.kind == "julia":
        julia = shutil.which("julia")
        if julia is None or not (repo_root / "envs" / key / "Manifest.toml").exists():
            return None
        return [
            julia,
            f"--project={repo_root / 'envs' / key}",
            "--startup-file=no",
            str(repo_root / "adapters" / key / "adapter.jl"),
            "--device",
            device,
        ]
    venv_python = repo_root / "envs" / key / ".venv" / "bin" / "python"
    if not venv_python.exists():
        return None
    return [
        str(venv_python),
        str(repo_root / "adapters" / key / "adapter.py"),
        "--device",
        device,
    ]
