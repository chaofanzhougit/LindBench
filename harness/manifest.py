"""Session manifests: the declarative unit of measurement work.

A manifest TOML lists what a session measures (entries x problems x dims x
tolerances, on which device/tier/season). The same manifest drives the local
CPU dry-run and the rented-GPU session; the dry-run gate (PROJECT_ANCHOR
§5.2.5) is keyed on `manifest_hash`, so any edit invalidates the certificate.

No numerical constants live here: tolerance ladders come from
problems/protocol.toml, problem constants from problems/*.toml (§9).
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from itertools import product
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from harness.entries import REGISTRY, entry_name
from harness.protocol_config import ProtocolConfig


class ManifestMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    season: str
    division: Literal["closed", "open", "dev"]
    tier: str
    device: str = "cuda"
    est_hours: float  # for the session cost estimate (§5.2.6)
    description: str = ""


class CellGroup(BaseModel):
    """One [[cells]] block: an entry on one problem, expanded over sweep x tolerances."""

    model_config = ConfigDict(extra="forbid")
    entry: str
    problem: str
    variant: str
    task: str = "T1"
    device: str | None = None  # overrides manifest-level device
    sweep: dict[str, list[int]] = {}
    tolerances: list[float] | Literal["ladder"] = "ladder"

    @field_validator("entry")
    @classmethod
    def _known_entry(cls, v: str) -> str:
        if v not in REGISTRY:
            raise ValueError(f"unknown entry {v!r} (known: {sorted(REGISTRY)})")
        return v


class ExpandedCell(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entry_key: str
    entry: str  # "<key>-<device>"
    device: str
    problem: str
    variant: str
    task: str
    cell: dict[str, int]
    tolerance: dict[str, float]


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest: ManifestMeta
    cells: list[CellGroup]

    def expand(self, protocol: ProtocolConfig) -> list[ExpandedCell]:
        expanded: list[ExpandedCell] = []
        for group in self.cells:
            device = group.device or self.manifest.device
            if not REGISTRY[group.entry].supports(device):
                raise ValueError(
                    f"manifest cell {group.entry}/{group.problem}: device {device!r} "
                    "not supported by entry (N/S cells are omitted, never forced)"
                )
            tols = (
                protocol.tolerance_ladder.values
                if group.tolerances == "ladder"
                else group.tolerances
            )
            dims = sorted(group.sweep)
            dim_values = [group.sweep[d] for d in dims]
            for combo, tol in product(product(*dim_values), tols):
                expanded.append(
                    ExpandedCell(
                        entry_key=group.entry,
                        entry=entry_name(group.entry, device),
                        device=device,
                        problem=group.problem,
                        variant=group.variant,
                        task=group.task,
                        cell=dict(zip(dims, combo, strict=True)),
                        tolerance={"rtol": float(tol), "atol": float(tol)},
                    )
                )
        return expanded

    def hash(self) -> str:
        """Stable content hash; the dry-run certificate binds to it."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_manifest(path: Path) -> Manifest:
    with path.open("rb") as fh:
        return Manifest.model_validate(tomllib.load(fh))
