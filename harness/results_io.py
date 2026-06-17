"""Append-only, atomic, idempotent result-cell storage (PROJECT_ANCHOR §5.2.4, §9).

Every cell writes its own file via tmp+rename; an existing cell is never
overwritten — re-running a manifest skips completed cells. Corrections happen
through errata releases, not edits (RFC §6.4).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from harness.schema import CellRecord


@dataclass(frozen=True)
class WriteResult:
    path: Path
    written: bool  # False = cell already existed (idempotent skip)


def cell_identity_id(
    *,
    season: str,
    entry: str,
    division: str,
    tier: str,
    dtype: str,
    problem: str,
    variant: str,
    task: str,
    dim_cell: dict[str, int],
    tolerance: dict[str, float],
) -> str:
    """Stable identity hash over the fields that define a cell."""
    identity = {
        "season": season,
        "entry": entry,
        "division": division,
        "tier": tier,
        "dtype": dtype,
        "problem": problem,
        "variant": variant,
        "task": task,
        "dim_cell": dict(sorted(dim_cell.items())),
        "tolerance": dict(sorted(tolerance.items())),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    return digest.hexdigest()[:12]


def cell_identity_path(
    results_dir: Path,
    *,
    season: str,
    entry: str,
    division: str,
    tier: str,
    dtype: str,
    problem: str,
    variant: str,
    task: str,
    dim_cell: dict[str, int],
    tolerance: dict[str, float],
) -> Path:
    """Cell path from identity alone — lets a manifest skip completed cells
    BEFORE measuring (resumability, PROJECT_ANCHOR §5.2.4)."""
    dims = "-".join(f"{k}{v}" for k, v in sorted(dim_cell.items())) or "fixed"
    cid = cell_identity_id(
        season=season,
        entry=entry,
        division=division,
        tier=tier,
        dtype=dtype,
        problem=problem,
        variant=variant,
        task=task,
        dim_cell=dim_cell,
        tolerance=tolerance,
    )
    name = f"{problem}_{variant}_{task}_{dims}_rtol{tolerance.get('rtol', 0):.0e}_{cid}.json"
    return results_dir / season / entry / name


def cell_id(record: CellRecord) -> str:
    return cell_identity_id(
        season=record.season,
        entry=record.entry,
        division=record.division,
        tier=record.tier,
        dtype=record.dtype,
        problem=record.problem,
        variant=record.variant,
        task=record.task,
        dim_cell=record.dim_cell,
        tolerance=record.tolerance,
    )


def cell_path(results_dir: Path, record: CellRecord) -> Path:
    return cell_identity_path(
        results_dir,
        season=record.season,
        entry=record.entry,
        division=record.division,
        tier=record.tier,
        dtype=record.dtype,
        problem=record.problem,
        variant=record.variant,
        task=record.task,
        dim_cell=record.dim_cell,
        tolerance=record.tolerance,
    )


def write_cell(results_dir: Path, record: CellRecord) -> WriteResult:
    path = cell_path(results_dir, record)
    if path.exists():
        return WriteResult(path=path, written=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(record.model_dump_json(indent=2))
    tmp.replace(path)
    return WriteResult(path=path, written=True)


def load_cell(path: Path) -> CellRecord:
    return CellRecord.model_validate_json(path.read_text())
