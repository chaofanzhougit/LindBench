"""Reference-data registry: load certified S1-S4 reference trajectories
(RFC §4.4.1) from groundtruth/references/.

A reference file is written once by scripts/make_references.py after passing
the dual-framework agreement gate; it carries the mean reference trajectory,
both frameworks' raw data, the frozen 'from_reference' scales, and the
certificates. Loading fails loudly if the agreement cert is absent or failed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REFERENCES_DIR = Path(__file__).resolve().parent.parent / "groundtruth" / "references"


@dataclass(frozen=True)
class Reference:
    problem: str
    variant: str
    task: str
    cell: dict[str, int]
    observables: dict[str, np.ndarray]
    scales: dict[str, float]
    agreement_value: float
    truncation_shift: float | None  # vs the 2N cell, when computed

    def max_valid_error_floor(self, safety_factor: float) -> float | None:
        """Smallest eps_target this cell's truncation supports (RFC §4.4.4)."""
        if self.truncation_shift is None:
            return None
        return self.truncation_shift * safety_factor


def reference_filename(problem: str, variant: str, task: str, cell: dict[str, int]) -> str:
    dims = "-".join(f"{k}{v}" for k, v in sorted(cell.items())) or "fixed"
    return f"{problem}_{variant}_{task}_{dims}.json"


def reference_path(
    problem: str,
    variant: str,
    task: str,
    cell: dict[str, int],
    references_dir: Path = REFERENCES_DIR,
) -> Path:
    return references_dir / reference_filename(problem, variant, task, cell)


def load_reference(
    problem: str,
    variant: str,
    task: str,
    cell: dict[str, int],
    references_dir: Path = REFERENCES_DIR,
) -> Reference:
    path = reference_path(problem, variant, task, cell, references_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"no certified reference at {path}; generate with scripts/make_references.py"
        )
    data = json.loads(path.read_text())
    agreement = data["agreement"]
    if not agreement.get("passed"):
        raise ValueError(f"reference {path.name} failed its agreement gate; cell is blocked")
    return Reference(
        problem=data["problem"],
        variant=data["variant"],
        task=data["task"],
        cell={k: int(v) for k, v in data["cell"].items()},
        observables={k: np.asarray(v, dtype=np.float64) for k, v in data["observables"].items()},
        scales={k: float(v) for k, v in data["scales_frozen"].items()},
        agreement_value=float(agreement["metric_value"]),
        truncation_shift=(float(data["truncation"]["shift"]) if data.get("truncation") else None),
    )
