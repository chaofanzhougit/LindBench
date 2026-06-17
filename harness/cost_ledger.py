"""Append-only GPU spend ledger (PROJECT_ANCHOR §1.3, §5.2.6).

Every rented session appends one row to results/cost_ledger.csv; rows are
never edited or removed (results/ is append-only, §9). `total_spend` feeds
the budget guard: pilot target <= $300, hard stop and re-plan at $500.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

LEDGER_NAME = "cost_ledger.csv"

# §5.2.6 budget envelope; the values are operational guards, not measurements.
PILOT_BUDGET_USD = 300.0
HARD_STOP_USD = 500.0


@dataclass(frozen=True)
class LedgerEntry:
    started_utc: str
    ended_utc: str
    provider: str
    gpu: str
    instance: str
    price_usd_per_hour: float
    hours: float
    cost_usd: float
    manifest: str
    manifest_hash: str
    season: str
    notes: str = ""


_COLUMNS = [f.name for f in fields(LedgerEntry)]


def ledger_path(results_dir: Path) -> Path:
    return results_dir / LEDGER_NAME


def append_entry(results_dir: Path, entry: LedgerEntry) -> Path:
    path = ledger_path(results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
        if fh.tell() == 0:
            writer.writeheader()
        writer.writerow(asdict(entry))
    return path


def load_entries(results_dir: Path) -> list[LedgerEntry]:
    path = ledger_path(results_dir)
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [
        LedgerEntry(
            **{
                **row,
                "price_usd_per_hour": float(row["price_usd_per_hour"]),
                "hours": float(row["hours"]),
                "cost_usd": float(row["cost_usd"]),
            }
        )
        for row in rows
    ]


def total_spend(results_dir: Path) -> float:
    return sum(e.cost_usd for e in load_entries(results_dir))
