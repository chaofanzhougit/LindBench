"""Generate the capability matrix from adapters' live declarations (RFC §5.3,
Appendix C). Each adapter answers `capabilities` over the wire; this renders
the declared matrix as Markdown — the same declaration the all-or-none rule
and the conformance gate are enforced against, so the published matrix can
never drift from what the adapters actually claim.

Entries whose pinned environment is not provisioned on this host (e.g. cudaq,
which is CUDA-only) are listed as "not provisioned here" — run on a host with
that environment to populate the row. Nothing is hardcoded.

Usage: uv run python analysis/capability_matrix.py [--out docs/capability_matrix.md]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harness.entries import REGISTRY, entry_name
from harness.runner import AdapterClient, HarnessError

COLUMNS = [
    ("problems", "Problems"),
    ("tasks", "Tasks"),
    ("devices", "Devices"),
    ("dtypes", "dtypes"),
    ("batching", "Batching"),
    ("gradient_modes", "Gradients"),
    ("integrator_family", "Integrator family"),
    ("checkpoint_mechanism", "Checkpoint mech."),
]


def _fmt(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "—"
    if value in (None, ""):
        return "—"
    return str(value)


def query(entry_key: str, device: str) -> dict | None:
    from harness.entries import adapter_command

    cmd = adapter_command(entry_key, device, REPO_ROOT)
    if cmd is None:
        return None
    try:
        with AdapterClient(cmd, hello_timeout_s=600.0) as client:
            return client.request("capabilities")["capabilities"]
    except HarnessError:
        return None


def build_rows() -> list[tuple[str, dict | None]]:
    rows: list[tuple[str, dict | None]] = []
    for key, spec in REGISTRY.items():
        device = "cpu" if spec.supports("cpu") else spec.devices[0]
        rows.append((entry_name(key, device), query(key, device)))
    return rows


def render(rows: list[tuple[str, dict | None]]) -> str:
    header = "| Entry | " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 1)
    lines = [
        "# Capability matrix",
        "",
        "Generated from each adapter's live `capabilities` declaration "
        "(RFC §5.3, Appendix C) — the declaration the conformance gate and the "
        "all-or-none rule are enforced against. Regenerate with "
        "`uv run python analysis/capability_matrix.py`.",
        "",
        header,
        sep,
    ]
    for entry, caps in rows:
        if caps is None:
            lines.append(
                f"| `{entry}` | _environment not provisioned on this host "
                f"(run where its env exists to populate)_ |" + " |" * (len(COLUMNS) - 1)
            )
            continue
        cells = [_fmt(caps.get(field)) for field, _ in COLUMNS]
        lines.append(f"| `{entry}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Legend: a value is what the entry **declares**; the conformance gate "
        "verifies declared behaviour on CPU before an entry is timeable. "
        "Unsupported capabilities are declared away (N/S), never faked.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "capability_matrix.md")
    args = parser.parse_args()
    rows = build_rows()
    text = render(rows)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"[write] {args.out}")
    queried = sum(1 for _, c in rows if c is not None)
    print(f"queried {queried}/{len(rows)} entries live")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
