"""Manifest model: parsing, expansion, hash stability (phase-3 machinery).

CPU-only, no adapters, no cloud (PROJECT_ANCHOR §9).
"""

from pathlib import Path

import pytest

from harness.manifest import Manifest, load_manifest
from harness.protocol_config import load_protocol

PROTOCOL = load_protocol()
MANIFESTS_DIR = Path(__file__).resolve().parent.parent / "manifests"


def make_manifest(**overrides) -> Manifest:
    base = {
        "manifest": {
            "name": "t",
            "season": "test",
            "division": "dev",
            "tier": "T-smoke",
            "device": "cuda",
            "est_hours": 1.0,
        },
        "cells": [
            {
                "entry": "dynamiqs",
                "problem": "A2",
                "variant": "lindblad",
                "sweep": {"N": [16, 128]},
                "tolerances": [1e-6, 1e-10],
            }
        ],
    }
    base.update(overrides)
    return Manifest.model_validate(base)


def test_expansion_is_sweep_cross_tolerances() -> None:
    cells = make_manifest().expand(PROTOCOL)
    assert len(cells) == 4
    assert {c.entry for c in cells} == {"dynamiqs-cuda"}
    assert {(c.cell["N"], c.tolerance["rtol"]) for c in cells} == {
        (16, 1e-6),
        (16, 1e-10),
        (128, 1e-6),
        (128, 1e-10),
    }
    assert all(c.device == "cuda" and c.task == "T1" for c in cells)


def test_ladder_tolerances_come_from_protocol() -> None:
    manifest = make_manifest()
    manifest.cells[0].tolerances = "ladder"
    cells = manifest.expand(PROTOCOL)
    assert len(cells) == 2 * len(PROTOCOL.tolerance_ladder.values)
    assert {c.tolerance["rtol"] for c in cells} == set(PROTOCOL.tolerance_ladder.values)


def test_cell_device_overrides_manifest_device() -> None:
    manifest = make_manifest()
    manifest.cells[0].device = "cpu"
    cells = manifest.expand(PROTOCOL)
    assert {c.entry for c in cells} == {"dynamiqs-cpu"}


def test_unknown_entry_rejected() -> None:
    with pytest.raises(ValueError, match="unknown entry"):
        make_manifest(cells=[{"entry": "nope", "problem": "A1", "variant": "default"}])


def test_unsupported_device_rejected_at_expansion() -> None:
    manifest = make_manifest(
        cells=[{"entry": "qutip", "problem": "A1", "variant": "default"}]
    )  # qutip is cpu-only; manifest device is cuda
    with pytest.raises(ValueError, match="not supported"):
        manifest.expand(PROTOCOL)


def test_hash_stable_and_content_sensitive() -> None:
    a, b = make_manifest(), make_manifest()
    assert a.hash() == b.hash()
    b.cells[0].tolerances = [1e-6]
    assert a.hash() != b.hash()


@pytest.mark.parametrize(
    "name", ["smoke.toml", "anchors_tc.toml", "anchors_td.toml", "anchors_audit.toml"]
)
def test_repo_manifests_load_and_expand(name: str) -> None:
    manifest = load_manifest(MANIFESTS_DIR / name)
    cells = manifest.expand(PROTOCOL)
    assert cells, name
    assert manifest.manifest.est_hours > 0
    # cudaq cells must be declared cuda-only (no silent CPU expectation).
    for cell in cells:
        if cell.entry_key == "cudaq":
            assert cell.device == "cuda"
