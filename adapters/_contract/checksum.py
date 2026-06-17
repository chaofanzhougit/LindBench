"""Canonical observable checksum `sha256-obs-v1` (PROTOCOL.md §6).

Single reference implementation, imported by both the adapter-side timing
helper and the harness-side validator.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np

CHECKSUM_ALGO = "sha256-obs-v1"


def canonicalize_observables(raw: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Coerce observables to contiguous little-endian float64 host arrays.

    On the adapter side this conversion is what forces device->host
    materialization inside the timing boundary (RFC §4.6).
    """
    out: dict[str, np.ndarray] = {}
    for name, values in raw.items():
        out[str(name)] = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return out


def observables_checksum(obs: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    canonical = canonicalize_observables(obs)
    for name in sorted(canonical):
        arr = canonical[name]
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(struct.pack("<q", arr.ndim))
        for dim in arr.shape:
            digest.update(struct.pack("<q", dim))
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()
