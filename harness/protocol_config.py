"""Loader for problems/protocol.toml — protocol-level constants.

Like the problem specs, this file is the single source of truth: code takes
the tolerance ladder, accuracy levels, repeat policy, and certification
thresholds from here, never from literals (PROJECT_ANCHOR §9).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from harness.problem_spec import PROBLEMS_DIR


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProtocolVersions(_Strict):
    version: str
    contract_version: str


class ToleranceLadder(_Strict):
    values: list[float]


class RepeatPolicy(_Strict):
    n_cold_min: int
    n_warm_min: int
    n_warm_fast: int
    fast_threshold_s: float
    max_thermal_reruns: int


class ReferencePolicy(_Strict):
    rtol: float
    atol: float
    agreement_threshold: float
    truncation_safety_factor: float


class CertificationPolicy(_Strict):
    closed_form_dps: int
    closed_form_max_dev: float
    residual_max: float
    gradient_max_dev: float


class PrecisionTracks(_Strict):
    primary_dtype: str
    optional_dtype: str


class HarnessPolicy(_Strict):
    overhead_fraction_max: float


class ChecksumPolicy(_Strict):
    algo: str


class MethodEquivalence(_Strict):
    accepted: list[str]
    annotated_fallback: str
    adaptive_rk45_methods: list[str]


class ObservablesPolicy(_Strict):
    checkpoint_mechanisms: list[str]


class StatisticsPolicy(_Strict):
    confidence: float
    bootstrap_resamples: int
    bootstrap_seed: int


class HygienePolicy(_Strict):
    gpu_idle_between_cells_s: float
    telemetry_interval_s: float


class ConformancePolicy(_Strict):
    epsilon_max: float
    rtol: float
    atol: float
    a2_cell_N: int


class ProtocolConfig(_Strict):
    protocol: ProtocolVersions
    tolerance_ladder: ToleranceLadder
    accuracy_levels: dict[str, float]
    repeats: RepeatPolicy
    reference: ReferencePolicy
    certification: CertificationPolicy
    precision: PrecisionTracks
    harness: HarnessPolicy
    hygiene: HygienePolicy
    method_equivalence: MethodEquivalence
    observables: ObservablesPolicy
    statistics: StatisticsPolicy
    checksum: ChecksumPolicy
    conformance: ConformancePolicy


def load_protocol(path: Path | None = None) -> ProtocolConfig:
    with (path or PROBLEMS_DIR / "protocol.toml").open("rb") as fh:
        return ProtocolConfig.model_validate(tomllib.load(fh))
