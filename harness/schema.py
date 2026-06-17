"""Result record schema (RFC Appendix B) and assembly from measurements.

Every summarized field ships with the raw repeats it came from (`audit`):
nothing summarized is unpublishable in raw form.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from harness.runner import CellMeasurement


class HarnessAudit(BaseModel):
    """Raw per-repeat data and integrity trail behind the summary fields."""

    model_config = ConfigDict(extra="forbid")
    cold_raw_s: list[float]
    warm_raw_s: list[float]
    warm_discarded_s: list[float]
    warmup_s: float | None
    overhead_raw_s: list[float]
    cold_pids: list[int]
    cold_cache_busters: list[str]
    warm_call_indices: list[int]
    checksums: list[str]
    adapter_env: dict[str, Any]


class CellRecord(BaseModel):
    """One (entry x problem x cell x variant x task x tolerance) result cell."""

    model_config = ConfigDict(extra="forbid")

    problem: str
    dim_cell: dict[str, int]
    variant: str
    task: str
    division: Literal["closed", "open", "dev"]
    tier: str
    dtype: str
    entry: str
    protocol_version: str
    season: str
    tolerance: dict[str, float]
    error_metric_value: float | None
    warm_median_s: float
    warm_iqr_s: float
    cold_median_s: float
    setup_s: float
    compile_s: float | None
    overhead_median_s: float
    peak_host_mem_MB: float
    peak_device_mem_MB: float | None
    n_warm: int
    n_cold: int
    thermal_flag: bool
    gpu_clock_log_ref: str | None
    container_digest: str | None
    timestamp: str
    audit: HarnessAudit
    solver_stats: dict[str, Any] = Field(default_factory=dict)
    observables: dict[str, list[float]] | None = Field(default=None, repr=False)

    @classmethod
    def from_measurement(
        cls,
        measurement: CellMeasurement,
        *,
        entry: str,
        division: Literal["closed", "open", "dev"],
        tier: str,
        season: str,
        protocol_version: str,
        error_metric_value: float | None = None,
        gpu_clock_log_ref: str | None = None,
        container_digest: str | None = None,
        include_observables: bool = True,
        timestamp: str | None = None,
    ) -> CellRecord:
        warm = measurement.warm_summary
        cold = measurement.cold_summary
        overhead = measurement.overhead_summary
        last = measurement.warm[-1]
        return cls(
            problem=measurement.problem_id,
            dim_cell=measurement.cell,
            variant=measurement.variant,
            task=measurement.task_id,
            division=division,
            tier=tier,
            dtype=measurement.dtype,
            entry=entry,
            protocol_version=protocol_version,
            season=season,
            tolerance=measurement.tolerance,
            error_metric_value=error_metric_value,
            warm_median_s=warm.median,
            warm_iqr_s=warm.iqr,
            cold_median_s=cold.median,
            setup_s=measurement.setup_s,
            compile_s=measurement.compile_s,
            overhead_median_s=overhead.median,
            peak_host_mem_MB=last.peak_host_mb,
            peak_device_mem_MB=last.peak_device_mb,
            n_warm=warm.n,
            n_cold=cold.n,
            thermal_flag=measurement.thermal_flagged,
            gpu_clock_log_ref=gpu_clock_log_ref,
            container_digest=container_digest,
            timestamp=timestamp or datetime.now(UTC).isoformat(timespec="seconds"),
            solver_stats=measurement.solver_stats,
            audit=HarnessAudit(
                cold_raw_s=[r.solve_s for r in measurement.cold],
                warm_raw_s=[r.solve_s for r in measurement.warm],
                warm_discarded_s=[r.solve_s for r in measurement.warm_discarded],
                warmup_s=measurement.warmup.solve_s if measurement.warmup else None,
                overhead_raw_s=[r.overhead_s for r in measurement.cold + measurement.warm],
                cold_pids=[r.pid for r in measurement.cold],
                cold_cache_busters=[r.cache_buster for r in measurement.cold],
                warm_call_indices=[r.call_index for r in measurement.warm],
                checksums=[r.checksum for r in measurement.cold + measurement.warm],
                adapter_env=measurement.adapter_env,
            ),
            observables=measurement.observables if include_observables else None,
        )
