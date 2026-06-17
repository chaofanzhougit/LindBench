"""Adapter conformance gate (PROJECT_ANCHOR §7.3).

An adapter becomes *timeable* only after passing, on CPU: A1+A2 at tight
tolerance with error below the gate epsilon against the certified closed
forms; payload/schema validity (enforced by the runner on every exchange);
trajectory determinism under a fixed seed where T3 is declared; and a
capability declaration consistent with observed behaviour. Thresholds come
from problems/protocol.toml [conformance].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from groundtruth.closed_forms import A1ClosedForm, A2ClosedForm
from harness.metrics import normalized_rmse
from harness.problem_spec import ProblemSpec, load_problem_by_id, resolve
from harness.protocol_config import ProtocolConfig, RepeatPolicy
from harness.runner import AdapterClient, CellRunner, HarnessError

# The gate checks correctness, not statistics: single cold + single warm repeat.
GATE_POLICY = RepeatPolicy(
    n_cold_min=1, n_warm_min=1, n_warm_fast=1, fast_threshold_s=0.0, max_thermal_reruns=1
)

CLOSED_FORM_DPS = 30  # far below the 1e-8 gate; certified separately to 1e-30


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConformanceReport:
    adapter: str
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def summary(self) -> str:
        lines = [f"conformance: {self.adapter}: {'PASS' if self.passed else 'FAIL'}"]
        lines += [f"  [{'ok' if c.passed else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        return "\n".join(lines)


def _anchor_truth(problem_id: str, spec: ProblemSpec, variant: str | None) -> dict:
    if problem_id == "A1":
        return A1ClosedForm(spec, dps=CLOSED_FORM_DPS).observables_f64()
    return A2ClosedForm(spec, dps=CLOSED_FORM_DPS, variant=variant).observables_f64()


def run_conformance(
    adapter_cmd: list[str],
    protocol: ProtocolConfig,
    *,
    stderr_dir: Path | None = None,
    adapter_timeout_s: float = 600.0,
) -> ConformanceReport:
    cfg = protocol.conformance
    checks: list[CheckResult] = []
    adapter_name = adapter_cmd[-1]

    # 1. Handshake + capability declaration.
    try:
        with AdapterClient(
            adapter_cmd, timeout_s=adapter_timeout_s, stderr_dir=stderr_dir
        ) as client:
            adapter_name = str(client.hello.get("adapter", adapter_name))
            caps = client.request("capabilities")["capabilities"]
    except HarnessError as exc:
        checks.append(CheckResult("handshake", False, str(exc)))
        return ConformanceReport(adapter=adapter_name, checks=tuple(checks))
    problems = caps.get("problems", [])
    tasks = caps.get("tasks", [])
    well_formed = isinstance(problems, list) and isinstance(tasks, list)
    checks.append(
        CheckResult(
            "capabilities declared",
            well_formed,
            f"problems={problems} tasks={tasks}",
        )
    )
    checks.append(
        CheckResult(
            "anchors declared",
            {"A1", "A2"} <= set(problems) and "T1" in tasks,
            "gate requires A1+A2 with T1 (PROJECT_ANCHOR §7.3)",
        )
    )
    if not checks[-1].passed:
        return ConformanceReport(adapter=adapter_name, checks=tuple(checks))

    # Method-class + checkpoint-mechanism declaration (RFC §5.1 Q3, §4.2 Q1).
    me = protocol.method_equivalence
    family = caps.get("integrator_family")
    mechanism = caps.get("checkpoint_mechanism")
    checks.append(
        CheckResult(
            "integrator family in closed-division class",
            family in ({*me.accepted, me.annotated_fallback}),
            f"declared {family!r}; accepted {me.accepted} (+fallback {me.annotated_fallback!r})",
        )
    )
    allowed_mech = protocol.observables.checkpoint_mechanisms
    checks.append(
        CheckResult(
            "checkpoint mechanism declared",
            mechanism in allowed_mech,
            f"declared {mechanism!r}; one of {allowed_mech} (RFC §4.2)",
        )
    )

    runner = CellRunner(
        protocol, policy=GATE_POLICY, adapter_timeout_s=adapter_timeout_s, stderr_dir=stderr_dir
    )
    tolerance = {"rtol": cfg.rtol, "atol": cfg.atol}

    # 2./3. Anchor accuracy at tight tolerance vs certified closed forms.
    anchor_cells: list[tuple[str, dict[str, int], str | None]] = [
        ("A1", {}, None),
        ("A2", {"N": cfg.a2_cell_N}, "lindblad"),
    ]
    for problem_id, cell, variant in anchor_cells:
        spec = load_problem_by_id(problem_id)
        label = f"{problem_id} accuracy @ rtol={cfg.rtol:.0e}"
        try:
            measurement = runner.run_cell(
                adapter_cmd, spec, cell=cell, variant=variant, tolerance=tolerance
            )
            truth = _anchor_truth(problem_id, spec, variant)
            resolved = resolve(spec, cell, variant)
            scales = {o.name: o.numeric_scale() for o in resolved.observables}
            error = normalized_rmse(measurement.observables, truth, scales).value
            checks.append(
                CheckResult(
                    label,
                    error < cfg.epsilon_max,
                    f"eps={error:.3e} (gate {cfg.epsilon_max:.0e})",
                )
            )
        except HarnessError as exc:
            checks.append(CheckResult(label, False, str(exc)))

    # 4. Trajectory determinism under fixed seed — only where T3 is declared.
    if "T3" in tasks:
        spec = load_problem_by_id("S1")
        try:
            runs = [
                runner.run_cell(
                    adapter_cmd,
                    spec,
                    cell={"N": 20},
                    task_id="T3",
                    task_params={"ntraj": 100},
                    tolerance={"rtol": 1e-6, "atol": 1e-6},
                    seed=1234,
                ).observables
                for _ in range(2)
            ]
            same = runs[0] == runs[1]
            checks.append(CheckResult("T3 determinism", same, "two seeded runs must be identical"))
        except HarnessError as exc:
            checks.append(CheckResult("T3 determinism", False, str(exc)))
    else:
        checks.append(CheckResult("T3 determinism", True, "T3 not declared (N/S) — skipped"))

    # 5. Capability consistency: every declared problem we have a spec for
    # must actually run end-to-end (schema validity enforced by the runner).
    for problem_id in sorted(set(problems) & {"S1"}):
        spec = load_problem_by_id(problem_id)
        label = f"declared capability runs ({problem_id})"
        try:
            runner.run_cell(
                adapter_cmd,
                spec,
                cell={"N": 20},
                tolerance={"rtol": 1e-6, "atol": 1e-6},
            )
            checks.append(CheckResult(label, True, "prepare+solve+validation ok"))
        except HarnessError as exc:
            checks.append(CheckResult(label, False, str(exc)))

    return ConformanceReport(adapter=adapter_name, checks=tuple(checks))
