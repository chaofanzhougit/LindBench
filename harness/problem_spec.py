"""Loader and resolver for problems/*.toml — the single source of truth.

`ProblemSpec` validates the declarative TOML (strictly: unknown keys are spec
errors); `resolve()` binds a sweep cell and a variant, evaluates the operator
DSL, and returns dense numpy objects ready for ground truth, validation, and
reference solves. No numerical constant may originate anywhere but the TOML
(PROJECT_ANCHOR §9).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.operator_dsl import (
    ComplexMatrix,
    OperatorContext,
    TimeCoeff,
    compile_time_coeff,
    eval_operator,
)

PROBLEMS_DIR = Path(__file__).resolve().parent.parent / "problems"

PROBLEM_IDS = ("A1", "A2", "S1", "S2", "S3", "S4")

# Basis-label → index maps per factor kind (problems/CONVENTIONS.md §3).
_QUBIT_LABELS = {"e": 0, "g": 1, "u": 0, "d": 1}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetaSpec(_Strict):
    id: str
    title: str
    spec_version: str
    role: Literal["anchor", "scaling"]
    ground_truth: Literal["closed_form", "dual_reference"]
    rfc_section: str
    default_variant: str = "default"
    notes: str | None = None


class FactorSpec(_Strict):
    kind: Literal["qubit", "fock"]
    label: str
    dim: int | str | None = None  # qubit: implicit 2; fock: literal or sweep symbol

    @model_validator(mode="after")
    def _check(self) -> FactorSpec:
        if self.kind == "qubit" and self.dim not in (None, 2):
            raise ValueError("qubit factors have dimension 2")
        if self.kind == "fock" and self.dim is None:
            raise ValueError("fock factors need a dim (literal or sweep symbol)")
        return self


class ChainSpec(_Strict):
    kind: Literal["qubit"]
    count_param: str


class HilbertSpec(_Strict):
    factors: list[FactorSpec] = Field(default_factory=list)
    chain: ChainSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> HilbertSpec:
        if bool(self.factors) == (self.chain is not None):
            raise ValueError("[hilbert] declares either factors or a chain, exactly one")
        return self


class TDTermSpec(_Strict):
    coeff: str
    op: str


class HamiltonianSpec(_Strict):
    static: list[str] = Field(default_factory=list)
    td: list[TDTermSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> HamiltonianSpec:
        if not self.static and not self.td:
            raise ValueError("a Hamiltonian needs at least one term")
        return self


class CollapseEach(_Strict):
    """Per-site collapse template: expr with `foreach` ranging over range(count)."""

    expr: str
    foreach: str
    count: str


CollapseEntry = str | CollapseEach


class DissipationSpec(_Strict):
    collapse: list[CollapseEntry] = Field(default_factory=list)


class InitialStateSpec(_Strict):
    labels: list[str]
    pattern: Literal["alternating"] | None = None


class ObservableSpec(_Strict):
    name: str
    expr: str
    scale: float | Literal["from_reference"]

    @model_validator(mode="after")
    def _check(self) -> ObservableSpec:
        if isinstance(self.scale, float) and self.scale <= 0:
            raise ValueError("observable scales must be positive")
        return self


class CheckpointSpec(_Strict):
    t_start: float
    t_end: float
    n: int

    @model_validator(mode="after")
    def _check(self) -> CheckpointSpec:
        if self.n < 2 or self.t_end <= self.t_start:
            raise ValueError("checkpoints need n >= 2 and t_end > t_start")
        return self

    def grid(self) -> np.ndarray:
        return np.linspace(self.t_start, self.t_end, self.n)


class SweepSpec(_Strict):
    axes: list[str]
    values: list[int | list[int]]

    @model_validator(mode="after")
    def _check(self) -> SweepSpec:
        for v in self.values:
            if isinstance(v, list) != (len(self.axes) > 1) or (
                isinstance(v, list) and len(v) != len(self.axes)
            ):
                raise ValueError("sweep values must bind every axis")
        return self

    def cells(self) -> list[dict[str, int]]:
        out: list[dict[str, int]] = []
        for v in self.values:
            vals = v if isinstance(v, list) else [v]
            out.append(dict(zip(self.axes, vals, strict=True)))
        return out


class VariantSpec(_Strict):
    description: str = ""
    hamiltonian: HamiltonianSpec | None = None
    collapse: list[CollapseEntry] | None = None  # None = inherit; [] = unitary
    params: dict[str, float] | None = None
    scales: dict[str, float] | None = None


class TaskSpec(BaseModel):
    """Task binding (RFC §4.3). Task-specific normative fields ride along."""

    model_config = ConfigDict(extra="allow", frozen=True)
    variants: list[str]


class ProblemSpec(_Strict):
    meta: MetaSpec
    hilbert: HilbertSpec
    params: dict[str, float]
    hamiltonian: HamiltonianSpec | None = None
    dissipation: DissipationSpec | None = None
    initial_states: list[InitialStateSpec]
    observables: list[ObservableSpec]
    checkpoints: CheckpointSpec
    sweep: SweepSpec | None = None
    variants: dict[str, VariantSpec] = Field(default_factory=dict)
    tasks: dict[str, TaskSpec] = Field(default_factory=dict)
    raw: dict = Field(default_factory=dict, repr=False)  # original TOML, for the wire

    @property
    def default_variant(self) -> str:
        return self.meta.default_variant

    @property
    def collapse(self) -> list[CollapseEntry]:
        return self.dissipation.collapse if self.dissipation else []

    @model_validator(mode="after")
    def _check(self) -> ProblemSpec:
        names = self.variant_names()
        if self.default_variant not in names:
            raise ValueError(f"default_variant {self.default_variant!r} is not defined")
        for task_id, task in self.tasks.items():
            for v in task.variants:
                if v not in names:
                    raise ValueError(f"task {task_id} references unknown variant {v!r}")
        for v_name in names:
            variant = self.variants.get(v_name)
            if (variant.hamiltonian if variant else None) is None and self.hamiltonian is None:
                raise ValueError(f"variant {v_name!r} has no Hamiltonian")
        if not self.initial_states or not self.observables:
            raise ValueError("a problem needs initial states and observables")
        return self

    def variant_names(self) -> tuple[str, ...]:
        return tuple(self.variants) if self.variants else ("default",)

    def cells(self) -> list[dict[str, int]]:
        return self.sweep.cells() if self.sweep else [{}]


@dataclass(frozen=True)
class ResolvedObservable:
    name: str
    matrix: ComplexMatrix
    scale: float | None  # None = "from_reference", frozen at certification time

    def numeric_scale(self) -> float:
        if self.scale is None:
            raise ValueError(f"scale for {self.name!r} is not yet frozen (from_reference)")
        return self.scale


@dataclass(frozen=True)
class ResolvedProblem:
    """A (problem, cell, variant) bound to dense numpy objects."""

    problem_id: str
    variant: str
    cell: dict[str, int]
    factor_kinds: tuple[str, ...]
    factor_dims: tuple[int, ...]
    params: dict[str, float]
    h_static: ComplexMatrix
    h_td: tuple[tuple[TimeCoeff, ComplexMatrix], ...]
    c_ops: tuple[ComplexMatrix, ...]
    initial_states: tuple[np.ndarray, ...]
    observables: tuple[ResolvedObservable, ...]
    checkpoints: np.ndarray

    @property
    def dim_total(self) -> int:
        out = 1
        for d in self.factor_dims:
            out *= d
        return out

    def h_total(self, t: float) -> ComplexMatrix:
        h = self.h_static.copy()
        for coeff, op in self.h_td:
            h += coeff(t) * op
        return h


def _state_vector(
    state: InitialStateSpec, kinds: tuple[str, ...], dims: tuple[int, ...]
) -> np.ndarray:
    if state.pattern == "alternating":
        labels = [state.labels[i % len(state.labels)] for i in range(len(dims))]
    else:
        labels = state.labels
    if len(labels) != len(dims):
        raise ValueError(f"initial state needs one label per factor, got {labels}")
    indices: list[int] = []
    for label, kind, dim in zip(labels, kinds, dims, strict=True):
        if kind == "qubit":
            idx = _QUBIT_LABELS[label]
        else:  # fock: integer index, with g/e sugar for 0/1 (CONVENTIONS §3)
            idx = _QUBIT_LABELS[label] if label in ("g", "e") else int(label)
        if not 0 <= idx < dim:
            raise ValueError(f"label {label!r} out of range for dim {dim}")
        indices.append(idx)
    vec = np.array([1.0 + 0.0j])
    for idx, dim in zip(indices, dims, strict=True):
        unit = np.zeros(dim, dtype=np.complex128)
        unit[idx] = 1.0
        vec = np.kron(vec, unit)
    return vec


def resolve(
    spec: ProblemSpec, cell: dict[str, int] | None = None, variant: str | None = None
) -> ResolvedProblem:
    """Bind a sweep cell and variant; evaluate every expression to numpy objects."""
    cell = dict(cell or {})
    variant_name = variant or spec.default_variant
    if variant_name not in spec.variant_names():
        raise ValueError(f"unknown variant {variant_name!r} for {spec.meta.id}")
    v = spec.variants.get(variant_name)

    params = dict(spec.params)
    if v and v.params:
        params.update(v.params)

    if spec.hilbert.chain is not None:
        n = cell[spec.hilbert.chain.count_param]
        kinds = ("qubit",) * n
        dims = (2,) * n
    else:
        kinds_l: list[str] = []
        dims_l: list[int] = []
        for f in spec.hilbert.factors:
            kinds_l.append(f.kind)
            if f.kind == "qubit":
                dims_l.append(2)
            elif isinstance(f.dim, int):
                dims_l.append(f.dim)
            else:
                dims_l.append(cell[str(f.dim)])
        kinds, dims = tuple(kinds_l), tuple(dims_l)

    ctx = OperatorContext(kinds, dims, {**params, **cell})

    ham = (v.hamiltonian if v else None) or spec.hamiltonian
    assert ham is not None  # guaranteed by ProblemSpec validation
    h_static = np.zeros((ctx.dim_total, ctx.dim_total), dtype=np.complex128)
    for term in ham.static:
        h_static = h_static + eval_operator(term, ctx)
    h_td = tuple((compile_time_coeff(t.coeff, ctx), eval_operator(t.op, ctx)) for t in ham.td)

    collapse = spec.collapse if (v is None or v.collapse is None) else v.collapse
    c_ops: list[ComplexMatrix] = []
    for entry in collapse:
        if isinstance(entry, str):
            c_ops.append(eval_operator(entry, ctx))
        else:
            count = ctx.names[entry.count]
            for i in range(int(count)):
                site_ctx = OperatorContext(kinds, dims, {**params, **cell, entry.foreach: i})
                c_ops.append(eval_operator(entry.expr, site_ctx))

    scales = (v.scales if v else None) or {}
    unknown = set(scales) - {o.name for o in spec.observables}
    if unknown:
        raise ValueError(f"variant {variant_name!r} overrides unknown observables {unknown}")
    observables: list[ResolvedObservable] = []
    for obs in spec.observables:
        scale = scales.get(obs.name, obs.scale)
        observables.append(
            ResolvedObservable(
                name=obs.name,
                matrix=eval_operator(obs.expr, ctx),
                scale=None if scale == "from_reference" else float(scale),
            )
        )

    return ResolvedProblem(
        problem_id=spec.meta.id,
        variant=variant_name,
        cell=cell,
        factor_kinds=kinds,
        factor_dims=dims,
        params=params,
        h_static=h_static,
        h_td=h_td,
        c_ops=tuple(c_ops),
        initial_states=tuple(_state_vector(s, kinds, dims) for s in spec.initial_states),
        observables=tuple(observables),
        checkpoints=spec.checkpoints.grid(),
    )


def load_problem(path: Path) -> ProblemSpec:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    spec = ProblemSpec.model_validate({**data, "raw": data})
    if spec.meta.id != path.stem:
        raise ValueError(f"{path.name}: meta.id {spec.meta.id!r} must match the filename")
    return spec


def load_problem_by_id(problem_id: str, problems_dir: Path = PROBLEMS_DIR) -> ProblemSpec:
    if problem_id not in PROBLEM_IDS:
        raise ValueError(f"unknown problem id {problem_id!r}")
    return load_problem(problems_dir / f"{problem_id}.toml")


def load_all_problems(problems_dir: Path = PROBLEMS_DIR) -> dict[str, ProblemSpec]:
    return {pid: load_problem_by_id(pid, problems_dir) for pid in PROBLEM_IDS}
