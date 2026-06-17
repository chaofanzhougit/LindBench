"""Recipe resolution + generic operator-expression evaluation for adapters.

Adapters receive the raw problems/*.toml dict over the wire and must build
operators NATIVELY (their own constructors, their own data layouts — fairness
demands it). This module supplies the library-agnostic part:

- `resolve_recipe()` — pure-dict (variant, cell) resolution mirroring the
  harness resolver;
- a generic evaluator for the CONVENTIONS.md §5 expression grammar with a
  pluggable `OperatorFactory`, so the *structure* comes from the spec and the
  *objects* come from the library.

Deliberately stdlib-only (adapter envs ship no harness dependencies), and
deliberately separate from harness/operator_dsl.py: the harness's numpy
construction and an adapter's native construction are independent
implementations whose agreement is enforced by the conformance gate (A1/A2 vs
certified closed forms) and the dual-framework reference agreement gate.
"""

from __future__ import annotations

import ast
import cmath
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol


class SpecError(ValueError):
    """The spec dict or an expression is outside the normative grammar."""


_QUBIT_LABELS = {"e": 0, "g": 1, "u": 0, "d": 1}
_BUILDER_NAMES = {
    "qeye",
    "sigmax",
    "sigmay",
    "sigmaz",
    "sigmap",
    "sigmam",
    "a",
    "adag",
    "num",
    "parity",
}
_SCALAR_FUNCS: dict[str, Callable[[complex], complex]] = {
    "sqrt": cmath.sqrt,
    "exp": cmath.exp,
    "cos": cmath.cos,
    "sin": cmath.sin,
    "tanh": cmath.tanh,
    "conj": lambda x: complex(x).conjugate(),
}


class OperatorFactory(Protocol):
    """Native operator construction hooks an adapter provides."""

    def embedded(self, name: str, factor_index: int) -> Any:
        """Catalog operator `name` on factor `factor_index`, embedded in the
        full Hilbert space (CONVENTIONS.md §2-4)."""
        ...

    def add(self, a: Any, b: Any) -> Any: ...

    def scale(self, c: complex, op: Any) -> Any: ...

    def matmul(self, a: Any, b: Any) -> Any: ...


@dataclass(frozen=True)
class Recipe:
    """A (problem, cell, variant) resolved to plain data, ready for native build."""

    problem_id: str
    variant: str
    cell: dict[str, int]
    factor_kinds: tuple[str, ...]
    factor_dims: tuple[int, ...]
    params: dict[str, float]
    names: dict[str, float | int]  # params + cell symbols, the expression env
    static_exprs: tuple[str, ...]
    td_terms: tuple[tuple[str, str], ...]  # (coeff_expr, op_expr)
    collapse_terms: tuple[tuple[str, dict[str, int]], ...]  # (expr, extra env)
    initial_state_indices: tuple[tuple[int, ...], ...]
    observable_exprs: tuple[tuple[str, str], ...]  # (name, expr)
    checkpoints: tuple[float, ...]

    @property
    def dim_total(self) -> int:
        out = 1
        for d in self.factor_dims:
            out *= d
        return out


def _label_index(label: str, kind: str, dim: int) -> int:
    if kind == "qubit":
        idx = _QUBIT_LABELS[label]
    else:
        idx = _QUBIT_LABELS[label] if label in ("g", "e") else int(label)
    if not 0 <= idx < dim:
        raise SpecError(f"label {label!r} out of range for dim {dim}")
    return idx


def resolve_recipe(
    problem: Mapping[str, Any],
    cell: Mapping[str, int] | None = None,
    variant: str | None = None,
) -> Recipe:
    cell = dict(cell or {})
    meta = problem["meta"]
    variants: dict[str, Any] = problem.get("variants", {})
    variant_name = variant or meta.get("default_variant", "default")
    if variants and variant_name not in variants:
        raise SpecError(f"unknown variant {variant_name!r} for {meta['id']}")
    v = variants.get(variant_name, {})

    params = dict(problem["params"])
    params.update(v.get("params", {}))

    hilbert = problem["hilbert"]
    if "chain" in hilbert:
        n = int(cell[hilbert["chain"]["count_param"]])
        kinds: tuple[str, ...] = ("qubit",) * n
        dims: tuple[int, ...] = (2,) * n
    else:
        kinds_l, dims_l = [], []
        for f in hilbert["factors"]:
            kinds_l.append(f["kind"])
            if f["kind"] == "qubit":
                dims_l.append(2)
            else:
                dim = f["dim"]
                dims_l.append(int(dim) if isinstance(dim, int) else int(cell[dim]))
        kinds, dims = tuple(kinds_l), tuple(dims_l)

    names: dict[str, float | int] = {**params, **cell}

    ham = v.get("hamiltonian") or problem.get("hamiltonian")
    if ham is None:
        raise SpecError(f"variant {variant_name!r} has no Hamiltonian")
    static_exprs = tuple(ham.get("static", []))
    td_terms = tuple((t["coeff"], t["op"]) for t in ham.get("td", []))

    collapse = v.get("collapse")
    if collapse is None:
        collapse = problem.get("dissipation", {}).get("collapse", [])
    collapse_terms: list[tuple[str, dict[str, int]]] = []
    for entry in collapse:
        if isinstance(entry, str):
            collapse_terms.append((entry, {}))
        else:
            count = int(names[entry["count"]])
            collapse_terms.extend((entry["expr"], {entry["foreach"]: i}) for i in range(count))

    initial: list[tuple[int, ...]] = []
    for state in problem["initial_states"]:
        labels = state["labels"]
        if state.get("pattern") == "alternating":
            labels = [labels[i % len(labels)] for i in range(len(dims))]
        if len(labels) != len(dims):
            raise SpecError(f"initial state needs one label per factor, got {labels}")
        initial.append(
            tuple(
                _label_index(label, kind, dim)
                for label, kind, dim in zip(labels, kinds, dims, strict=True)
            )
        )

    cp = problem["checkpoints"]
    t0, t1, n_cp = float(cp["t_start"]), float(cp["t_end"]), int(cp["n"])
    checkpoints = tuple(t0 + (t1 - t0) * k / (n_cp - 1) for k in range(n_cp))

    return Recipe(
        problem_id=meta["id"],
        variant=variant_name,
        cell=cell,
        factor_kinds=kinds,
        factor_dims=dims,
        params=params,
        names=names,
        static_exprs=static_exprs,
        td_terms=td_terms,
        collapse_terms=tuple(collapse_terms),
        initial_state_indices=tuple(initial),
        observable_exprs=tuple((o["name"], o["expr"]) for o in problem["observables"]),
        checkpoints=checkpoints,
    )


# -- generic expression evaluation --------------------------------------------


def _is_scalar(v: Any) -> bool:
    return isinstance(v, int | float | complex)


class _Eval:
    def __init__(self, recipe: Recipe, factory: OperatorFactory | None, extra: Mapping[str, Any]):
        self.recipe = recipe
        self.factory = factory
        self.extra = dict(extra)

    def eval(self, node: ast.expr) -> Any:
        method = getattr(self, f"_eval_{type(node).__name__}", None)
        if method is None:
            raise SpecError(f"disallowed syntax: {type(node).__name__}")
        return method(node)

    def _eval_Constant(self, node: ast.Constant) -> complex:
        if isinstance(node.value, bool) or not isinstance(node.value, int | float | complex):
            raise SpecError(f"disallowed literal: {node.value!r}")
        return node.value

    def _eval_Name(self, node: ast.Name) -> Any:
        if node.id in self.extra:
            return self.extra[node.id]
        if node.id in self.recipe.names:
            return self.recipe.names[node.id]
        if node.id == "pi":
            return cmath.pi
        raise SpecError(f"unknown name {node.id!r}")

    def _eval_UnaryOp(self, node: ast.UnaryOp) -> Any:
        v = self.eval(node.operand)
        if isinstance(node.op, ast.USub):
            return -v if _is_scalar(v) else self._factory().scale(-1.0, v)
        if isinstance(node.op, ast.UAdd):
            return v
        raise SpecError(f"disallowed unary operator: {type(node.op).__name__}")

    def _eval_BinOp(self, node: ast.BinOp) -> Any:
        left, right = self.eval(node.left), self.eval(node.right)
        ls, rs = _is_scalar(left), _is_scalar(right)
        op = node.op
        if isinstance(op, ast.Add | ast.Sub):
            if ls != rs:
                raise SpecError("cannot add a scalar to an operator (no implicit identity)")
            if ls:
                return left + right if isinstance(op, ast.Add) else left - right
            f = self._factory()
            return f.add(left, right if isinstance(op, ast.Add) else f.scale(-1.0, right))
        if isinstance(op, ast.Mult):
            if ls and rs:
                return left * right
            if not ls and not rs:
                return self._factory().matmul(left, right)
            scalar, operator = (left, right) if ls else (right, left)
            return self._factory().scale(complex(scalar), operator)
        if isinstance(op, ast.Div):
            if rs and ls:
                return left / right
            if rs:
                return self._factory().scale(1.0 / complex(right), left)
            raise SpecError("cannot divide by an operator")
        if isinstance(op, ast.Pow):
            if ls and rs:
                return left**right
            if not ls and rs and _is_int(right):
                k = int(complex(right).real)
                if k < 1:
                    raise SpecError("operator powers require an integer exponent >= 1")
                out = left
                for _ in range(k - 1):
                    out = self._factory().matmul(out, left)
                return out
            raise SpecError("operator powers require an integer exponent")
        if isinstance(op, ast.FloorDiv):
            if ls and rs and _is_int(left) and _is_int(right):
                return int(complex(left).real) // int(complex(right).real)
            raise SpecError("// requires integer scalars")
        raise SpecError(f"disallowed operator: {type(op).__name__}")

    def _eval_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise SpecError("only plain calls to whitelisted functions are allowed")
        fname = node.func.id
        if fname == "sum":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
                raise SpecError("sum() takes exactly one generator expression")
            return self._eval_sum(node.args[0])
        args = [self.eval(a) for a in node.args]
        if fname in _BUILDER_NAMES:
            if len(args) > 1 or any(not _is_scalar(a) for a in args):
                raise SpecError(f"{fname}() takes at most one integer factor index")
            if args:
                if not _is_int(args[0]):
                    raise SpecError(f"{fname}() factor index must be an integer")
                idx = int(complex(args[0]).real)
            elif len(self.recipe.factor_dims) == 1:
                idx = 0
            else:
                raise SpecError(f"{fname}() needs a factor index in a multi-factor problem")
            if not 0 <= idx < len(self.recipe.factor_dims):
                raise SpecError(f"factor index {idx} out of range for {fname}()")
            return self._factory().embedded(fname, idx)
        if fname in _SCALAR_FUNCS:
            if len(args) != 1 or not _is_scalar(args[0]):
                raise SpecError(f"{fname}() takes one scalar argument")
            return _SCALAR_FUNCS[fname](complex(args[0]))
        raise SpecError(f"unknown function {fname!r}")

    def _eval_sum(self, gen: ast.GeneratorExp) -> Any:
        if len(gen.generators) != 1:
            raise SpecError("sum() supports a single 'for' clause")
        comp = gen.generators[0]
        if comp.ifs or comp.is_async or not isinstance(comp.target, ast.Name):
            raise SpecError("sum() comprehension must be 'for <name> in range(...)'")
        it = comp.iter
        if not (
            isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
        ):
            raise SpecError("sum() iterates over range(...) only")
        bounds = [self.eval(a) for a in it.args]
        if not 1 <= len(bounds) <= 2 or any(not (_is_scalar(b) and _is_int(b)) for b in bounds):
            raise SpecError("range() takes one or two integer arguments")
        ints = [int(complex(b).real) for b in bounds]
        rng = range(ints[0]) if len(ints) == 1 else range(ints[0], ints[1])
        total: Any = None
        for i in rng:
            term = _Eval(self.recipe, self.factory, {**self.extra, comp.target.id: i}).eval(gen.elt)
            if total is None:
                total = term
            elif _is_scalar(total) and _is_scalar(term):
                total = total + term
            elif _is_scalar(total) != _is_scalar(term):
                raise SpecError("sum() mixes scalars and operators")
            else:
                total = self._factory().add(total, term)
        if total is None:
            raise SpecError("sum() over an empty range")
        return total

    def _factory(self) -> OperatorFactory:
        if self.factory is None:
            raise SpecError("expression needs operators but no factory was given")
        return self.factory


def _is_int(v: Any) -> bool:
    c = complex(v)
    return c.imag == 0 and float(c.real).is_integer()


def _parse(src: str) -> ast.expr:
    try:
        return ast.parse(src, mode="eval").body
    except SyntaxError as exc:
        raise SpecError(f"cannot parse expression {src!r}: {exc}") from exc


def eval_operator_expr(
    src: str,
    recipe: Recipe,
    factory: OperatorFactory,
    extra: Mapping[str, Any] | None = None,
) -> Any:
    value = _Eval(recipe, factory, extra or {}).eval(_parse(src))
    if _is_scalar(value):
        raise SpecError(f"expression {src!r} is a scalar, expected an operator")
    return value


def eval_scalar_expr(src: str, recipe: Recipe, *, t: float | None = None) -> complex:
    extra: dict[str, Any] = {} if t is None else {"t": t}
    value = _Eval(recipe, None, extra).eval(_parse(src))
    if not _is_scalar(value):
        raise SpecError(f"expression {src!r} is an operator, expected a scalar")
    return complex(value)


def compile_coeff(src: str, recipe: Recipe) -> Callable[[float], complex]:
    tree = _parse(src)
    _Eval(recipe, None, {"t": 0.0}).eval(tree)  # surface spec errors at build time

    def coeff(t: float) -> complex:
        value = _Eval(recipe, None, {"t": t}).eval(tree)
        if not _is_scalar(value):
            raise SpecError(f"time coefficient {src!r} evaluated to an operator")
        return complex(value)

    return coeff


def static_hamiltonian(recipe: Recipe, factory: OperatorFactory) -> Any:
    if not recipe.static_exprs:
        raise SpecError("no static Hamiltonian terms (td-only H unsupported here)")
    total: Any = None
    for src in recipe.static_exprs:
        term = eval_operator_expr(src, recipe, factory)
        total = term if total is None else factory.add(total, term)
    return total


def collapse_operators(recipe: Recipe, factory: OperatorFactory) -> list[Any]:
    return [eval_operator_expr(src, recipe, factory, extra) for src, extra in recipe.collapse_terms]


def observable_operators(recipe: Recipe, factory: OperatorFactory) -> list[tuple[str, Any]]:
    return [
        (name, eval_operator_expr(src, recipe, factory)) for name, src in recipe.observable_exprs
    ]
