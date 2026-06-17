"""Safe evaluator for the problem-spec expression DSL (problems/CONVENTIONS.md §5).

Builds dense numpy complex128 operators from spec expression strings. The
grammar is a fixed whitelist enforced on the AST — anything outside it is a
spec error, never executed. This module belongs to the harness/spec layer; the
ground-truth module builds its own mpmath operators independently, and the
meta-tests cross-check the two constructions.
"""

from __future__ import annotations

import ast
import cmath
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]
Scalar = complex
Value = Scalar | ComplexMatrix
TimeCoeff = Callable[[float], complex]


class DslError(ValueError):
    """An expression falls outside the normative DSL grammar or is ill-typed."""


_QUBIT_ONLY = {"sigmax", "sigmay", "sigmaz", "sigmap", "sigmam"}
_FOCK_OK = {"a", "adag", "num", "parity", "qeye"}
_BUILDER_NAMES = _QUBIT_ONLY | _FOCK_OK

_SCALAR_FUNCS: dict[str, Callable[[complex], complex]] = {
    "sqrt": cmath.sqrt,
    "exp": cmath.exp,
    "cos": cmath.cos,
    "sin": cmath.sin,
    "tanh": cmath.tanh,
    "conj": lambda x: complex(x).conjugate(),
}


def _prim(name: str, kind: str, dim: int) -> ComplexMatrix:
    """Single-factor operator matrix per the catalog in CONVENTIONS.md §4."""
    if name in _QUBIT_ONLY:
        if kind != "qubit" or dim != 2:
            raise DslError(f"{name}() requires a qubit factor, got kind={kind!r} dim={dim}")
        # Basis order (|e>, |g>): sigmaz = diag(+1, -1), sigmam = |g><e|.
        mats = {
            "sigmax": [[0, 1], [1, 0]],
            "sigmay": [[0, -1j], [1j, 0]],
            "sigmaz": [[1, 0], [0, -1]],
            "sigmap": [[0, 1], [0, 0]],
            "sigmam": [[0, 0], [1, 0]],
        }
        return np.array(mats[name], dtype=np.complex128)
    if name == "qeye":
        return np.eye(dim, dtype=np.complex128)
    if kind != "fock":
        raise DslError(f"{name}() requires a fock factor, got kind={kind!r}")
    n = np.arange(dim)
    if name == "a":
        return np.diag(np.sqrt(n[1:]).astype(np.complex128), k=1)
    if name == "adag":
        return np.diag(np.sqrt(n[1:]).astype(np.complex128), k=-1)
    if name == "num":
        return np.diag(n.astype(np.complex128))
    if name == "parity":
        return np.diag(((-1.0) ** n).astype(np.complex128))
    raise DslError(f"unknown operator constructor {name!r}")


@dataclass(frozen=True)
class OperatorContext:
    """Hilbert-space context an expression is evaluated in."""

    factor_kinds: tuple[str, ...]
    factor_dims: tuple[int, ...]
    names: Mapping[str, float | int]

    @property
    def dim_total(self) -> int:
        out = 1
        for d in self.factor_dims:
            out *= d
        return out

    def embed(self, m: ComplexMatrix, idx: int) -> ComplexMatrix:
        """Kronecker-embed a single-factor operator at factor `idx` (CONVENTIONS §2)."""
        out = np.array([[1.0 + 0.0j]])
        for i, d in enumerate(self.factor_dims):
            out = np.kron(out, m if i == idx else np.eye(d, dtype=np.complex128))
        return np.asarray(out, dtype=np.complex128)

    def build(self, name: str, idx: int | None) -> ComplexMatrix:
        if idx is None:
            if len(self.factor_dims) != 1:
                raise DslError(f"{name}() needs a factor index in a multi-factor problem")
            idx = 0
        if not 0 <= idx < len(self.factor_dims):
            raise DslError(f"factor index {idx} out of range for {name}()")
        return self.embed(_prim(name, self.factor_kinds[idx], self.factor_dims[idx]), idx)


def _is_matrix(v: Value) -> bool:
    return isinstance(v, np.ndarray)


class _Evaluator:
    def __init__(self, ctx: OperatorContext, extra: Mapping[str, complex] | None = None):
        self.ctx = ctx
        self.extra = dict(extra or {})

    def eval(self, node: ast.expr) -> Value:
        method = getattr(self, f"_eval_{type(node).__name__}", None)
        if method is None:
            raise DslError(f"disallowed syntax: {type(node).__name__}")
        return method(node)

    def _eval_Constant(self, node: ast.Constant) -> Scalar:
        if isinstance(node.value, bool) or not isinstance(node.value, int | float | complex):
            raise DslError(f"disallowed literal: {node.value!r}")
        return complex(node.value) if isinstance(node.value, complex) else node.value

    def _eval_Name(self, node: ast.Name) -> Scalar:
        name = node.id
        if name in self.extra:
            return self.extra[name]
        if name in self.ctx.names:
            return self.ctx.names[name]
        if name == "pi":
            return cmath.pi
        raise DslError(f"unknown name {name!r}")

    def _eval_UnaryOp(self, node: ast.UnaryOp) -> Value:
        v = self.eval(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        raise DslError(f"disallowed unary operator: {type(node.op).__name__}")

    def _eval_BinOp(self, node: ast.BinOp) -> Value:
        left, right = self.eval(node.left), self.eval(node.right)
        lm, rm = _is_matrix(left), _is_matrix(right)
        op = node.op
        if isinstance(op, ast.Add | ast.Sub):
            if lm != rm:
                raise DslError("cannot add a scalar to an operator (no implicit identity)")
            return left + right if isinstance(op, ast.Add) else left - right
        if isinstance(op, ast.Mult):
            if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
                return left @ right  # operator composition (CONVENTIONS §5)
            return left * right
        if isinstance(op, ast.Div):
            if rm:
                raise DslError("cannot divide by an operator")
            return left / right
        if isinstance(op, ast.Pow):
            if lm:
                if rm or not _is_int(right):
                    raise DslError("operator powers require a non-negative integer exponent")
                k = int(right.real)
                if k < 0:
                    raise DslError("operator powers require a non-negative integer exponent")
                return np.linalg.matrix_power(left, k)
            if rm:
                raise DslError("cannot raise a scalar to an operator power")
            return left**right
        if isinstance(op, ast.FloorDiv):
            if lm or rm or not (_is_int(left) and _is_int(right)):
                raise DslError("// requires integer scalars")
            return int(left.real) // int(right.real)
        raise DslError(f"disallowed operator: {type(op).__name__}")

    def _eval_Call(self, node: ast.Call) -> Value:
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise DslError("only plain calls to whitelisted functions are allowed")
        fname = node.func.id
        if fname == "sum":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
                raise DslError("sum() takes exactly one generator expression")
            return self._eval_sum(node.args[0])
        args = [self.eval(a) for a in node.args]
        if fname in _BUILDER_NAMES:
            if len(args) > 1 or any(_is_matrix(a) for a in args):
                raise DslError(f"{fname}() takes at most one integer factor index")
            idx = None
            if args:
                if not _is_int(args[0]):
                    raise DslError(f"{fname}() factor index must be an integer")
                idx = int(complex(args[0]).real)
            return self.ctx.build(fname, idx)
        if fname in _SCALAR_FUNCS:
            if len(args) != 1 or _is_matrix(args[0]):
                raise DslError(f"{fname}() takes one scalar argument")
            return _SCALAR_FUNCS[fname](complex(args[0]))
        raise DslError(f"unknown function {fname!r}")

    def _eval_sum(self, gen: ast.GeneratorExp) -> Value:
        if len(gen.generators) != 1:
            raise DslError("sum() supports a single 'for' clause")
        comp = gen.generators[0]
        if comp.ifs or comp.is_async or not isinstance(comp.target, ast.Name):
            raise DslError("sum() comprehension must be 'for <name> in range(...)'")
        it = comp.iter
        if not (
            isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
        ):
            raise DslError("sum() iterates over range(...) only")
        bounds = [self.eval(a) for a in it.args]
        if not 1 <= len(bounds) <= 2 or any(not _is_int(b) for b in bounds):
            raise DslError("range() takes one or two integer arguments")
        ints = [int(complex(b).real) for b in bounds]
        rng = range(ints[0]) if len(ints) == 1 else range(ints[0], ints[1])
        total: Value | None = None
        var = comp.target.id
        for i in rng:
            sub = _Evaluator(self.ctx, {**self.extra, var: i})
            term = sub.eval(gen.elt)
            total = term if total is None else total + term
        if total is None:
            raise DslError("sum() over an empty range")
        return total


def _is_int(v: Value) -> bool:
    if isinstance(v, np.ndarray):
        return False
    c = complex(v)
    return c.imag == 0 and float(c.real).is_integer()


def _parse(src: str) -> ast.expr:
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise DslError(f"cannot parse expression {src!r}: {exc}") from exc
    return tree.body


def eval_operator(src: str, ctx: OperatorContext) -> ComplexMatrix:
    """Evaluate an operator expression to a dense complex128 matrix."""
    value = _Evaluator(ctx).eval(_parse(src))
    if not isinstance(value, np.ndarray):
        raise DslError(f"expression {src!r} is a scalar, expected an operator")
    return value


def eval_scalar(src: str, ctx: OperatorContext, *, t: float | None = None) -> complex:
    """Evaluate a scalar expression, optionally with the time symbol bound."""
    extra: dict[str, complex] = {} if t is None else {"t": t}
    value = _Evaluator(ctx, extra).eval(_parse(src))
    if isinstance(value, np.ndarray):
        raise DslError(f"expression {src!r} is an operator, expected a scalar")
    return complex(value)


def compile_time_coeff(src: str, ctx: OperatorContext) -> Callable[[float], complex]:
    """Compile a time-dependent coefficient expression to a callable of t."""
    tree = _parse(src)  # parse once; validate at t = 0 so spec errors surface at load time
    _Evaluator(ctx, {"t": 0.0}).eval(tree)

    def coeff(t: float) -> complex:
        value = _Evaluator(ctx, {"t": t}).eval(tree)
        if isinstance(value, np.ndarray):
            raise DslError(f"time coefficient {src!r} evaluated to an operator")
        return complex(value)

    return coeff
