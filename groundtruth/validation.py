"""High-precision physics validators and independent operator constructions.

Used by the §7.1 meta-tests (master-equation residuals, trajectory property
tests) and, in phase 2, by the S1-S4 reference certification. Everything here
is mpmath; the operator matrices implement problems/CONVENTIONS.md §3-4
*independently* of harness.operator_dsl, on purpose — agreement between the
two constructions is itself a meta-test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from groundtruth.mpshim import mp

MpMatrix = Any  # mpmath.matrix carries no type stubs


def dagger(m: MpMatrix) -> MpMatrix:
    return m.transpose_conj()


# -- independent operator construction (CONVENTIONS §3-4) ---------------------


def mp_sigmax() -> MpMatrix:
    return mp.matrix([[0, 1], [1, 0]])


def mp_sigmay() -> MpMatrix:
    return mp.matrix([[0, -1j], [1j, 0]])


def mp_sigmaz() -> MpMatrix:
    return mp.matrix([[1, 0], [0, -1]])


def mp_sigmam() -> MpMatrix:
    # |g><e| in basis order (|e>, |g>).
    return mp.matrix([[0, 0], [1, 0]])


def mp_destroy(dim: int) -> MpMatrix:
    a = mp.zeros(dim, dim)
    for n in range(1, dim):
        a[n - 1, n] = mp.sqrt(n)
    return a


def mp_num(dim: int) -> MpMatrix:
    out = mp.zeros(dim, dim)
    for n in range(dim):
        out[n, n] = mp.mpf(n)
    return out


def mp_coherent(alpha: Any, dim: int) -> MpMatrix:
    """Coherent state |alpha> truncated to `dim` Fock states (normalized prefactor)."""
    ket = mp.zeros(dim, 1)
    pref = mp.e ** (-(abs(alpha) ** 2) / 2)
    for n in range(dim):
        ket[n, 0] = pref * alpha**n / mp.sqrt(mp.factorial(n))
    return ket


def mp_dm(ket: MpMatrix) -> MpMatrix:
    return ket * dagger(ket)


# -- Lindblad right-hand side -------------------------------------------------


def mp_lindblad_rhs(h: MpMatrix, c_ops: Sequence[MpMatrix], rho: MpMatrix) -> MpMatrix:
    """drho/dt = -i[H, rho] + sum_k ( L rho L† - 1/2 {L†L, rho} )."""
    out = -1j * (h * rho - rho * h)
    for c in c_ops:
        cd = dagger(c)
        cdc = cd * c
        out += c * rho * cd - (cdc * rho + rho * cdc) / 2
    return out


# -- trajectory property checks (PROJECT_ANCHOR §7.1) -------------------------


def trace_deviation(rho: MpMatrix) -> Any:
    tr = mp.mpf(0)
    for i in range(rho.rows):
        tr += rho[i, i]
    return abs(tr - 1)


def hermiticity_deviation(rho: MpMatrix) -> Any:
    diff = rho - dagger(rho)
    return max(abs(diff[i, j]) for i in range(rho.rows) for j in range(rho.cols))


def min_eigenvalue(rho: MpMatrix) -> Any:
    """Smallest eigenvalue of a (numerically Hermitian) density matrix."""
    herm = (rho + dagger(rho)) / 2
    eigvals = mp.eigh(herm, eigvals_only=True)
    return min(eigvals)


def validate_density(rho: MpMatrix, tol: Any) -> list[str]:
    """Return violation messages (empty list = valid density matrix within tol)."""
    problems: list[str] = []
    dev = trace_deviation(rho)
    if dev > tol:
        problems.append(f"trace deviates from 1 by {mp.nstr(dev)}")
    dev = hermiticity_deviation(rho)
    if dev > tol:
        problems.append(f"not Hermitian, max deviation {mp.nstr(dev)}")
    lo = min_eigenvalue(rho)
    if lo < -tol:
        problems.append(f"negative eigenvalue {mp.nstr(lo)}")
    return problems
