# Problem-spec conventions (NORMATIVE)

Companion to `problems/*.toml`. The TOML files carry every numerical constant
(PROJECT_ANCHOR §9); this file pins the *mathematical conventions* those specs
are written in, so that a spec has exactly one meaning in every library.
Normative measurement rules live in `rfc/LindBench_RFC-001_protocol_draft.md`
§4–5. Spec changes that alter numerics bump the per-problem `spec_version`.

## 1. Units

ħ = 1. All parameters are dimensionless multiples of the problem's reference
frequency (RFC §4.1); time is measured in inverse reference-frequency units.

## 2. Hilbert space and tensor ordering

A problem declares an ordered list of **factors** under `[hilbert]`. The
composite space is the Kronecker product **in declared order**: the first
factor is the leftmost (slowest-varying, most significant) index. For factors
of dimensions (d₀, d₁, …), the flat index of basis state |i₀, i₁, …⟩ is
i₀·(d₁·d₂·…) + i₁·(d₂·…) + … . Chain problems declare `[hilbert.chain]` with a
site count parameter; sites are factors 0…n−1 in chain order.

Internal representation inside a solver is free (RFC §4.2); the *model* —
operators, state, observables — is defined by this tensor structure.

## 3. Factor kinds and bases

- **qubit** — dimension 2, basis order **(|e⟩, |g⟩)** = indices (0, 1).
  σz = diag(+1, −1), so σz|e⟩ = +|e⟩ and σ⁻ = |g⟩⟨e| lowers the qubit.
  Chain-site aliases: "u" ≡ index 0 (σz = +1), "d" ≡ index 1 (σz = −1).
- **fock** — dimension N means Fock states |0⟩ … |N−1⟩; the index *is* the
  excitation number. a|n⟩ = √n |n−1⟩. "Cutoff N" always means Hilbert-space
  dimension N for that mode (so S1 at cavity cutoff N has total dimension 2N).
  State labels "g"/"e" are sugar for |0⟩/|1⟩ (used for the S2 transmon).

## 4. Operator catalog (exact matrices)

Single-factor operators, embedded into the composite space by Kronecker
products with identities on all other factors. In expressions, `op(i)` acts on
factor index i (0-based, declared order); the index may be omitted in
single-factor problems.

| name | definition |
|---|---|
| `qeye` | identity |
| `sigmax` | [[0, 1], [1, 0]] (basis e, g) |
| `sigmay` | [[0, −i], [i, 0]] |
| `sigmaz` | [[1, 0], [0, −1]] |
| `sigmap` | σ⁺ = \|e⟩⟨g\| = [[0, 1], [0, 0]] |
| `sigmam` | σ⁻ = \|g⟩⟨e\| = [[0, 0], [1, 0]] |
| `a` | annihilation: a[m, n] = √n δ_{m, n−1} |
| `adag` | a† |
| `num` | a†a = diag(0, 1, 2, …) |
| `parity` | exp(iπ a†a) = diag(+1, −1, +1, …) |

## 5. Expression DSL

Operator and coefficient expressions in the TOML specs use a small, fixed
grammar (anything outside it is a spec error, enforced by the loader):

- literals: ints, floats, complex via `1j`;
- names: problem parameters (`[params]`), sweep symbols (e.g. `n_sites`),
  `pi`, and `t` (only inside time-dependent coefficients);
- arithmetic: `+ − * / ** //` and unary `−`; parentheses;
- `*` between operators is **operator composition** (matrix product); since
  embedded operators on different factors commute, `adag(0)*sigmam(1)` is the
  usual a†⊗σ⁻; `**` takes non-negative integer powers;
- functions on scalars: `sqrt exp cos sin tanh conj`;
- operator constructors from the catalog above;
- site sums: `sum(expr for i in range(...))` with `range(stop)` or
  `range(start, stop)`.

## 6. Hamiltonian, collapse operators, time dependence

`[hamiltonian].static` is a list of operator expressions summed to H₀.
`[hamiltonian].td` entries are pairs `{coeff, op}` contributing coeff(t)·op;
H(t) = H₀ + Σₖ coeffₖ(t)·opₖ **must be Hermitian as written** — Hermitian
conjugate partners are spelled out explicitly, never implied.

`collapse` is a list of Lindblad operators L (full dissipator
D[L]ρ = LρL† − ½{L†L, ρ}). An entry is either an expression string or a
per-site template `{expr, foreach, count}` expanding the index variable over
`range(count)` (used by S4).

## 7. Initial states

`[[initial_states]]` entries give one basis label per factor, in factor order
(qubit: "e"/"g"; fock: integer string, or "g"/"e" sugar), or a chain `pattern`
(`alternating` with `labels`, starting at site 0). Every declared initial
state is a **required, separately-reported run** (S2 readout runs both |g…⟩
and |e…⟩).

## 8. Observables and scales

Each observable is a Hermitian operator expression; reported values are real
expectation values ⟨O(t)⟩ at the checkpoints (Re⟨a⟩ and Im⟨a⟩ appear as the
Hermitian operators (a+a†)/2 and (a−a†)/2i). `scale` is the normative
denominator s_k of RFC §4.4.2: either an explicit number, or the string
`"from_reference"`, meaning it is frozen as max_t |⟨O⟩_ref| when that
problem's reference is certified, and recorded in the certificate.

## 9. Checkpoints

The checkpoint grid is the inclusive uniform grid `linspace(t_start, t_end,
n)`. Solvers must report observables *at* these times by whatever dense-output
mechanism they natively use (RFC §4.2).

## 10. Sweeps, variants, tasks

`[sweep]` declares axis names and the list of cells (a cell binds every axis
symbol). `[variants.<name>]` may override the Hamiltonian, the collapse list,
parameters, or observable scales; `default_variant` names the base case.
`[tasks.<ID>]` (IDs per RFC §4.3) binds each task to the variant(s) it runs
and carries task-specific normative data (trajectory counts, batch grids,
gradient functionals).

Protocol-wide constants (tolerance ladder, accuracy levels, repeat policy,
certification thresholds) live in `problems/protocol.toml` — same
single-source-of-truth rule.
