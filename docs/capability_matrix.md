# Capability matrix

Generated from each adapter's live `capabilities` declaration (RFC §5.3, Appendix C) — the declaration the conformance gate and the all-or-none rule are enforced against. Regenerate with `uv run python analysis/capability_matrix.py`.

| Entry | Problems | Tasks | Devices | dtypes | Batching | Gradients | Integrator family | Checkpoint mech. |
|---|---|---|---|---|---|---|---|---|
| `qutip-cpu` | A1, A2, S1 | T1 | cpu | complex128 | none | — | adaptive_rk45 | interpolation |
| `dynamiqs-cpu` | A1, A2, S1 | T1 | cpu | complex128 | native | — | adaptive_rk45 | dense_output |
| `qutip_jax-cpu` | A1, A2, S1 | T1 | cpu | complex128 | none | — | adaptive_rk45 | point_to_point |
| `quantumtoolbox_jl-cpu` | A1, A2, S1 | T1 | cpu | complex128 | none | — | adaptive_rk45 | dense_output |
| `cudaq-cuda` | _environment not provisioned on this host (run where its env exists to populate)_ | | | | | | | |

Legend: a value is what the entry **declares**; the conformance gate verifies declared behaviour on CPU before an entry is timeable. Unsupported capabilities are declared away (N/S), never faked.
