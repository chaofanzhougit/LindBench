"""Independent high-precision ground truth (RFC §4.4.1).

mpmath-backed; no benchmarked library is ever in this package's import graph.
It also deliberately does NOT reuse the harness operator DSL: operators here
are constructed independently from the spec parameters and the conventions
document, and the meta-tests cross-check the two constructions against each
other (PROJECT_ANCHOR §7.1).
"""
