"""Analysis layer: work-precision curves, plots, capability matrix, cost ledger.

Consumes result cells (results/) and certificates (groundtruth/references/);
never measures anything itself. Accuracy levels are read off curves, never
targeted (RFC §4.4.5); no composite score, ever (RFC §6.3).
"""
