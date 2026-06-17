"""LindBench harness: spec loading, metrics, statistics, matrix runner.

The harness is fairness-neutral by construction (PROJECT_ANCHOR §6.5): it
never implements solver numerics and never times across the IPC boundary.
"""
