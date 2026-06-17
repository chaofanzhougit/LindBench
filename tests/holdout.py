"""Hypothesis strategies drawing problem parameters from holdout_ranges.toml,
so the §7.1 property tests cover the whole region a season re-draw (RFC §6.6)
can land in, not just the pilot values.
"""

import tomllib

from hypothesis import strategies as st

from harness.problem_spec import PROBLEMS_DIR


def _load_ranges() -> dict[str, dict[str, list[float]]]:
    with (PROBLEMS_DIR / "holdout_ranges.toml").open("rb") as fh:
        data = tomllib.load(fh)
    data.pop("meta", None)
    return data


_RANGES = _load_ranges()


def holdout_params_strategy(problem_id: str) -> st.SearchStrategy[dict[str, float]]:
    ranges = _RANGES[problem_id]
    return st.fixed_dictionaries(
        {
            name: st.floats(min_value=lo, max_value=hi, allow_nan=False, allow_infinity=False)
            for name, (lo, hi) in ranges.items()
        }
    )
