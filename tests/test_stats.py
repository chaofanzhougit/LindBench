"""Statistics meta-tests (PROJECT_ANCHOR §7.5): median/IQR machinery, the
repeat-count policy, and thermal-flag discard logic on synthetic flags."""

import pytest

from harness.protocol_config import load_protocol
from harness.stats import (
    bootstrap_median_ci,
    filter_throttled,
    overhead_acceptable,
    required_cold_repeats,
    required_warm_repeats,
    summarize,
)

CFG = load_protocol()


def test_bootstrap_ci_brackets_median_and_is_deterministic() -> None:
    samples = [1.0, 1.1, 1.05, 1.2, 0.95, 1.15, 1.0]
    lo, hi = bootstrap_median_ci(samples, confidence=0.95, resamples=2000, seed=0)
    median = sorted(samples)[len(samples) // 2]
    assert lo <= median <= hi
    assert lo < hi  # genuine spread for n > 1
    # Deterministic given the seed (reproducible CIs).
    assert (lo, hi) == bootstrap_median_ci(samples, confidence=0.95, resamples=2000, seed=0)


def test_bootstrap_ci_degenerate_for_small_n() -> None:
    assert bootstrap_median_ci([2.5]) == (2.5, 2.5)  # one repeat: no spread
    lo, hi = bootstrap_median_ci([])
    assert lo != lo and hi != hi  # NaN


def test_bootstrap_ci_tightens_with_more_samples() -> None:
    rng = __import__("numpy").random.default_rng(1)
    wide = bootstrap_median_ci(list(rng.normal(1.0, 0.1, 8)), seed=0)
    narrow = bootstrap_median_ci(list(rng.normal(1.0, 0.1, 400)), seed=0)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_summarize_known_values() -> None:
    s = summarize([1.0, 2.0, 3.0, 4.0])
    assert s.n == 4
    assert s.median == pytest.approx(2.5)
    assert s.q1 == pytest.approx(1.75)  # linear-interpolation quantiles, pinned
    assert s.q3 == pytest.approx(3.25)
    assert s.iqr == pytest.approx(1.5)

    odd = summarize([5.0, 1.0, 3.0])
    assert odd.median == pytest.approx(3.0)

    single = summarize([2.0])
    assert single.median == 2.0 and single.iqr == 0.0


def test_summarize_rejects_empty() -> None:
    with pytest.raises(ValueError):
        summarize([])


def test_repeat_count_policy_follows_protocol_toml() -> None:
    policy = CFG.repeats
    assert required_cold_repeats(policy) == policy.n_cold_min >= 3
    # RFC §4.6: warm n >= 7; n >= 15 for sub-100 ms cells.
    assert required_warm_repeats(0.5, policy) == policy.n_warm_min
    assert required_warm_repeats(0.05, policy) == policy.n_warm_fast
    assert required_warm_repeats(policy.fast_threshold_s, policy) == policy.n_warm_min
    assert policy.n_warm_fast > policy.n_warm_min >= 7


def test_thermal_discard_logic() -> None:
    result = filter_throttled([False, True, False, True, False])
    assert result.kept == [0, 2, 4]
    assert result.discarded == [1, 3]
    assert not result.all_discarded

    cleared = filter_throttled([False, False])
    assert cleared.kept == [0, 1] and cleared.discarded == []

    cooked = filter_throttled([True, True, True])
    assert cooked.all_discarded


def test_overhead_policy() -> None:
    frac = CFG.harness.overhead_fraction_max
    assert overhead_acceptable(0.5 * frac, 1.0, frac)
    assert not overhead_acceptable(2.0 * frac, 1.0, frac)
    assert not overhead_acceptable(0.0011, 0.1, frac) or frac > 0.011
