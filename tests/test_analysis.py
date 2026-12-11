import random

import pytest

from bookir.analysis import compare, paired_deltas


def test_counts_and_mean():
    candidate = {"a": 1.0, "b": 0.5, "c": 0.2, "d": 0.0}
    baseline = {"a": 0.5, "b": 0.5, "c": 0.6, "d": 0.0}

    result = compare(candidate, baseline, resamples=500)

    assert (result.wins, result.ties, result.losses) == (1, 2, 1)
    assert result.mean_delta == pytest.approx(0.025)
    assert result.ci_low <= result.mean_delta <= result.ci_high


def test_clear_improvement_is_significant_and_noise_is_not():
    rng = random.Random(1)
    baseline = {str(i): rng.random() * 0.5 for i in range(200)}
    better = {q: s + 0.2 + rng.gauss(0, 0.05) for q, s in baseline.items()}
    noisy = {q: s + rng.gauss(0, 0.2) for q, s in baseline.items()}

    assert compare(better, baseline, resamples=2000).significant
    assert compare(better, baseline, resamples=2000).ci_low > 0.15
    assert not compare(noisy, baseline, resamples=2000).significant


def test_same_seed_gives_same_interval():
    a = {str(i): i / 10 for i in range(10)}
    b = {str(i): (9 - i) / 10 for i in range(10)}
    assert compare(a, b, resamples=300) == compare(a, b, resamples=300)


def test_mismatched_queries_are_rejected():
    with pytest.raises(ValueError):
        paired_deltas({"a": 1.0}, {"b": 1.0})
    with pytest.raises(ValueError):
        compare({}, {})
