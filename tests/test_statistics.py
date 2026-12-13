import pytest

from grpo_credit.statistics import (
    bootstrap_mean_ci,
    mcnemar_exact,
    paired_bootstrap_difference,
)


def test_bootstrap_mean_is_deterministic_and_contains_observed_mean():
    mean, lo, hi = bootstrap_mean_ci([0, 0, 1, 1], n_resamples=500, seed=7)
    assert mean == 0.5
    assert lo <= mean <= hi
    assert (mean, lo, hi) == bootstrap_mean_ci([0, 0, 1, 1], n_resamples=500, seed=7)


def test_paired_bootstrap_uses_differences():
    estimate, lo, hi = paired_bootstrap_difference(
        [True, True, False, True],
        [False, True, False, False],
        n_resamples=500,
    )
    assert estimate == 0.5
    assert lo <= estimate <= hi


def test_exact_mcnemar_counts_discordant_pairs():
    result = mcnemar_exact(
        [True, True, True, False, False],
        [False, False, True, True, False],
    )
    assert result["left_only_correct"] == 2
    assert result["right_only_correct"] == 1
    assert result["discordant"] == 3
    assert result["p_value"] == 1.0


def test_statistics_validate_inputs():
    with pytest.raises(ValueError):
        bootstrap_mean_ci([])
    with pytest.raises(ValueError):
        paired_bootstrap_difference([1], [])
    with pytest.raises(ValueError):
        mcnemar_exact([], [])
