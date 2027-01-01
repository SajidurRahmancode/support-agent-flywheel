"""Metric correctness, checked against hand-computed values.

If these are wrong, every number the project reports is wrong, so the
expectations here are worked out by hand rather than captured from the
implementation.
"""

from __future__ import annotations

import pytest

from flywheel.eval.metrics import (
    bootstrap_over_tasks,
    min_trials_for,
    paired_bootstrap_delta,
    pass_at_k,
    pass_hat_k,
    score_judge,
    suite_pass_hat_k,
    suite_pass_rate,
    wilson_interval,
)

# --- pass^k ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "trials", "k", "expected"),
    [
        (6, 6, 3, 1.0),  # C(6,3)/C(6,3)
        (3, 6, 3, 1 / 20),  # C(3,3)/C(6,3) = 1/20
        (4, 6, 2, 6 / 15),  # C(4,2)/C(6,2)
        (5, 6, 2, 10 / 15),  # C(5,2)/C(6,2)
        (2, 6, 3, 0.0),  # fewer successes than k
        (0, 6, 1, 0.0),
        (4, 6, 1, 4 / 6),  # pass^1 is just the success rate
    ],
)
def test_pass_hat_k_matches_hand_computed(
    successes: int, trials: int, k: int, expected: float
) -> None:
    assert pass_hat_k(successes, trials, k) == pytest.approx(expected)


def test_pass_hat_k_differs_from_the_naive_estimator() -> None:
    """The whole reason for the combinatorial form.

    With 3 of 6 trials passing, the naive ``(c/n)^k`` claims 12.5% but the
    unbiased estimator says 5% -- a 2.5x overstatement of reliability.
    """
    combinatorial = pass_hat_k(3, 6, 3)
    naive = (3 / 6) ** 3
    assert combinatorial == pytest.approx(0.05)
    assert naive == pytest.approx(0.125)
    assert combinatorial < naive


def test_pass_hat_k_rejects_k_above_trials() -> None:
    with pytest.raises(ValueError, match="needs at least 5 trials"):
        pass_hat_k(3, 3, 5)


def test_pass_hat_k_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match=r"within \[0, 3\]"):
        pass_hat_k(4, 3, 2)


def test_pass_hat_k_collapses_to_indicator_when_n_equals_k() -> None:
    """Why ``min_trials_for`` exists: at n == k there is no gradation left."""
    assert pass_hat_k(5, 5, 5) == 1.0
    assert pass_hat_k(4, 5, 5) == 0.0
    assert min_trials_for(5) == 6


# --- pass@k (contrast only) ------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "trials", "k", "expected"),
    [
        (1, 6, 3, 1 - 10 / 20),  # 1 - C(5,3)/C(6,3)
        (0, 6, 3, 0.0),
        (6, 6, 3, 1.0),
    ],
)
def test_pass_at_k_matches_hand_computed(
    successes: int, trials: int, k: int, expected: float
) -> None:
    assert pass_at_k(successes, trials, k) == pytest.approx(expected)


def test_pass_at_k_and_pass_hat_k_diverge_sharply() -> None:
    """A flaky agent looks great on pass@k and poor on pass^k. That gap is the
    thing a customer-service reliability report exists to surface."""
    assert pass_at_k(3, 6, 3) == pytest.approx(1 - 1 / 20)  # 0.95
    assert pass_hat_k(3, 6, 3) == pytest.approx(0.05)


# --- Suite aggregation -----------------------------------------------------


def test_suite_aggregation_averages_over_tasks() -> None:
    results = {
        "always": [True] * 4,
        "never": [False] * 4,
        "half": [True, True, False, False],
    }
    assert suite_pass_rate(results) == pytest.approx(6 / 12)
    # pass^2: 1.0, 0.0, C(2,2)/C(4,2)=1/6  -> mean = 7/18
    assert suite_pass_hat_k(results, 2) == pytest.approx((1.0 + 0.0 + 1 / 6) / 3)


def test_suite_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="no tasks"):
        suite_pass_hat_k({}, 1)


# --- Wilson interval -------------------------------------------------------


def test_wilson_interval_matches_published_value() -> None:
    """5/10 at 95% is the textbook [0.2366, 0.7634]."""
    ci = wilson_interval(5, 10)
    assert ci.point == pytest.approx(0.5)
    assert ci.low == pytest.approx(0.2366, abs=1e-4)
    assert ci.high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_interval_stays_in_unit_range_at_the_extremes() -> None:
    perfect = wilson_interval(10, 10)
    zero = wilson_interval(0, 10)
    assert perfect.high <= 1.0
    assert perfect.low > 0.0  # unlike the normal approximation, not degenerate
    assert zero.low >= 0.0
    assert zero.high < 1.0


# --- Bootstrap -------------------------------------------------------------


def test_bootstrap_over_tasks_is_reproducible_and_brackets_the_point() -> None:
    results = {f"t{i}": [i % 2 == 0] * 4 for i in range(10)}
    a = bootstrap_over_tasks(results, suite_pass_rate, n_resamples=500, seed=7)
    b = bootstrap_over_tasks(results, suite_pass_rate, n_resamples=500, seed=7)
    assert a == b
    assert a.low <= a.point <= a.high
    assert a.low >= 0.0 and a.high <= 1.0


def test_bootstrap_requires_more_than_one_task() -> None:
    with pytest.raises(ValueError, match="at least 2 tasks"):
        bootstrap_over_tasks({"only": [True]}, suite_pass_rate)


def test_bootstrap_resamples_tasks_not_trials() -> None:
    """Every task is unanimous, so any task-level resample yields the same rate
    and the interval must be degenerate. A trial-level bootstrap could not
    produce this, which is how we know the right thing is being resampled."""
    results = {f"t{i}": [True] * 5 for i in range(6)}
    ci = bootstrap_over_tasks(results, suite_pass_rate, n_resamples=200, seed=3)
    assert ci.low == pytest.approx(1.0)
    assert ci.high == pytest.approx(1.0)


# --- Paired comparison -----------------------------------------------------


def test_paired_delta_detects_a_clean_improvement() -> None:
    tasks = [f"t{i}" for i in range(8)]
    baseline = {t: [False] * 4 for t in tasks}
    candidate = {t: [True] * 4 for t in tasks}
    d = paired_bootstrap_delta(baseline, candidate, suite_pass_rate, n_resamples=200, seed=5)
    assert d.point == pytest.approx(1.0)
    assert d.low > 0.0  # interval excludes zero -> a real change


def test_paired_delta_is_centred_on_zero_for_no_change() -> None:
    tasks = {f"t{i}": [i % 2 == 0] * 4 for i in range(8)}
    d = paired_bootstrap_delta(tasks, dict(tasks), suite_pass_rate, n_resamples=200, seed=5)
    assert d.point == pytest.approx(0.0)
    assert d.low <= 0.0 <= d.high


def test_paired_delta_requires_shared_tasks() -> None:
    with pytest.raises(ValueError, match="shared tasks"):
        paired_bootstrap_delta({"a": [True]}, {"b": [True]}, suite_pass_rate)


# --- Judge scoring ---------------------------------------------------------


def test_lenient_judge_is_exposed_by_tnr_not_agreement() -> None:
    """The documented failure mode: a judge that always says "pass" scores 95%
    agreement on skewed data while catching none of the failures."""
    labels = [True] * 95 + [False] * 5
    always_pass = [True] * 100
    s = score_judge(always_pass, labels)
    assert s.raw_agreement == pytest.approx(0.95)  # looks excellent
    assert s.tpr == pytest.approx(1.0)
    assert s.tnr == pytest.approx(0.0)  # catches nothing
    assert s.cohens_kappa == pytest.approx(0.0)  # chance-corrected: worthless


def test_perfect_judge_scores_one_across_the_board() -> None:
    labels = [True, False, True, False]
    s = score_judge(list(labels), labels)
    assert s.tpr == pytest.approx(1.0)
    assert s.tnr == pytest.approx(1.0)
    assert s.cohens_kappa == pytest.approx(1.0)


def test_judge_scoring_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        score_judge([True, False], [True])
