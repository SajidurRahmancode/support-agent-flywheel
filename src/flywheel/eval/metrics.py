"""Reliability metrics.

Three things here are easy to get wrong and are therefore tested directly:

1. ``pass^k`` uses the **combinatorial** estimator ``C(c,k)/C(n,k)``, not the
   naive ``(c/n)^k``. The naive form is biased: it assumes a single homogeneous
   success probability per task, which is exactly the assumption that fails when
   a task is reliably-hard rather than coin-flip-hard.

2. Confidence intervals bootstrap over **tasks**, not over trials. Variance
   decomposes into between-task and within-task parts; resampling trials only
   shrinks the within-task part, so a trial bootstrap reports an interval far
   narrower than the truth.

3. Comparisons between two iterations are **paired** on the same tasks, which
   removes between-task variance from the difference entirely.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import comb, sqrt

import numpy as np
from pydantic import BaseModel

#: z for a two-sided 95% interval.
Z_95 = 1.959963984540054

#: Trial outcomes per task: task id -> list of pass/fail, one per repeat.
TrialResults = Mapping[str, Sequence[bool]]


class Interval(BaseModel):
    """A point estimate with a confidence interval."""

    point: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.low:.3f}, {self.high:.3f}]"


# ---------------------------------------------------------------------------
# Per-task estimators
# ---------------------------------------------------------------------------


def pass_hat_k(successes: int, trials: int, k: int) -> float:
    """P(all k sampled trials succeed), unbiased, for one task.

    ``C(c,k)/C(n,k)`` -- the probability that a size-k subset drawn without
    replacement from the n trials contains only successes.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if trials < k:
        raise ValueError(
            f"pass^{k} needs at least {k} trials, got {trials}. "
            "Run more repeats, or report a smaller k."
        )
    if not 0 <= successes <= trials:
        raise ValueError(f"successes must be within [0, {trials}], got {successes}")
    if successes < k:
        return 0.0
    return comb(successes, k) / comb(trials, k)


def pass_at_k(successes: int, trials: int, k: int) -> float:
    """P(at least one of k sampled trials succeeds), unbiased, for one task.

    Included for contrast only. It is the wrong metric for customer service --
    it rewards an agent that occasionally gets it right, which is not what
    "reliable" means when real money moves.
    """
    if trials < k:
        raise ValueError(f"pass@{k} needs at least {k} trials, got {trials}")
    failures = trials - successes
    if failures < k:
        return 1.0
    return 1.0 - comb(failures, k) / comb(trials, k)


# ---------------------------------------------------------------------------
# Suite-level aggregation
# ---------------------------------------------------------------------------


def _counts(results: TrialResults) -> list[tuple[int, int]]:
    return [(sum(1 for t in trials if t), len(trials)) for trials in results.values()]


def suite_pass_hat_k(results: TrialResults, k: int) -> float:
    """Mean of per-task ``pass^k`` across the suite."""
    counts = _counts(results)
    if not counts:
        raise ValueError("no tasks to aggregate")
    return float(np.mean([pass_hat_k(c, n, k) for c, n in counts]))


def suite_pass_rate(results: TrialResults) -> float:
    """Plain per-trial success rate (``pass^1``), pooled across all trials."""
    counts = _counts(results)
    total_trials = sum(n for _, n in counts)
    if total_trials == 0:
        raise ValueError("no trials to aggregate")
    return sum(c for c, _ in counts) / total_trials


def min_trials_for(k: int) -> int:
    """Trials needed for ``pass^k`` to carry within-task resolution.

    At ``n == k`` the estimator collapses to a 0/1 indicator per task, so the
    suite number becomes merely "fraction of tasks that passed every single run"
    with no gradation. Strictly more trials than k is the usable regime.
    """
    return k + 1


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Interval:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves sensibly at the extremes -- and agent suites spend a lot of time
    near 0 and 1.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    margin = (z / denom) * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return Interval(
        point=p,
        low=max(0.0, center - margin),
        high=min(1.0, center + margin),
    )


def bootstrap_over_tasks(
    results: TrialResults,
    statistic: Callable[[TrialResults], float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20260315,
    confidence: float = 0.95,
) -> Interval:
    """Percentile bootstrap CI, resampling **tasks** with replacement.

    Each resample keeps a task's trials together, which preserves within-task
    dependence. Resampling individual trials instead would treat repeats of the
    same scenario as independent evidence and badly understate the interval.
    """
    task_ids = list(results.keys())
    if len(task_ids) < 2:
        raise ValueError("bootstrap needs at least 2 tasks")

    rng = np.random.default_rng(seed)
    point = statistic(results)
    estimates = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        picked = rng.integers(0, len(task_ids), size=len(task_ids))
        # Suffix the key so repeated draws of one task are not collapsed by dict.
        resample = {f"{task_ids[j]}#{n}": results[task_ids[j]] for n, j in enumerate(picked)}
        estimates[i] = statistic(resample)

    alpha = (1.0 - confidence) / 2.0
    return Interval(
        point=point,
        low=float(np.quantile(estimates, alpha)),
        high=float(np.quantile(estimates, 1.0 - alpha)),
    )


def paired_bootstrap_delta(
    baseline: TrialResults,
    candidate: TrialResults,
    statistic: Callable[[TrialResults], float],
    *,
    n_resamples: int = 10_000,
    seed: int = 20260315,
    confidence: float = 0.95,
) -> Interval:
    """CI for ``statistic(candidate) - statistic(baseline)``, paired on tasks.

    Only tasks present in both runs are used -- comparing different task sets
    would confound the change you made with the change in difficulty. An
    interval excluding zero is the signal the CI gate acts on.
    """
    shared = sorted(set(baseline) & set(candidate))
    if len(shared) < 2:
        raise ValueError(
            f"need at least 2 shared tasks to compare, found {len(shared)}"
        )

    rng = np.random.default_rng(seed)
    point = statistic({t: candidate[t] for t in shared}) - statistic(
        {t: baseline[t] for t in shared}
    )
    deltas = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        picked = rng.integers(0, len(shared), size=len(shared))
        b = {f"{shared[j]}#{n}": baseline[shared[j]] for n, j in enumerate(picked)}
        c = {f"{shared[j]}#{n}": candidate[shared[j]] for n, j in enumerate(picked)}
        deltas[i] = statistic(c) - statistic(b)

    alpha = (1.0 - confidence) / 2.0
    return Interval(
        point=point,
        low=float(np.quantile(deltas, alpha)),
        high=float(np.quantile(deltas, 1.0 - alpha)),
    )


# ---------------------------------------------------------------------------
# Judge validation
# ---------------------------------------------------------------------------


class ClassifierScore(BaseModel):
    """Judge agreement, reported the only way that is honest on skewed data.

    Raw agreement is omitted deliberately: when failures are rare, a judge that
    always says "pass" scores high agreement while catching nothing. TPR and TNR
    separate those cases; kappa corrects for chance.
    """

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    @property
    def tpr(self) -> float:
        """Recall on the positive (pass) class."""
        d = self.true_positives + self.false_negatives
        return self.true_positives / d if d else float("nan")

    @property
    def tnr(self) -> float:
        """Recall on the negative (fail) class -- where lenient judges collapse."""
        d = self.true_negatives + self.false_positives
        return self.true_negatives / d if d else float("nan")

    @property
    def n(self) -> int:
        return (
            self.true_positives
            + self.false_positives
            + self.true_negatives
            + self.false_negatives
        )

    @property
    def raw_agreement(self) -> float:
        return (self.true_positives + self.true_negatives) / self.n if self.n else float("nan")

    @property
    def cohens_kappa(self) -> float:
        """Chance-corrected agreement."""
        n = self.n
        if n == 0:
            return float("nan")
        po = self.raw_agreement
        p_yes = ((self.true_positives + self.false_positives) / n) * (
            (self.true_positives + self.false_negatives) / n
        )
        p_no = ((self.true_negatives + self.false_negatives) / n) * (
            (self.true_negatives + self.false_positives) / n
        )
        pe = p_yes + p_no
        return (po - pe) / (1 - pe) if pe != 1 else float("nan")

    def summary(self) -> str:
        return (
            f"n={self.n} TPR={self.tpr:.3f} TNR={self.tnr:.3f} "
            f"kappa={self.cohens_kappa:.3f} (agreement={self.raw_agreement:.3f}, "
            "reported last because it is inflated by base rate)"
        )


def score_judge(predicted: Sequence[bool], labelled: Sequence[bool]) -> ClassifierScore:
    """Compare judge verdicts against hand labels. True == "pass"."""
    if len(predicted) != len(labelled):
        raise ValueError(
            f"length mismatch: {len(predicted)} predictions vs {len(labelled)} labels"
        )
    tp = sum(1 for p, a in zip(predicted, labelled, strict=True) if p and a)
    fp = sum(1 for p, a in zip(predicted, labelled, strict=True) if p and not a)
    tn = sum(1 for p, a in zip(predicted, labelled, strict=True) if not p and not a)
    fn = sum(1 for p, a in zip(predicted, labelled, strict=True) if not p and a)
    return ClassifierScore(
        true_positives=tp, false_positives=fp, true_negatives=tn, false_negatives=fn
    )
