"""
Safety statistics for screening: certified bounds on missed cases, decision thresholds,
and post-deployment monitoring. Offline research code (needs scipy); not used by the server.

Methods follow the external review (research/answer_from_gpt.md, round 2, sections 1, 7, 8, 14):
  - one-sided Clopper-Pearson upper bound on the false-negative rate (FNR)
  - Learn-then-Test threshold certification with fixed-sequence testing
  - Mondrian (per-subgroup) certification
  - cost-based decision threshold and net benefit
  - Population Stability Index and a Bernoulli CUSUM for FNR drift
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import beta, binom


def fnr_upper_bound(false_negatives: int, positives: int, delta: float = 0.05) -> float:
    """One-sided (1 - delta) Clopper-Pearson upper bound on FNR = FN / positives."""
    if positives <= 0:
        return 1.0
    if false_negatives >= positives:
        return 1.0
    return float(beta.ppf(1 - delta, false_negatives + 1, positives - false_negatives))


def min_positives_to_certify(alpha: float, delta: float = 0.05) -> int:
    """Smallest number of reference-positive cases that can certify FNR <= alpha,
    even with zero misses: (1 - alpha)^m <= delta  =>  m >= ln(delta) / ln(1 - alpha)."""
    return math.ceil(math.log(delta) / math.log(1 - alpha))


def certify_threshold(pos_scores: Sequence[float], thresholds: Iterable[float],
                      alpha: float = 0.02, delta: float = 0.05) -> dict:
    """Learn-then-Test with fixed-sequence testing.

    A case is flagged when score >= t. FNR(t) rises with t, so thresholds are tested from
    the lowest (most sensitive) upward and testing stops at the first non-rejection; this
    controls the family-wise error at delta without a Bonferroni penalty.
    H0(t): FNR(t) >= alpha.  p(t) = P(Binomial(m, alpha) <= FN(t)).
    Returns the highest certified threshold (best specificity) or None.
    pos_scores must come from an independent calibration set of reference positives only.
    """
    pos = np.asarray(pos_scores, dtype=float)
    m = int(pos.size)
    accepted = None
    for t in sorted(set(thresholds)):
        fn = int((pos < t).sum())
        if binom.cdf(fn, m, alpha) > delta:
            break
        accepted = {"threshold": t, "false_negatives": fn, "positives": m,
                    "fnr_upper": fnr_upper_bound(fn, m, delta)}
    return {"alpha": alpha, "delta": delta, "certified": accepted,
            "min_positives_needed": min_positives_to_certify(alpha, delta)}


def certify_by_group(pos_scores: Sequence[float], groups: Sequence[str], thresholds: Iterable[float],
                     alpha: float = 0.02, delta: float = 0.05) -> dict:
    """Mondrian certification: a separate threshold per subgroup, so a small group's
    misses are not hidden by a large group's good performance."""
    thresholds = list(thresholds)
    pos, grp = np.asarray(pos_scores, dtype=float), np.asarray(groups)
    return {g: certify_threshold(pos[grp == g], thresholds, alpha, delta) for g in sorted(set(grp.tolist()))}


def decision_threshold(cost_false_positive: float, cost_false_negative: float) -> float:
    """Expected-utility threshold: flag when P(risk) >= C_FP / (C_FP + C_FN)."""
    return cost_false_positive / (cost_false_positive + cost_false_negative)


def net_benefit(y_true: Sequence[int], flagged: Sequence[int], p_t: float) -> float:
    """NB = TP/N - FP/N * p_t / (1 - p_t)."""
    y, f = np.asarray(y_true, bool), np.asarray(flagged, bool)
    n = y.size
    tp, fp = int((y & f).sum()), int((~y & f).sum())
    return tp / n - fp / n * p_t / (1 - p_t)


def psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index over quantile bins of the expected distribution.
    Rule of thumb: > 0.2 means investigate (never auto-retrain)."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / e.size + eps
    pa = np.histogram(a, edges)[0] / a.size + eps
    return float(((pa - pe) * np.log(pa / pe)).sum())


def bernoulli_cusum(misses: Sequence[int], p0: float, p1: float, h: float) -> int | None:
    """CUSUM on a stream of reference-positive cases (1 = missed). Detects a shift of the
    miss rate from p0 to p1 > p0. Returns the index of the first alarm, or None.
    S_t = max(0, S_{t-1} + x_t ln(p1/p0) + (1 - x_t) ln((1-p1)/(1-p0)))."""
    up, down = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    s = 0.0
    for i, x in enumerate(misses):
        s = max(0.0, s + (up if x else down))
        if s > h:
            return i
    return None
