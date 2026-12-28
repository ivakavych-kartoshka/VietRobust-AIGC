"""FPR-constrained evaluation, threshold drift, calibration (ECE), and statistical tests.

Implemented using Python standard library + optional numpy/scipy/sklearn so that
core metrics can be verified even in minimal environments.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence, Tuple


def _validate_binary_inputs(y_true: Sequence[int], y_score: Sequence[float]) -> None:
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if not y_true:
        raise ValueError("Inputs must be non-empty")
    if any(y not in (0, 1) for y in y_true):
        raise ValueError("y_true must contain only binary labels 0 (human) and 1 (AI)")


def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact AUROC via average ranks (handles ties properly)."""
    _validate_binary_inputs(y_true, y_score)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires both positive and negative samples")

    indexed = sorted(enumerate(y_score), key=lambda x: x[1])
    ranks = [0.0] * len(y_score)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    pos_rank_sum = sum(r for y, r in zip(y_true, ranks) if y == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Macro-averaged F1 across class 0 (Human) and class 1 (AI)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")

    f1s: List[float] = []
    for cls in (0, 1):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / 2.0


def calibrate_threshold_at_fpr(
    y_true: Sequence[int],
    y_score: Sequence[float],
    target_fpr: float = 0.01,
) -> float:
    """Find the lowest score threshold ``tau`` achieving FPR <= ``target_fpr`` on validation.

    Predictions are positive (AI) when ``score >= tau``.
    """
    _validate_binary_inputs(y_true, y_score)
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be in [0.0, 1.0]")

    neg_scores = sorted((s for y, s in zip(y_true, y_score) if y == 0), reverse=True)
    if not neg_scores:
        raise ValueError("No negative (human) samples available for FPR calibration")

    allowed_fp = int(math.floor(target_fpr * len(neg_scores)))
    if allowed_fp == 0:
        return neg_scores[0] + 1e-12
    if allowed_fp >= len(neg_scores):
        return min(y_score) - 1e-12

    # Score strictly above the (allowed_fp)-th highest negative score guarantees <= allowed_fp FPs
    cutoff = neg_scores[allowed_fp]
    upper = neg_scores[allowed_fp - 1]
    if upper > cutoff:
        return (upper + cutoff) / 2.0
    return cutoff + 1e-12


def evaluate_at_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    """Evaluate realized FPR, TPR, Macro-F1 at a fixed decision threshold ``tau``."""
    _validate_binary_inputs(y_true, y_score)
    y_pred = [1 if s >= threshold else 0 for s in y_score]

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    macro_f1 = compute_macro_f1(y_true, y_pred)

    return {
        "threshold": threshold,
        "tpr": tpr,
        "fpr": fpr,
        "macro_f1": macro_f1,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over ``n_bins`` uniform probability bins."""
    _validate_binary_inputs(y_true, y_prob)
    if any(not 0.0 <= p <= 1.0 for p in y_prob):
        raise ValueError("y_prob values must be probabilities in [0.0, 1.0]")

    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            idxs = [i for i, p in enumerate(y_prob) if lo <= p <= hi]
        else:
            idxs = [i for i, p in enumerate(y_prob) if lo <= p < hi]
        if not idxs:
            continue
        avg_conf = sum(y_prob[i] for i in idxs) / len(idxs)
        avg_acc = sum(y_true[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


def bootstrap_ci(
    y_true: Sequence[int],
    y_score: Sequence[float],
    metric_fn: Callable[[Sequence[int], Sequence[float]], float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return ``(point_estimate, ci_low, ci_high)`` via non-parametric bootstrap."""
    _validate_binary_inputs(y_true, y_score)
    point = metric_fn(y_true, y_score)
    rng = random.Random(seed)
    n = len(y_true)
    samples: List[float] = []

    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idxs]
        ys = [y_score[i] for i in idxs]
        if len(set(yt)) < 2:
            continue
        samples.append(metric_fn(yt, ys))

    if not samples:
        return point, point, point

    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(math.floor(alpha * len(samples))))
    hi_idx = min(len(samples) - 1, int(math.ceil((1.0 - alpha) * len(samples))) - 1)
    return point, samples[lo_idx], samples[hi_idx]


def mcnemar_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
) -> Dict[str, float]:
    """Continuity-corrected McNemar chi-square statistic for paired binary classifiers."""
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("All sequences must have equal length")

    # b: A correct, B wrong; c: A wrong, B correct
    b = sum(1 for y, a, pb in zip(y_true, pred_a, pred_b) if a == y and pb != y)
    c = sum(1 for y, a, pb in zip(y_true, pred_a, pred_b) if a != y and pb == y)

    if b + c == 0:
        return {"b": 0.0, "c": 0.0, "chi2": 0.0, "p_value": 1.0}

    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    # 1-df chi-square survival function: erfc(sqrt(chi2 / 2))
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b": float(b), "c": float(c), "chi2": chi2, "p_value": p_value}
