"""Metrics. Accuracy and ROC-AUC say very little at a 0.1-0.2% fraud rate,
so most of what is reported here is ranking quality on the positive class
(average precision), what an analyst queue of fixed size would catch, and
money.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def ranking_metrics(y, score, k=100) -> dict:
    y = np.asarray(y)
    score = np.asarray(score)
    top = np.argsort(-score, kind="stable")[:k]
    hits = int(y[top].sum())
    return {
        "auprc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        f"precision@{k}": hits / k,
        f"recall@{k}": hits / max(int(y.sum()), 1),
    }


def label_metrics(y, pred) -> dict:
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins.

    Equal-width bins put nearly every transaction in the first bin when the
    base rate is 0.1%, which hides exactly the miscalibration we care about.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return float(total / len(p))


# ------------------------------------------------------------------ cost model
#
# Example-dependent costs in the style of Bahnsen et al. (2014):
#   missed fraud (FN)         -> lose the transaction amount
#   any alert (TP or FP)      -> fixed admin cost of a review, c_admin
#   correct pass (TN)         -> 0
# "Savings" compares against doing nothing, where every fraud is lost.

def total_cost(y, flag, amount, c_admin: float) -> float:
    y = np.asarray(y).astype(bool)
    flag = np.asarray(flag).astype(bool)
    amount = np.asarray(amount, dtype=float)
    return float(amount[y & ~flag].sum() + c_admin * flag.sum())


def savings(y, flag, amount, c_admin: float) -> float:
    base = float(np.asarray(amount, dtype=float)[np.asarray(y).astype(bool)].sum())
    if base == 0:
        return 0.0
    return 1.0 - total_cost(y, flag, amount, c_admin) / base


def bayes_flags(p, amount, c_admin: float) -> np.ndarray:
    """Flag when the expected loss of letting it through exceeds the review cost.

    p * amount > c_admin. Only makes sense if p is a calibrated probability,
    which is the point of the calibration experiment.
    """
    return np.asarray(p) * np.asarray(amount) > c_admin


def cost_optimal_threshold(y, score, amount, c_admin: float) -> float:
    """Single score threshold that minimises cost on the data given (use val)."""
    score = np.asarray(score)
    cands = np.unique(np.quantile(score, np.linspace(0.9, 1.0, 400)))
    costs = [total_cost(y, score >= t, amount, c_admin) for t in cands]
    return float(cands[int(np.argmin(costs))])


def f1_optimal_threshold(y, score) -> float:
    score = np.asarray(score)
    cands = np.unique(np.quantile(score, np.linspace(0.95, 1.0, 400)))
    f1s = [f1_score(y, score >= t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def paired_bootstrap_auprc(y, scores_a, scores_b, n_boot: int = 500, seed: int = 0):
    """Bootstrap the test transactions and recompute mean AUPRC (over seeds)
    for two configurations on the same resample. Returns the observed
    difference b - a and a 95% interval.

    With 75 frauds in the test window, AUPRC moves by several points from
    which frauds happen to land in the sample, so differences between
    strategies need this before they mean anything.
    """
    y = np.asarray(y)
    a = np.asarray(scores_a)  # (n_seeds, n)
    b = np.asarray(scores_b)
    rng = np.random.default_rng(seed)

    def diff(idx):
        yy = y[idx]
        return (np.mean([average_precision_score(yy, s[idx]) for s in b])
                - np.mean([average_precision_score(yy, s[idx]) for s in a]))

    observed = diff(np.arange(len(y)))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(n_boot):
        # resample frauds and legit separately so every replicate has the same fraud count
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(diff(idx))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(observed), float(lo), float(hi)
