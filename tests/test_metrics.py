import numpy as np
import pytest

from fraudlab import metrics as mt
from fraudlab.models import correct_undersampled, undersample


def test_ranking_metrics_perfect_and_k():
    y = np.array([0, 0, 1, 0, 1, 0])
    s = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.0])
    r = mt.ranking_metrics(y, s, k=2)
    assert r["auprc"] == pytest.approx(1.0)
    assert r["roc_auc"] == pytest.approx(1.0)
    assert r["precision@2"] == 1.0
    assert r["recall@2"] == 1.0


def test_ece_zero_for_calibrated_bins():
    rng = np.random.default_rng(0)
    p = np.repeat([0.01, 0.1, 0.5], 20000)
    y = rng.random(len(p)) < p
    assert mt.ece(y, p, bins=3) < 0.01
    assert mt.ece(y, np.clip(p * 3, 0, 1), bins=3) > 0.1


def test_cost_and_savings():
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 50.0, 20.0, 5.0])
    # flag nothing: lose both frauds
    assert mt.total_cost(y, np.zeros(4), amount, 10) == 150
    assert mt.savings(y, np.zeros(4), amount, 10) == 0
    # flag the first fraud and one legit: lose 50, pay 2 reviews
    flag = np.array([1, 0, 1, 0])
    assert mt.total_cost(y, flag, amount, 10) == 70
    assert mt.savings(y, flag, amount, 10) == pytest.approx(1 - 70 / 150)


def test_bayes_rule():
    p = np.array([0.5, 0.01, 0.2])
    amount = np.array([10.0, 5000.0, 10.0])
    # 5 > 3, 50 > 3, 2 < 3
    assert mt.bayes_flags(p, amount, 3.0).tolist() == [True, True, False]


def test_cost_optimal_threshold_separates_clean_data():
    y = np.r_[np.zeros(990), np.ones(10)]
    s = np.r_[np.linspace(0, 0.4, 990), np.linspace(0.6, 1, 10)]
    amount = np.full(1000, 100.0)
    t = mt.cost_optimal_threshold(y, s, amount, 5)
    assert 0.4 < t <= 0.6
    assert mt.savings(y, s >= t, amount, 5) == pytest.approx(1 - 50 / 1000)


def test_undersample_ratio_and_beta():
    y = np.r_[np.zeros(1000, int), np.ones(10, int)]
    X = np.arange(len(y))[:, None].astype(float)
    Xs, ys, beta = undersample(X, y, ratio=3, seed=1)
    assert ys.sum() == 10 and (ys == 0).sum() == 30
    assert beta == pytest.approx(0.03)


def test_undersampling_correction_recovers_prior():
    # a perfectly calibrated model on 1:1 data predicts 0.5 for an average point;
    # with beta = n_pos/n_neg that maps back to the base rate
    base = 0.002
    beta = base / (1 - base)
    assert correct_undersampled(0.5, beta) == pytest.approx(base, rel=1e-6)
    assert correct_undersampled(1.0, beta) == pytest.approx(1.0)
    assert correct_undersampled(0.0, beta) == 0.0


def test_paired_bootstrap_sees_a_real_gap_and_no_gap():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(3000, int), np.ones(60, int)]
    good = y * 2.0 + rng.normal(size=len(y))
    bad = y * 0.5 + rng.normal(size=len(y))
    d, lo, hi = mt.paired_bootstrap_auprc(y, [bad], [good], n_boot=200)
    assert d > 0 and lo > 0
    d, lo, hi = mt.paired_bootstrap_auprc(y, [good], [good], n_boot=50)
    assert d == 0 and lo == 0 and hi == 0
