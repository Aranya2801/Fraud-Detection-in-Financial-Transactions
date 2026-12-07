import json
import os

import numpy as np
import pandas as pd
import pytest

from fraudlab.data import CREDITCARD_FEATURE_NAMES, creditcard_features, split_creditcard
from fraudlab.models import fit_supervised

ROOT = os.path.dirname(os.path.dirname(__file__))


def fake_creditcard(n=3000, frauds=30, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"V{i}": rng.normal(size=n) for i in range(1, 29)})
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.exponential(80, n).round(2)
    y = np.zeros(n, int)
    y[rng.choice(n, frauds, replace=False)] = 1
    df["V14"] -= 4 * y
    df["Class"] = y
    return df


def test_features_shape_and_hour():
    df = fake_creditcard()
    X = creditcard_features(df)
    assert X.shape == (len(df), len(CREDITCARD_FEATURE_NAMES))
    # 6 hours in gives hour_sin = 1
    one = pd.DataFrame([{**{f"V{i}": 0.0 for i in range(1, 29)}, "Time": 6 * 3600, "Amount": 0.0}])
    assert creditcard_features(one)[0, -2] == pytest.approx(1.0, abs=1e-6)


def test_time_split_is_ordered_and_disjoint():
    df = fake_creditcard()
    tr, va, te = split_creditcard(df, "time")
    assert len(tr.y) + len(va.y) + len(te.y) == len(df)
    assert tr.time.max() <= va.time.min() and va.time.max() <= te.time.min()


def test_random_split_keeps_fraud_rate():
    df = fake_creditcard(n=10000, frauds=100)
    tr, va, te = split_creditcard(df, "random", seed=3)
    for s in (tr, va, te):
        assert abs(s.y.mean() - 0.01) < 0.003


@pytest.mark.parametrize("model", ["lr", "xgb"])
@pytest.mark.parametrize("strategy", ["none", "weight", "under", "smote"])
def test_every_model_strategy_trains(model, strategy):
    df = fake_creditcard()
    tr, va, te = split_creditcard(df, "time")
    clf, beta = fit_supervised(model, strategy, tr.X, tr.y, va.X, va.y, seed=0)
    p = clf.predict_proba(te.X)[:, 1]
    assert p.shape == te.y.shape and np.all((p >= 0) & (p <= 1))
    assert (beta is not None) == (strategy == "under")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "models/scorer/xgb.json")), reason="no trained scorer")
def test_api_scores_example():
    from fastapi.testclient import TestClient

    from fraudlab.serve import app

    with open(os.path.join(ROOT, "examples/transaction.json")) as f:
        payload = json.load(f)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score", json=payload)
    assert r.status_code == 200
    fraud, legit = r.json()["results"]
    assert fraud["flag"] and not legit["flag"]
    assert fraud["fraud_probability"] > 0.5 > legit["fraud_probability"]
    assert len(fraud["top_features"]) == 5

    bad = {"transactions": [{**payload["transactions"][0], "Amount": -1}]}
    assert client.post("/score", json=bad).status_code == 422
