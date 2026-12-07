"""A deployable scorer built from what the experiments found:

- XGBoost on the original class ratio (no resampling),
- Platt scaling fitted on the validation days so the output is a probability,
- flag a transaction when p * amount > admin cost (the Bayes rule), and
- per-transaction feature contributions from XGBoost's built-in TreeSHAP.

    python -m fraudlab.scorer            # trains and writes models/scorer/
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import CREDITCARD_FEATURE_NAMES, creditcard_features, load_creditcard, split_creditcard
from .metrics import ranking_metrics, savings

MODEL_DIR = "models/scorer"


class Scorer:
    def __init__(self, model_dir: str = MODEL_DIR):
        from xgboost import Booster

        self.booster = Booster()
        self.booster.load_model(os.path.join(model_dir, "xgb.json"))
        with open(os.path.join(model_dir, "meta.json")) as f:
            self.meta = json.load(f)

    def _calibrate(self, margin):
        a, b = self.meta["platt_a"], self.meta["platt_b"]
        return 1.0 / (1.0 + np.exp(-(a * margin + b)))

    def score(self, rows: list[dict], c_admin: float | None = None, top: int = 5) -> list[dict]:
        import pandas as pd
        from xgboost import DMatrix

        c_admin = self.meta["c_admin"] if c_admin is None else c_admin
        df = pd.DataFrame(rows)
        X = creditcard_features(df)
        dm = DMatrix(X, feature_names=CREDITCARD_FEATURE_NAMES)
        margin = self.booster.predict(dm, output_margin=True)
        contrib = self.booster.predict(dm, pred_contribs=True)[:, :-1]  # last column is the bias
        p = self._calibrate(margin)
        out = []
        for i in range(len(df)):
            order = np.argsort(-np.abs(contrib[i]))[:top]
            amount = float(df["Amount"].iloc[i])
            out.append({
                "fraud_probability": float(p[i]),
                "expected_loss_eur": round(float(p[i]) * amount, 4),
                "flag": bool(p[i] * amount > c_admin),
                "top_features": [
                    {"feature": CREDITCARD_FEATURE_NAMES[j], "contribution": round(float(contrib[i, j]), 4)}
                    for j in order
                ],
            })
        return out


def train(model_dir=MODEL_DIR, data=None, c_admin=10.0, seed=0):
    from sklearn.linear_model import LogisticRegression
    from xgboost import DMatrix

    from .models import make_model

    df = load_creditcard(data)
    tr, va, te = split_creditcard(df, "time")
    model = make_model("xgb", "none", seed)
    model.fit(tr.X, tr.y, eval_set=[(va.X, va.y)], verbose=False)
    booster = model.get_booster()
    booster.feature_names = CREDITCARD_FEATURE_NAMES

    def margin(X):
        return booster.predict(DMatrix(X, feature_names=CREDITCARD_FEATURE_NAMES), output_margin=True,
                               iteration_range=(0, model.best_iteration + 1))

    platt = LogisticRegression(C=1e4, max_iter=1000).fit(margin(va.X)[:, None], va.y)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])

    # keep only the trees early stopping chose
    booster = booster[: model.best_iteration + 1]
    os.makedirs(model_dir, exist_ok=True)
    booster.save_model(os.path.join(model_dir, "xgb.json"))

    p_test = 1 / (1 + np.exp(-(a * margin(te.X) + b)))
    report = ranking_metrics(te.y, p_test)
    report["savings_bayes"] = savings(te.y, p_test * te.amount > c_admin, te.amount, c_admin)
    meta = {"platt_a": a, "platt_b": b, "c_admin": c_admin, "n_trees": int(model.best_iteration + 1),
            "trained_on": "credit card, first 60% of transactions; Platt fitted on the next 20%",
            "test": {k: round(v, 4) for k, v in report.items()}}
    with open(os.path.join(model_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=MODEL_DIR)
    ap.add_argument("--c-admin", type=float, default=10.0)
    args = ap.parse_args()
    train(args.out, args.data, args.c_admin)
