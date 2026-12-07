"""Train every (model, imbalance strategy, seed) on the credit card data and
save validation and test scores. Metrics are computed afterwards by
fraudlab.analyze_creditcard, so changing a metric never needs a retrain.

    python -m fraudlab.run_creditcard --split time --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import models as M
from .data import load_creditcard, split_creditcard

OUT = "results/creditcard/scores"


def run_one(model, strategy, seed, tr, va, te):
    if model == "iforest":
        return M.isolation_forest_scores(tr.X, va.X, seed), M.isolation_forest_scores(tr.X, te.X, seed), None
    if model == "ae":
        # train once, score both sets
        both = np.vstack([va.X, te.X])
        s = M.autoencoder_scores(tr.X, tr.y, both, seed)
        return s[: len(va.X)], s[len(va.X) :], None
    clf, beta = M.fit_supervised(model, strategy, tr.X, tr.y, va.X, va.y, seed)
    return M.predict_proba(clf, va.X), M.predict_proba(clf, te.X), beta


def save_labels(split, seed, va, te):
    """Labels and amounts, so the analysis never needs the raw CSV. The time
    split is the same for every seed and is stored once as seed 0."""
    path = f"{OUT}/{split}_labels_s{seed if split == 'random' else 0}.npz"
    if not os.path.exists(path):
        np.savez_compressed(path, y_val=va.y, y_test=te.y, amount_val=va.amount,
                            amount_test=te.amount, time_test=te.time)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--split", default="time", choices=["time", "random"])
    ap.add_argument("--models", nargs="+", default=["lr", "rf", "xgb"])
    ap.add_argument("--strategies", nargs="+", default=list(M.STRATEGIES))
    ap.add_argument("--unsupervised", action="store_true", help="also run isolation forest and the autoencoder")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(OUT, exist_ok=True)
    df = load_creditcard(args.data)

    jobs = [(m, s) for m in args.models for s in args.strategies]
    if args.unsupervised:
        jobs += [("iforest", "none"), ("ae", "none")]

    for seed in args.seeds:
        # the random split changes with the seed, the time split does not
        tr, va, te = split_creditcard(df, args.split, seed=seed)
        save_labels(args.split, seed, va, te)
        for model, strategy in jobs:
            path = f"{OUT}/{args.split}_{model}_{strategy}_s{seed}.npz"
            if os.path.exists(path) and not args.force:
                continue
            t0 = time.time()
            s_val, s_test, beta = run_one(model, strategy, seed, tr, va, te)
            np.savez_compressed(
                path,
                val=s_val.astype(np.float64),
                test=s_test.astype(np.float64),
                beta=np.nan if beta is None else beta,
            )
            print(f"{args.split:6s} {model:7s} {strategy:6s} seed={seed}  {time.time() - t0:6.1f}s", flush=True)

    with open(f"{OUT}/../split_{args.split}.json", "w") as f:
        json.dump(
            {k: {"n": int(len(s.y)), "fraud": int(s.y.sum()), "fraud_eur": round(float(s.amount[s.y == 1].sum()), 2)}
             for k, s in zip(["train", "val", "test"], (tr, va, te))},
            f, indent=2,
        )


if __name__ == "__main__":
    main()
