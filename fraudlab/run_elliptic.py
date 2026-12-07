"""Elliptic experiments: temporal split, tree models vs graph networks.

Train on time steps 1-34, test on 35-49, as in Weber et al. (2019). Every
model gets the same labelled training nodes; the GNNs also see the
unlabelled nodes and all edges (transductive), which is the standard setup.
The time step itself is never a feature.

    python -m fraudlab.run_elliptic --seeds 0 1 2 3 4 --nn-seeds 0 1 2
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import elliptic_masks, load_elliptic
from .graph import neighbour_features, train_node_classifier

OUT = "results/elliptic/scores"


def rf(seed):
    # 50 trees, 50 features per split: the setting Weber et al. report
    return RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=seed)


def xgb(seed):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
        tree_method="hist", n_jobs=2, random_state=seed,
    )


def lr(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


TABULAR = {"lr": lr, "rf": rf, "xgb": xgb}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--nn-seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="the networks take minutes per run on a CPU, so they get fewer seeds")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)

    g = load_elliptic(args.data)
    train, test = elliptic_masks(g)
    np.savez_compressed(f"{OUT}/labels.npz", y=g.y, step=g.step, train=train, test=test)

    feats = {"local": g.features("local"), "all": g.features("all")}
    ne = neighbour_features(g.x_local, g.edges)
    feats["all+nbr"] = np.hstack([feats["all"], ne])

    fit_nodes = g.step <= 34

    def standardise(x):
        # z-score with statistics from the training steps (labels not used),
        # clipped because some aggregated features have values past 250 sd
        mu, sd = x[fit_nodes].mean(0), x[fit_nodes].std(0) + 1e-6
        return np.clip((x - mu) / sd, -10, 10).astype(np.float32)

    def save(name, seed, prob):
        np.savez_compressed(f"{OUT}/{name}_s{seed}.npz", prob=prob.astype(np.float32))

    def done(name, seed):
        return os.path.exists(f"{OUT}/{name}_s{seed}.npz") and not args.force

    for seed in args.seeds:
        # tabular models on three feature sets
        for fs, x in feats.items():
            for mname, make in TABULAR.items():
                name = f"{mname}_{fs}"
                if done(name, seed):
                    continue
                t0 = time.time()
                clf = make(seed).fit(x[train], g.y[train])
                save(name, seed, clf.predict_proba(x)[:, 1])
                print(f"{name:16s} seed={seed} {time.time() - t0:6.1f}s", flush=True)

        # neural nets on local and all features
        if seed not in args.nn_seeds:
            continue
        for fs in ("local", "all"):
            x = standardise(feats[fs])
            for kind in ("mlp", "gcn", "sage"):
                name = f"{kind}_{fs}"
                if done(name, seed) and not (kind == "gcn" and fs == "all" and not done("rf_all+gcnemb", seed)):
                    continue
                t0 = time.time()
                prob, emb = train_node_classifier(kind, x, g.y, g.edges, train, fit_nodes, seed, epochs=args.epochs)
                save(name, seed, prob)
                print(f"{name:16s} seed={seed} {time.time() - t0:6.1f}s", flush=True)
                if kind == "gcn" and fs == "all":
                    # RF on features + GCN embeddings ("RF+EMB" in Weber et al.)
                    xe = np.hstack([feats["all"], emb])
                    clf = rf(seed).fit(xe[train], g.y[train])
                    save("rf_all+gcnemb", seed, clf.predict_proba(xe)[:, 1])


if __name__ == "__main__":
    main()
