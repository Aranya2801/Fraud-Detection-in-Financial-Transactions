"""Tabular models and the ways of dealing with class imbalance that get compared."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

STRATEGIES = ("none", "weight", "under", "smote")


# ------------------------------------------------------------------ resampling

def undersample(X, y, ratio: float = 1.0, seed: int = 0):
    """Keep every positive and `ratio` negatives per positive.

    Returns the resampled data and beta, the fraction of negatives kept,
    which is what the probability correction needs.
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_keep = min(len(neg), int(round(ratio * len(pos))))
    keep = rng.choice(neg, size=n_keep, replace=False)
    idx = np.sort(np.concatenate([pos, keep]))
    return X[idx], y[idx], n_keep / len(neg)


def correct_undersampled(p, beta: float):
    """Undo the prior shift caused by undersampling (Dal Pozzolo et al., 2015).

    A model trained on data where negatives were kept with probability beta
    outputs p_s; the probability under the original class ratio is
        beta * p_s / (beta * p_s - p_s + 1).
    """
    p = np.asarray(p, dtype=float)
    return beta * p / (beta * p - p + 1.0)


def smote(X, y, seed: int = 0):
    from imblearn.over_sampling import SMOTE

    return SMOTE(k_neighbors=5, random_state=seed).fit_resample(X, y)


# ---------------------------------------------------------------- supervised

def make_model(name: str, strategy: str, seed: int, pos_weight: float = 1.0):
    weighted = strategy == "weight"
    if name == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced" if weighted else None),
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=100,
            scale_pos_weight=pos_weight if weighted else 1.0,
            n_jobs=2,
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}")


def fit_supervised(name, strategy, Xtr, ytr, Xva, yva, seed):
    """Fit one (model, strategy) pair. Returns (model, beta) where beta is set
    only for undersampling."""
    beta = None
    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    X, y = Xtr, ytr
    if strategy == "under":
        X, y, beta = undersample(Xtr, ytr, ratio=1.0, seed=seed)
    elif strategy == "smote":
        X, y = smote(Xtr, ytr, seed=seed)
    elif strategy not in ("none", "weight"):
        raise ValueError(strategy)

    model = make_model(name, strategy, seed, pos_weight)
    if name == "xgb":
        # early stopping looks at validation AUPRC, the test set is never touched
        model.fit(X, y, eval_set=[(Xva, yva)], verbose=False)
    else:
        model.fit(X, y)
    return model, beta


def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]


# -------------------------------------------------------------- unsupervised

def isolation_forest_scores(Xtr, Xte, seed):
    iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=-1).fit(Xtr)
    return -iso.score_samples(Xte)


class Autoencoder(nn.Module):
    def __init__(self, d: int, hidden=(24, 12, 6)):
        super().__init__()
        enc, dec = [], []
        dims = (d, *hidden)
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ELU()]
        enc.pop()  # no activation on the bottleneck
        rdims = dims[::-1]
        for a, b in zip(rdims[:-1], rdims[1:]):
            dec += [nn.Linear(a, b), nn.ELU()]
        dec.pop()
        self.enc = nn.Sequential(*enc)
        self.dec = nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


def autoencoder_scores(Xtr, ytr, Xte, seed, epochs=30, batch=512, lr=1e-3):
    """Train on legitimate training transactions only, score by reconstruction error.

    Labels are used for nothing except dropping the training frauds, which is
    the usual "novelty detection" setup.
    """
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(Xtr[ytr == 0])
    xtr = torch.tensor(scaler.transform(Xtr[ytr == 0]), dtype=torch.float32)
    xte = torch.tensor(scaler.transform(Xte), dtype=torch.float32)
    model = Autoencoder(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), batch):
            xb = xtr[perm[i : i + batch]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return ((model(xte) - xte) ** 2).mean(dim=1).numpy()


# --------------------------------------------------------------- calibration

def platt(score_val, y_val, score_test):
    """Fit a 1-d logistic regression on validation scores (as logits)."""
    def logit(s):
        s = np.clip(np.asarray(s, dtype=float), 1e-7, 1 - 1e-7)
        return np.log(s / (1 - s))[:, None]

    lr = LogisticRegression(C=1e4, max_iter=1000).fit(logit(score_val), y_val)
    return lr.predict_proba(logit(score_test))[:, 1]
