"""Loading and splitting for the two datasets.

Credit card (ULB / Worldline, Kaggle "mlg-ulb/creditcardfraud"):
    284,807 card transactions over two days in September 2013, 492 frauds.
    V1..V28 are PCA components, Amount is in euros, Time is seconds since
    the first transaction.

Elliptic (Kaggle "ellipticco/elliptic-data-set"):
    203,769 Bitcoin transactions, 234,355 payment-flow edges, 49 time steps
    about two weeks apart. 4,545 illicit, 42,019 licit, the rest unlabelled.
    Column 1 is the time step, the next 93 are "local" features of the
    transaction itself and the last 72 are aggregates over 1-hop neighbours
    that Elliptic computed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("FRAUDLAB_DATA", "data")

CREDITCARD_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


# ---------------------------------------------------------------- credit card

@dataclass
class Split:
    X: np.ndarray
    y: np.ndarray
    amount: np.ndarray
    time: np.ndarray


def load_creditcard(path: str | None = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "creditcard.csv")
    df = pd.read_csv(path)
    # rows are already in time order in the Kaggle file, but don't rely on it
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def creditcard_features(df: pd.DataFrame) -> np.ndarray:
    """V1..V28, log amount, and hour of day on the unit circle.

    Raw Time is dropped. It only counts seconds from the start of the
    recording, so a model trained on day one would see values it has never
    seen on day two.
    """
    hour = (df["Time"].to_numpy() / 3600.0) % 24
    cols = [df[f"V{i}"].to_numpy() for i in range(1, 29)]
    cols.append(np.log1p(df["Amount"].to_numpy()))
    cols.append(np.sin(2 * np.pi * hour / 24))
    cols.append(np.cos(2 * np.pi * hour / 24))
    return np.column_stack(cols).astype(np.float32)


CREDITCARD_FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]


def _make_split(df: pd.DataFrame, idx: np.ndarray) -> Split:
    sub = df.iloc[idx]
    return Split(
        X=creditcard_features(sub),
        y=sub["Class"].to_numpy().astype(np.int64),
        amount=sub["Amount"].to_numpy().astype(np.float64),
        time=sub["Time"].to_numpy().astype(np.float64),
    )


def split_creditcard(df: pd.DataFrame, how: str = "time", fracs=(0.6, 0.2, 0.2), seed: int = 0):
    """Return (train, val, test).

    how="time":   first 60% of transactions / next 20% / last 20%.
    how="random": stratified shuffle with the same proportions. Only used to
                  show how much a random split flatters the numbers.
    """
    n = len(df)
    a = int(fracs[0] * n)
    b = int((fracs[0] + fracs[1]) * n)
    if how == "time":
        order = np.arange(n)
    elif how == "random":
        rng = np.random.default_rng(seed)
        y = df["Class"].to_numpy()
        # shuffle each class separately, then interleave so every slice keeps the fraud rate
        pos = rng.permutation(np.flatnonzero(y == 1))
        neg = rng.permutation(np.flatnonzero(y == 0))
        key = np.empty(n)
        key[pos] = (np.arange(len(pos)) + rng.random(len(pos))) / len(pos)
        key[neg] = (np.arange(len(neg)) + rng.random(len(neg))) / len(neg)
        order = np.argsort(key, kind="stable")
    else:
        raise ValueError(f"unknown split {how!r}")
    return _make_split(df, order[:a]), _make_split(df, order[a:b]), _make_split(df, order[b:])


# ------------------------------------------------------------------- elliptic

@dataclass
class EllipticGraph:
    x_local: np.ndarray        # (n, 93)
    x_agg: np.ndarray          # (n, 72)
    y: np.ndarray              # 1 illicit, 0 licit, -1 unknown
    step: np.ndarray           # 1..49
    edges: np.ndarray          # (2, m) node indices, directed as in the file
    tx_id: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.y)

    def features(self, which: str) -> np.ndarray:
        if which == "local":
            return self.x_local
        if which == "all":
            return np.hstack([self.x_local, self.x_agg])
        raise ValueError(which)


def load_elliptic(root: str | None = None) -> EllipticGraph:
    root = root or os.path.join(DATA_DIR, "elliptic")
    feats = pd.read_csv(os.path.join(root, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(os.path.join(root, "elliptic_txs_classes.csv"))
    edges = pd.read_csv(os.path.join(root, "elliptic_txs_edgelist.csv"))

    tx = feats[0].to_numpy()
    step = feats[1].to_numpy().astype(np.int64)
    values = feats.iloc[:, 2:].to_numpy(dtype=np.float32)

    label_map = {"1": 1, "2": 0, "unknown": -1}
    lab = classes.set_index("txId")["class"].astype(str).map(label_map)
    y = lab.reindex(tx).to_numpy().astype(np.int64)

    pos = pd.Series(np.arange(len(tx)), index=tx)
    src = pos.reindex(edges["txId1"].to_numpy()).to_numpy()
    dst = pos.reindex(edges["txId2"].to_numpy()).to_numpy()

    return EllipticGraph(
        x_local=values[:, :93],
        x_agg=values[:, 93:],
        y=y,
        step=step,
        edges=np.vstack([src, dst]).astype(np.int64),
        tx_id=tx,
    )


def elliptic_masks(g: EllipticGraph, train_until: int = 34):
    """Temporal split from Weber et al. (2019): train on steps 1-34, test on 35-49."""
    labelled = g.y >= 0
    train = labelled & (g.step <= train_until)
    test = labelled & (g.step > train_until)
    return train, test
