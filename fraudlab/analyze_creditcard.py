"""Tables and figures for the credit card study, from the saved scores.

    python -m fraudlab.analyze_creditcard
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from . import metrics as mt
from .models import correct_undersampled, platt

SCORES = "results/creditcard/scores"
OUT = "results/creditcard"
FIG = "figures"
C_ADMIN = 10.0   # euros per manual review; see the README for why 10
K = 100          # analyst queue size for precision/recall@k

NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
         "iforest": "Isolation forest", "ae": "Autoencoder"}


def load_runs(split):
    runs = defaultdict(list)
    for path in sorted(glob.glob(f"{SCORES}/{split}_*_s*.npz")):
        m = re.match(rf".*/{split}_(\w+?)_(none|weight|under|smote)_s(\d+)\.npz", path)
        if m:
            d = np.load(path)
            runs[(m[1], m[2])].append((int(m[3]), d["val"], d["test"], float(d["beta"])))
    return runs


def labels(split, seed):
    return np.load(f"{SCORES}/{split}_labels_s{seed if split == 'random' else 0}.npz")


def calibrated(strategy, beta, s_val, y_val, s_test, model):
    """Probability estimate for the test set after the cheapest sensible fix."""
    if model in ("iforest", "ae"):
        return None
    if strategy == "under":
        return correct_undersampled(s_test, beta)
    return platt(s_val, y_val, s_test)


def evaluate_time_split():
    runs = load_runs("time")
    L = labels("time", 0)
    yv, yt, av, at = L["y_val"], L["y_test"], L["amount_val"], L["amount_test"]
    rows = []
    for (model, strategy), items in runs.items():
        for seed, sv, st, beta in items:
            r = {"model": model, "strategy": strategy, "seed": seed}
            r.update(mt.ranking_metrics(yt, st, k=K))
            supervised = model not in ("iforest", "ae")
            if supervised:
                r["brier"] = mt.brier(yt, st)
                r["ece"] = mt.ece(yt, st)
                pc = calibrated(strategy, beta, sv, yv, st, model)
                r["ece_cal"] = mt.ece(yt, pc)
                r["brier_cal"] = mt.brier(yt, pc)
                r["savings_t05"] = mt.savings(yt, st >= 0.5, at, C_ADMIN)
                r["f1_t05"] = mt.label_metrics(yt, st >= 0.5)["f1"]
                r["savings_bayes_raw"] = mt.savings(yt, mt.bayes_flags(st, at, C_ADMIN), at, C_ADMIN)
                r["savings_bayes_cal"] = mt.savings(yt, mt.bayes_flags(pc, at, C_ADMIN), at, C_ADMIN)
            t_val = mt.cost_optimal_threshold(yv, sv, av, C_ADMIN)
            r["savings_valthr"] = mt.savings(yt, st >= t_val, at, C_ADMIN)
            r["alerts_valthr"] = int((st >= t_val).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def evaluate_random_split():
    rows = []
    for (model, strategy), items in load_runs("random").items():
        for seed, _, st, _ in items:
            L = labels("random", seed)
            r = {"model": model, "strategy": strategy, "seed": seed, "split": "random"}
            r.update(mt.ranking_metrics(L["y_test"], st, k=K))
            rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_table(n_boot=500):
    """AUPRC change from each imbalance strategy relative to no resampling, same model."""
    runs = load_runs("time")
    yt = labels("time", 0)["y_test"]
    rows = []
    for model in ("lr", "rf", "xgb"):
        base = [st for _, _, st, _ in sorted(runs[(model, "none")], key=lambda r: r[0])]
        for strategy in ("weight", "under", "smote"):
            other = [st for _, _, st, _ in sorted(runs[(model, strategy)], key=lambda r: r[0])]
            d, lo, hi = mt.paired_bootstrap_auprc(yt, base, other, n_boot=n_boot)
            rows.append({"model": model, "strategy": strategy, "delta_auprc": d, "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/bootstrap_vs_none.csv", index=False)
    lines = ["| model | strategy | AUPRC change vs. none | 95% bootstrap interval |", "|---|---|---|---|"]
    for _, r in out.iterrows():
        lines.append(f"| {NAMES[r['model']]} | {r['strategy']} | {r['delta_auprc']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] |")
    return ["## Does the imbalance strategy change AUPRC? (paired bootstrap over test transactions, mean of 5 seeds)", "", *lines, ""]


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def write_tables(df, dr):
    order = {"none": 0, "weight": 1, "under": 2, "smote": 3}
    df = df.copy()
    df["o"] = df["strategy"].map(order)
    df["mo"] = df["model"].map({"lr": 0, "rf": 1, "xgb": 2, "iforest": 3, "ae": 4})
    agg = df.groupby(["mo", "model", "o", "strategy"]).agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    agg = agg.sort_values(["mo", "o"])
    agg.drop(columns=[c for c in agg.columns if c.startswith(("seed", "mo", "o_"))] + ["o"], errors="ignore") \
        .to_csv(f"{OUT}/summary_time.csv", index=False)

    lines = ["| model | imbalance | AUPRC | ROC-AUC | P@100 | R@100 | ECE raw | ECE calibrated |", "|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        sup = not np.isnan(r.get("ece_mean", np.nan))
        lines.append(
            f"| {NAMES[r['model']]} | {r['strategy']} | {fmt(r['auprc_mean'], r['auprc_std'])} | "
            f"{r['roc_auc_mean']:.3f} | {r['precision@100_mean']:.2f} | {r['recall@100_mean']:.2f} | "
            + (f"{r['ece_mean']:.4f} | {r['ece_cal_mean']:.4f} |" if sup else "- | - |")
        )
    md = ["## Credit card, chronological split, test set (last 20% of transactions)", "", *lines, ""]

    lines = ["| model | imbalance | F1 @0.5 | savings @0.5 | savings, val-tuned threshold | savings, Bayes rule raw p | savings, Bayes rule calibrated p |",
             "|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        if np.isnan(r.get("savings_t05_mean", np.nan)):
            lines.append(f"| {NAMES[r['model']]} | {r['strategy']} | - | - | {r['savings_valthr_mean']:.3f} | - | - |")
            continue
        lines.append(
            f"| {NAMES[r['model']]} | {r['strategy']} | {r['f1_t05_mean']:.3f} | {r['savings_t05_mean']:.3f} | "
            f"{fmt(r['savings_valthr_mean'], r['savings_valthr_std'])} | {r['savings_bayes_raw_mean']:.3f} | "
            f"{fmt(r['savings_bayes_cal_mean'], r['savings_bayes_cal_std'])} |"
        )
    md += [f"## Money saved on the test set (admin cost {C_ADMIN:.0f} EUR per alert)", "", *lines, ""]

    if len(dr):
        t = df[df.strategy == "none"].groupby("model")["auprc"].agg(["mean", "std"])
        r = dr.groupby("model")["auprc"].agg(["mean", "std"])
        lines = ["| model | AUPRC, random split | AUPRC, chronological split |", "|---|---|---|"]
        for m in ["lr", "rf", "xgb"]:
            if m in r.index and m in t.index:
                lines.append(f"| {NAMES[m]} | {fmt(r.loc[m, 'mean'], r.loc[m, 'std'])} | {fmt(t.loc[m, 'mean'], t.loc[m, 'std'])} |")
        md += ["## Random vs chronological split (no resampling)", "", *lines, ""]

    md += bootstrap_table()

    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    return agg


def figures(df):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    L = labels("time", 0)
    yv, yt, av, at = L["y_val"], L["y_test"], L["amount_val"], L["amount_test"]
    runs = load_runs("time")

    def seed0(model, strategy):
        for seed, sv, st, beta in runs[(model, strategy)]:
            if seed == 0:
                return sv, st, beta

    # 1. precision-recall curves
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for (m, s), c in [(("xgb", "none"), "C0"), (("rf", "none"), "C2"), (("lr", "none"), "C1"),
                      (("xgb", "smote"), "C3"), (("iforest", "none"), "C7"), (("ae", "none"), "C5")]:
        _, st, _ = seed0(m, s)
        p, r, _ = precision_recall_curve(yt, st)
        ap = mt.ranking_metrics(yt, st)["auprc"]
        ax.plot(r, p, color=c, lw=1.4, label=f"{NAMES[m]}{'' if s == 'none' else ' + ' + s.upper()} ({ap:.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Test set, seed 0 (AUPRC in brackets)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/cc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. reliability diagram, equal-mass bins on a log scale
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, title, calib in [(axes[0], "raw model output", False), (axes[1], "after correction / Platt on val", True)]:
        for s, c in [("none", "C0"), ("weight", "C1"), ("under", "C2"), ("smote", "C3")]:
            sv, st, beta = seed0("xgb", s)
            p = calibrated(s, beta, sv, yv, st, "xgb") if calib else st
            order = np.argsort(p)
            bins = np.array_split(order, 15)
            px = [p[b].mean() for b in bins]
            py = [yt[b].mean() for b in bins]
            ax.plot(px, py, "o-", color=c, ms=3, lw=1.2, label=f"XGBoost {s} (ECE {mt.ece(yt, p):.4f})")
        lim = [1e-6, 1]
        ax.plot(lim, lim, "k:", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-4)
        ax.set_xlim(1e-6, 1)
        ax.set_xlabel("mean predicted probability")
        ax.set_title(title)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    axes[0].set_ylabel("observed fraud rate")
    fig.tight_layout()
    fig.savefig(f"{FIG}/cc_reliability.png", dpi=150)
    plt.close(fig)

    # 3. savings vs admin cost
    costs = np.array([1, 2, 5, 10, 20, 50, 100], dtype=float)
    fig, ax = plt.subplots(figsize=(5.4, 4))
    for (m, s), c, ls in [(("xgb", "none"), "C0", "-"), (("xgb", "under"), "C2", "-"), (("xgb", "smote"), "C3", "-")]:
        sv, st, beta = seed0(m, s)
        pc = calibrated(s, beta, sv, yv, st, m)
        bay = [mt.savings(yt, mt.bayes_flags(pc, at, c_), at, c_) for c_ in costs]
        thr = [mt.savings(yt, st >= mt.cost_optimal_threshold(yv, sv, av, c_), at, c_) for c_ in costs]
        ax.plot(costs, bay, ls, color=c, marker="o", ms=3, label=f"{s}: Bayes rule, calibrated p")
        ax.plot(costs, thr, "--", color=c, marker="s", ms=3, label=f"{s}: one threshold tuned on val")
    ax.set_xscale("log")
    ax.set_xlabel("admin cost per alert (EUR)")
    ax.set_ylabel("savings vs. no model")
    ax.set_title("XGBoost, test set, seed 0")
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/cc_savings_vs_cost.png", dpi=150)
    plt.close(fig)


def main():
    df = evaluate_time_split()
    dr = evaluate_random_split() if glob.glob(f"{SCORES}/random_*") else pd.DataFrame()
    df.to_csv(f"{OUT}/per_seed_time.csv", index=False)
    if len(dr):
        dr.to_csv(f"{OUT}/per_seed_random.csv", index=False)
    write_tables(df, dr)
    figures(df)
    with open(f"{OUT}/split_time.json") as f:
        print(json.dumps(json.load(f)))


if __name__ == "__main__":
    main()
