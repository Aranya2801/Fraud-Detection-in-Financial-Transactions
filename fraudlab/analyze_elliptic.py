"""Tables and figures for the Elliptic study.

    python -m fraudlab.analyze_elliptic
"""

from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from . import metrics as mt

SCORES = "results/elliptic/scores"
OUT = "results/elliptic"
FIG = "figures"
SHUTDOWN = 43  # dark market closure reported by Weber et al. (2019)

MODEL_NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
               "mlp": "MLP", "gcn": "GCN", "sage": "GraphSAGE"}
FEAT_NAMES = {"local": "local (93)", "all": "all (165)", "all+nbr": "all + neighbour agg. (352)",
              "all+gcnemb": "all + GCN embedding (265)"}

# Table 1 of Weber et al. (2019), illicit class on steps 35-49
WEBER = {("lr", "all"): 0.481, ("lr", "local"): 0.457, ("rf", "all"): 0.788, ("rf", "local"): 0.694,
         ("mlp", "all"): 0.653, ("mlp", "local"): 0.649, ("gcn", "all"): 0.628, ("rf", "all+gcnemb"): 0.796}


def load():
    lab = np.load(f"{SCORES}/labels.npz")
    runs = defaultdict(dict)
    for path in glob.glob(f"{SCORES}/*_s*.npz"):
        m = re.match(r".*/(\w+?)_(local|all\+nbr|all\+gcnemb|all)_s(\d+)\.npz", path)
        if m:
            runs[(m[1], m[2])][int(m[3])] = np.load(path)["prob"]
    return lab, runs


def summarize(lab, runs):
    y, test, step = lab["y"], lab["test"], lab["step"]
    before = test & (step < SHUTDOWN)
    after = test & (step >= SHUTDOWN)
    rows = []
    for (model, fs), seeds in runs.items():
        for seed, p in seeds.items():
            pred = p >= 0.5
            r = {"model": model, "features": fs, "seed": seed}
            r.update(mt.label_metrics(y[test], pred[test]))
            r["auprc"] = mt.ranking_metrics(y[test], p[test])["auprc"]
            r["f1_before"] = mt.label_metrics(y[before], pred[before])["f1"]
            r["f1_after"] = mt.label_metrics(y[after], pred[after])["f1"]
            r["recall_after"] = mt.label_metrics(y[after], pred[after])["recall"]
            rows.append(r)
    return pd.DataFrame(rows)


def write_table(df):
    agg = df.groupby(["model", "features"]).agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = df.groupby(["model", "features"]).size().values
    morder = {k: i for i, k in enumerate(MODEL_NAMES)}
    forder = {k: i for i, k in enumerate(FEAT_NAMES)}
    agg = agg.sort_values(["features", "model"], key=lambda s: s.map(forder if s.name == "features" else morder))
    agg.drop(columns=[c for c in agg.columns if c.startswith("seed")]).to_csv(f"{OUT}/summary.csv", index=False)

    lines = ["| features | model | precision | recall | F1 | AUPRC | F1 steps 35-42 | F1 steps 43-49 | Weber et al. F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        w = WEBER.get((r["model"], r["features"]))
        lines.append(
            f"| {FEAT_NAMES[r['features']]} | {MODEL_NAMES[r['model']]} | {r['precision_mean']:.3f} | {r['recall_mean']:.3f} | "
            f"{r['f1_mean']:.3f} ± {r['f1_std']:.3f} | {r['auprc_mean']:.3f} | {r['f1_before_mean']:.3f} | "
            f"{r['f1_after_mean']:.3f} | {'' if w is None else f'{w:.3f}'} |"
        )
    md = "## Elliptic, illicit class, test steps 35-49 (threshold 0.5)\n\n" + "\n".join(lines) + "\n"
    with open(f"{OUT}/tables.md", "w") as f:
        f.write(md)
    print(md)


def figures(lab, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    y, step = lab["y"], lab["step"]
    steps = np.arange(35, 50)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax2 = ax.twinx()
    counts = [int(((step == s) & (y == 1)).sum()) for s in steps]
    ax2.bar(steps, counts, color="0.88", width=0.7, zorder=0)
    ax2.set_ylabel("illicit transactions in step", color="0.5")
    ax2.spines["top"].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    shown = [(("rf", "all"), "C0"), (("xgb", "all+nbr"), "C2"), (("gcn", "all"), "C3"), (("lr", "all"), "C1")]
    for (m, fs), c in shown:
        if (m, fs) not in runs:
            continue
        f1 = []
        for s in steps:
            mask = (step == s) & (y >= 0)
            vals = [mt.label_metrics(y[mask], p[mask] >= 0.5)["f1"] for p in runs[(m, fs)].values()]
            f1.append(np.mean(vals))
        ax.plot(steps, f1, "o-", color=c, ms=3.5, lw=1.4, label=f"{MODEL_NAMES[m]}, {FEAT_NAMES[fs]}")
    ax.axvline(SHUTDOWN - 0.5, color="k", ls=":", lw=1)
    ax.text(SHUTDOWN - 0.35, 0.95, "dark market\nshutdown", fontsize=8, va="top")
    ax.set_xlabel("time step")
    ax.set_ylabel("illicit F1")
    ax.set_ylim(0, 1)
    ax.set_xticks(steps)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/elliptic_f1_by_step.png", dpi=150)
    plt.close(fig)


def main():
    lab, runs = load()
    df = summarize(lab, runs)
    df.to_csv(f"{OUT}/per_seed.csv", index=False)
    write_table(df)
    figures(lab, runs)


if __name__ == "__main__":
    main()
