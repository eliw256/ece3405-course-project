"""Problem 4: label-efficiency curves and the gain / AUC table, from results.csv.

Figure results/figures/p4_label_efficiency.png: rows = cities, columns = method
pairs. Macro F1 vs % labels (log axis); semi-supervised solid, its
supervised-only baseline dashed; error bars = std over seeds.

Table results/p4_gains.csv (also printed):
    gain_p<k> = macro F1 (semi-supervised) - macro F1 (supervised), same labels
    auc_ssl / auc_sup = area under the curve over the spec's 10/30/50%,
                        divided by the 40-point width (so it reads as a mean F1)

Run: python scripts/plot_p4.py [--metric macro_f1]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pv.results import RESULTS

PAIRS = [("st_logreg", "logreg", "Self-training vs logistic regression"),
         ("st_gbm", "gbm", "Self-training vs GBM"),
         ("spread", "knn", "Label spreading vs kNN"),
         ("ae_mlp", "mlp", "AE-pretrained MLP vs MLP")]
SSL_C, SUP_C = "#2a78d6", "#eb6834"         # palette slots 1 (blue), 2 (orange)
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SPEC_P = [10, 30, 50]


def load(metric: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS, dtype={"git": str})
    df = df[(df["problem"] == "P4")]
    df = df[(df["git"] == df["git"].iloc[-1]) & (df["metric"] == metric)]
    parts = df["setup"].str.split(":", expand=True)
    return df.assign(city=parts[1], p=parts[3].str[1:].astype(int))


def curve(df, city, model):
    return df[(df["city"] == city) & (df["model"] == model)].groupby("p")["value"].agg(["mean", "std"])


def auc(c: pd.DataFrame) -> float:
    y = c.loc[SPEC_P, "mean"].to_numpy()
    return float(np.trapezoid(y, SPEC_P) / (SPEC_P[-1] - SPEC_P[0]))


def main(metric="macro_f1"):
    df = load(metric)
    cities = list(dict.fromkeys(df["city"]))
    fig, axes = plt.subplots(len(cities), len(PAIRS), figsize=(16, 3.6 * len(cities)),
                             sharey="row", squeeze=False)
    rows = []
    for i, city in enumerate(cities):
        for j, (ssl, sup, title) in enumerate(PAIRS):
            ax = axes[i, j]
            c_ssl, c_sup = curve(df, city, ssl), curve(df, city, sup)
            ax.errorbar(c_sup.index, c_sup["mean"], yerr=c_sup["std"], color=SUP_C, linewidth=2,
                        linestyle="--", marker="o", markersize=4, capsize=3, label="supervised only")
            ax.errorbar(c_ssl.index, c_ssl["mean"], yerr=c_ssl["std"], color=SSL_C, linewidth=2,
                        marker="o", markersize=5, capsize=3, label="semi-supervised")
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 30, 50, 100], ["1", "5", "10", "30", "50", "100"])
            ax.minorticks_off()
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.grid(color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{city}: {title}", color=INK, fontsize=9.5, loc="left")
            if i == len(cities) - 1:
                ax.set_xlabel("% of training labels used", color=INK)
            if j == 0:
                ax.set_ylabel(metric.replace("_", " "), color=INK)
            row = {"city": city, "ssl": ssl, "supervised": sup}
            for p in c_ssl.index:
                row[f"gain_p{p}"] = round(c_ssl.loc[p, "mean"] - c_sup.loc[p, "mean"], 4)
            row["auc_ssl"], row["auc_sup"] = round(auc(c_ssl), 4), round(auc(c_sup), 4)
            rows.append(row)
    axes[0, 0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.suptitle(f"P4 label efficiency, sky classification ({metric.replace('_', ' ')}, "
                 "mean ± std over 3 seeds; 100% = supervised ceiling)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = RESULTS.parent / "figures" / "p4_label_efficiency.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=BG)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS.parent / "p4_gains.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="macro_f1")
    main(ap.parse_args().metric)
