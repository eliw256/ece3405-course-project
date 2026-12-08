"""Problem 3 figures for one city (default Davis):

1. p3_variance_<city>.png  cumulative PCA explained variance vs #components,
   for the sky and regression feature spaces (train rows): where's the elbow?
1b. p3_recon_vs_d_<city>.png  HELD-OUT reconstruction MSE vs d: PCA at every d
   (fit on train, scored on test), kernel PCA and autoencoder at d = 2, 5, 10
   from results.csv (mean +/- std over seeds). Where's the knee?
2. p3_score_vs_d_<city>.png  downstream score vs d for each reducer (mean +/- std
   over seeds, from results.csv), raw features as a dashed reference line.
3. p3_embed_<city>.png  2-D maps of up to 3,000 test rows colored by sky class: PCA-2,
   autoencoder-2, t-SNE. Titles give trustworthiness (1 = 2-D neighbors match
   neighbors in the full feature space).

Run: python scripts/plot_p3.py [davis]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

from configs.features import BANNED_SKY, P1_SKY, P2
from pv.data import SheetId, load_workbook
from pv.labels import SKY_NAMES, sky_label
from pv.nets import TorchAutoencoder
from pv.preprocess import make_preprocessor
from pv.reduce import DIMS
from pv.results import RESULTS
from pv.splits import make_split

INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REDUCER_COLOR = {"pca": "#2a78d6", "kpca": "#eb6834", "ae": "#1baf7a"}   # palette slots 1-3
REDUCER_NAME = {"pca": "PCA", "kpca": "Kernel PCA", "ae": "Autoencoder"}
SKY_COLOR = {"clear": "#2a78d6", "partly_cloudy": "#eb6834", "overcast": "#6250d6"}
FIG = RESULTS.parent / "figures"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def variance_curve(city, split):
    fig, ax = plt.subplots(figsize=(6, 4))
    for (label, feats, banned), color in zip(
            [("Sky features", P1_SKY, BANNED_SKY), ("Regression features", P2, [])],
            ["#2a78d6", "#eb6834"]):
        X = make_preprocessor(feats, banned).fit_transform(split.train[feats])
        cum = np.cumsum(PCA().fit(X).explained_variance_ratio_)
        k = np.arange(1, len(cum) + 1)
        ax.plot(k, cum, color=color, linewidth=2, marker="o", markersize=4, label=label)
    for d in DIMS:
        ax.axvline(d, color=GRID, linewidth=1.5, zorder=0)
    ax.set(xlabel="Number of PCA components", ylabel="Cumulative explained variance",
           ylim=(0, 1.02))
    style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    ax.set_title(f"P3 {city}: PCA explained variance (train rows); lines at d = 2, 5, 10",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / f"p3_variance_{city}.png", dpi=150, facecolor=BG)


def latest_p3():
    df = pd.read_csv(RESULTS, dtype={"git": str})
    df = df[df["problem"] == "P3"]
    return df[df["git"] == df["git"].iloc[-1]]               # latest P3 run only


def recon_vs_d(city, split, hist):
    df = latest_p3()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (task, label, feats, banned) in zip(
            axes, [("sky", "Sky features", P1_SKY, BANNED_SKY), ("reg", "Regression features", P2, [])]):
        pre = make_preprocessor(feats, banned).fit(split.train[feats])
        X_tr, X_te = pre.transform(split.train[feats]), pre.transform(split.test[feats])
        ks = np.arange(1, X_tr.shape[1] + 1)
        mse = [np.mean((X_te - (p := PCA(k).fit(X_tr)).inverse_transform(p.transform(X_te))) ** 2)
               for k in ks]
        ax.plot(ks, mse, color=REDUCER_COLOR["pca"], linewidth=2, marker="o", markersize=3,
                label="PCA (every d)")
        sub = df[(df["metric"] == "recon_mse") & df["setup"].str.startswith(f"{task}:{city}:{hist}:")]
        parts = sub["setup"].str.split(":", expand=True)
        sub = sub.assign(red=parts[3], d=parts[4].str[1:].astype(int))
        for red in ("kpca", "ae"):
            g = sub[sub["red"] == red].groupby("d")["value"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], color=REDUCER_COLOR[red], linewidth=0,
                        elinewidth=1.5, marker="s", markersize=6, capsize=3, label=REDUCER_NAME[red])
        logged = sub[sub["red"] == "pca"].groupby("d")["value"].mean()   # sanity check
        print(f"{task} PCA recon, plotted vs logged:",
              {int(d): (round(float(mse[d - 1]), 4), round(float(v), 4)) for d, v in logged.items()})
        for d in DIMS:
            ax.axvline(d, color=GRID, linewidth=1.5, zorder=0)
        ax.set_xticks([t for t in (1, 2, 5, 10, 15, 20, 25) if t <= ks[-1]])
        ax.set(xlabel="d (components)", ylabel="held-out reconstruction MSE (scaled units)")
        ax.set_title(label, color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    fig.suptitle(f"P3 {city} {hist}: test-row reconstruction error vs d (lower = better)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"p3_recon_vs_d_{city}.png", dpi=150, facecolor=BG)


def score_vs_d(city, hist):
    df = latest_p3()
    panels = [("sky", "logreg", "balanced_acc", "Sky, logistic regression"),
              ("sky", "gbm", "balanced_acc", "Sky, GBM"),
              ("reg", "ridge", "nrmse", "Power, ridge"),
              ("reg", "gbm", "nrmse", "Power, GBM")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (task, model, metric, title) in zip(axes, panels):
        sub = df[(df["model"] == model) & (df["metric"] == metric)
                 & df["setup"].str.startswith(f"{task}:{city}:{hist}:")]
        parts = sub["setup"].str.split(":", expand=True)
        sub = sub.assign(red=parts[3], d=parts[4].str[1:].astype(int))
        raw = sub[sub["red"] == "raw"]["value"].mean()
        ax.axhline(raw, color=MUTED, linestyle="--", linewidth=1.5)
        ax.text(12.4, raw, f"raw features ({int(sub[sub['red'] == 'raw']['d'].iloc[0])})",
                color=MUTED, fontsize=8, va="bottom", ha="right")   # just above the line
        for red, color in REDUCER_COLOR.items():
            g = sub[sub["red"] == red].groupby("d")["value"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], color=color, linewidth=2,
                        marker="o", markersize=5, capsize=3, label=REDUCER_NAME[red])
        ax.set_xticks(DIMS)
        ax.set_xlim(1, 12.5)
        ax.set_xlabel("d (components)", color=INK)
        ax.set_ylabel("balanced accuracy (higher = better)" if metric == "balanced_acc"
                      else "nRMSE (lower = better)", color=INK, fontsize=9)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.suptitle(f"P3 {city} {hist}: downstream score vs d (mean ± std over 3 seeds)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"p3_score_vs_d_{city}.png", dpi=150, facecolor=BG)


def embeddings(city, split, n=3000, seed=0):
    pre = make_preprocessor(P1_SKY, BANNED_SKY).fit(split.train[P1_SKY])
    X_tr = pre.transform(split.train[P1_SKY])
    n = min(n, len(split.test))                 # Davis test has 2,412 rows: then use them all
    rows = np.random.default_rng(seed).choice(len(split.test), n, replace=False)
    X = pre.transform(split.test[P1_SKY].iloc[rows])
    y = sky_label(split.test).iloc[rows].to_numpy()
    maps = {
        "PCA (2)": PCA(2, random_state=seed).fit(X_tr).transform(X),
        "Autoencoder (2)": TorchAutoencoder(d=2, seed=seed).fit(X_tr).transform(X),
        # t-SNE has no transform for new rows, so it embeds the test sample directly.
        "t-SNE": TSNE(2, perplexity=30, init="pca", random_state=seed).fit_transform(X),
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (name, Z) in zip(axes, maps.items()):
        tw = trustworthiness(X, Z, n_neighbors=10)
        for cls in (2, 1, 0):                   # clear first, so rarer classes draw on top
            m = y == cls
            ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, linewidths=0,
                       color=SKY_COLOR[SKY_NAMES[cls]], label=SKY_NAMES[cls].replace("_", " "))
        ax.set_title(f"{name}, trustworthiness {tw:.3f}", color=INK, fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, markerscale=2.5, loc="best")
    fig.suptitle(f"P3 {city}: 2-D maps of {n} test rows (sky features), colored by sky class",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"p3_embed_{city}.png", dpi=150, facecolor=BG)


def main(city="davis"):
    FIG.mkdir(parents=True, exist_ok=True)
    sheets = load_workbook()
    hist = 6 if SheetId(city, 6) in sheets else 3
    split = make_split(sheets, city, hist)
    variance_curve(city, split)
    recon_vs_d(city, split, f"{hist}yr")
    score_vs_d(city, f"{hist}yr")
    embeddings(city, split)
    print(f"wrote p3_variance_{city}, p3_recon_vs_d_{city}, p3_score_vs_d_{city}, p3_embed_{city} in {FIG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("city", nargs="?", default="davis")
    main(ap.parse_args().city)
