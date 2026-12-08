"""Confusion matrices for P1 (seed-0 predictions), sky and power side by side.

Rows are normalized by the TRUE class, so each row sums to 1 and the diagonal
is per-class recall. Each cell shows the share and the raw count.

Run: python scripts/plot_p1.py davis 6yr gbm
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from pv.labels import POWER_NAMES, SKY_NAMES
from pv.results import RESULTS

INK, MUTED = "#0b0b0b", "#52514e"
# Single-hue blue ramp (palette steps 100 -> 700): light = small share, dark = large.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
PRETTY = {"partly_cloudy": "partly cloudy"}


def panel(ax, preds_csv, names, title):
    df = pd.read_csv(preds_csv)
    ids = list(range(len(names)))
    counts = confusion_matrix(df["true"], df["pred"], labels=ids)
    share = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in ids:
        for j in ids:
            dark = share[i, j] > 0.55        # white text on dark cells, ink on light
            ax.text(j, i, f"{share[i, j]:.2f}\n({counts[i, j]})", ha="center", va="center",
                    fontsize=9, color="white" if dark else INK)
    labels = [PRETTY.get(n, n) for n in names]
    ax.set_xticks(ids, labels)
    ax.set_yticks(ids, labels)
    ax.set_xlabel("Predicted", color=INK)
    ax.set_ylabel("True", color=INK)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    bal = np.mean(np.diag(share))           # balanced accuracy = mean of the diagonal
    ax.set_title(f"{title}\nbalanced accuracy {bal:.3f}", color=INK, fontsize=10, loc="left")


def plot(city: str, hist: str, model: str):
    d = RESULTS.parent / "preds" / "p1"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    panel(axes[0], d / f"sky:{city}:{hist}__{model}.csv", SKY_NAMES, "Sky condition")
    panel(axes[1], d / f"power:{city}:{hist}__{model}.csv", POWER_NAMES, "Power tercile")
    fig.suptitle(f"P1 {city} {hist}, {model} (test window, seed 0)", color=INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = RESULTS.parent / "figures" / f"p1_confusion_{city}_{hist}_{model}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("hist")
    ap.add_argument("model")
    a = ap.parse_args()
    print(plot(a.city, a.hist, a.model))
