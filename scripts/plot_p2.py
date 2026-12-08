"""Prediction-vs-truth figure for one P2 setup and model (seed 0 predictions).

Left: scatter of predicted vs measured power with the y = x line.
Right: one week of measured vs predicted power. Rows are plotted by position,
so the overnight gap (15:00 -> 10:00) is a thin day divider, not a long line.

Run: python scripts/plot_p2.py same:davis:6yr gbm [--start 2016-07-01]
(no --start: the most variable week in the test window)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pv.results import RESULTS

TRUTH, PRED = "#2a78d6", "#eb6834"         # palette slots 1 (blue), 2 (orange)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def plot(setup: str, model: str, start: str | None = None) -> Path:
    preds = RESULTS.parent / "preds" / "p2" / f"{setup}__{model}.csv"
    df = pd.read_csv(preds, parse_dates=["timestamp"])
    rmse = float(np.sqrt(((df["pred"] - df["power"]) ** 2).mean()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 2]})
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    top = max(df["power"].max(), df["pred"].max()) * 1.03
    ax1.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--")
    ax1.scatter(df["power"], df["pred"], s=8, color=TRUTH, alpha=0.25, linewidths=0)
    ax1.set(xlim=(0, top), ylim=(0, top))
    ax1.set_xlabel("Measured power (kW)", color=INK)
    ax1.set_ylabel("Predicted power (kW)", color=INK)
    ax1.set_title(f"All test rows, RMSE {rmse:.1f} kW", color=INK, fontsize=10, loc="left")

    if start:
        t0 = pd.Timestamp(start)
    else:   # default: the week (starting at midnight) where measured power jumps around most
        days = df["timestamp"].dt.normalize()
        jumpiness = df["power"].diff().abs().groupby(days).sum()
        t0 = jumpiness.rolling(7).sum().shift(-6).idxmax()
    wk = df[(df["timestamp"] >= t0) & (df["timestamp"] < t0 + pd.Timedelta(days=7))].reset_index(drop=True)
    x = np.arange(len(wk))
    ax2.plot(x, wk["power"], color=TRUTH, linewidth=2, label="Measured")
    ax2.plot(x, wk["pred"], color=PRED, linewidth=2, label="Predicted")
    new_day = np.flatnonzero(wk["timestamp"].dt.date.diff().ne(pd.Timedelta(0)).to_numpy()[1:]) + 1
    for d in new_day:
        ax2.axvline(d - 0.5, color=GRID, linewidth=1.5)
    starts = np.r_[0, new_day]
    ax2.set_xticks(starts, wk["timestamp"].iloc[starts].dt.strftime("%b %d"))
    ax2.set_ylabel("Power (kW)", color=INK)
    ax2.set_ylim(bottom=0)
    ax2.grid(axis="x", visible=False)          # day dividers replace vertical grid lines
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.06), fontsize=9,
               labelcolor=INK, ncol=2, borderaxespad=0)   # above the plot, off the data
    ax2.set_title("One week, 10:00-15:00 each day", color=INK, fontsize=10, loc="right")

    fig.suptitle(f"P2 {setup}, {model}", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = RESULTS.parent / "figures" / f"p2_{setup.replace(':', '_').replace('>', '')}_{model}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("setup")
    ap.add_argument("model")
    ap.add_argument("--start", default=None)
    a = ap.parse_args()
    print(plot(a.setup, a.model, a.start))
