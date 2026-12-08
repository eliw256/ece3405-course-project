"""Problem 5: transfer curves and the gain table, from results.csv.

Figure results/figures/p5_transfer.png: nRMSE on Amherst's test window vs the
number of labeled Amherst rows k (log axis; "all" = every Amherst training row).
Transfer methods solid, few-shot baselines dashed, best zero-shot model as a
flat dotted line (it uses no Amherst labels). Error bars = std over seeds.

Table results/p5_gains.csv (also printed), one row per k:
    best_zeroshot / best_fewshot / best_transfer   lowest mean nRMSE in each group
    gain_vs_zeroshot, gain_vs_fewshot              baseline - transfer (> 0 = transfer wins)

Run: python scripts/plot_p5.py [--metric nrmse]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pv.results import RESULTS

TRANSFER = {"recal_gbm": "#2a78d6", "recal_shrunk": "#0f3f7a", "stack_gbm": "#1baf7a", "finetune_mlp": "#6250d6"}
FEWSHOT = {"fewshot_ridge": "#b8b6af", "fewshot_gbm": "#eb6834", "fewshot_mlp": "#52514e"}
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ALL_X = 10_000                                 # where "all" (~9.6k rows) sits on the log axis


def load(metric: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS, dtype={"git": str})
    df = df[df["problem"] == "P5"]
    df = df[(df["git"] == df["git"].iloc[-1]) & (df["metric"] == metric)]
    k = df["setup"].str.split(":k", expand=True)[1]
    return df.assign(k=k, x=k.replace("all", str(ALL_X)).astype(int))


def stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["model", "k", "x"])["value"].agg(["mean", "std"]).reset_index()


def main(metric="nrmse"):
    s = stats(load(metric))
    zs = s[s["model"].str.startswith("zeroshot")].sort_values("mean").iloc[0]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.axhline(zs["mean"], color=INK, linestyle=":", linewidth=1.5)
    ax.text(10, zs["mean"], f"  zero-shot ({zs['model'][9:]}): {zs['mean']:.3f}",
            color=INK, fontsize=9, va="bottom")
    for group, style in ((FEWSHOT, dict(linestyle="--", markersize=4)),
                         (TRANSFER, dict(linestyle="-", markersize=5))):
        for model, color in group.items():
            c = s[s["model"] == model].sort_values("x")
            ax.errorbar(c["x"], c["mean"], yerr=c["std"], color=color, linewidth=2, marker="o",
                        capsize=3, label=model, **style)
    ks = sorted(s.loc[s["k"] != "0", "x"].unique())
    ax.set_xscale("log")
    ax.set_xticks(ks, [("all" if x == ALL_X else str(x)) for x in ks])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("labeled Amherst training rows (k)", color=INK)
    ax.set_ylabel(metric, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncols=2)
    ax.set_title(f"P5 transfer Davis (6-yr) → Amherst, power {metric} on Amherst test window\n"
                 "mean ± std over 3 seeds; solid = transfer, dashed = Amherst-only",
                 color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    out = RESULTS.parent / "figures" / "p5_transfer.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=BG)

    rows = []
    for (k, x), g in s[s["k"] != "0"].groupby(["k", "x"]):
        few = g[g["model"].isin(FEWSHOT)].sort_values("mean").iloc[0]
        tr = g[g["model"].isin(TRANSFER)].sort_values("mean").iloc[0]
        rows.append({"k": k, "best_zeroshot": f"{zs['model']} {zs['mean']:.4f}",
                     "best_fewshot": f"{few['model']} {few['mean']:.4f}",
                     "best_transfer": f"{tr['model']} {tr['mean']:.4f} ± {tr['std']:.4f}",
                     "gain_vs_zeroshot": round(zs["mean"] - tr["mean"], 4),
                     "gain_vs_fewshot": round(few["mean"] - tr["mean"], 4), "x": x})
    table = pd.DataFrame(rows).sort_values("x").drop(columns="x")
    table.to_csv(RESULTS.parent / "p5_gains.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="nrmse")
    main(ap.parse_args().metric)
