"""Mean +/- std over seeds for one problem, straight from results/results.csv.

Run: python scripts/summarize.py P2 [--metric nrmse] [--git a7d5fa3]
By default only rows from the most recent git hash for that problem are used,
so an older run of changed code never mixes into the table.
"""
from __future__ import annotations

import argparse

import pandas as pd

from pv.results import RESULTS


def summarize(problem: str, metric: str, git: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(RESULTS, dtype={"git": str})
    df = df[(df["problem"] == problem) & (df["metric"] == metric)]
    git = git or df["git"].iloc[-1]             # latest run's commit
    df = df[df["git"] == git]
    # If a setup was run twice at the same commit, keep each seed's last value.
    df = df.drop_duplicates(["setup", "model", "seed"], keep="last")
    g = df.groupby(["setup", "model"])["value"]
    table = g.agg(["mean", "std", "count"]).reset_index()
    cell = table.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    out = table.assign(cell=cell).pivot(index="setup", columns="model", values="cell")
    print(f"{problem} {metric} (git {git}, n seeds = {sorted(table['count'].unique())})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--metric", default="nrmse")
    ap.add_argument("--git", default=None)
    a = ap.parse_args()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summarize(a.problem, a.metric, a.git).to_string())
