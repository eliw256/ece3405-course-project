"""Problem 2: regress Output Power on concurrent weather (no power lags).

Same-city: every city, 3-yr and 6-yr history, scored on the city's fixed test window.
Zero-shot: each Davis model is also scored on Huron / Santa Barbara / La Jolla.

Target is normalized per city: y = power / capacity, capacity = max power in the
city's TRAIN rows. Predictions go back to kW by multiplying by the capacity of the
city being predicted. For zero-shot that is the target's capacity: one number from
the target, treated as known plant metadata (no target labels are used to fit).

Run: python scripts/p2_regression.py [--xlsx PATH] [--results PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from configs.features import P2
from pv.data import CITIES, DEFAULT_XLSX, SheetId, load_workbook
from pv.metrics import regression
from pv.nets import TorchMLPRegressor
from pv.preprocess import make_preprocessor
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.splits import make_split

ZERO_SHOT_TARGETS = ["huron", "santa_barbara", "la_jolla"]

# name -> function(seed) returning (feature list, unfitted estimator)
MODELS = {
    # Physics baseline: power is roughly proportional to GHI.
    "ghi_linear": lambda seed: (["ghi"], LinearRegression()),
    "ridge": lambda seed: (P2, Ridge(alpha=1.0)),
    "rf": lambda seed: (P2, RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
    # Fixed iteration count: sklearn's built-in early stopping uses a random
    # (non-chronological) validation split.
    "gbm": lambda seed: (P2, HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=seed)),
    "mlp": lambda seed: (P2, TorchMLPRegressor(seed=seed)),
}


def score(model, feats, test: pd.DataFrame, capacity: float, setup: str, name: str,
          seed: int, results: Path, preds_dir: Path) -> dict[str, float]:
    # Power can't be negative, so clip, then convert normalized -> kW.
    pred_kw = model.predict(test[feats]).clip(min=0) * capacity
    m = regression(test["power"], pred_kw, capacity)
    log("P2", setup, name, seed, m, path=results)
    if seed == SEEDS[0]:                        # keep one run's predictions for plots
        preds_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"timestamp": test["timestamp"], "power": test["power"],
                      "pred": pred_kw}).to_csv(preds_dir / f"{setup}__{name}.csv", index=False)
    return m


def main(xlsx=DEFAULT_XLSX, results=RESULTS) -> None:
    results = Path(results)
    preds_dir = results.parent / "preds" / "p2"
    sheets = load_workbook(xlsx)
    splits = {(c, h): make_split(sheets, c, h)
              for c in CITIES for h in (3, 6) if SheetId(c, h) in sheets}

    for (city, hist), s in splits.items():
        cap = s.train["power"].max()
        for name, make in MODELS.items():
            for seed in SEEDS:
                set_seed(seed)
                feats, est = make(seed)
                model = Pipeline([("pre", make_preprocessor(feats)), ("model", est)])
                model.fit(s.train[feats], s.train["power"] / cap)

                m = score(model, feats, s.test, cap, f"same:{city}:{hist}yr", name,
                          seed, results, preds_dir)
                print(f"{city:14}{hist}yr {name:10} seed{seed}  "
                      f"RMSE {m['rmse_kw']:7.2f} kW  nRMSE {m['nrmse']:.4f}")

                if city == "davis":             # same fitted model, other cities' test rows
                    for tgt in ZERO_SHOT_TARGETS:
                        t = splits[(tgt, 3)]    # 3-yr and 6-yr share the test window
                        m = score(model, feats, t.test, t.train["power"].max(),
                                  f"zeroshot:davis{hist}yr->{tgt}", name, seed,
                                  results, preds_dir)
                        print(f"  zero-shot -> {tgt:14} RMSE {m['rmse_kw']:7.2f} kW  "
                              f"nRMSE {m['nrmse']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    main(**vars(ap.parse_args()))
