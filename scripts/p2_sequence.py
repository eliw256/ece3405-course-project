"""Problem 2, sequence variant: the last K=12 steps -> next step's Output Power.

Input window = 12 past rows of the P2 features plus each row's (past) power.
Target = power at the row right after the window. Windows never span a gap
(pv.sequences); 15:00 -> 10:00 next day is a normal step.

Models (all scored on the same target rows):
    persistence        next = last power
    smart_persistence  last power x clear-sky GHI(t) / clear-sky GHI(t-1)
                       (clear-sky GHI is astronomy, known in advance)
    ridge_seq, gbm_seq the 12-step window flattened into one row
    lstm               PyTorch LSTM over the 12 steps
Same-city for every city/history; each Davis model is also scored zero-shot.
Power is normalized per city (/ train max) as in p2_regression.py.

Run: python scripts/p2_sequence.py [--xlsx PATH] [--results PATH] [--seeds 0 1 2]
Faster: one process per seed, run in parallel (each uses one PyTorch thread):
    for s in 0 1 2; do OMP_NUM_THREADS=2 python scripts/p2_sequence.py --seeds $s & done; wait
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from configs.features import P2
from pv.data import CITIES, DEFAULT_XLSX, SheetId, load_workbook
from pv.metrics import regression
from pv.nets import TorchLSTMRegressor
from pv.preprocess import make_preprocessor
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.sequences import forecast_windows
from pv.splits import make_split

K = 12
ZERO_SHOT_TARGETS = ["huron", "santa_barbara", "la_jolla"]
LEARNED = {   # name -> function(seed) returning an unfitted model
    "ridge_seq": lambda seed: Ridge(alpha=1.0),
    "gbm_seq": lambda seed: HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, early_stopping=False, random_state=seed),
    "lstm": lambda seed: TorchLSTMRegressor(seed=seed),
}
FLAT = {"ridge_seq", "gbm_seq"}               # these take (n, K*f), not (n, K, f)


def windows(frame: pd.DataFrame, pre, cap: float, first_target: int = 0):
    """Scaled features + normalized past power for every row, cut into windows.
    Returns inputs (n, K, f+1) and target row positions in `frame`."""
    frame = frame.reset_index(drop=True)
    X = np.column_stack([pre.transform(frame[P2]), frame["power"].to_numpy() / cap])
    return forecast_windows(X, frame["timestamp"], K, first_target)


def test_frame(split) -> pd.DataFrame:
    """Last K train rows (history only, never scored) followed by the test rows."""
    return pd.concat([split.train.tail(K), split.test]).reset_index(drop=True)


def score_all(models: dict, split, pre, cap: float, setup: str, seed: int,
              results: Path, preds_dir: Path) -> None:
    frame = test_frame(split)
    Xw, t = windows(frame, pre, cap, first_target=K)
    p, cs = frame["power"].to_numpy(), frame["clearsky_ghi"].to_numpy()
    preds_kw = {
        "persistence": p[t - 1],
        "smart_persistence": p[t - 1] * cs[t] / cs[t - 1],
    }
    for name, m in models.items():
        X = Xw.reshape(len(Xw), -1) if name in FLAT else Xw
        preds_kw[name] = m.predict(X).clip(min=0) * cap
    for name, pred in preds_kw.items():
        met = regression(p[t], pred, cap)
        log("P2", setup, name, seed, met, path=results)
        print(f"  {setup:34} {name:18} seed{seed} nRMSE {met['nrmse']:.4f}  (n={len(t)})")
        if seed == SEEDS[0]:
            preds_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"timestamp": frame["timestamp"].to_numpy()[t], "power": p[t],
                          "pred": pred}).to_csv(preds_dir / f"{setup}__{name}.csv", index=False)


def main(xlsx=DEFAULT_XLSX, results=RESULTS, seeds=SEEDS) -> None:
    # One thread per process: more threads made a small LSTM slower here
    # (contention); parallelize across seeds instead.
    torch.set_num_threads(1)
    results = Path(results)
    preds_dir = results.parent / "preds" / "p2"
    sheets = load_workbook(xlsx)
    splits = {(c, h): make_split(sheets, c, h)
              for c in CITIES for h in (3, 6) if SheetId(c, h) in sheets}

    for (city, hist), s in splits.items():
        cap = s.train["power"].max()
        pre = make_preprocessor(P2).fit(s.train[P2])        # fit on train rows only
        Xw, t = windows(s.train, pre, cap)
        y = s.train["power"].to_numpy()[t] / cap
        for seed in seeds:
            set_seed(seed)
            models = {}
            for name, make in LEARNED.items():
                X = Xw.reshape(len(Xw), -1) if name in FLAT else Xw
                models[name] = make(seed).fit(X, y)
            score_all(models, s, pre, cap, f"seq:same:{city}:{hist}yr", seed, results, preds_dir)
            if city == "davis":   # Davis models + Davis scaler; target's own power scale
                for tgt in ZERO_SHOT_TARGETS:
                    ts_ = splits[(tgt, 3)]
                    score_all(models, ts_, pre, ts_.train["power"].max(),
                              f"seq:zeroshot:davis{hist}yr->{tgt}", seed, results, preds_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(**vars(ap.parse_args()))
