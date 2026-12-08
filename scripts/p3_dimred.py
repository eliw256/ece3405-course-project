"""Problem 3: reduce-then-predict vs predict on raw features.

Two tasks, each with its own feature space (so the sky reducer can't sneak the
label back in through irradiance):
    sky - P1 sky label from the 20 leak-free P1_SKY columns
    reg - P2 power regression from the 25 P2 columns (target / train max)
For each city (longest history), seed, reducer (pca / kpca / ae) and d (2/5/10):
    scale -> reducer, both fit on train rows only
    intrinsic: explained variance (pca/kpca) and HELD-OUT reconstruction MSE
    downstream: a linear and a nonlinear model on the d components
        sky: logistic regression, GBM (balanced class weights)
        reg: ridge, GBM
The same downstream models on the raw (scaled) features are the reference.
Logged as problem P3; setup "<task>:<city>:<hist>yr:<reducer>:d<d>", model = the
downstream model, or "intrinsic" for evr / recon_mse.

Run: python scripts/p3_dimred.py [--xlsx PATH] [--results PATH] [--seeds 0 1 2]
Faster: for s in 0 1 2; do python scripts/p3_dimred.py --seeds $s & done; wait
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from configs.features import BANNED_SKY, P1_SKY, P2
from pv.data import CITIES, DEFAULT_XLSX, SheetId, load_workbook
from pv.labels import sky_label
from pv.metrics import classification, regression
from pv.preprocess import make_preprocessor
from pv.reduce import DIMS, explained_variance, make_reducer, reconstruction_mse
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.splits import make_split

REDUCERS = ["pca", "kpca", "ae"]
GBM = dict(max_iter=300, learning_rate=0.05, early_stopping=False)
DOWNSTREAM = {   # task -> {name: function(seed) -> unfitted model}
    "sky": {"logreg": lambda s: LogisticRegression(class_weight="balanced", max_iter=2000),
            "gbm": lambda s: HistGradientBoostingClassifier(**GBM, class_weight="balanced",
                                                            random_state=s)},
    "reg": {"ridge": lambda s: Ridge(alpha=1.0),
            "gbm": lambda s: HistGradientBoostingRegressor(**GBM, random_state=s)},
}


def task_data(task: str, split):
    """(features, banned, y_train, y_test, capacity) for one task."""
    if task == "sky":
        return P1_SKY, BANNED_SKY, sky_label(split.train), sky_label(split.test), None
    cap = split.train["power"].max()
    return P2, [], split.train["power"] / cap, split.test["power"], cap


def downstream(task, Z_tr, y_tr, Z_te, y_te, cap, setup, seed, results):
    for name, make in DOWNSTREAM[task].items():
        # Re-standardize the components: AE codes have arbitrary scale, and the
        # linear models are sensitive to it. (Harmless for PCA and trees.)
        model = make_pipeline(StandardScaler(), make(seed)).fit(Z_tr, y_tr)
        pred = model.predict(Z_te)
        if task == "reg":
            m = regression(y_te, pred.clip(min=0) * cap, cap)
            head = f"nRMSE {m['nrmse']:.4f}"
        else:
            m = classification(y_te, pred)
            head = f"bal_acc {m['balanced_acc']:.4f}"
        log("P3", setup, name, seed, m, path=results)
        print(f"{setup:36} {name:7} seed{seed}  {head}")


def main(xlsx=DEFAULT_XLSX, results=RESULTS, seeds=SEEDS) -> None:
    # Cap threads inside the process: unlimited OpenMP threads made a GBM on 2k rows
    # take 14 s instead of ~1 s on this machine. Parallelize across seed processes.
    torch.set_num_threads(1)
    threadpool_limits(limits=2)
    results = Path(results)
    sheets = load_workbook(xlsx)
    for city in CITIES:
        hist = 6 if SheetId(city, 6) in sheets else 3
        s = make_split(sheets, city, hist)
        for task in ("sky", "reg"):
            feats, banned, y_tr, y_te, cap = task_data(task, s)
            pre = make_preprocessor(feats, banned).fit(s.train[feats])   # train only
            X_tr, X_te = pre.transform(s.train[feats]), pre.transform(s.test[feats])
            base = f"{task}:{city}:{hist}yr"
            for seed in seeds:
                set_seed(seed)
                downstream(task, X_tr, y_tr, X_te, y_te, cap,
                           f"{base}:raw:d{X_tr.shape[1]}", seed, results)
                for red in REDUCERS:
                    for d in DIMS:
                        setup = f"{base}:{red}:d{d}"
                        r = make_reducer(red, d, seed).fit(X_tr)        # unsupervised, train only
                        intrinsic = {"recon_mse": reconstruction_mse(r, X_te)}
                        ev = explained_variance(r)
                        if ev is not None:
                            intrinsic["evr"] = ev
                        log("P3", setup, "intrinsic", seed, intrinsic, path=results)
                        downstream(task, r.transform(X_tr), y_tr, r.transform(X_te), y_te,
                                   cap, setup, seed, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(**vars(ap.parse_args()))
