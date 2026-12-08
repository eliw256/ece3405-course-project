"""Problem 5: transfer Davis (6-yr, source) -> Amherst (3-yr, target), power regression.

Target = Amherst's fixed test window. k labeled target rows are drawn at random
from Amherst's training period (a new draw per seed). Labels are scarce,
features are not, so scalers may use all Amherst training features.
Power is normalized by capacity; every method uses Amherst's train max as its
capacity (known plant metadata, as in P2 zero-shot): the max of 10 sampled
rows would underestimate it.

Baselines
    zeroshot_{ridge,gbm,mlp}  Davis models applied to Amherst as-is (Davis scaler)
    fewshot_{ridge,gbm,mlp}   trained on the k Amherst rows only (Amherst scaler)
Transfer
    recal_gbm     power ~ a * davis_gbm_pred + b, (a, b) fit on the k rows
    recal_shrunk  same, but shrunk toward the Davis prediction (a=1, b=0) by a ridge
                  penalty whose strength is chosen by leave-one-out CV on the k rows
                  (added after the first P5 run showed recal_gbm < zero-shot at k=10)
    stack_gbm     GBM on the k rows with the Davis GBM prediction as an extra feature
    finetune_mlp  Davis MLP, all layers trained further on the k rows (lr 1e-4)
Tiny-k neural training: few-shot and fine-tuned MLPs train a fixed number of
epochs with no validation split (val_frac=0): at k=10 a validation split is 1 row.
k = 10, 50, 100 (spec), 500, 1000 and "all" (every Amherst training row: ceiling).
Logged as P5, setup "davis6yr->amherst:k<k>" (zero-shot under k0).

Run: python scripts/p5_transfer.py [--xlsx PATH] [--results PATH] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from threadpoolctl import threadpool_limits

from configs.features import P2
from pv.data import DEFAULT_XLSX, load_workbook
from pv.metrics import regression
from pv.nets import TorchMLPRegressor
from pv.preprocess import make_preprocessor
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.splits import make_split

KS = [10, 50, 100, 500, 1000, "all"]
GBM = dict(max_iter=300, learning_rate=0.05, early_stopping=False)
FIXED_EPOCHS = 200                              # tiny-k neural training, no validation split
SHRINK_ALPHAS = np.logspace(-3, 3, 13)          # ridge strengths tried by recal_shrunk's CV


def shrunk_recal(d_k, y_k):
    """Fit the CORRECTION y - d = a'*d + b' with a ridge penalty on (a', b').
    Big alpha -> a', b' ~ 0 -> exactly the zero-shot Davis prediction; small alpha
    -> plain recalibration. RidgeCV picks alpha by leave-one-out on the k rows
    only. fit_intercept=False plus a column of ones so b' is penalized too."""
    X = np.column_stack([d_k, np.ones_like(d_k)])
    return RidgeCV(alphas=SHRINK_ALPHAS, fit_intercept=False).fit(X, y_k - d_k)


def gbm(seed, n_rows):
    # GBM's default min_samples_leaf=20 can't split 10 rows: scale it down for tiny k.
    return HistGradientBoostingRegressor(**GBM, min_samples_leaf=min(20, max(2, n_rows // 5)),
                                         random_state=seed)


def main(xlsx=DEFAULT_XLSX, results=RESULTS, seeds=SEEDS) -> None:
    torch.set_num_threads(1)
    threadpool_limits(limits=2)
    results = Path(results)
    sheets = load_workbook(xlsx)
    src, tgt = make_split(sheets, "davis", 6), make_split(sheets, "amherst", 3)
    cap_s, cap_t = src.train["power"].max(), tgt.train["power"].max()
    y_te = tgt.test["power"].to_numpy()

    pre_s = make_preprocessor(P2).fit(src.train[P2])            # Davis scaler
    pre_t = make_preprocessor(P2).fit(tgt.train[P2])            # Amherst scaler (features only)
    Xs = pre_s.transform(src.train[P2])
    Xt_s, Xte_s = pre_s.transform(tgt.train[P2]), pre_s.transform(tgt.test[P2])  # Davis-scaled
    Xt_t, Xte_t = pre_t.transform(tgt.train[P2]), pre_t.transform(tgt.test[P2])  # Amherst-scaled
    ys, yt = src.train["power"].to_numpy() / cap_s, tgt.train["power"].to_numpy() / cap_t

    def score(name, k, seed, pred_norm, **extra):
        m = {**regression(y_te, np.clip(pred_norm, 0, None) * cap_t, cap_t), **extra}
        log("P5", f"davis6yr->amherst:k{k}", name, seed, m, path=results)
        print(f"k={str(k):>5} {name:14} seed{seed}  nRMSE {m['nrmse']:.4f}  RMSE {m['rmse_kw']:.2f} kW")

    for seed in seeds:
        set_seed(seed)
        # Source models, trained once per seed on all Davis training rows.
        src_models = {"ridge": Ridge(alpha=1.0).fit(Xs, ys),
                      "gbm": gbm(seed, len(Xs)).fit(Xs, ys),
                      "mlp": TorchMLPRegressor(seed=seed).fit(Xs, ys)}
        for name, m in src_models.items():
            score(f"zeroshot_{name}", 0, seed, m.predict(Xte_s))
        mlp_before = src_models["mlp"].predict(Xte_s)
        dav_tr, dav_te = src_models["gbm"].predict(Xt_s), src_models["gbm"].predict(Xte_s)

        for k in KS:
            n = len(yt) if k == "all" else k
            if n > len(yt):                     # small workbooks (tests) lack 1000 rows
                continue
            rows = np.sort(np.random.default_rng(seed).choice(len(yt), n, replace=False))
            y_k = yt[rows]
            # Few-shot baselines: target rows only.
            score("fewshot_ridge", k, seed, Ridge(alpha=1.0).fit(Xt_t[rows], y_k).predict(Xte_t))
            score("fewshot_gbm", k, seed, gbm(seed, n).fit(Xt_t[rows], y_k).predict(Xte_t))
            few_mlp = TorchMLPRegressor(seed=seed, val_frac=0, max_epochs=FIXED_EPOCHS,
                                        batch_size=min(256, n))
            score("fewshot_mlp", k, seed, few_mlp.fit(Xt_t[rows], y_k).predict(Xte_t))
            # Transfer 1: two-parameter recalibration of the Davis GBM.
            recal = LinearRegression().fit(dav_tr[rows, None], y_k)
            score("recal_gbm", k, seed, recal.predict(dav_te[:, None]))
            # Transfer 1b: the same, shrunk toward "trust Davis as-is".
            shr = shrunk_recal(dav_tr[rows], y_k)
            corr = shr.predict(np.column_stack([dav_te, np.ones_like(dav_te)]))
            score("recal_shrunk", k, seed, dav_te + corr, alpha=float(shr.alpha_))
            # Transfer 2: Davis prediction as an extra input feature.
            stack = gbm(seed, n).fit(np.column_stack([Xt_s[rows], dav_tr[rows]]), y_k)
            score("stack_gbm", k, seed, stack.predict(np.column_stack([Xte_s, dav_te])))
            # Transfer 3: fine-tune every layer of the Davis MLP, 10x smaller lr.
            ft = TorchMLPRegressor(seed=seed, init_from=src_models["mlp"], lr=1e-4, val_frac=0,
                                   max_epochs=FIXED_EPOCHS, batch_size=min(256, n))
            score("finetune_mlp", k, seed, ft.fit(Xt_s[rows], y_k).predict(Xte_s))
        # Fine-tuning copies weights; the Davis network itself must be unchanged.
        assert np.array_equal(mlp_before, src_models["mlp"].predict(Xte_s)), "source MLP changed"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(**vars(ap.parse_args()))
