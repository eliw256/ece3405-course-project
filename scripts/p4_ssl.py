"""Problem 4: semi-supervised sky classification (label efficiency).

Base task: the P1 sky label from the leak-free P1_SKY features. For each city,
seed and labeled fraction p, a random p of training rows keep their label
(pv.ssl.mask_labels); the rest are unlabeled (-1). Test = the full test window.

Pairs (semi-supervised vs its supervised-only baseline on the SAME labeled rows):
    st_logreg   self-training, logistic regression   vs  logreg
    st_gbm      self-training, GBM                   vs  gbm
    spread      label spreading on a 10-NN graph     vs  knn
    ae_mlp      AE-pretrained MLP (deep)             vs  mlp
p = 0.01, 0.05 (extra: where unlabeled data can matter), 0.10, 0.30, 0.50 (spec),
and 1.0 (supervised ceiling; semi-supervised models skipped, nothing is unlabeled).
Logged as P4, setup "sky:<city>:<hist>yr:p<percent>".

Run: python scripts/p4_ssl.py [--xlsx PATH] [--results PATH] [--seeds 0 1 2]
Faster: for s in 0 1 2; do python scripts/p4_ssl.py --seeds $s & done; wait
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from threadpoolctl import threadpool_limits

from configs.features import BANNED_SKY, P1_SKY
from pv.data import DEFAULT_XLSX, SheetId, load_workbook
from pv.labels import sky_label
from pv.metrics import classification
from pv.nets import TorchMLPClassifier
from pv.preprocess import make_preprocessor
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.splits import make_split
from pv.ssl import HIDDEN, UNLABELED, AEPretrainedMLP, mask_labels

CITIES = ["davis", "amherst"]
FRACS = [0.01, 0.05, 0.10, 0.30, 0.50, 1.0]
GBM = dict(max_iter=300, learning_rate=0.05, early_stopping=False, class_weight="balanced")

SUPERVISED = {   # trained on labeled rows only
    "logreg": lambda s: LogisticRegression(class_weight="balanced", max_iter=2000),
    "gbm": lambda s: HistGradientBoostingClassifier(**GBM, random_state=s),
    "knn": lambda s: KNeighborsClassifier(n_neighbors=10),
    "mlp": lambda s: TorchMLPClassifier(hidden=HIDDEN, seed=s),
}
SEMI = {         # trained on all rows, unlabeled ones marked -1
    # Self-training: predict the unlabeled rows, adopt predictions with probability
    # >= 0.9 as labels, refit, repeat (at most 10 rounds).
    "st_logreg": lambda s: SelfTrainingClassifier(
        LogisticRegression(class_weight="balanced", max_iter=2000), threshold=0.9),
    "st_gbm": lambda s: SelfTrainingClassifier(
        HistGradientBoostingClassifier(**GBM, random_state=s), threshold=0.9),
    # Label spreading: labels diffuse over a 10-nearest-neighbor graph of all rows;
    # alpha = 0.2 lets 20% of a known label be overwritten by its neighbors.
    "spread": lambda s: LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2),
    "ae_mlp": lambda s: AEPretrainedMLP(seed=s),
}


def main(xlsx=DEFAULT_XLSX, results=RESULTS, seeds=SEEDS) -> None:
    torch.set_num_threads(1)
    threadpool_limits(limits=2)                 # see p3_dimred.py: avoids thread contention
    results = Path(results)
    sheets = load_workbook(xlsx)
    for city in CITIES:
        hist = 6 if SheetId(city, 6) in sheets else 3
        s = make_split(sheets, city, hist)
        # The scaler sees all training FEATURES (unlabeled rows have features too).
        pre = make_preprocessor(P1_SKY, BANNED_SKY).fit(s.train[P1_SKY])
        X_tr, X_te = pre.transform(s.train[P1_SKY]), pre.transform(s.test[P1_SKY])
        y_full = sky_label(s.train).to_numpy().astype(int)
        y_te = sky_label(s.test).to_numpy().astype(int)
        for seed in seeds:
            for frac in FRACS:
                set_seed(seed)
                y_ssl = mask_labels(y_full, frac, seed)
                lab = y_ssl != UNLABELED
                setup = f"sky:{city}:{hist}yr:p{round(frac * 100)}"
                models = {n: (make, X_tr[lab], y_ssl[lab]) for n, make in SUPERVISED.items()}
                if frac < 1.0:
                    models |= {n: (make, X_tr, y_ssl) for n, make in SEMI.items()}
                for name, (make, X, y) in models.items():
                    model = make(seed)
                    if name == "knn":               # can't ask for more neighbors than labels
                        model.set_params(n_neighbors=min(10, len(y)))
                    pred = model.fit(X, y).predict(X_te)
                    m = {**classification(y_te, pred), "n_labeled": int(lab.sum())}
                    log("P4", setup, name, seed, m, path=results)
                    print(f"{setup:22} {name:10} seed{seed}  macro_f1 {m['macro_f1']:.4f}  "
                          f"bal_acc {m['balanced_acc']:.4f}  (labels {lab.sum()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(**vars(ap.parse_args()))
