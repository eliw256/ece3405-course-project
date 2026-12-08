"""Problem 1: classify sky condition and power regime.

Labels (pv.labels):
    sky   - clear-sky index k = GHI / Clearsky GHI, fixed cuts 0.4 / 0.85
            (overcast / partly cloudy / clear). Features P1_SKY: weather + time,
            nothing that can rebuild k (no GHI, Clearsky GHI, DHI, DNI, power).
    power - Output Power terciles (low / medium / high), cut-points fit on each
            city's TRAIN rows. Features P1_POWER: irradiance + weather + time.
Every city, 3-yr and 6-yr history, seeds 0-2. Classes are weighted inversely
to their train frequency (clear sky is 67-86% of CA test rows), because the
metrics are balanced accuracy and macro F1.

Run: python scripts/p1_classification.py [--xlsx PATH] [--results PATH] [--seeds 0 1 2]
Faster: for s in 0 1 2; do OMP_NUM_THREADS=2 python scripts/p1_classification.py --seeds $s & done; wait
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline

from configs.features import BANNED_SKY, P1_POWER, P1_SKY
from pv.data import CITIES, DEFAULT_XLSX, SheetId, load_workbook
from pv.labels import POWER_NAMES, SKY_NAMES, fit_power_terciles, power_label, sky_label
from pv.metrics import classification
from pv.nets import TorchMLPClassifier
from pv.preprocess import make_preprocessor
from pv.results import RESULTS, log
from pv.seeds import SEEDS, set_seed
from pv.splits import make_split

MODELS = {   # name -> function(seed) returning an unfitted classifier
    "logreg": lambda seed: LogisticRegression(class_weight="balanced", max_iter=2000),
    "rf": lambda seed: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=2,
        random_state=seed),
    "gbm": lambda seed: HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, early_stopping=False, class_weight="balanced",
        random_state=seed),
    "mlp": lambda seed: TorchMLPClassifier(seed=seed),
}


def labels(task: str, split):
    """(features, banned, class names, y_train, y_test) for one task and split."""
    if task == "sky":
        return P1_SKY, BANNED_SKY, SKY_NAMES, sky_label(split.train), sky_label(split.test)
    cuts = fit_power_terciles(split.train)      # train rows only
    return (P1_POWER, [], POWER_NAMES,
            power_label(split.train, cuts), power_label(split.test, cuts))


def per_class(y_true, y_pred, names) -> dict[str, float]:
    """Recall and F1 for each class, e.g. recall_overcast, f1_clear."""
    ids = list(range(len(names)))
    rec = recall_score(y_true, y_pred, labels=ids, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=ids, average=None, zero_division=0)
    return {**{f"recall_{n}": r for n, r in zip(names, rec)},
            **{f"f1_{n}": f for n, f in zip(names, f1)}}


def main(xlsx=DEFAULT_XLSX, results=RESULTS, seeds=SEEDS) -> None:
    torch.set_num_threads(1)                    # parallelize across seed processes instead
    results = Path(results)
    preds_dir = results.parent / "preds" / "p1"
    sheets = load_workbook(xlsx)
    splits = {(c, h): make_split(sheets, c, h)
              for c in CITIES for h in (3, 6) if SheetId(c, h) in sheets}

    for task in ("sky", "power"):
        for (city, hist), s in splits.items():
            feats, banned, names, y_tr, y_te = labels(task, s)
            setup = f"{task}:{city}:{hist}yr"
            for name, make in MODELS.items():
                for seed in seeds:
                    set_seed(seed)
                    model = Pipeline([("pre", make_preprocessor(feats, banned)),
                                      ("model", make(seed))])
                    model.fit(s.train[feats], y_tr)
                    pred = model.predict(s.test[feats])
                    m = {**classification(y_te, pred), **per_class(y_te, pred, names)}
                    log("P1", setup, name, seed, m, path=results)
                    print(f"{setup:24} {name:7} seed{seed}  bal_acc {m['balanced_acc']:.4f}  "
                          f"macro_f1 {m['macro_f1']:.4f}")
                    if seed == SEEDS[0]:        # predictions for confusion matrices
                        preds_dir.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame({"timestamp": s.test["timestamp"], "true": y_te,
                                      "pred": pred}).to_csv(
                            preds_dir / f"{setup}__{name}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    main(**vars(ap.parse_args()))
