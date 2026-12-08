"""Feature preprocessing as an sklearn ColumnTransformer.

Put it inside a Pipeline with the model; Pipeline.fit only ever sees train
rows, so the imputer, scaler and one-hot encoder are fit on train only.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from configs.features import BANNED_EVERYWHERE, CATEGORICAL


def make_preprocessor(features: list[str], banned: list[str] = ()) -> ColumnTransformer:
    bad = set(features) & (set(BANNED_EVERYWHERE) | set(banned))
    if bad:
        raise ValueError(f"banned features requested: {sorted(bad)}")
    cat = [f for f in features if f in CATEGORICAL]
    num = [f for f in features if f not in CATEGORICAL]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])  # dense output: the PyTorch models need a plain array, not a sparse matrix
