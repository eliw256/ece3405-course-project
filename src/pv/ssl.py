"""Semi-supervised helpers for Problem 4.

Convention (sklearn's): an unlabeled training row has label -1. Semi-supervised
models get every training row (features for all, labels for some); their
supervised-only baselines get only the labeled rows.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from .nets import TorchAutoencoder, TorchMLPClassifier

UNLABELED = -1
HIDDEN = (64, 32)       # shared by the AE encoder and both MLPs, so weights line up


def mask_labels(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Keep the labels of a random `frac` of rows (exact count); set the rest to -1.
    Random, not chronological: the spec says "randomly withhold labels"."""
    y = np.asarray(y).copy()
    keep = np.random.default_rng(seed).choice(len(y), int(round(frac * len(y))), replace=False)
    out = np.full(len(y), UNLABELED, dtype=y.dtype)
    out[keep] = y[keep]
    return out


class AEPretrainedMLP(ClassifierMixin, BaseEstimator):
    """Deep semi-supervised classifier in two stages:
    1. an autoencoder learns from ALL training rows (this is where the unlabeled
       data is used: it shapes the hidden layers);
    2. an MLP starting from the encoder's hidden layers is fine-tuned on the
       labeled rows only (class-weighted cross-entropy)."""

    def __init__(self, d=10, seed=0):
        self.d, self.seed = d, seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
        ae = TorchAutoencoder(d=self.d, hidden=HIDDEN, seed=self.seed).fit(X)
        lab = y != UNLABELED
        self.clf_ = TorchMLPClassifier(hidden=HIDDEN, encoder_init=ae.model_.encoder,
                                       seed=self.seed).fit(X[lab], y[lab])
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, X):
        return self.clf_.predict(X)
