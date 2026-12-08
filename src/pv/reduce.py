"""Dimension reducers for Problem 3, all with fit / transform / inverse_transform.

    pca  - linear; explained variance = share of variance in the top d components
    kpca - RBF kernel PCA, fit on a fixed random sample of TRAIN rows (the kernel
           matrix is n x n: 21k^2 floats is ~3.5 GB). Explained variance = share
           of the kernel eigenvalues in the top d.
    ae   - PyTorch autoencoder (pv.nets.TorchAutoencoder); no explained variance

All are unsupervised: they never see a label. They sit after the scaler in the
Pipeline, so they're fit on train rows only, like everything else.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, KernelPCA

from .nets import TorchAutoencoder

DIMS = [2, 5, 10]


class SubsampledKernelPCA(BaseEstimator, TransformerMixin):
    def __init__(self, d=5, n_fit=2000, seed=0):
        self.d, self.n_fit, self.seed = d, n_fit, seed

    def fit(self, X, y=None):
        X = np.asarray(X)
        rows = np.random.default_rng(self.seed).choice(len(X), min(self.n_fit, len(X)),
                                                      replace=False)
        # fit_inverse_transform: also learn a map from the d components back to the
        # features (a kernel ridge fit), so we can measure reconstruction error.
        self.kpca_ = KernelPCA(n_components=self.d, kernel="rbf", fit_inverse_transform=True,
                               random_state=self.seed).fit(X[rows])
        # Explained variance: top-d eigenvalues of the centered kernel / all eigenvalues.
        all_eig = KernelPCA(kernel="rbf", random_state=self.seed).fit(X[rows]).eigenvalues_
        self.explained_variance_ratio_ = self.kpca_.eigenvalues_ / all_eig.sum()
        return self

    def transform(self, X):
        return self.kpca_.transform(np.asarray(X))

    def inverse_transform(self, Z):
        return self.kpca_.inverse_transform(Z)


def make_reducer(name: str, d: int, seed: int):
    if name == "pca":
        return PCA(n_components=d, random_state=seed)
    if name == "kpca":
        return SubsampledKernelPCA(d=d, seed=seed)
    if name == "ae":
        return TorchAutoencoder(d=d, seed=seed)
    raise ValueError(name)


def explained_variance(reducer) -> float | None:
    """Share of variance kept by the d components (PCA, KPCA); None for the AE."""
    evr = getattr(reducer, "explained_variance_ratio_", None)
    return None if evr is None else float(np.sum(evr))


def reconstruction_mse(reducer, X_scaled: np.ndarray) -> float:
    """Mean squared error of encode -> decode, in standardized feature units.
    Pass HELD-OUT (test) rows: this is the spec's hold-out reconstruction error."""
    X_hat = reducer.inverse_transform(reducer.transform(X_scaled))
    return float(np.mean((X_scaled - X_hat) ** 2))
