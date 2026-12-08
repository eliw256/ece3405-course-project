"""PyTorch models with sklearn's fit/predict interface.

_TorchNet holds the training loop (Adam, chronological early stopping).
Defaults are for regression (MSE on one output); subclasses say which network
to build and, for classification, override the target format and loss:
    TorchMLPRegressor  - rows (n, features), for the static P2 models
    TorchLSTMRegressor - windows (n, K, features), for the K=12 sequence variant
    TorchMLPClassifier - rows, class-weighted cross-entropy, for P1
    TorchAutoencoder   - rows -> d-dim bottleneck -> rows, for P3
Looking like sklearn estimators means the MLP goes in the same Pipeline as the
preprocessor, so the imputer/scaler are still fit on train rows only.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .seeds import set_seed


def _mlp(n_in: int, hidden, n_out: int) -> nn.Sequential:
    """Linear+ReLU layers of the given widths, then a linear output layer."""
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class _TorchNet(BaseEstimator):
    def __init__(self, lr=1e-3, weight_decay=1e-4, batch_size=256, max_epochs=200,
                 patience=15, val_frac=0.1, seed=0):
        # sklearn convention: __init__ only stores hyperparameters.
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.val_frac, self.seed = max_epochs, patience, val_frac, seed

    def _build(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    # Hooks. Regression defaults: float targets as a column, MSE loss.
    def _prep_y(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(y.astype(np.float32)).reshape(-1, 1)

    def _loss_fn(self) -> nn.Module:
        return nn.MSELoss()

    def _raw_predict(self, X) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            return self.model_(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy()

    def fit(self, X, y):
        set_seed(self.seed)
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        y = self._prep_y(np.asarray(y))

        # Early-stopping validation set = the LAST val_frac of the training rows.
        # Rows are in time order, so this is chronological, like the test split.
        # val_frac = 0: no validation, train exactly max_epochs and keep the final
        # weights (for tiny training sets, where a 1-row validation set is noise).
        early_stop = self.val_frac > 0
        if early_stop:
            n_val = max(1, int(len(X) * self.val_frac))
            X_tr, y_tr, X_va, y_va = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        else:
            X_tr, y_tr = X, y

        self.model_ = self._build(X.shape[-1])  # last axis = features, for rows or windows
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = self._loss_fn()
        # Shuffling mini-batches WITHIN the training rows is fine: the no-shuffle
        # rule is about the train/test split, and the split is already fixed.
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=self.batch_size,
                            shuffle=True, generator=torch.Generator().manual_seed(self.seed))

        best, best_state, bad = np.inf, None, 0
        self.val_curve_ = []                    # per-epoch validation MSE, for a learning curve
        for _ in range(self.max_epochs):
            self.model_.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(self.model_(xb), yb).backward()
                opt.step()
            if not early_stop:
                continue
            self.model_.eval()
            with torch.no_grad():
                val = loss_fn(self.model_(X_va), y_va).item()
            self.val_curve_.append(val)
            if val < best - 1e-6:               # improved: remember these weights
                best, best_state, bad = val, copy.deepcopy(self.model_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:        # no improvement for `patience` epochs
                    break
        if early_stop:
            self.model_.load_state_dict(best_state)  # roll back to the best epoch
        return self


class TorchMLPRegressor(RegressorMixin, _TorchNet):
    def __init__(self, hidden=(128, 64), lr=1e-3, weight_decay=1e-4, batch_size=256,
                 max_epochs=200, patience=15, val_frac=0.1, seed=0, init_from=None):
        super().__init__(lr, weight_decay, batch_size, max_epochs, patience, val_frac, seed)
        self.hidden = hidden
        # Optional: a fitted TorchMLPRegressor (same shape) to start from, i.e.
        # fine-tuning. Used by P5 to adapt a Davis-trained network to Amherst.
        self.init_from = init_from

    def _build(self, n_features: int) -> nn.Module:
        net = _mlp(n_features, self.hidden, 1)  # one output: normalized power
        if self.init_from is not None:
            net.load_state_dict(self.init_from.model_.state_dict())   # copy all weights
        return net

    def predict(self, X):
        return self._raw_predict(X).ravel()


class TorchMLPClassifier(ClassifierMixin, _TorchNet):
    """Same MLP, one output per class, cross-entropy weighted by inverse class
    frequency in the TRAIN labels (like sklearn's class_weight="balanced"), so
    rare classes (overcast) count as much as common ones (clear)."""

    def __init__(self, hidden=(128, 64), lr=1e-3, weight_decay=1e-4, batch_size=256,
                 max_epochs=200, patience=15, val_frac=0.1, seed=0, encoder_init=None):
        super().__init__(lr, weight_decay, batch_size, max_epochs, patience, val_frac, seed)
        self.hidden = hidden
        # Optional: a trained autoencoder encoder (same hidden widths) whose hidden
        # layers become this network's starting weights (used by P4's AE pretraining).
        self.encoder_init = encoder_init

    def _prep_y(self, y: np.ndarray) -> torch.Tensor:
        # Map labels to 0..C-1 and remember the weights before training starts.
        self.classes_, codes = np.unique(y, return_inverse=True)
        counts = np.bincount(codes, minlength=len(self.classes_))
        self.class_weight_ = len(codes) / (len(self.classes_) * counts)
        return torch.as_tensor(codes, dtype=torch.long)

    def _loss_fn(self) -> nn.Module:
        return nn.CrossEntropyLoss(weight=torch.as_tensor(self.class_weight_, dtype=torch.float32))

    def _build(self, n_features: int) -> nn.Module:
        net = _mlp(n_features, self.hidden, len(self.classes_))
        if self.encoder_init is not None:
            # Both are [Linear, ReLU, Linear, ReLU, ..., Linear]. Copy every hidden
            # Linear layer; the last layer differs (d codes vs C classes) and stays random.
            for i in range(0, 2 * len(self.hidden), 2):
                net[i].load_state_dict(self.encoder_init[i].state_dict())
        return net

    def predict(self, X):
        return self.classes_[self._raw_predict(X).argmax(axis=1)]   # highest score wins


class _AENet(nn.Module):
    """Encoder squeezes n features to d; decoder rebuilds the n features from d."""

    def __init__(self, n_features: int, d: int, hidden):
        super().__init__()
        self.encoder = _mlp(n_features, hidden, d)
        self.decoder = _mlp(d, tuple(reversed(hidden)), n_features)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class TorchAutoencoder(TransformerMixin, _TorchNet):
    """Unsupervised: trained to reproduce its own (scaled) input through a
    d-wide bottleneck. transform() gives the d bottleneck values;
    inverse_transform() decodes them back, for reconstruction error."""

    def __init__(self, d=5, hidden=(64, 32), lr=1e-3, weight_decay=1e-4, batch_size=256,
                 max_epochs=200, patience=15, val_frac=0.1, seed=0):
        super().__init__(lr, weight_decay, batch_size, max_epochs, patience, val_frac, seed)
        self.d, self.hidden = d, hidden

    def _prep_y(self, y: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(y.astype(np.float32))          # target = the whole input row

    def _build(self, n_features: int) -> nn.Module:
        return _AENet(n_features, self.d, self.hidden)

    def fit(self, X, y=None):                                  # y ignored: unsupervised
        return super().fit(X, np.asarray(X, dtype=np.float32))

    def _run(self, part: nn.Module, X) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            return part(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy()

    def transform(self, X):
        return self._run(self.model_.encoder, X)

    def inverse_transform(self, Z):
        return self._run(self.model_.decoder, Z)


class _LSTMNet(nn.Module):
    """LSTM over the K steps; the hidden state after the last step -> one number."""

    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                       # x: (batch, K, features)
        out, _ = self.lstm(x)                   # out: (batch, K, hidden), one per step
        return self.head(out[:, -1, :])         # use only the last step's summary


class TorchLSTMRegressor(RegressorMixin, _TorchNet):
    # Bigger batches and a tighter epoch budget than the MLP: an LSTM epoch costs
    # ~3-4 s on this CPU, vs well under 1 s for the MLP.
    def __init__(self, hidden=64, layers=1, dropout=0.0, lr=1e-3, weight_decay=1e-4,
                 batch_size=512, max_epochs=60, patience=8, val_frac=0.1, seed=0):
        super().__init__(lr, weight_decay, batch_size, max_epochs, patience, val_frac, seed)
        self.hidden, self.layers, self.dropout = hidden, layers, dropout

    def _build(self, n_features: int) -> nn.Module:
        return _LSTMNet(n_features, self.hidden, self.layers, self.dropout)

    def predict(self, X):
        return self._raw_predict(X).ravel()
