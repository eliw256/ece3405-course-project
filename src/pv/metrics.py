"""Metrics the spec asks for."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error)


def regression(y_true, y_pred, capacity: float) -> dict[str, float]:
    """RMSE and MAE in kW plus nRMSE = RMSE / capacity, so cities compare across
    scales. Pass the TRAIN max power as capacity."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse_kw": rmse, "nrmse": rmse / capacity, "mae_kw": mae}


def classification(y_true, y_pred) -> dict[str, float]:
    return {"balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}
