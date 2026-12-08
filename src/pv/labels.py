"""Problem 1 labels.

Sky label: from k = GHI / Clearsky GHI with fixed physical cut-points, so no
fitting is needed.
Power terciles: cut-points fit on the TRAIN split only, per city, then applied
to test. Fitting on all data would leak the test distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SKY_CUTS = (0.4, 0.85)          # <0.4 overcast, 0.4-0.85 partly cloudy, >=0.85 clear
SKY_NAMES = ["overcast", "partly_cloudy", "clear"]
POWER_NAMES = ["low", "medium", "high"]


def sky_label(df: pd.DataFrame) -> pd.Series:
    k = df["clearsky_index"]
    lab = np.select([k < SKY_CUTS[0], k < SKY_CUTS[1]], [0, 1], default=2)
    return pd.Series(lab, index=df.index, name="sky").where(k.notna())


def fit_power_terciles(train: pd.DataFrame) -> tuple[float, float]:
    q1, q2 = train["power"].quantile([1 / 3, 2 / 3])
    return float(q1), float(q2)


def power_label(df: pd.DataFrame, cuts: tuple[float, float]) -> pd.Series:
    p = df["power"]
    lab = np.select([p < cuts[0], p < cuts[1]], [0, 1], default=2)
    return pd.Series(lab, index=df.index, name="power_tercile")
