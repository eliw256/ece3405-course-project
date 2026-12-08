"""Gap-aware windows for the K=12 sequence models.

Rows are 30 min apart from 10:00 to 15:00 (11 per day), so a 12-step window
always crosses one night. We treat 15:00 -> 10:00 next day as a normal step
(an "expected" step). Any other jump (a dropped outage row, a missing day)
breaks the run, and no window may span a break.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=30)
OVERNIGHT = pd.Timedelta(hours=19)   # 15:00 -> 10:00 next day


def run_ids(ts: pd.Series) -> np.ndarray:
    """Integer id per row; a new id starts after every unexpected gap."""
    gaps = ts.diff()
    expected = (gaps == STEP) | (gaps == OVERNIGHT)
    expected.iloc[0] = True
    return (~expected).cumsum().to_numpy()


def window_end_indices(ts: pd.Series, k: int = 12) -> np.ndarray:
    """Row positions t such that rows t-k+1..t are one unbroken run."""
    ids = run_ids(ts.reset_index(drop=True))
    ends = np.arange(k - 1, len(ids))
    ok = ids[ends] == ids[ends - k + 1]
    return ends[ok]


def forecast_windows(X: np.ndarray, ts: pd.Series, k: int = 12, first_target: int = 0):
    """Forecasting windows: the k rows BEFORE row t are the input, row t is the target.

    Needs k+1 unbroken rows (the window and its target can't span a gap).
    `first_target` skips targets before that row position, so you can prepend
    the last k train rows as history and still score only test rows.
    Returns (inputs (n, k, f), target row positions (n,))."""
    ends = window_end_indices(ts, k + 1)        # runs of k+1 rows ending at the target
    ends = ends[ends >= first_target]
    idx = ends[:, None] + np.arange(-k, 0)[None, :]   # rows t-k .. t-1, never t itself
    return X[idx], ends


def make_windows(X: np.ndarray, y: np.ndarray, ts: pd.Series, k: int = 12):
    """X: (n, f) already-scaled features. Returns (n_win, k, f), (n_win,).
    Target is y at the window's last row; drop the target from X yourself
    (or keep only its PAST values) before calling."""
    ends = window_end_indices(ts, k)
    idx = ends[:, None] + np.arange(-k + 1, 1)[None, :]
    return X[idx], y[ends]
