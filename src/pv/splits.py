"""Chronological splits with ONE fixed test window per city.

Test window = the last 20% (by row order) of the city's 3-yr sheet. Train =
every earlier row of whichever history you pick (3-yr or 6-yr). Because the
3-yr sheet is exactly the tail of the 6-yr sheet, both histories are scored on
the same test rows, so the 3-yr vs 6-yr comparison is fair.

Cleaning differs by side:
    train: drop NaN targets AND outage rows (Eli's rule, see data.flag_outages;
           snow-covered rows are not outages and stay)
    test:  drop NaN targets only (you can't score a missing label);
           outages stay in, because the real world has outages.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import SheetId, flag_outages

TEST_FRAC = 0.20


@dataclass
class Split:
    city: str
    history: int          # years of training history requested (3 or 6)
    test_start: pd.Timestamp
    train: pd.DataFrame
    test: pd.DataFrame
    n_outages_dropped: int


def test_start(sheets: dict[SheetId, pd.DataFrame], city: str) -> pd.Timestamp:
    three = sheets[SheetId(city, 3)]
    return three["timestamp"].iloc[int(len(three) * (1 - TEST_FRAC))]


def make_split(sheets: dict[SheetId, pd.DataFrame], city: str, history: int = 3) -> Split:
    if SheetId(city, history) not in sheets:
        raise KeyError(f"no {history}-yr sheet for {city}")
    t0 = test_start(sheets, city)
    hist = sheets[SheetId(city, history)]
    three = sheets[SheetId(city, 3)]

    train = hist[hist["timestamp"] < t0].dropna(subset=["power"])
    max_power = train["power"].max()  # from train only
    outage = flag_outages(train, max_power)
    train = train[~outage].reset_index(drop=True)

    test = three[three["timestamp"] >= t0].dropna(subset=["power"]).reset_index(drop=True)

    assert train["timestamp"].max() < test["timestamp"].min(), "train/test overlap"
    return Split(city, history, t0, train, test, int(outage.sum()))
