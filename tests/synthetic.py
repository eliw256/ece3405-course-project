"""A small fake workbook with the real file's shape: real sheet names and
headers, 30-min rows 10:00-15:00, 3-yr sheets equal to the tail of 6-yr
sheets, one outage, NaN test targets, and Amherst's empty trailing column.

Sheet names copy the real ones exactly (the '14-'16 name contains a "6", which
is what broke the old loader). The synthetic dates are much shorter than the
names claim; only the names decide 3-yr vs 6-yr."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sheet(start: str, days: int, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    ts = pd.DatetimeIndex([d + pd.Timedelta(minutes=30 * i) + pd.Timedelta(hours=10)
                           for d in dates for i in range(11)])
    n = len(ts)
    cs = 900 * np.sin(np.pi * (ts.hour + ts.minute / 60 - 6) / 12).to_numpy().clip(0.1)
    k = rng.uniform(0.2, 1.05, n)
    ghi = cs * k
    # Same column order as the real workbook.
    return pd.DataFrame({
        "Year": ts.year, "Month": ts.month, "Day": ts.day, "Hour": ts.hour, "Minute": ts.minute,
        "DHI": ghi * 0.3, "DNI": ghi * 0.8, "GHI": ghi,
        "Clearsky DHI": cs * 0.1, "Clearsky DNI": cs * 0.9, "Clearsky GHI": cs,
        "Cloud Type": rng.integers(0, 8, n), "Dew Point": rng.normal(8, 4, n),
        "Solar Zenith Angle": rng.uniform(20, 70, n), "Surface Albedo": 0.2,
        "Wind Speed": rng.uniform(0, 8, n), "Precipitable Water": rng.uniform(0.5, 3, n),
        "Wind Direction": rng.uniform(0, 360, n), "Relative Humidity": rng.uniform(20, 90, n),
        "Temperature": rng.normal(20, 5, n), "Pressure": 1010.0,
        "Output Power": ghi * 0.25 + rng.normal(0, 2, n),
    })


def write_workbook(path) -> None:
    rng = np.random.default_rng(0)
    sheets = {}
    for city in ["Davis", "Huron", "Snt.Barb", "LaJolla"]:
        six = make_sheet("2011-01-01", 200, rng)
        three = six.iloc[len(six) // 2:].reset_index(drop=True)
        sheets[f"{city} 5hr-daily '11-'16"] = six
        sheets[f"{city} 5hr-daily '14-'16"] = three
    amh = make_sheet("2018-01-01", 100, rng)
    amh.loc[len(amh) - 20: len(amh) - 17, "Output Power"] = np.nan   # NaN test rows
    amh[""] = np.nan     # blank trailing header like the real file (pandas skips it on read)
    sheets["Amhst 5hr-daily '18-'20"] = amh
    sheets["Davis 5hr-daily '11-'16"].loc[50, ["GHI", "Output Power"]] = [700.0, 0.0]  # outage in train
    with pd.ExcelWriter(path) as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
