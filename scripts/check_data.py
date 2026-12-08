"""Day-1 exit test. Run: python scripts/check_data.py [path/to/workbook.xlsx]

Prints which headers matched, then per city: train/test rows for 3-yr and
6-yr history, outages dropped, and the leak checks. Exits non-zero on failure.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from configs.features import BANNED_SKY, P1_POWER, P1_SKY
from pv.data import (DEFAULT_XLSX, SheetId, drop_empty_columns, load_workbook,
                     normalize_columns, parse_sheet_name)
from pv.splits import make_split

REQUIRED = sorted(set(P1_SKY + P1_POWER + ["power", "ghi", "clearsky_ghi"])
                  - {"doy_sin", "doy_cos", "hour_sin", "hour_cos"})


def main(path=DEFAULT_XLSX) -> int:
    ok = True
    raw = pd.read_excel(path, sheet_name=None, nrows=1)
    for name, df in raw.items():
        _, mapping = normalize_columns(drop_empty_columns(df))
        sid = parse_sheet_name(name)
        missing = [c for c in REQUIRED if c not in mapping.values()]
        unmatched = [c for c in df.columns if c not in mapping]
        print(f"{name!r:28} -> {sid.city}/{sid.years}yr  missing={missing} unmatched={unmatched}")
        ok &= not missing

    leak = set(P1_SKY) & set(BANNED_SKY)
    print(f"\nsky-label leak check: {'OK' if not leak else 'LEAK ' + str(sorted(leak))}")
    ok &= not leak

    sheets = load_workbook(path)

    # Profile each sheet: shape checks that must hold, plus counts to compare by eye.
    print(f"\n{'sheet':16} {'rows':>6} {'rows/day':>8} {'NaN pw':>6} {'zero pw':>7} {'max kW':>7}  dates")
    for sid, df in sorted(sheets.items(), key=lambda kv: (kv[0].city, kv[0].years)):
        per_day = df["timestamp"].dt.date.value_counts()
        times = df["timestamp"].dt.strftime("%H:%M")
        shape_ok = per_day.eq(11).all() and times.min() == "10:00" and times.max() == "15:00"
        print(f"{sid.city + ' ' + str(sid.years) + 'yr':16} {len(df):>6} "
              f"{per_day.min():>3}-{per_day.max():<4} {df['power'].isna().sum():>6} "
              f"{(df['power'] == 0).sum():>7} {df['power'].max():>7.1f}  "
              f"{df['timestamp'].min():%Y-%m-%d}..{df['timestamp'].max():%Y-%m-%d}"
              f"{'' if shape_ok else '  BAD SHAPE (want 11 rows/day, 10:00-15:00)'}")
        ok &= shape_ok

    # The fair 3-yr vs 6-yr comparison relies on the 3-yr sheet being the 6-yr
    # sheet's tail. Compare with a tolerance: Davis has ~1e-13 kW float noise.
    for sid in sheets:
        if sid.years == 6 and SheetId(sid.city, 3) in sheets:
            three, six = sheets[SheetId(sid.city, 3)], sheets[sid]
            tail = six.iloc[-len(three):].reset_index(drop=True)
            num = three.select_dtypes("number").columns
            same = (tail["timestamp"].equals(three["timestamp"])
                    and np.allclose(tail[num], three[num], equal_nan=True))
            print(f"{sid.city}: 3-yr sheet == tail of 6-yr sheet: {same}")
            ok &= same

    print(f"\n{'city':14} {'hist':>4} {'train':>6} {'test':>5} {'outages':>7}  test window")
    for city in sorted({s.city for s in sheets}):
        for hist in (3, 6):
            try:
                s = make_split(sheets, city, hist)
            except KeyError:
                continue
            print(f"{city:14} {hist:>4} {len(s.train):>6} {len(s.test):>5} "
                  f"{s.n_outages_dropped:>7}  {s.test['timestamp'].min()} .. {s.test['timestamp'].max()}")
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
