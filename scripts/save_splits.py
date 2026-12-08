"""Save the exact train/test row indices of every split (reproducibility, brief §7).

Each split is stored as runs of consecutive sheet rows, which is exact and
small: train is one block minus the rows dropped as NaN/outage, test is one
block minus NaN rows. One line per run in results/splits.csv:
    sheet, city, history, part (train/test), first_row, last_row, n_rows,
    first_timestamp, last_timestamp
Rows are 0-based data rows of the sheet; the Excel row number is row + 2
(row 1 holds the headers). The script rebuilds every split from the runs and
checks it matches make_split row for row before writing.

Run: python scripts/save_splits.py [--xlsx PATH] [--out results/splits.csv]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pv.data import DEFAULT_XLSX, SheetId, load_workbook
from pv.results import RESULTS
from pv.splits import make_split


def runs(rows: np.ndarray) -> list[tuple[int, int]]:
    """Sorted row numbers -> (first, last) of each block of consecutive rows."""
    breaks = np.flatnonzero(np.diff(rows) != 1)
    starts = np.r_[rows[0], rows[breaks + 1]]
    ends = np.r_[rows[breaks], rows[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def sheet_rows(sheet: pd.DataFrame, part: pd.DataFrame) -> np.ndarray:
    """Position in the sheet of every row of a split part, found by timestamp."""
    pos = pd.Series(np.arange(len(sheet)), index=sheet["timestamp"])
    assert pos.index.is_unique, "timestamps must be unique within a sheet"
    return pos.loc[part["timestamp"]].to_numpy()


def main(xlsx=DEFAULT_XLSX, out=RESULTS.parent / "splits.csv") -> None:
    sheets = load_workbook(xlsx)
    names = pd.ExcelFile(xlsx).sheet_names          # same order as load_workbook
    sheet_name = dict(zip(sheets, names))
    lines = []
    for sid in sorted(sheets, key=lambda s: (s.city, s.years)):
        s = make_split(sheets, sid.city, sid.years)
        # Test rows always come from the 3-yr sheet; train from the chosen history.
        for part, frame, src in (("train", s.train, sid), ("test", s.test, SheetId(sid.city, 3))):
            sheet = sheets[src]
            rows = sheet_rows(sheet, frame)
            assert np.all(np.diff(rows) > 0), "split rows must keep sheet order"
            rebuilt = np.concatenate([np.arange(a, b + 1) for a, b in runs(rows)])
            assert np.array_equal(rebuilt, rows)
            assert sheet["timestamp"].to_numpy()[rebuilt].tolist() == frame["timestamp"].tolist()
            for a, b in runs(rows):
                lines.append({"sheet": sheet_name[src], "city": sid.city, "history": sid.years,
                              "part": part, "first_row": a, "last_row": b, "n_rows": b - a + 1,
                              "first_timestamp": sheet["timestamp"].iloc[a],
                              "last_timestamp": sheet["timestamp"].iloc[b]})
            print(f"{sid.city:14} {sid.years}yr {part:5}: {len(rows):6} rows in {len(runs(rows))} runs")
    pd.DataFrame(lines).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--out", default=RESULTS.parent / "splits.csv")
    main(**vars(ap.parse_args()))
