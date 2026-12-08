"""Guards for the rules the grade depends on. Run: pytest"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from configs.features import BANNED_SKY, P1_SKY
from pv.data import (SheetId, drop_empty_columns, flag_outages, load_workbook,
                     parse_sheet_name)
from pv.labels import fit_power_terciles, power_label, sky_label
from pv.preprocess import make_preprocessor
from pv.sequences import forecast_windows, make_windows, run_ids
from pv.splits import make_split
from tests.synthetic import write_workbook


@pytest.fixture(scope="module")
def sheets(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "wb.xlsx"
    write_workbook(p)
    return load_workbook(p)


def test_sheets_parsed(sheets):
    assert SheetId("santa_barbara", 6) in sheets and SheetId("amherst", 3) in sheets


@pytest.mark.parametrize("name, city, years", [
    ("Davis 5hr-daily '14-'16", "davis", 3),      # contains a "6" but is 3 years
    ("LaJolla 5hr-daily '11-'16", "la_jolla", 6),
    ("Snt.Barb 5hr-daily '14-'16", "santa_barbara", 3),
    ("Amhst 5hr-daily '18-'20", "amherst", 3),
])
def test_parse_real_sheet_names(name, city, years):
    assert parse_sheet_name(name) == SheetId(city, years)


def test_empty_unnamed_column_dropped():
    df = pd.DataFrame({"GHI": [1.0, 2.0], "Unnamed: 22": [np.nan, np.nan]})
    assert list(drop_empty_columns(df).columns) == ["GHI"]
    df.loc[0, "Unnamed: 22"] = 5.0                       # stray data: refuse to drop silently
    with pytest.raises(ValueError):
        drop_empty_columns(df)


def test_chronological_and_same_test_window(sheets):
    s3, s6 = make_split(sheets, "davis", 3), make_split(sheets, "davis", 6)
    assert s3.train["timestamp"].max() < s3.test["timestamp"].min()
    assert s3.test["timestamp"].equals(s6.test["timestamp"])
    assert len(s6.train) > len(s3.train)


def test_outage_dropped_from_train_only(sheets):
    assert make_split(sheets, "davis", 6).n_outages_dropped >= 1


def test_cloud_type_1_merged_into_clear(sheets):
    ct = pd.concat([df["cloud_type"] for df in sheets.values()])
    assert 1 not in set(ct) and 0 in set(ct)          # the synthetic data draws types 0-7


def test_snow_is_not_an_outage():
    # rows: fault (bright, dry ground), snow-covered (bright, albedo 0.87), dim, normal
    df = pd.DataFrame({"power": [0.0, 0.5, 0.0, 80.0], "ghi": [700, 700, 150, 700],
                       "albedo": [0.15, 0.87, 0.15, 0.15]})
    assert flag_outages(df, max_power=100).tolist() == [True, False, False, False]


def test_nan_targets_dropped_from_test(sheets):
    assert make_split(sheets, "amherst", 3).test["power"].notna().all()


def test_sky_features_dont_leak():
    assert not set(P1_SKY) & set(BANNED_SKY)


def test_power_target_banned():
    with pytest.raises(ValueError):
        make_preprocessor(["ghi", "power"])


def test_scaler_fit_on_train_only(sheets):
    s = make_split(sheets, "davis", 3)
    pre = make_preprocessor(["temperature", "cloud_type"]).fit(s.train)
    mean = pre.named_transformers_["num"].named_steps["scale"].mean_[0]
    assert mean == pytest.approx(s.train["temperature"].mean())


def test_terciles_from_train(sheets):
    s = make_split(sheets, "davis", 3)
    cuts = fit_power_terciles(s.train)
    counts = power_label(s.train, cuts).value_counts(normalize=True)
    assert counts.between(0.3, 0.37).all()
    assert sky_label(s.test).isin([0, 1, 2]).all()


def test_forecast_windows_use_only_the_past():
    ts = pd.Series(pd.date_range("2020-01-01 10:00", periods=11, freq="30min").append(
        pd.date_range("2020-01-02 10:00", periods=11, freq="30min")))
    ts = ts.drop(index=15).reset_index(drop=True)          # gap: runs of 15 and 6 rows
    X = np.arange(len(ts)).reshape(-1, 1)                  # feature = row position
    Xw, t = forecast_windows(X, ts, k=12)
    assert (t == [12, 13, 14]).all()                       # only the 15-row run has 13 rows
    assert (Xw[:, -1, 0] == t - 1).all()                   # last input is the row before target
    Xw, t = forecast_windows(X, ts, k=12, first_target=14)
    assert (t == [14]).all()


def test_windows_skip_gaps():
    ts = pd.Series(pd.date_range("2020-01-01 10:00", periods=11, freq="30min").append(
        pd.date_range("2020-01-02 10:00", periods=11, freq="30min")))
    assert len(set(run_ids(ts))) == 1                      # overnight is a normal step
    ts_gap = ts.drop(index=15).reset_index(drop=True)      # a dropped outage row
    assert len(set(run_ids(ts_gap))) == 2
    X, y = np.arange(len(ts_gap) * 2).reshape(-1, 2), np.arange(len(ts_gap))
    ids = run_ids(ts_gap)
    Xw, yw = make_windows(X, y, ts_gap, k=12)
    assert len(Xw) == 15 - 12 + 1                          # only the 15-row run fits k=12
    rows = Xw[:, :, 0] // 2
    assert (ids[rows] == ids[rows[:, :1]]).all()           # no window spans the gap
    Xw, yw = make_windows(X[:], y, ts_gap, k=5)
    assert Xw.shape[1:] == (5, 2) and (yw == Xw[:, -1, 0] // 2).all()


def _log_rows(path, seed):
    from pv.results import log
    for i in range(50):
        log("PX", f"setup{i}", "model", seed, {"a": 1.0, "b": 2.0}, path=path)


def test_parallel_logging_writes_one_header(tmp_path):
    # Seeds run as parallel processes appending to one results.csv. Starting
    # from no file, they used to each write a header line.
    import multiprocessing as mp
    path = tmp_path / "results.csv"
    procs = [mp.get_context("spawn").Process(target=_log_rows, args=(path, s)) for s in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    lines = path.read_text().splitlines()
    assert sum(line.startswith("time_utc") for line in lines) == 1
    assert len(pd.read_csv(path)) == 4 * 50 * 2
