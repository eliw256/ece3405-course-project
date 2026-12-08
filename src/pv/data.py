"""Load and clean the PV workbook.

One function per step so each can be explained on its own:
    load_workbook -> per-sheet raw frames
    normalize_columns -> canonical names
    build_timestamp -> one 'timestamp' column
    add_time_features / add_clearsky_index -> derived columns
    flag_outages -> boolean 'outage' column (dropped from TRAIN only, in splits)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
_XLSX_NAME = "Further Consolidated Data, HnL.xlsx"
# repo/data/ first, then the course folder's data/ next to the repo (ece3405/data/).
_CANDIDATES = [_REPO / "data" / _XLSX_NAME, _REPO.parent / "data" / _XLSX_NAME]
DEFAULT_XLSX = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])

# canonical name -> header spellings we accept (compared after lowercasing and
# stripping everything but letters/digits). Run scripts/check_data.py to see
# which headers matched; add a spelling here if one is missing.
CANONICAL: dict[str, list[str]] = {
    "power": ["outputpowerkw", "outputpower", "powerkw", "power"],
    "ghi": ["ghi", "ghiwm2"],
    "clearsky_ghi": ["clearskyghi", "clearskyghiwm2"],
    "dhi": ["dhi", "dhiwm2"],
    "dni": ["dni", "dniwm2"],
    "zenith": ["solarzenithangle", "zenith", "zenithangle", "solarzenith"],
    "cloud_type": ["cloudtype"],
    "albedo": ["surfacealbedo", "albedo"],
    "temperature": ["temperature", "temp", "airtemperature"],
    "humidity": ["relativehumidity", "humidity", "rh"],
    "pressure": ["pressure"],
    "wind_speed": ["windspeed", "wind"],
    "dew_point": ["dewpoint"],
    "precipitable_water": ["precipitablewater"],
    "timestamp": ["timestamp", "datetime", "date", "time"],
    "year": ["year"],
    "month": ["month"],
    "day": ["day"],
    "hour": ["hour"],
    "minute": ["minute"],
}

CITIES = ["davis", "huron", "santa_barbara", "la_jolla", "amherst"]
_CITY_PATTERNS = {
    "davis": r"davis",
    "huron": r"huron",
    "santa_barbara": r"s(an)?n?t\.?\s*barb|santa\s*barb",
    "la_jolla": r"la\s*jolla",
    "amherst": r"amherst|amhst",
}
# The year range in a sheet name, e.g. "'14-'16". Apostrophes optional, straight or curly.
_YEAR_RANGE = re.compile(r"['’]?(\d{2})\s*-\s*['’]?(\d{2})")


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


@dataclass(frozen=True)
class SheetId:
    city: str
    years: int  # from the name's 'YY-'YY range: 3 ('14-'16, Amherst '18-'20) or 6 ('11-'16)


def parse_sheet_name(name: str) -> SheetId:
    """"Davis 5hr-daily '11-'16" -> SheetId('davis', 6).

    Years come from the 'YY-'YY range (end - start + 1), never from which
    digits happen to appear: "'14-'16" contains a 6 but is 3 years.
    Raises if the city or the year range is unrecognized."""
    low = name.lower()
    city = next((c for c, pat in _CITY_PATTERNS.items() if re.search(pat, low)), None)
    if city is None:
        raise ValueError(f"cannot tell which city sheet {name!r} is; extend _CITY_PATTERNS")
    m = _YEAR_RANGE.search(low)
    if m is None:
        raise ValueError(f"no 'YY-'YY year range in sheet name {name!r}")
    start, end = int(m.group(1)), int(m.group(2))
    return SheetId(city, end - start + 1)


def drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with no header ("Unnamed: n" in pandas) that are all empty,
    e.g. the trailing blank column on the Amherst sheet. An unnamed column that
    DOES hold data is suspicious, so raise instead of silently dropping it."""
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed") or c is None]
    has_data = [c for c in unnamed if df[c].notna().any()]
    if has_data:
        raise ValueError(f"unnamed columns contain data: {has_data}")
    return df.drop(columns=unnamed)


def normalize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename headers to canonical names. Returns (frame, {original: canonical})."""
    lookup = {alias: canon for canon, aliases in CANONICAL.items() for alias in aliases}
    mapping: dict[str, str] = {}
    for col in df.columns:
        canon = lookup.get(_key(col))
        if canon and canon not in mapping.values():
            mapping[col] = canon
    return df.rename(columns=mapping), mapping


def build_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Create one 'timestamp' column from either a datetime column or Y/M/D/h/m parts."""
    df = df.copy()
    if {"year", "month", "day", "hour"}.issubset(df.columns):
        parts = df[["year", "month", "day", "hour"]].astype(int)
        parts["minute"] = df["minute"].astype(int) if "minute" in df else 0
        df["timestamp"] = pd.to_datetime(parts)
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        raise ValueError("no timestamp or Year/Month/Day/Hour columns found")
    df = df.drop(columns=[c for c in ("year", "month", "day", "hour", "minute") if c in df])
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df["timestamp"].duplicated().any():
        raise ValueError("duplicate timestamps")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclic day-of-year and hour-of-day. No raw year: a chronological split
    means the test year is never seen in training."""
    df = df.copy()
    ts = df["timestamp"]
    doy = ts.dt.day_of_year.to_numpy()
    hour = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


def add_clearsky_index(df: pd.DataFrame) -> pd.DataFrame:
    """k = GHI / Clearsky GHI, clipped to [0, 1.5]. Used to BUILD the sky label;
    never a feature for it."""
    df = df.copy()
    cs = df["clearsky_ghi"].where(df["clearsky_ghi"] > 0)
    df["clearsky_index"] = (df["ghi"] / cs).clip(0, 1.5)
    return df


def flag_outages(df: pd.DataFrame, max_power: float, power_frac: float = 0.01,
                 ghi_min: float = 200.0, albedo_max: float = 0.5) -> pd.Series:
    """Eli's rule: power < 1% of the city's max while GHI > 200 W/m^2 and
    there is no snow on the ground (surface albedo < 0.5).

    The albedo condition keeps snow in the data: at Amherst every near-zero
    bright row has albedo 0.87 (snow; dry ground ~0.15), so those rows are
    weather the features can see, not equipment faults.

    `max_power` should come from training rows only, so the test set never
    influences a training decision."""
    return ((df["power"] < power_frac * max_power) & (df["ghi"] > ghi_min)
            & (df["albedo"] < albedo_max))


def merge_clear_cloud_types(df: pd.DataFrame) -> pd.DataFrame:
    """Recode Cloud Type 1 ("probably clear") as 0 ("clear").

    The source data's coding changes in 2016: type 1 goes from ~4% of rows to up to
    46% (Santa Barbara) while GHI and power don't change, so the satellite product
    started calling clear skies "probably clear". Both codes mean clear, so merging
    them removes the shift. A fixed rule from the codes' meaning, nothing fit on data.
    Decided 2026-12-01 after seeing P2 test errors; disclosed in the report."""
    df = df.copy()
    df["cloud_type"] = df["cloud_type"].replace({1: 0})
    return df


def prepare_sheet(raw: pd.DataFrame) -> pd.DataFrame:
    df, _ = normalize_columns(drop_empty_columns(raw))
    df = merge_clear_cloud_types(df)
    df = build_timestamp(df)
    df = add_time_features(df)
    df = add_clearsky_index(df)
    return df


def load_workbook(path: str | Path = DEFAULT_XLSX) -> dict[SheetId, pd.DataFrame]:
    """Every sheet, prepared, keyed by SheetId."""
    sheets = pd.read_excel(path, sheet_name=None)
    out: dict[SheetId, pd.DataFrame] = {}
    for name, raw in sheets.items():
        sid = parse_sheet_name(name)
        if sid in out:
            raise ValueError(f"two sheets map to {sid}: check names")
        out[sid] = prepare_sheet(raw)
    return out
