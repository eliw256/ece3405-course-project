"""Feature lists per problem. These are Eli's decisions (roadmap doc, 2026-11-30).

Every name here is a *canonical* column name (see pv.data.CANONICAL). Time
features (doy_sin, ...) are derived in pv.data.add_time_features.

Leak rule for the sky label: a feature is banned if it, alone or combined with
others, can rebuild k = GHI / Clearsky GHI. That rules out GHI, Clearsky GHI,
DHI + DNI (DHI + DNI*cos(zenith) ~= GHI within 0.5 W/m^2), and Output Power
(corr with GHI 0.97 at Davis).
"""

TIME = ["doy_sin", "doy_cos", "hour_sin", "hour_cos"]

WEATHER = [
    "cloud_type",
    "zenith",
    "albedo",
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "dew_point",
    "precipitable_water",
]

# Problem 1, sky-condition label (clear / partly cloudy / overcast).
P1_SKY = WEATHER + TIME

# Problem 1, power-tercile label (low / medium / high). Irradiance is allowed;
# Output Power and its lags are not.
P1_POWER = ["dhi", "dni", "ghi"] + WEATHER + TIME

# Problem 2, Output Power regression from concurrent weather (no power lags;
# those belong to the K=12 sequence variant). Clear-sky GHI and the clear-sky
# index are allowed here: they're only banned for the sky label they define.
P2 = ["dhi", "dni", "ghi", "clearsky_ghi", "clearsky_index"] + WEATHER + TIME

# Columns that must never appear in any feature list.
TARGET = "power"
BANNED_EVERYWHERE = [TARGET]
BANNED_SKY = ["ghi", "clearsky_ghi", "clearsky_index", "dhi", "dni", "power"]

# One-hot encode these (unknown categories ignored at test time).
CATEGORICAL = ["cloud_type"]
