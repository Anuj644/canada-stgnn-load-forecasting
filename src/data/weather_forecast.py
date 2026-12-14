"""Archived next-day weather FORECAST inputs (improvement 4) -- data contract.

STATUS: BLOCKED ON DATA ACQUISITION. The repository contains historical
OBSERVED weather only. Observed target-day weather must never be substituted
for a forecast: at 23:00 issuance it does not exist yet, and training on it
would leak the future. This module implements the input plumbing and the
data contract so the feature can be switched on the day a real forecast
archive is acquired; until then the flag stays off and enabling it without
the files raises with this contract in the message.

Data contract (one CSV per region in the configured directory):

    <weather_forecast_dir>/<STATE>.csv     e.g. ON.csv, QC.csv, ...

Columns (exact names):
    issued_at            UTC timestamp the forecast was issued (ISO 8601)
    target_at            UTC timestamp of the forecast valid hour start
    temperature_c        forecast air temperature, degrees C
    relative_humidity    forecast relative humidity, %
    wind_speed_ms        forecast wind speed, m/s

Rules enforced by ``load_weather_forecasts`` / ``align_weather_forecast``:
- For a sample issued at time T, only rows with issued_at <= T may be used,
  and among those the LATEST issuance wins (the forecast the operator
  actually held). Rows issued after T are never read into features.
- target_at must cover the sample's 24 target hours; missing hours stay
  missing (mask 0), never filled from observations.
- Duplicate (issued_at, target_at) rows are an error, not silently deduped.

Suggested acquisition routes (not yet done): ECCC archived deterministic
forecasts (e.g. GDPS/RDPS GRIB archives), or a commercial archive with
issue-time stamps. Whatever the source, issue timestamps are mandatory:
a forecast without an issue time cannot be proven available at issuance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FORECAST_COLUMNS = ["temperature_c", "relative_humidity", "wind_speed_ms"]
REQUIRED_COLUMNS = ["issued_at", "target_at", *FORECAST_COLUMNS]

CONTRACT = (
    "Archived weather-forecast data not found. Expected one CSV per region "
    "at <weather_forecast_dir>/<STATE>.csv with columns "
    "issued_at,target_at,temperature_c,relative_humidity,wind_speed_ms "
    "(UTC timestamps). Observed weather is never substituted. "
    "See src/data/weather_forecast.py for the full contract."
)


def load_weather_forecasts(directory, states):
    """Load and validate per-region forecast archives.

    Returns {state: DataFrame sorted by (issued_at, target_at)} with
    datetime64 UTC-naive issued_at/target_at columns.
    Raises FileNotFoundError with the contract if any region file is absent.
    """
    directory = Path(directory)
    frames = {}
    for state in states:
        path = directory / f"{state}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{CONTRACT} Missing: {path}")
        frame = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        frame = frame[REQUIRED_COLUMNS].copy()
        for col in ("issued_at", "target_at"):
            frame[col] = pd.to_datetime(frame[col], utc=True).dt.tz_localize(None)
        if frame.duplicated(["issued_at", "target_at"]).any():
            raise ValueError(f"{path}: duplicate (issued_at, target_at) rows")
        frames[state] = frame.sort_values(["issued_at", "target_at"]).reset_index(drop=True)
    return frames


def align_weather_forecast(frame, issued_at, targets):
    """Forecast values for one sample's target hours, as held at issuance.

    ``frame``: one region's archive from ``load_weather_forecasts``.
    ``issued_at``: sample issue time (UTC-naive). ``targets``: DatetimeIndex
    of target hour starts. Returns (values, mask): float32 (len(targets), 3)
    with NaN where no eligible forecast exists, and a bool observed mask.
    Only rows issued at or before ``issued_at`` are eligible; the latest
    eligible issuance per target hour wins.
    """
    targets = pd.DatetimeIndex(targets)
    eligible = frame.loc[frame.issued_at <= pd.Timestamp(issued_at)]
    values = np.full((len(targets), len(FORECAST_COLUMNS)), np.nan, dtype=np.float32)
    if len(eligible):
        latest = (eligible.sort_values("issued_at")
                  .drop_duplicates("target_at", keep="last")
                  .set_index("target_at"))
        hit = latest.reindex(targets)
        values = hit[FORECAST_COLUMNS].to_numpy(dtype=np.float32)
    return values, np.isfinite(values)
