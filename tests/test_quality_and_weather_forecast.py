"""Quality channel (item 2) and weather-forecast contract (item 4)."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.quality import fit_quality_thresholds, quality_channel
from src.data.weather_forecast import align_weather_forecast, load_weather_forecasts


def test_quality_grades_zero_extreme_and_ordinary():
    rng = np.random.default_rng(1)
    train = [rng.normal(1000, 50, 5000), rng.normal(200, 10, 5000)]
    thresholds = fit_quality_thresholds(train)
    demand = np.array([[1000.0, 0.0, 5000.0, np.nan],
                       [200.0, 205.0, 0.0, 50.0]])
    nodes = np.array([0, 1])
    q = quality_channel(demand, nodes, thresholds)
    np.testing.assert_array_equal(q[0], [0.0, 0.5, 1.0, 0.0])
    # Region 1: 50 MW is below its training lower quantile -> extreme;
    # zero grades 0.5 as its own audited category.
    np.testing.assert_array_equal(q[1], [0.0, 0.0, 0.5, 1.0])


def test_quality_thresholds_come_from_training_only():
    thresholds = fit_quality_thresholds([np.arange(1000.0)])
    # Thresholds are a function of the training array alone; extreme test
    # values cannot move them.
    assert thresholds["upper"][0] < 1000.0
    try:
        fit_quality_thresholds([np.array([np.nan, np.nan])])
    except ValueError:
        pass
    else:
        raise AssertionError("empty training region must raise")


def _write_archive(directory, state="ON"):
    rows = []
    # Two issuances for the same target hours: the later (but still
    # pre-issuance) one must win; a post-issuance row must never be used.
    for issued, temp in [("2024-07-09 12:00", 20.0),
                         ("2024-07-09 22:00", 21.0),
                         ("2024-07-10 05:00", 99.0)]:
        for h in range(24):
            rows.append({"issued_at": issued,
                         "target_at": pd.Timestamp("2024-07-10") + pd.Timedelta(hours=h),
                         "temperature_c": temp, "relative_humidity": 50.0,
                         "wind_speed_ms": 3.0})
    pd.DataFrame(rows).to_csv(Path(directory) / f"{state}.csv", index=False)


def test_weather_forecast_latest_eligible_issuance_wins():
    with tempfile.TemporaryDirectory() as tmp:
        _write_archive(tmp)
        frames = load_weather_forecasts(tmp, ["ON"])
        targets = pd.date_range("2024-07-10", periods=24, freq="h")
        values, mask = align_weather_forecast(
            frames["ON"], pd.Timestamp("2024-07-10 03:00"), targets)
        assert mask.all()
        assert (values[:, 0] == 21.0).all()  # not 20 (older), never 99 (future)


def test_weather_forecast_missing_archive_raises_contract():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            load_weather_forecasts(tmp, ["ON"])
        except FileNotFoundError as exc:
            assert "never substituted" in str(exc)
        else:
            raise AssertionError("missing archive must raise, not fall back")


def test_weather_forecast_uncovered_hours_stay_missing():
    with tempfile.TemporaryDirectory() as tmp:
        _write_archive(tmp)
        frames = load_weather_forecasts(tmp, ["ON"])
        targets = pd.date_range("2024-08-01", periods=24, freq="h")
        values, mask = align_weather_forecast(
            frames["ON"], pd.Timestamp("2024-07-31 03:00"), targets)
        assert not mask.any() and np.isnan(values).all()
