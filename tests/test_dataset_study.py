"""Protect the study's time, missingness and extrema definitions."""
import numpy as np
import pandas as pd
import pytest

from src.data.dataset_study import coverage, daily_statistics, profile_variable, study_scope, feature_meaning


def test_daily_extrema_exclude_incomplete_and_non_24_hour_days():
    days = []
    for day, count in [("2023-01-01", 24), ("2023-01-02", 24), ("2023-01-03", 23)]:
        times = pd.date_range(day, periods=count, freq="h")
        days.append(pd.DataFrame({"time": times, "local_time": times, "entity": "ON", "demand": np.arange(count, dtype=float)}))
    frame = pd.concat(days, ignore_index=True)
    frame.loc[frame.time.eq("2023-01-02 05:00"), "demand"] = np.nan
    daily = daily_statistics(frame, "demand")
    assert len(daily) == 1
    assert daily.iloc[0].peak == 23
    assert daily.iloc[0].trough == 0
    assert daily.iloc[0].peak_hour == 23


def test_peak_ties_choose_first_hour_and_nonfinite_days_are_excluded():
    index = pd.date_range("2023-01-01", periods=48, freq="h")
    frame = pd.DataFrame({"time": index, "entity": "ON", "demand": 10.})
    frame.loc[25, "demand"] = np.inf
    daily = daily_statistics(frame, "demand")
    assert len(daily) == 1
    assert daily.iloc[0].peak_hour == 0


def test_training_scope_uses_canadian_local_dates():
    frame = pd.DataFrame({"time": pd.to_datetime(["2024-01-01 04:00", "2024-01-01 05:00"]),
                          "local_time": pd.to_datetime(["2023-12-31 23:00", "2024-01-01 00:00"])})
    selected = study_scope({"frame": frame}, "canada")
    assert len(selected) == 1
    assert selected.iloc[0].time == pd.Timestamp("2024-01-01 04:00")


def test_missing_timestamp_counts_against_brazilian_archive_coverage():
    frame = pd.DataFrame({"entity": ["A", "A", "B", "B", "B"],
        "time": pd.to_datetime(["2017-01-01 00:00", "2017-01-01 02:00", "2017-01-01 00:00", "2017-01-01 01:00", "2017-01-01 02:00"]),
        "load": [1., 3., 1., 2., 3.]})
    result = coverage(frame, "load").set_index("entity")
    assert result.loc["A", "missing_timestamp_hours"] == 1
    assert np.isclose(result.loc["A", "missing_demand_pct"], 100/3)


def test_absent_feature_is_not_treated_as_zero_or_constant_observation():
    frame = pd.DataFrame({"entity": ["A"] * 3, "feature": [np.nan] * 3, "load": [1., 2., 3.]})
    row = profile_variable(frame, "feature", "load").iloc[0]
    assert row.observed == 0
    assert row.missing_pct == 100
    assert row["unique"] == 0
    assert np.isnan(row["median"])
    assert np.isnan(row.within_region_spearman_with_demand)


def test_weather_meaning_handles_original_unit_encoding_and_distinguishes_std():
    meaning = feature_meaning("AIR TEMPERATURE (\u00c2\u00b0C)_std", "brazil")
    assert "Standard deviation" in meaning
    assert "weather-station" in meaning
    assert "not forecast uncertainty" in meaning


def test_encoded_calendar_and_availability_features_have_interpretable_meanings():
    assert "Monday" in feature_meaning("calendar_4", "canada")
    assert "Sunday" in feature_meaning("calendar_10", "canada")
    assert "Availability mask" in feature_meaning("demand_mw_observed", "canada")
    assert "not documented" in feature_meaning("season", "brazil")


def test_unknown_feature_definition_cannot_silently_be_published():
    with pytest.raises(ValueError, match="not been documented"):
        feature_meaning("unverified_new_column", "brazil")
