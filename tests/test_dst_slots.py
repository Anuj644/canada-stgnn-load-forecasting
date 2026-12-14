"""DST target-slot mapping (item 6): 23/25-hour days handled, not excluded."""
import numpy as np
import pandas as pd

from src.data.dst_slots import slot_actual, target_slots


def _local_hours(date, timezone):
    start = pd.Timestamp(date).tz_localize(timezone)
    stop = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize(timezone)
    times = pd.date_range(start, stop, freq="h", inclusive="left")
    return times.hour.to_numpy(), times


def test_spring_forward_missing_hour_is_masked_slot():
    hours, _ = _local_hours("2024-03-10", "America/Toronto")  # 23-hour day
    assert len(hours) == 23
    values = np.arange(23, dtype=float) + 100
    slots = slot_actual(values, hours)
    assert np.isnan(slots[2])                    # 02:00 does not exist
    assert np.isfinite(np.delete(slots, 2)).all()
    assert slots[0] == 100 and slots[1] == 101 and slots[3] == 102


def test_fall_back_repeated_hour_is_averaged():
    hours, _ = _local_hours("2024-11-03", "America/Toronto")  # 25-hour day
    assert len(hours) == 25
    values = np.arange(25, dtype=float) + 100
    slots = slot_actual(values, hours)
    assert np.isfinite(slots).all()
    # Local 01:00 occurs at positions 1 and 2 -> mean of 101 and 102.
    assert slots[1] == 101.5
    assert slots[2] == 103


def test_normal_day_is_identity():
    hours = np.arange(24)
    values = np.arange(24, dtype=float) * 10
    np.testing.assert_array_equal(slot_actual(values, hours), values)
    _, positions = target_slots(hours)
    assert all(len(p) == 1 for p in positions)


def test_missing_actual_in_repeated_hour_uses_observed_one():
    hours, _ = _local_hours("2024-11-03", "America/Toronto")
    values = np.full(25, 100.0)
    values[1] = np.nan
    assert slot_actual(values, hours)[1] == 100.0
