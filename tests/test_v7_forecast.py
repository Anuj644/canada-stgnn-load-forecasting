"""Dashboard v7 serving (item 7): discovery, honest fallback, feature build."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.regional_timezones import TIMEZONES
from src.data.v7_forecast import (
    build_v7_inputs, find_v7_checkpoint, missing_checkpoint_message)


def test_checkpoint_discovery_and_honest_fallback():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert find_v7_checkpoint(root) is None
        message = missing_checkpoint_message(root)
        assert "will not silently substitute" in message
        path = (root / "results/coherent_daily_v7/canada/dyn_gcn_intertie"
                / "D/seed_42/best.pt")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"checkpoint")
        assert find_v7_checkpoint(root) == path


def _synthetic():
    states = list(TIMEZONES)
    data = {"states": states, "center": np.full(8, 1000.0),
            "scale": np.full(8, 100.0),
            "weather_center": np.array([0.0, 10.0, 50.0, 3.0]),
            "weather_scale": np.array([1.0, 5.0, 10.0, 1.0])}
    index = pd.date_range("2025-06-12", periods=96, freq="h")
    demand, weather = {}, {}
    for i, s in enumerate(states):
        # Newfoundland sits on a half-hour UTC grid; others on the hour.
        idx = index + pd.Timedelta(minutes=30) if s == "NL" else index
        demand[s] = pd.Series(1000.0 + 10 * i, index=idx)
        weather[s] = pd.DataFrame({"temperature_c": 20.0,
                                   "relative_humidity": 50.0,
                                   "wind_speed": 10.8}, index=idx)
    holidays = {s: set() for s in states}
    return data, demand, weather, holidays


def test_build_v7_inputs_shapes_presence_and_anchor():
    data, demand, weather, holidays = _synthetic()
    inputs = build_v7_inputs(data, "2025-06-15", demand, weather, holidays)
    assert inputs["x"].shape == (1, 8, 24, 24)       # level D + eve interact
    assert inputs["future"].shape == (1, 8, 24, 15)
    assert inputs["anchor"].shape == (1, 8, 24)
    assert (inputs["present"] == 1).all()
    # Constant demand: anchor equals that constant for every region.
    np.testing.assert_allclose(inputs["anchor_mw"][:, 0],
                               1000.0 + 10 * np.arange(8))
    # Evening interaction column is last; standardized demand is 0 for the
    # first region (demand == center), so its interaction is 0 everywhere.
    assert (inputs["x"][0, 0, :, -1] == 0).all()


def test_build_v7_inputs_marks_sparse_region_absent():
    data, demand, weather, holidays = _synthetic()
    sparse = demand["NS"].copy()
    sparse.iloc[:] = np.nan
    sparse.iloc[-5:] = 900.0  # only 5 observed in any 24h window
    demand["NS"] = sparse
    inputs = build_v7_inputs(data, "2025-06-15", demand, weather, holidays)
    ns = list(TIMEZONES).index("NS")
    assert inputs["present"][0, ns] == 0
    assert inputs["present"].sum() == 7


def test_default_forecast_model_is_v7_stgnn():
    from src.data.v7_forecast import (
        DEFAULT_FORECAST_MODEL, FORECAST_MODEL_ORDER, default_model_index)
    assert DEFAULT_FORECAST_MODEL == "dyn_gcn_intertie"
    assert FORECAST_MODEL_ORDER[default_model_index()] == "dyn_gcn_intertie"
    # Baselines and earlier STGNNs remain selectable.
    for model in ("naive", "xgboost", "lstm", "base_stgnn", "multiscale_stgnn"):
        assert model in FORECAST_MODEL_ORDER


def _anchor_demand():
    # ON (UTC-4 in June): forecast day 2025-06-15 local, issued 2025-06-14
    # 23:00 local = 2025-06-15 03:00 UTC. History intervals start
    # 2025-06-14 03:00..2025-06-15 02:00 UTC (00:00..22:00 local on the
    # 14th, plus 23:00 local on the 13th). Demand encodes local hour.
    index = pd.date_range("2025-06-13", periods=96, freq="h")
    local_hour = index.tz_localize("UTC").tz_convert("America/Toronto").hour
    return pd.Series(1000.0 + local_hour, index=index)


def test_anchor_fallback_copies_yesterday_and_fills_2300():
    from src.data.v7_forecast import anchor_fallback_forecast
    frame, context = anchor_fallback_forecast("ON", "2025-06-15", _anchor_demand())
    assert len(frame) == 24
    # Hours 0..22 copy yesterday's matching hour; 23:00 was not completed at
    # issuance, so it takes the latest observed input value (22:00's).
    np.testing.assert_allclose(frame.predicted.to_numpy()[:23],
                               1000.0 + np.arange(23))
    assert frame.predicted.iloc[23] == 1022.0
    assert context["fallback_hours"] == 1
    assert context["is_anchor_fallback"] is True


def test_anchor_fallback_never_reads_post_issuance_actuals():
    from src.data.v7_forecast import anchor_fallback_forecast
    demand = _anchor_demand()
    poisoned = demand.copy()
    poisoned.loc[poisoned.index >= "2025-06-15 03:00"] = 99999.0
    clean, _ = anchor_fallback_forecast("ON", "2025-06-15", demand)
    dirty, _ = anchor_fallback_forecast("ON", "2025-06-15", poisoned)
    np.testing.assert_allclose(clean.predicted, dirty.predicted)


def test_anchor_fallback_missing_matching_hour_uses_latest_observed():
    from src.data.v7_forecast import anchor_fallback_forecast
    demand = _anchor_demand()
    # Remove yesterday 10:00 local (= 2025-06-14 14:00 UTC) from history.
    demand.loc["2025-06-14 14:00"] = np.nan
    frame, context = anchor_fallback_forecast("ON", "2025-06-15", demand)
    assert frame.predicted.iloc[10] == 1022.0  # latest observed input value
    assert context["fallback_hours"] == 2      # 10:00 and 23:00


def test_anchor_fallback_empty_window_holds_last_observed():
    from src.data.v7_forecast import anchor_fallback_forecast
    demand = _anchor_demand()
    demand.loc[demand.index >= "2025-06-10"] = np.nan
    demand.loc["2025-06-09 12:00"] = 777.0
    frame, context = anchor_fallback_forecast("ON", "2025-06-15", demand)
    assert (frame.predicted == 777.0).all()
    assert "held constant" in context["anchor_basis"]


def test_anchor_fallback_handles_dst_days():
    from src.data.v7_forecast import anchor_fallback_forecast
    demand = _anchor_demand()
    # 2025-03-09 is the 23-hour spring-forward day in Ontario; extend the
    # synthetic series backwards so history exists.
    index = pd.date_range("2025-03-06", periods=24 * 10, freq="h")
    series = pd.Series(900.0, index=index)
    frame, _ = anchor_fallback_forecast("ON", "2025-03-09", series)
    assert len(frame) == 23
    assert (frame.predicted == 900.0).all()


def test_fallback_reason_message_gives_enabling_steps():
    from src.data.v7_forecast import fallback_reason_message
    with tempfile.TemporaryDirectory() as tmp:
        message = fallback_reason_message("no checkpoint", Path(tmp))
    assert "daily naive anchor" in message
    assert "run_improvements_v8.py" in message
    assert "best.pt" in message
    assert "coherent_daily_v5" in message
