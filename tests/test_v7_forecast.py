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
