"""UI chart builders: 3D surface, animated network, curve toggles."""
import numpy as np
import pandas as pd

from dashboard.charts import (INTERTIE_EDGES, demand_surface_fig,
                              forecast_curve_fig, mae_bar_fig,
                              network_3d_fig, regional_terrain_fig)

FORECASTS = {s: (1000 * (i + 1) + 100 * np.sin(np.arange(24) / 3)).tolist()
             for i, s in enumerate(
                 ["AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"])}


def test_surface_omits_absent_province_never_fills():
    fig = demand_surface_fig(FORECASTS, present=["AB", "ON"], selected="ON")
    surface = fig.data[0]
    assert list(surface.y) == ["AB", "ON"]
    assert np.asarray(surface.z).shape == (2, 24)
    assert fig.data[1].name == "ON forecast"  # selected trace


def test_network_animation_frames_and_edges():
    fig = network_3d_fig(FORECASTS, present=list(FORECASTS), selected="ON")
    assert len(fig.frames) == 24
    edge_trace = fig.data[1]
    # each intertie contributes a 3-point segment (a, b, None)
    assert len(edge_trace.x) == 3 * len(INTERTIE_EDGES)
    nodes = fig.data[2]
    assert list(nodes.text) == ["AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"]
    # heights are the hour-0 forecast values, not invented numbers
    assert nodes.z[5] == FORECASTS["ON"][0]


def test_curve_toggles_control_traces():
    frame = pd.DataFrame({"hour": range(24), "predicted": np.arange(24.0),
                          "actual": np.arange(24.0) + 1,
                          "high_demand": [False] * 24})
    full = forecast_curve_fig(frame, "Forecast (v7 STGNN)", threshold=20,
                              show_naive=True, naive=np.arange(24.0))
    names = [t.name for t in full.data]
    assert "Simple guess (repeat yesterday)" in names and "Actual demand" in names
    bare = forecast_curve_fig(frame, "Forecast (v7 STGNN)", threshold=20,
                              show_actual=False, show_threshold=False,
                              hour_range=(6, 12))
    names = [t.name for t in bare.data]
    assert "Actual demand" not in names
    assert len(bare.data[0].x) == 7  # hour range applied


def test_bar_and_terrain_builders():
    fig = mae_bar_fig([{"method": "Our model", "period": "2025",
                        "value": 227.70, "std": 1.2}])
    assert fig.data[0].y[0] == 227.70
    frame = pd.DataFrame([
        {"model": "Our model", "state": s, "mae": 10.0 + i}
        for i, s in enumerate(["AB", "ON", "QC"])])
    terrain = regional_terrain_fig(frame)
    assert np.asarray(terrain.data[0].z).shape == (1, 3)
