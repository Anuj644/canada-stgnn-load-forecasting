"""Interactive chart builders shared by all dashboard pages.

Pure functions: data in, Plotly figure out, so they are unit-testable and
the preview exporter renders exactly what the pages show. 3D is used where
it suits the data: the hour x province demand surface, the geographic
intertie network (animated over the 24 forecast hours), and the regional
error terrain. Everything else stays a clear interactive 2D chart.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from dashboard.theme import (AMBER, GREY, MODEL_COLORS, RED,
                             MAGENTA, SURFACE_SCALE, style_fig, style_scene)
from src.models.stgnn.graph_builder import REGION_COORDS

# The intertie graph the v7 model actually shares information over
# (results/coherent_daily_v7/graphs/graphs.json, "intertie" edges).
INTERTIE_EDGES = [("AB", "BC"), ("NB", "NS"), ("NB", "PE"), ("NB", "QC"),
                  ("NL", "NS"), ("ON", "QC")]
PROVINCES = ["AB", "BC", "NB", "NL", "NS", "ON", "PE", "QC"]
PROVINCE_NAMES = {
    "AB": "Alberta", "BC": "British Columbia", "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador", "NS": "Nova Scotia", "ON": "Ontario",
    "PE": "Prince Edward Island", "QC": "Quebec",
}


def forecast_curve_fig(frame, forecast_name, threshold=None,
                       show_actual=True, show_naive=False, naive=None,
                       show_threshold=True, hour_range=(0, 23),
                       title=None):
    """2D day curve with hover values, peak marker and optional overlays."""
    lo, hi = hour_range
    part = frame[(frame.hour >= lo) & (frame.hour <= hi)]
    fig = go.Figure()
    colour = MODEL_COLORS.get(forecast_name, MAGENTA)
    fig.add_scatter(
        x=part.hour, y=part.predicted, name=forecast_name, mode="lines+markers",
        line=dict(color=colour, width=3.5), marker=dict(size=5),
        hovertemplate="%{x:02d}:00<br>Forecast %{y:,.0f} MW<extra></extra>")
    if show_naive and naive is not None:
        naive = np.asarray(naive, dtype=float)[lo:hi + 1]
        fig.add_scatter(
            x=part.hour, y=naive, name="Simple guess (repeat yesterday)", mode="lines",
            line=dict(color=GREY, width=2, dash="dash"),
            hovertemplate="%{x:02d}:00<br>Anchor %{y:,.0f} MW<extra></extra>")
    if show_actual and "actual" in part:
        fig.add_scatter(
            x=part.hour, y=part.actual, name="Actual demand",
            mode="lines+markers", connectgaps=False,
            line=dict(color=AMBER, width=2.5), marker=dict(size=4),
            hovertemplate="%{x:02d}:00<br>Actual %{y:,.0f} MW<extra></extra>")
    peak = int(np.nanargmax(part.predicted.to_numpy()))
    fig.add_scatter(
        x=[part.hour.iloc[peak]], y=[part.predicted.iloc[peak]],
        name="Busiest hour", mode="markers",
        marker=dict(size=14, color=AMBER, symbol="diamond",
                    line=dict(color="#160a2e", width=1.5)),
        hovertemplate="Peak %{y:,.0f} MW at %{x:02d}:00<extra></extra>")
    if show_threshold and threshold is not None:
        fig.add_hline(y=threshold, line_dash="dot", line_color=RED,
                      annotation_text=f"90th percentile {threshold:,.0f} MW",
                      annotation_position="top left",
                      annotation_font=dict(color=RED, size=12))
    fig.update_layout(xaxis_title="Local hour", yaxis_title="Demand (MW)",
                      xaxis=dict(dtick=2, range=[lo - 0.4, hi + 0.4]))
    return style_fig(fig, height=470, title=title)


def _ordered_present(forecasts, present):
    return [s for s in PROVINCES if s in forecasts
            and (present is None or s in present)]


def demand_surface_fig(forecasts, present=None, selected=None, title=None):
    """3D terrain of the forecast day: hour x province x MW.

    ``forecasts`` maps province code to its 24 hourly MW values from the
    same day-grouped serving pass. Absent provinces are omitted, never
    filled in. The selected province's curve is traced on the surface.
    """
    states = _ordered_present(forecasts, present)
    hours = np.arange(24)
    z = np.array([np.asarray(forecasts[s], dtype=float) for s in states])
    fig = go.Figure(go.Surface(
        x=hours, y=states, z=z, colorscale=SURFACE_SCALE,
        colorbar=dict(title="MW", thickness=14),
        hovertemplate="%{y} %{x:02d}:00<br>%{z:,.0f} MW<extra></extra>",
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True))))
    if selected in states:
        fig.add_scatter3d(
            x=hours, y=[selected] * 24, z=np.asarray(forecasts[selected], float),
            mode="lines", name=f"{selected} forecast",
            line=dict(color=RED, width=6),
            hovertemplate=f"{selected} %{{x:02d}}:00<br>%{{z:,.0f}} MW<extra></extra>")
    style_fig(fig, height=560, title=title)
    return style_scene(fig, "Local hour", "Province", "Forecast demand (MW)")


def _network_traces(values, present, selected, hour_label):
    """Node/edge traces for one hour of the geographic intertie network."""
    states = _ordered_present(values, present)
    lon = {s: REGION_COORDS[s][1] for s in states}
    lat = {s: REGION_COORDS[s][0] for s in states}
    demand = {s: float(values[s]) for s in states}
    top = max(demand.values(), default=0.0) or 1.0
    ex, ey, ez = [], [], []
    for a, b in INTERTIE_EDGES:
        if a in demand and b in demand:
            ex += [lon[a], lon[b], None]
            ey += [lat[a], lat[b], None]
            ez += [demand[a], demand[b], None]
    edges = go.Scatter3d(
        x=ex, y=ey, z=ez, mode="lines", name="Intertie (model graph)",
        line=dict(color="rgba(240,171,252,0.75)", width=4), hoverinfo="skip")
    nodes = go.Scatter3d(
        x=[lon[s] for s in states], y=[lat[s] for s in states],
        z=[demand[s] for s in states], mode="markers+text",
        name=f"Forecast demand {hour_label}",
        text=states, textposition="top center",
        textfont=dict(size=12.5, color="#f4efff"),
        marker=dict(
            size=[14 + 26 * np.sqrt(demand[s] / top) for s in states],
            color=[demand[s] for s in states], colorscale=SURFACE_SCALE,
            colorbar=dict(title="MW", thickness=14),
            line=dict(color="#160a2e", width=1)),
        customdata=[[PROVINCE_NAMES[s]] for s in states],
        hovertemplate="%{customdata[0]} (%{text})<br>%{z:,.0f} MW<extra></extra>")
    stems_x, stems_y, stems_z = [], [], []
    for s in states:
        stems_x += [lon[s], lon[s], None]
        stems_y += [lat[s], lat[s], None]
        stems_z += [0, demand[s], None]
    stems = go.Scatter3d(x=stems_x, y=stems_y, z=stems_z, mode="lines",
                         name="Demand height", line=dict(color="rgba(196,165,253,0.35)", width=2),
                         hoverinfo="skip", showlegend=False)
    traces = [stems, edges, nodes]
    if selected in demand:
        traces.append(go.Scatter3d(
            x=[lon[selected]], y=[lat[selected]], z=[demand[selected]],
            mode="markers", name=f"Selected: {selected}",
            marker=dict(size=32, color="rgba(0,0,0,0)",
                        line=dict(color=RED, width=3)),
            hoverinfo="skip"))
    return traces


def network_3d_fig(forecasts, present=None, selected=None, title=None):
    """Animated 3D intertie network over the 24 forecast hours.

    Provinces sit at their real reference coordinates (longitude/latitude
    from the repo's REGION_COORDS); height, size and colour are the
    forecast demand at each hour. Press play or drag the hour slider.
    """
    states = _ordered_present(forecasts, present)
    at_hour = lambda h: {s: np.asarray(forecasts[s], float)[h] for s in states}
    fig = go.Figure(data=_network_traces(at_hour(0), present, selected, "00:00"))
    fig.frames = [
        go.Frame(data=_network_traces(at_hour(h), present, selected, f"{h:02d}:00"),
                 name=f"{h:02d}:00")
        for h in range(24)]
    peak = max(float(np.max(forecasts[s])) for s in states)
    fig.update_layout(
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.02, y=0.98,
            buttons=[dict(label="▶ Play day", method="animate",
                          args=[None, dict(frame=dict(duration=450, redraw=True),
                                           fromcurrent=True)]),
                     dict(label="⏸ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False),
                                              mode="immediate")])])],
        sliders=[dict(
            active=0, x=0.08, len=0.88, y=0.02,
            currentvalue=dict(prefix="Forecast hour: ", font=dict(size=13)),
            steps=[dict(label=f"{h:02d}:00", method="animate",
                        args=[[f"{h:02d}:00"],
                              dict(frame=dict(duration=0, redraw=True),
                                   mode="immediate")])
                   for h in range(24)])])
    style_fig(fig, height=600, title=title)
    style_scene(fig, "Longitude", "Latitude", "Forecast demand (MW)")
    fig.update_layout(scene=dict(zaxis=dict(range=[0, peak * 1.08]),
                                 aspectratio=dict(x=1.7, y=0.85, z=0.7)))
    return fig


def mae_bar_fig(rows, title=None, y_title="Average miss (MW), lower is better"):
    """Grouped interactive bars. rows: dicts with method, period, value,
    optional std (error bar) and hover note."""
    periods = list(dict.fromkeys(r["period"] for r in rows))
    fig = go.Figure()
    for period in periods:
        part = [r for r in rows if r["period"] == period]
        fig.add_bar(
            x=[r["method"] for r in part], y=[r["value"] for r in part],
            name=period,
            marker_color=[MODEL_COLORS.get(r["method"], GREY) for r in part],
            opacity=1.0 if period == periods[0] else 0.62,
            error_y=dict(type="data", array=[r.get("std") or 0 for r in part],
                         visible=any(r.get("std") for r in part)),
            text=[f"{r['value']:,.1f}" for r in part], textposition="outside",
            customdata=[[r.get("note", "")] for r in part],
            hovertemplate="%{x}<br>" + period +
                          " %{y:,.2f} MW<br>%{customdata[0]}<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title=y_title,
                      hovermode="closest")
    return style_fig(fig, height=470, title=title)


def regional_terrain_fig(frame, value="mae", title=None):
    """3D error terrain: province x method x error, from regional metrics.

    ``frame`` is seed-mean regional metrics with state/model/value columns.
    Missing combinations stay as gaps in the surface, never zero.
    """
    grid = frame.pivot_table(index="model", columns="state", values=value)
    states = [s for s in PROVINCES if s in grid.columns]
    grid = grid.reindex(columns=states)
    fig = go.Figure(go.Surface(
        x=states, y=list(grid.index), z=grid.to_numpy(dtype=float),
        colorscale=SURFACE_SCALE, colorbar=dict(title="MW", thickness=14),
        hovertemplate="%{x} · %{y}<br>%{z:,.2f} MW<extra></extra>",
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True))))
    style_fig(fig, height=540, title=title)
    return style_scene(fig, "Province", "Method", f"{value.upper()} (MW)")


def monthly_fig(monthly, title=None):
    """2026 monthly error lines with exact hover values."""
    fig = go.Figure()
    fig.add_scatter(
        x=monthly["month"], y=monthly["winner_mae_seedmean"], name="Our model",
        mode="lines+markers", line=dict(color=MAGENTA, width=3),
        hovertemplate="%{x}<br>Our model %{y:,.2f} MW<extra></extra>")
    fig.add_scatter(
        x=monthly["month"], y=monthly["naive_mae"], name="Repeat yesterday",
        mode="lines+markers", line=dict(color=GREY, width=2, dash="dash"),
        hovertemplate="%{x}<br>Repeat yesterday %{y:,.2f} MW<extra></extra>")
    fig.update_layout(xaxis_title="Month", yaxis_title="Average miss (MW)")
    return style_fig(fig, height=440, title=title)


def province_map_fig(title=None):
    """Static 3D province/intertie map for the Datasets page (no values)."""
    values = {s: 0.0 for s in PROVINCES}
    fig = go.Figure(data=_network_traces(values, None, None, ""))
    fig.data[2].marker.update(size=12, color=MAGENTA, showscale=False)
    fig.data[2].hovertemplate = "%{customdata[0]} (%{text})<extra></extra>"
    fig.data[2].name = "Province reference point"
    style_fig(fig, height=480, title=title)
    style_scene(fig, "Longitude", "Latitude", "")
    fig.update_layout(scene=dict(zaxis=dict(visible=False, range=[-1, 1]),
                                 aspectratio=dict(x=1.7, y=0.85, z=0.15)))
    return fig
