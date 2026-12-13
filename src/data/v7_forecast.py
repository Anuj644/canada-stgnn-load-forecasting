"""Serve the v7 dynamic intertie model on the dashboard Forecast page.

Improvement 7 (dev branch only). Previously the Forecast page served only
earlier (v1) models while the Results pages showed v7 -- a working Forecast
page therefore did not validate v7 serving. This module is the v7 loading
path:

- ``find_v7_checkpoint`` locates a trained checkpoint. Checkpoints are
  gitignored (*.pt), so a fresh clone has none: callers must show the honest
  fallback message from ``missing_checkpoint_message`` instead of silently
  serving an earlier model under the v7 name.
- ``build_v7_inputs`` constructs the exact level-D + evening-interaction
  feature rows the v7 winner was trained on, for ALL regions at once (the
  dynamic model message-passes over neighbours; serving one region alone
  would change the computation).
- ``serve_v7`` runs the checkpoint and returns the requested region's curve.
- ``parity_check`` compares the serving path against the offline
  ``predict_dynamic`` path on identical tensors; they must agree to float
  tolerance before the dashboard number is trusted.

Torch is imported lazily so checkpoint discovery and feature construction
are testable without a GPU stack.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.regional_timezones import TIMEZONES

V7_MODEL = "dyn_gcn_intertie"
# Dynamic-array column layout of the v5/v7 cache (28 columns); level D plus
# the evening-interaction column 27 is the fixed v7 feature set.
LEVEL_D_COLS = list(range(0, 8)) + list(range(8, 23)) + [27]


def checkpoint_candidates(root, model=V7_MODEL, level="D", seed=42):
    root = Path(root)
    return [
        root / "results/improvements_v8/canada" / f"{model}_avail" / level / f"seed_{seed}" / "best.pt",
        root / "results/coherent_daily_v7/canada" / model / level / f"seed_{seed}" / "best.pt",
    ]


def find_v7_checkpoint(root, model=V7_MODEL, level="D", seed=42):
    """First existing v7 checkpoint path, or None. Never falls back to v1."""
    for path in checkpoint_candidates(root, model, level, seed):
        if path.exists():
            return path
    return None


def missing_checkpoint_message(root, model=V7_MODEL, level="D", seed=42):
    searched = "\n".join(f"  - {p}" for p in checkpoint_candidates(root, model, level, seed))
    return (
        "The v7 intertie model cannot be served yet: no trained checkpoint "
        "was found. Checkpoints (*.pt) are gitignored, so a fresh clone does "
        "not contain one, and this page will not silently substitute an "
        "earlier model. Train it (docs/improvements_runbook.md) or copy a "
        f"checkpoint to one of:\n{searched}")


def encode_calendar_v5(times, timezone, holiday_dates):
    """15-value v2/v5 calendar encoding; mirrors
    src/data/coherent_benchmark_v5.encode_calendar exactly (parity-checked
    by scripts/check_dashboard_parity.py where sklearn is available)."""
    local = pd.DatetimeIndex(times).tz_localize("UTC").tz_convert(timezone)
    dates = pd.DatetimeIndex(local.date)
    holidays = pd.DatetimeIndex(sorted(holiday_dates))
    tomorrow = (dates + pd.Timedelta(days=1)).normalize()
    yesterday = (dates - pd.Timedelta(days=1)).normalize()
    return np.column_stack([np.sin(local.hour * np.pi / 12), np.cos(local.hour * np.pi / 12),
        np.sin(local.dayofyear * 2 * np.pi / 366), np.cos(local.dayofyear * 2 * np.pi / 366),
        np.eye(7)[local.dayofweek], np.isin(local.date, list(holiday_dates)),
        tomorrow.isin(holidays), yesterday.isin(holidays),
        ((local.hour >= 15) & (local.hour <= 19)).astype("float32")]).astype("float32")


def day_grid_v7(date, timezone):
    """(issue, history, targets) UTC-naive timestamps; 24h days only."""
    date = pd.Timestamp(date).normalize()
    start = date.tz_localize(timezone)
    stop = (date + pd.Timedelta(days=1)).tz_localize(timezone)
    targets = pd.date_range(start, stop, freq="h", inclusive="left") \
        .tz_convert("UTC").tz_localize(None)
    if len(targets) != 24:
        raise ValueError("Daylight-saving transition day (23/25 hours); the "
                         "published v7 protocol evaluates 24-hour days. "
                         "Protocol v8 handles these days in training.")
    issue = targets[0] - pd.Timedelta(hours=1)
    history = pd.date_range(end=issue - pd.Timedelta(hours=1), periods=24, freq="h")
    return issue, history, targets


def _daily_naive(values, history, targets, timezone):
    values = np.asarray(values, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        raise ValueError("A daily naive forecast needs observed history")
    local_history = history.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
    local_target = targets.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
    desired = local_target.to_numpy() - np.timedelta64(1, "D")
    matching = (desired[:, None] == local_history.to_numpy()[None, :]) \
        & np.isfinite(values)[None, :]
    present = matching.any(axis=1)
    positions = np.where(present, matching.argmax(axis=1), valid[-1])
    return values[positions].astype("float32"), ~present


def build_v7_inputs(data, date, demand_by_state, weather_by_state,
                    holidays_by_state):
    """Day-grouped v7 inputs for every region.

    ``data``: loaded v5/v8 Canada cache dict (center/scale/weather scaler,
    states). ``demand_by_state``: {state: Series of hourly demand MW indexed
    by UTC-naive timestamps}; ``weather_by_state``: {state: DataFrame with
    temperature_c/relative_humidity/wind_speed columns on the same index};
    ``holidays_by_state``: {state: set of local holiday dates}.
    Returns dict with x (1,N,24,F), future (1,N,24,15), anchor (1,N,24)
    standardized, present (1,N), anchor_mw (N,24), issues {state: Timestamp}.
    Regions with <12 observed history demand are marked absent (present=0)
    rather than dropped, matching training-time presence masking.
    """
    states = list(data["states"])
    center = np.asarray(data["center"], dtype=float)
    scale = np.asarray(data["scale"], dtype=float)
    weather_center = np.asarray(data["weather_center"], dtype=float)
    weather_scale = np.asarray(data["weather_scale"], dtype=float)
    xs, futures, anchors, anchors_mw, present, issues = [], [], [], [], [], {}
    dynamic_rows = []
    for node, state in enumerate(states):
        timezone = TIMEZONES[state]
        issue, history, targets = day_grid_v7(date, timezone)
        issues[state] = issue
        demand = demand_by_state[state].where(demand_by_state[state].ge(0))
        observed_demand = demand.reindex(history).to_numpy(dtype="float32")
        weather = weather_by_state[state].reindex(history)
        raw = np.column_stack([
            observed_demand,
            weather["temperature_c"].to_numpy(dtype="float32"),
            weather["relative_humidity"].to_numpy(dtype="float32"),
            weather["wind_speed"].to_numpy(dtype="float32") / 3.6]).astype("float32")
        masks = np.isfinite(raw)
        normalized = raw.copy()
        normalized[:, 0] = (raw[:, 0] - center[node]) / scale[node]
        normalized[:, 1:4] = (raw[:, 1:4] - weather_center[None, 1:4]) \
            / weather_scale[None, 1:4]
        normalized = np.where(masks, normalized, 0)
        calendar = encode_calendar_v5(history, timezone, holidays_by_state[state])
        # Full 28-column v5 layout; weekly columns 23-26 are unused by the
        # v7 feature set and stay zero, column 27 is evening x demand.
        dynamic = np.zeros((24, 28), dtype="float32")
        dynamic[:, 0:4] = normalized
        dynamic[:, 4:8] = masks
        dynamic[:, 8:23] = calendar
        dynamic[:, 27] = calendar[:, 14] * normalized[:, 0]
        dynamic_rows.append(dynamic)
        xs.append(dynamic[:, LEVEL_D_COLS])
        futures.append(encode_calendar_v5(targets, timezone, holidays_by_state[state]))
        if np.isfinite(observed_demand).any():
            anchor_mw, _ = _daily_naive(observed_demand, history, targets, timezone)
        else:
            # Absent region (present=0): anchor at the region mean so tensors
            # stay finite; message passing masks it out via presence.
            anchor_mw = np.full(24, center[node], dtype="float32")
        anchors_mw.append(anchor_mw)
        anchors.append(((anchor_mw - center[node]) / scale[node]).astype("float32"))
        present.append(1.0 if np.isfinite(observed_demand).sum() >= 12 else 0.0)
    return {"dynamic_rows": np.asarray(dynamic_rows, dtype="float32"),
            "x": np.asarray(xs, dtype="float32")[None],
            "future": np.asarray(futures, dtype="float32")[None],
            "anchor": np.asarray(anchors, dtype="float32")[None],
            "anchor_mw": np.asarray(anchors_mw, dtype="float32"),
            "present": np.asarray(present, dtype="float32")[None],
            "issues": issues, "states": states}


def serve_v7(root, data, region, date, demand_by_state, weather_by_state,
             holidays_by_state, level="D", seed=42, device="cpu",
             availability_safe=False):
    """Forecast one region with the v7 dynamic model over all regions.

    Raises FileNotFoundError with the honest fallback message when no
    checkpoint exists. Returns (frame, context) like coherent_forecast.serve.
    """
    checkpoint = find_v7_checkpoint(root, level=level, seed=seed)
    if checkpoint is None:
        raise FileNotFoundError(missing_checkpoint_message(root, level=level, seed=seed))
    import torch
    from scripts.run_coherent_benchmark_v7 import build_model, load_graphs
    from src.models.stgnn_v7 import DEFAULT_CONFIG

    inputs = build_v7_inputs(data, date, demand_by_state, weather_by_state,
                             holidays_by_state)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    config = dict(DEFAULT_CONFIG)
    config.update(saved.get("config", {}))
    config["name"] = V7_MODEL
    load_graphs(Path(root) / "results/coherent_daily_v7")
    network = build_model(config, data, inputs["x"].shape[-1],
                          inputs["future"].shape[-1], device)
    network.load_state_dict(saved["state_dict"])
    network.eval()
    x = torch.as_tensor(inputs["x"], device=device)
    future = torch.as_tensor(inputs["future"], device=device)
    anchor = torch.as_tensor(inputs["anchor"], device=device)
    present = torch.as_tensor(inputs["present"], device=device)
    kwargs = {}
    if availability_safe:
        from src.data.availability import (
            issue_times_utc, presence_from_history, source_cutoffs)
        issues = issue_times_utc(date, inputs["states"], TIMEZONES)
        cutoffs = source_cutoffs(issues, history_hours=24)
        observed = inputs["x"][0, :, :, 4] > 0
        present_by_recipient = presence_from_history(observed, cutoffs,
                                                     min_observed=12)
        kwargs = {"cutoffs": torch.as_tensor(cutoffs[None], device=device),
                  "present_by_recipient": torch.as_tensor(
                      present_by_recipient[None].astype("float32"), device=device)}
    with torch.inference_mode():
        pred = network(x, future, anchor, present, **kwargs).cpu().numpy()[0]
    node = inputs["states"].index(region)
    values = pred[node] * float(data["scale"][node]) + float(data["center"][node])
    _, _, targets = day_grid_v7(date, TIMEZONES[region])
    actual = demand_by_state[region].reindex(targets).to_numpy(dtype="float32")
    train = data["splits"]["train"]
    threshold = float(np.nanpercentile(
        data["actual"][train[data["nodes"][train] == node]], 90))
    frame = pd.DataFrame({"hour": np.arange(24), "target_at": targets,
                          "predicted": values, "actual": actual,
                          "high_demand": values >= threshold})
    context = {"issued_at": inputs["issues"][region],
               "checkpoint": str(checkpoint),
               "high_demand_threshold_mw": threshold,
               "present_regions": [s for s, p in zip(inputs["states"],
                                   inputs["present"][0]) if p > 0]}
    return frame, context


def parity_check(root, data, date, demand_by_state, weather_by_state,
                 holidays_by_state, level="D", seed=42, device="cpu",
                 tolerance_mw=1e-3):
    """Offline/online parity: dashboard serving vs predict_dynamic.

    Builds the day-grouped inputs once, then (a) runs the checkpoint through
    the serving assembly and (b) runs scripts.run_coherent_benchmark_v7.
    predict_dynamic on a synthetic one-day dataset built from the same rows.
    The two must agree to float tolerance in MW before dashboard numbers are
    trusted. Raises FileNotFoundError if no checkpoint exists.
    """
    checkpoint = find_v7_checkpoint(root, level=level, seed=seed)
    if checkpoint is None:
        raise FileNotFoundError(missing_checkpoint_message(root, level=level, seed=seed))
    import torch
    from scripts.run_coherent_benchmark_v7 import (
        build_model, load_graphs, predict_dynamic)
    from src.models.stgnn_v7 import DEFAULT_CONFIG

    inputs = build_v7_inputs(data, date, demand_by_state, weather_by_state,
                             holidays_by_state)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    config = dict(DEFAULT_CONFIG)
    config.update(saved.get("config", {}))
    config["name"] = V7_MODEL
    config["availability_safe"] = False
    load_graphs(Path(root) / "results/coherent_daily_v7")

    # (a) serving assembly
    network = build_model(config, data, inputs["x"].shape[-1],
                          inputs["future"].shape[-1], device)
    network.load_state_dict(saved["state_dict"])
    network.eval()
    with torch.inference_mode():
        online = network(torch.as_tensor(inputs["x"], device=device),
                         torch.as_tensor(inputs["future"], device=device),
                         torch.as_tensor(inputs["anchor"], device=device),
                         torch.as_tensor(inputs["present"], device=device)
                         ).cpu().numpy()[0]
    scale = np.asarray(data["scale"], dtype=float)[:, None]
    center = np.asarray(data["center"], dtype=float)[:, None]
    online_mw = online * scale + center

    # (b) offline predict_dynamic on the same rows as a one-day dataset.
    # Absent regions (present=0) are excluded from the offline sample set,
    # matching how training batches represent missing region-days.
    present_nodes = [i for i, p in enumerate(inputs["present"][0]) if p > 0]
    records = pd.DataFrame({
        "state": [inputs["states"][i] for i in present_nodes],
        "forecast_date": pd.Timestamp(date),
        "issued_at": [inputs["issues"][inputs["states"][i]] for i in present_nodes],
        "target_start": pd.Timestamp(date), "target_end": pd.Timestamp(date)})
    offline_data = dict(data)
    offline_data.update({
        "dynamic": inputs["dynamic_rows"][present_nodes],
        "future": inputs["future"][0][present_nodes],
        "actual": np.zeros((len(present_nodes), 24), dtype="float32"),
        "anchor": inputs["anchor_mw"][present_nodes],
        "anchor_weekly": inputs["anchor_mw"][present_nodes],
        "nodes": np.asarray(present_nodes, dtype=np.int64),
        "records": records})
    offline_mw = predict_dynamic(offline_data, config, level, seed,
                                 checkpoint.parent,
                                 np.arange(len(present_nodes)), device)
    max_diff_mw = float(np.abs(online_mw[present_nodes] - offline_mw).max())
    return {"checkpoint": str(checkpoint), "max_abs_diff_mw": max_diff_mw,
            "tolerance_mw": tolerance_mw, "parity_ok": max_diff_mw <= tolerance_mw,
            "regions_compared": [inputs["states"][i] for i in present_nodes]}
