"""Serve the v7 dynamic intertie model on the dashboard Forecast page.

Improvement 7 (dev branch only). Previously the Forecast page served only
earlier (v1) models while the Results pages showed v7 -- a working Forecast
page therefore did not validate v7 serving. This module is the v7 loading
path:

- ``find_v7_checkpoint`` locates a trained checkpoint. Checkpoints are
  gitignored (*.pt), so a fresh clone has none: callers must then show the
  daily naive anchor fallback (``anchor_fallback_forecast``), clearly
  labelled with the reason and the steps to enable full serving
  (``fallback_reason_message``), instead of a blank page or an earlier
  model silently served under the v7 name. Forecasting is the core of the
  project; the page always produces a curve.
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

# Forecast page model selection. The v7 intertie STGNN is the project's core
# forecasting model (Stage 4 report) and the page default; the baselines and
# earlier STGNNs remain selectable for comparison.
DEFAULT_FORECAST_MODEL = V7_MODEL
FORECAST_MODEL_LABELS = {
    "dyn_gcn_intertie": "Our model (v7 intertie STGNN, all provinces)",
    "naive": "Daily naive",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "base_stgnn": "Base-paper STGNN (GAT-GRU)",
    "multiscale_stgnn": "Multi-Scale Temporal STGNN",
}
FORECAST_MODEL_ORDER = list(FORECAST_MODEL_LABELS)


def default_model_index(models=None):
    """Index of the default model in the Forecast page selector."""
    return list(models or FORECAST_MODEL_ORDER).index(DEFAULT_FORECAST_MODEL)
# Dynamic-array column layout of the v5/v7 cache (28 columns); level D plus
# the evening-interaction column 27 is the fixed v7 feature set.
LEVEL_D_COLS = list(range(0, 8)) + list(range(8, 23)) + [27]


def checkpoint_candidates(root, model=V7_MODEL, level="D", seed=42):
    root = Path(root)
    # Published-protocol checkpoint first (a CPU-trained serving copy is
    # committed there so a fresh clone can forecast); the experimental
    # availability-safe checkpoint is the second choice.
    return [
        root / "results/coherent_daily_v7/canada" / model / level / f"seed_{seed}" / "best.pt",
        root / "results/improvements_v8/canada" / f"{model}_avail" / level / f"seed_{seed}" / "best.pt",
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


def anchor_grid(date, timezone):
    """(issue, history, targets) like day_grid_v7 but DST days are kept.

    The anchor fallback must always produce a curve, including on 23/25-hour
    daylight-saving days, so targets keep their true local length.
    """
    date = pd.Timestamp(date).normalize()
    start = date.tz_localize(timezone)
    stop = (date + pd.Timedelta(days=1)).tz_localize(timezone)
    targets = pd.date_range(start, stop, freq="h", inclusive="left") \
        .tz_convert("UTC").tz_localize(None)
    issue = targets[0] - pd.Timedelta(hours=1)
    history = pd.date_range(end=issue - pd.Timedelta(hours=1), periods=24, freq="h")
    return issue, history, targets


def anchor_fallback_forecast(region, date, demand):
    """Daily naive anchor forecast, exactly as defined in the Stage 4 report.

    Copies the previous calendar day's matching hour when available in the
    24 completed input hours; unavailable hours (including 23:00, which is
    not completed at the 23:00 issuance) use the latest observed input
    value. Only intervals starting before issuance are read, so actuals
    recorded later can never leak into the curve. If the whole input window
    is unobserved, the last value observed before issuance is held constant
    and the context says so. This is the fallback shown when the v7 STGNN
    cannot be served; it is never labelled as the STGNN.

    ``demand``: Series of hourly demand MW indexed by UTC-naive interval
    start. Returns (frame, context) in the same shape as serve_v7.
    """
    timezone = TIMEZONES[region]
    issue, history, targets = anchor_grid(date, timezone)
    full_demand = demand.where(lambda s: s.ge(0)).sort_index()
    full_demand = full_demand.groupby(level=0).first()  # archives can repeat stamps
    demand = full_demand[full_demand.index < issue]
    window = demand.reindex(history).to_numpy(dtype="float32")
    if np.isfinite(window).any():
        values, fallback = _daily_naive(window, history, targets, timezone)
        basis = "previous-day matching hours from the 24 completed input hours"
    else:
        observed = demand.dropna()
        if observed.empty:
            raise ValueError(
                f"No observed demand history for {region} before {issue} UTC; "
                "even the daily naive anchor cannot be built for this day.")
        values = np.full(len(targets), float(observed.iloc[-1]), dtype="float32")
        fallback = np.ones(len(targets), dtype=bool)
        basis = (f"input window unobserved; last value before issuance "
                 f"({observed.index[-1]} UTC) held constant")
    # Actuals are comparison labels only; the curve above never reads them.
    actual = full_demand.reindex(targets).to_numpy(dtype="float32")
    history_values = demand.dropna().to_numpy(dtype=float)
    threshold = float(np.percentile(history_values, 90)) if len(history_values) else float("nan")
    local_hours = targets.tz_localize("UTC").tz_convert(timezone).hour
    frame = pd.DataFrame({"hour": np.asarray(local_hours), "target_at": targets,
                          "predicted": values, "actual": actual,
                          "high_demand": values >= threshold})
    context = {"issued_at": issue, "is_anchor_fallback": True,
               "fallback_hours": int(fallback.sum()), "anchor_basis": basis,
               "high_demand_threshold_mw": threshold,
               "threshold_basis": "90th percentile of observed history before issuance"}
    return frame, context


def load_region_demand(root, region):
    """Best available archived demand series for one region (torch-free).

    Tries the dashboard archive loader first, then the processed HFED
    parquet shipped in the repo, so the anchor fallback works on a fresh
    clone with no feature caches. Raises FileNotFoundError if neither
    source exists.
    """
    root = Path(root)
    try:
        from src.data.benchmark_forecast import archive_demand
        return archive_demand(str(root), region)
    except Exception:
        pass
    parquet = root / "data/processed/hfed_processed.parquet"
    if parquet.exists():
        try:
            frame = pd.read_parquet(parquet, columns=["region", "time_utc", "demand_mw"])
            series = frame.loc[frame.region.eq(region)].set_index("time_utc").demand_mw
            if len(series):
                return series.sort_index()
        except ImportError:
            pass  # no parquet engine; fall through to the CSV archive
    holdout = root / f"data/external/hfed_holdout_2025/{region}.csv"
    if holdout.exists():
        frame = pd.read_csv(holdout, usecols=["TIME_PERIOD", "OBS_VALUE"])
        series = frame.set_index(pd.to_datetime(frame.TIME_PERIOD)).OBS_VALUE
        if len(series):
            return series.sort_index()
    raise FileNotFoundError(
        f"No archived demand for {region}: neither the HFED archive, "
        f"{parquet} nor {holdout} is available.")


def fallback_reason_message(reason, root, level="D", seed=42):
    """Why the anchor fallback is shown, and how to enable full v7 serving."""
    searched = "\n".join(f"  - {p}" for p in checkpoint_candidates(root, level=level, seed=seed))
    return (
        f"Showing the daily naive anchor forecast instead of the v7 intertie "
        f"STGNN. Reason: {reason}\n\n"
        "To enable full STGNN serving, either train the model "
        "(docs/improvements_runbook.md, Steps 3-5: build the protocol-v8 "
        "cache, then run scripts/run_improvements_v8.py fit) or copy a "
        f"trained checkpoint to one of:\n{searched}\n"
        "The v5 feature cache (data/processed/coherent_daily_v5/canada) "
        "must also exist; the runbook's prepare step builds the caches.")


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


# Loaded-network cache. Building the network and reading the checkpoint from
# disk on every dashboard rerun dominated serving latency; the network is
# stateless at inference (eval mode, inference_mode), so one loaded instance
# per (checkpoint, device, feature widths) is reused. The checkpoint mtime
# is part of the key so a retrained checkpoint is picked up automatically.
_NETWORK_CACHE = {}


def _network_cache_key(checkpoint, device, in_features, future_features):
    checkpoint = Path(checkpoint)
    return (str(checkpoint), checkpoint.stat().st_mtime_ns, str(device),
            int(in_features), int(future_features))


def load_v7_network(root, data, checkpoint, in_features, future_features,
                    device="cpu"):
    """Load (once) and return the eval-mode v7 network for a checkpoint."""
    key = _network_cache_key(checkpoint, device, in_features, future_features)
    if key not in _NETWORK_CACHE:
        import torch
        from scripts.run_coherent_benchmark_v7 import build_model, load_graphs
        from src.models.stgnn_v7 import DEFAULT_CONFIG
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        config = dict(DEFAULT_CONFIG)
        config.update(saved.get("config", {}))
        config["name"] = V7_MODEL
        load_graphs(Path(root) / "results/coherent_daily_v7")
        network = build_model(config, data, in_features, future_features, device)
        network.load_state_dict(saved["state_dict"])
        network.eval()
        _NETWORK_CACHE.clear()  # one serving network at a time; bound memory
        _NETWORK_CACHE[key] = network
    return _NETWORK_CACHE[key]


def _high_demand_threshold(data, node):
    """Training-demand 90th percentile per region, computed once per cache.

    The percentile scan over all training actuals ran on every forecast;
    the result depends only on the loaded cache, so it is memoized on it.
    """
    cache = data.setdefault("_threshold_cache", {})
    if node not in cache:
        train = data["splits"]["train"]
        cache[node] = float(np.nanpercentile(
            data["actual"][train[data["nodes"][train] == node]], 90))
    return cache[node]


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

    inputs = build_v7_inputs(data, date, demand_by_state, weather_by_state,
                             holidays_by_state)
    network = load_v7_network(root, data, checkpoint, inputs["x"].shape[-1],
                              inputs["future"].shape[-1], device)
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
    threshold = _high_demand_threshold(data, node)
    frame = pd.DataFrame({"hour": np.arange(24), "target_at": targets,
                          "predicted": values, "actual": actual,
                          "high_demand": values >= threshold})
    # The day-grouped pass already forecast every province; expose those
    # curves (and their daily naive anchors, in MW) so the dashboard can
    # draw the all-province 3D surface/network from the same single pass.
    all_forecasts = {
        state: (pred[i] * float(data["scale"][i])
                + float(data["center"][i])).tolist()
        for i, state in enumerate(inputs["states"])}
    all_anchors = {state: np.asarray(inputs["anchor_mw"][i],
                                     dtype=float).tolist()
                   for i, state in enumerate(inputs["states"])}
    context = {"issued_at": inputs["issues"][region],
               "checkpoint": str(checkpoint),
               "high_demand_threshold_mw": threshold,
               "present_regions": [s for s, p in zip(inputs["states"],
                                   inputs["present"][0]) if p > 0],
               "all_region_forecasts": all_forecasts,
               "all_region_anchors": all_anchors}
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
