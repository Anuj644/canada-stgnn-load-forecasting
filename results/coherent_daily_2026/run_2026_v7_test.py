"""Frozen v7 winner (dyn_gcn_intertie) on the reserved 2026 Canada period.

NO RETRAINING, NO FINE-TUNING, NO WEIGHT UPDATES. Loads the three frozen
Stage-B checkpoints (results/coherent_daily_v7/canada/dyn_gcn_intertie/D/
seed_42|123|456/best.pt) and runs the v7 predict path on 2026 samples.

Reserved period: 2026-10-01 .. 2026-11-30, EXCLUDING 2026-11-15 (a previously
inspected live-forecast date). 60 requested days per region.

IMPORTANT correction vs the task brief: src/data/coherent_forecast.py's
make_request does NOT produce 23-column v5 samples. It imports
encode_calendar from src.data.coherent_benchmark (v1: 12 calendar cols), so
it produces 20 dynamic cols and a 12-col future. The v7 model was trained on
v5-format samples (15 calendar cols, 28-col dynamic incl. col 27). Using
make_request as-is would zero the evening flag (col 22) and hence the
evening-interaction feature (col 27) the winner relies on. This script
therefore re-implements make_request EXACTLY (same day_grid, daily_naive,
align_weather, v5-cache scaling, same eligibility rules) but with the v5
encode_calendar (15 cols) for history and future -- the same builder the v5
cache itself uses (src/data/coherent_benchmark_v5.prepare). Eligibility does
not depend on the calendar, so per-region sample counts must reproduce the
v1 confirmation coverage exactly; the script asserts that.

Sample layout (v5 format):
  dynamic (24, 28): cols 0-3 raw (std demand, temp, rh, wind), 4-7 masks,
    8-22 v5 calendar (15), 23-26 zero (weekly/roll stats unused by this
    config), 27 = col 22 (evening flag) x col 0 (std demand).
  future (24, 15): v5 calendar of the target day.
  anchor_weekly = anchor (daily anchor) -- predict_dynamic ignores its value,
    but arrays() requires the key.
  Scaling: v5 cache center/scale/weather_center/weather_scale (never
    recomputed on 2026).

Raw 2026 files are read from data/external/coherent_confirmation_2026/ as
already downloaded (Dec 2). NOTHING is re-downloaded. BC is missing there
(HFED 404, see source_failures.json) and is excluded, never manufactured.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.coherent_benchmark_v5 import prepare as prepare_v5
from src.data.coherent_benchmark_v5 import day_grid, daily_naive, encode_calendar
from src.data.day_ahead_benchmark import align_weather, hourly_native
from src.data.hfed_loader import _read_hfed_csv, load_config
from src.data.holiday_client import fetch_holidays, build_holiday_dataframe
from src.data.regional_timezones import TIMEZONES

OUT = ROOT / "results" / "coherent_daily_2026"
V7_OUT = ROOT / "results" / "coherent_daily_v7"
CACHE_2026 = ROOT / "data" / "external" / "coherent_confirmation_2026"
V5_CACHE = ROOT / "data" / "processed" / "coherent_daily_v5" / "canada"
MODEL = "dyn_gcn_intertie"
LEVEL = "D"
SEEDS = [42, 123, 456]
DEVICE = "cuda"
RESERVED_START, RESERVED_END = "2026-10-01", "2026-11-30"
EXCLUDED = {"2026-11-15"}


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def confirmation_dates():
    return [d for d in pd.date_range(RESERVED_START, RESERVED_END, freq="D")
            if str(d.date()) not in EXCLUDED]


def make_request_v5(data, state, date, demand, weather, holiday_dates):
    """make_request, but with the v5 15-col calendar (see module docstring)."""
    node = data["states"].index(state)
    timezone = TIMEZONES[state]
    issue, history, targets = day_grid(date, timezone)
    if len(targets) != 24:
        raise ValueError("The selected daylight-saving transition day has 23 or 25 hours; this protocol evaluates 24-hour days")
    demand = demand.where(demand.ge(0))
    observed = demand.reindex(history).to_numpy(dtype="float32")
    if np.isfinite(observed).sum() < 12:
        raise ValueError("Fewer than 12 observed demand hours in the completed 24-hour input window")
    past_weather = align_weather(weather.sort_index(), history)
    raw = np.column_stack([observed, past_weather.temperature_c,
                           past_weather.relative_humidity,
                           past_weather.wind_speed / 3.6]).astype("float32")
    masks = np.isfinite(raw)
    normalized = raw.copy()
    normalized[:, 0] = (raw[:, 0] - data["center"][node]) / data["scale"][node]
    normalized[:, 1:4] = ((raw[:, 1:4] - np.asarray(data["weather_center"])[None, 1:4])
                          / np.asarray(data["weather_scale"])[None, 1:4])
    normalized = np.where(masks, normalized, 0)
    anchor, fallback = daily_naive(observed, history, targets, timezone)
    dyn23 = np.column_stack([normalized, masks,
                             encode_calendar(history, timezone, holiday_dates)]).astype("float32")
    assert dyn23.shape == (24, 23), dyn23.shape
    fut15 = encode_calendar(targets, timezone, holiday_dates).astype("float32")
    assert fut15.shape == (24, 15), fut15.shape
    # Extend to the 28-col v5 layout: cols 23-26 zero (unused by this config),
    # col 27 = evening flag (col 22) x standardized demand (col 0).
    dynamic = np.zeros((24, 28), dtype="float32")
    dynamic[:, :23] = dyn23
    dynamic[:, 27] = dyn23[:, 22] * dyn23[:, 0]
    sample = {"dynamic": dynamic, "future": fut15,
              "actual": demand.reindex(targets).to_numpy(dtype="float32"),
              "anchor": anchor, "nodes": np.array([node], dtype="int64")}
    context = {"issued_at": issue, "targets": targets,
               "fallback_hours": int(fallback.sum())}
    return sample, context


def build_2026_samples(data):
    """Build 2026 samples from the already-downloaded cached files only."""
    config = load_config(ROOT / "config" / "config.yaml")
    holidays = fetch_holidays([2026], cache_path=CACHE_2026 / "holidays.json")
    if not holidays.get(2026):
        raise ValueError("Official cached holiday response is unavailable; do not replace with guessed dates")
    holiday_frame = build_holiday_dataframe(holidays, hfed_regions=data["states"])
    samples, records, coverage, failures = [], [], [], []
    for state in data["states"]:
        print(f"2026 source: {state}", flush=True)
        try:
            variable = config["download"]["demand_variables"][state]
            path = CACHE_2026 / f"{state}_demand.csv"
            if not path.exists():
                raise FileNotFoundError(f"Cached 2026 demand file missing (not re-downloaded): {path}")
            raw = _read_hfed_csv(path)
            if not raw.ENERGY_FLOWS.eq(variable).all() or not raw.UNIT_MEASURE.eq("MW").all():
                raise ValueError("Unexpected demand variable or units")
            demand = hourly_native(raw.rename(columns={"TIME_PERIOD": "time_utc", "OBS_VALUE": "demand_mw"}), state)
            weather_path = CACHE_2026 / f"{state}_weather.csv"
            if not weather_path.exists():
                raise FileNotFoundError(f"Cached 2026 weather file missing (not re-downloaded): {weather_path}")
            weather = pd.read_csv(weather_path).rename(
                columns={"UTC_DATE": "time_utc", "TEMP": "temperature_c",
                         "RELATIVE_HUMIDITY": "relative_humidity", "WIND_SPEED": "wind_speed"})
            weather["time_utc"] = pd.to_datetime(weather.time_utc, utc=True).dt.tz_localize(None)
            for field in ["temperature_c", "relative_humidity", "wind_speed"]:
                weather[field] = pd.to_numeric(weather[field], errors="coerce")
            if len(weather) >= 10000:
                raise ValueError("Weather response may be truncated")
            weather = weather.groupby("time_utc")[["temperature_c", "relative_humidity", "wind_speed"]].mean()
            dates = set(holiday_frame.loc[holiday_frame.region.eq(state), "date"])
            count = 0
            for date in confirmation_dates():
                try:
                    sample, context = make_request_v5(data, state, date, demand, weather, dates)
                    if not np.isfinite(sample["actual"]).all():
                        continue
                    samples.append(sample)
                    records.append({"state": state, "forecast_date": date,
                                    "issued_at": context["issued_at"],
                                    "target_start": context["targets"][0],
                                    "target_end": context["targets"][-1] + pd.Timedelta(hours=1)})
                    count += 1
                except ValueError:
                    continue
            coverage.append({"state": state, "eligible_days": count,
                             "requested_days": len(confirmation_dates()),
                             "observed_target_hours": count * 24})
        except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError) as error:
            failures.append({"state": state, "error": str(error)})
            coverage.append({"state": state, "eligible_days": 0,
                             "requested_days": len(confirmation_dates()),
                             "observed_target_hours": 0})
    if not samples:
        raise ValueError("No complete 2026 curves available; inspect failures rather than inventing results")
    for name in ["dynamic", "future", "actual", "anchor", "nodes"]:
        data[name] = np.stack([row[name] for row in samples])
    # nodes stacks to (n, 1); the v7 predict path needs 1-D node ids.
    data["nodes"] = np.asarray(data["nodes"]).reshape(-1).astype("int64")
    assert data["nodes"].ndim == 1 and data["dynamic"].shape == (len(samples), 24, 28)
    assert data["future"].shape == (len(samples), 24, 15)
    data["anchor_weekly"] = data["anchor"].copy()  # fallback; ignored by predict_dynamic
    data["records"] = pd.DataFrame(records)
    data["splits"] = {"test2026": np.arange(len(samples))}
    return data, coverage, failures


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def main():
    import torch
    print(json.dumps({"stage": "loading_v5_cache", "cache": str(V5_CACHE)}), flush=True)
    data = prepare_v5(ROOT, "canada", V5_CACHE)
    assert data["dataset"] == "canada" and list(data["states"]) == list(TIMEZONES), data["states"]
    print(json.dumps({"stage": "v5_cache_loaded", "states": data["states"],
                      "center": [round(float(c), 2) for c in data["center"]],
                      "scale": [round(float(s), 2) for s in data["scale"]]}), flush=True)

    data, coverage, failures = build_2026_samples(data)
    n = len(data["records"])
    print(json.dumps({"stage": "samples_built", "n_samples": n, "coverage": coverage,
                      "failures": failures}), flush=True)
    # Cross-check against the Dec 2 coverage (v1 confirmation built the same
    # eligibility set; calendar choice cannot change eligibility).
    expected = pd.read_csv(CACHE_2026 / "coverage.csv")
    exp_map = dict(zip(expected.state, expected.eligible_days))
    got_map = {row["state"]: row["eligible_days"] for row in coverage}
    assert got_map == exp_map, f"Coverage mismatch vs Dec 2 coverage.csv: got {got_map}, expected {exp_map}"
    assert n == 384, f"Expected 384 samples, got {n}"
    print(json.dumps({"stage": "coverage_matches_dec2", "n_samples": n}), flush=True)

    # Frozen winner config, read from the v7 plan (not retyped).
    plan = json.loads((V7_OUT / "plan.json").read_text(encoding="utf-8"))
    config = next(c for c in plan["search_space"] if c["name"] == MODEL)
    assert config["graph_mode"] == "dynamic" and config["mp_adj"] == "intertie"
    assert config["eve_interact"] is True and config["weekly_lag"] is False and config["roll_stats"] is False

    from scripts.run_coherent_benchmark_v7 import predict, predictions_frame, load_graphs, location
    load_graphs(V7_OUT)
    print(json.dumps({"stage": "v7_graphs_loaded", "config": config}), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    ids = data["splits"]["test2026"]
    actual = data["actual"][ids]

    # Naive baseline on the same samples (anchor = copy previous day).
    naive_values = data["anchor"][ids]
    naive_mae = mae(naive_values, actual)
    naive_folder = OUT / "canada" / "naive" / "-" / "seed_0"
    naive_folder.mkdir(parents=True, exist_ok=True)
    predictions_frame(data, ids, naive_values).to_parquet(
        naive_folder / "predictions_test2026.parquet", index=False)
    print(json.dumps({"stage": "naive_done", "test2026_mae": naive_mae}), flush=True)

    per_seed, per_region = {}, {}
    for seed in SEEDS:
        folder = location(V7_OUT, "canada", MODEL, LEVEL, seed)
        ckpt = folder / "best.pt"
        assert ckpt.exists(), f"Missing frozen checkpoint: {ckpt}"
        ckpt_sha = hash_file(ckpt)
        fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
        values = predict(data, config, LEVEL, seed, folder, ids, DEVICE)
        assert values.shape == actual.shape, (values.shape, actual.shape)
        assert np.isfinite(values).all()
        m = mae(values, actual)
        rmse = float(np.sqrt(np.mean((values - actual) ** 2)))
        per_seed[seed] = {"mae": m, "rmse": rmse, "checkpoint_sha256": ckpt_sha,
                          "best_epoch": fit["best_epoch"],
                          "validation_mae": fit["validation_mae"]}
        dest = OUT / "canada" / MODEL / LEVEL / f"seed_{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        predictions_frame(data, ids, values).to_parquet(
            dest / "predictions_test2026.parquet", index=False)
        # Per-region MAE for this seed.
        states = data["records"]["state"].to_numpy()
        for state in sorted(set(states)):
            sel = states == state
            per_region.setdefault(state, {})[seed] = mae(values[sel], actual[sel])
        print(json.dumps({"stage": "seed_done", "seed": seed, "test2026_mae": m,
                          "rmse": rmse, "checkpoint_sha256": ckpt_sha[:12]}), flush=True)
        del values
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    maes = np.array([per_seed[s]["mae"] for s in SEEDS], dtype=float)
    rmes = np.array([per_seed[s]["rmse"] for s in SEEDS], dtype=float)
    summary = {
        "model": MODEL, "level": LEVEL, "dataset": "canada", "period": "test2026",
        "reserved_period": {"start": RESERVED_START, "end": RESERVED_END,
                            "excluded_dates": sorted(EXCLUDED),
                            "requested_days_per_region": len(confirmation_dates())},
        "n_samples": int(n), "n_observations": int(n * 24),
        "coverage": coverage, "failures": failures,
        "bc_excluded": "BC HFED demand URL returned 404 (see data/external/coherent_confirmation_2026/source_failures.json); BC excluded, never manufactured.",
        "retraining": "NONE. Frozen Stage-B checkpoints loaded with load_state_dict only; no training, fine-tuning, or weight updates. Weights: results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42|123|456/best.pt.",
        "config": config,
        "scaling": "v5 cache center/scale/weather_center/weather_scale (data/processed/coherent_daily_v5/canada); never recomputed on 2026.",
        "sample_format_note": "make_request in src/data/coherent_forecast.py produces v1-format samples (20 dynamic cols, 12-col future). This script re-implements it with the v5 15-col calendar and extends dynamic to 28 cols (23-26 zero, col 27 = evening flag x standardized demand), matching the v5 training format. anchor_weekly = anchor (fallback, ignored by predict_dynamic).",
        "per_seed": {str(s): per_seed[s] for s in SEEDS},
        "winner_test2026_mae_mean": float(maes.mean()),
        "winner_test2026_mae_std_ddof1": float(maes.std(ddof=1)),
        "winner_test2026_rmse_mean": float(rmes.mean()),
        "winner_test2026_rmse_std_ddof1": float(rmes.std(ddof=1)),
        "naive_test2026_mae": naive_mae,
        "naive_test2026_rmse": float(np.sqrt(np.mean((naive_values - actual) ** 2))),
        "comparison": {
            "winner_test2024_mae_seedmean": 175.45,
            "winner_test2025_mae_seedmean": 227.70,
            "winner_test2026_mae_seedmean": float(maes.mean()),
            "delta_vs_test2024": float(maes.mean() - 175.45),
            "delta_vs_test2025": float(maes.mean() - 227.70),
            "naive_test2026_mae": naive_mae,
            "winner_vs_naive_test2026": float(maes.mean() - naive_mae),
            "v1_confirmation_reference": {
                "v1_multiscale_D_test2026_mae_seedmean": 221.12,
                "v1_naive_test2026_mae": 327.52,
                "note": "v1 confirmation (results/coherent_daily_v1/confirmation_2026) used v1 models on the same 384 samples; shown for context only, not reused."}},
        "per_region_mae_seedmean": {s: float(np.mean([per_region[s][seed] for seed in SEEDS]))
                                    for s in sorted(per_region)},
        "per_region_mae_by_seed": per_region,
        "source_sha256_2026": json.loads((CACHE_2026 / "source_sha256.json").read_text(encoding="utf-8")),
        "device": DEVICE,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [{"model": MODEL, "level": LEVEL, "period": "test2026", "seed": s,
             "mae": per_seed[s]["mae"], "rmse": per_seed[s]["rmse"]} for s in SEEDS]
    rows.append({"model": MODEL, "level": LEVEL, "period": "test2026", "seed": "mean",
                 "mae": float(maes.mean()), "rmse": float(rmes.mean())})
    rows.append({"model": MODEL, "level": LEVEL, "period": "test2026", "seed": "std_ddof1",
                 "mae": float(maes.std(ddof=1)), "rmse": float(rmes.std(ddof=1))})
    rows.append({"model": "naive", "level": "-", "period": "test2026", "seed": 0,
                 "mae": naive_mae,
                 "rmse": float(np.sqrt(np.mean((naive_values - actual) ** 2)))})
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    print(json.dumps({"stage": "done", "winner_test2026_mae_mean": float(maes.mean()),
                      "winner_test2026_mae_std": float(maes.std(ddof=1)),
                      "naive_test2026_mae": naive_mae, "n_samples": int(n)}), flush=True)


if __name__ == "__main__":
    main()
