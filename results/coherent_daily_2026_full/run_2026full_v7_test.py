"""Frozen v7 winner (dyn_gcn_intertie) on the FULL testable 2026 year, Canada.

NO RETRAINING, NO FINE-TUNING, NO WEIGHT UPDATES. Loads the three frozen
Stage-B checkpoints (results/coherent_daily_v7/canada/dyn_gcn_intertie/D/
seed_42|123|456/best.pt) and runs the v7 predict path on 2026 samples.

Period: 2026-01-01 .. 2026-11-30, EXCLUDING 2026-11-15 (a previously
inspected live-forecast date -- same exclusion as the Oct-Nov run).
333 requested days per region.

Data: Jan-Sep 2026 downloaded Dec 4 (data/external/coherent_confirmation_2026_jansep/,
startPeriod=2025-12-31, endPeriod=2026-09-30) COMBINED with the Dec 2 Oct-Nov
pull (data/external/coherent_confirmation_2026/, 2026-09-29..2026-12-02).
On the Sep 29-30 overlap the Oct-Nov files win (dropped duplicates keep the
Oct-Nov value first), so the Oct-Nov subset of this run is bit-identical to
the earlier 384-sample run; the script asserts the Oct-Nov per-region counts
and the Oct-Nov seed-mean MAE (216.87) reproduce.

Known coverage limits (real HFED availability, probed Dec 4, never filled in):
  BC: demand exists Jan 1 .. Sep 1 06:00 only; Oct-Nov 404 NoRecordsFound.
      Contributes Jan-Aug targets only.
  NS: LOAD series starts 2026-06-16 21:01; Jan and Mar 2026 probe 404
      NoRecordsFound. Contributes ~Jun 18 .. Nov 30 only.
  DST transition days (Mar 8, Nov 1 2026) raise in day_grid and are skipped
  by the same eligibility rule as the Oct-Nov run.

Sample builder: same re-implemented make_request as
results/coherent_daily_2026/run_2026_v7_test.py -- v5 15-col calendar (NOT
the v1 12-col calendar), dynamic extended to 28 cols (23-26 zero, col 27 =
col 22 x col 0), anchor_weekly = anchor, same eligibility rules (>=12/24
observed + masks, no zero-fill), same v5-cache scaling (never recomputed
on 2026).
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

OUT = ROOT / "results" / "coherent_daily_2026_full"
V7_OUT = ROOT / "results" / "coherent_daily_v7"
CACHE_OCTNOV = ROOT / "data" / "external" / "coherent_confirmation_2026"
CACHE_JANSEP = ROOT / "data" / "external" / "coherent_confirmation_2026_jansep"
V5_CACHE = ROOT / "data" / "processed" / "coherent_daily_v5" / "canada"
MODEL = "dyn_gcn_intertie"
LEVEL = "D"
SEEDS = [42, 123, 456]
DEVICE = "cuda"
RESERVED_START, RESERVED_END = "2026-01-01", "2026-11-30"
EXCLUDED = {"2026-11-15"}
# Dec 2 Oct-Nov per-region eligible counts; the Oct-Nov subset must reproduce.
OCTNOV_EXPECTED = {"AB": 53, "BC": 0, "NB": 55, "NL": 54, "NS": 57, "ON": 59, "PE": 47, "QC": 59}
OCTNOV_MAE_MEAN = 216.87182466208984


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def full_dates():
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
    dynamic = np.zeros((24, 28), dtype="float32")
    dynamic[:, :23] = dyn23
    dynamic[:, 27] = dyn23[:, 22] * dyn23[:, 0]
    sample = {"dynamic": dynamic, "future": fut15,
              "actual": demand.reindex(targets).to_numpy(dtype="float32"),
              "anchor": anchor, "nodes": np.array([node], dtype="int64")}
    context = {"issued_at": issue, "targets": targets,
               "fallback_hours": int(fallback.sum())}
    return sample, context


def load_combined_series(state, variable):
    """Demand + weather for one region, Oct-Nov files first on overlap.

    Returns (demand_series, weather_frame, overlap_info). Raises if neither
    folder has the region's files.
    """
    raw_frames, overlap = [], {"demand_overlap_hours": 0, "demand_value_mismatches": 0,
                               "weather_overlap_hours": 0, "weather_value_mismatches": 0}
    for cache in (CACHE_OCTNOV, CACHE_JANSEP):
        path = cache / f"{state}_demand.csv"
        if path.exists():
            raw = _read_hfed_csv(path)
            if not raw.ENERGY_FLOWS.eq(variable).all() or not raw.UNIT_MEASURE.eq("MW").all():
                raise ValueError(f"Unexpected demand variable or units in {path}")
            raw_frames.append(raw)
    if not raw_frames:
        raise FileNotFoundError(f"No 2026 demand file for {state} in either cache folder")
    if len(raw_frames) == 2:
        a, b = raw_frames
        merged = a.merge(b, on="TIME_PERIOD", suffixes=("_octnov", "_jansep"), how="inner")
        overlap["demand_overlap_hours"] = int(len(merged))
        overlap["demand_value_mismatches"] = int(
            (merged["OBS_VALUE_octnov"] != merged["OBS_VALUE_jansep"]).sum())
    combined_raw = pd.concat(raw_frames, ignore_index=True).drop_duplicates(
        subset=["TIME_PERIOD"], keep="first").sort_values("TIME_PERIOD")
    demand = hourly_native(combined_raw.rename(columns={"TIME_PERIOD": "time_utc", "OBS_VALUE": "demand_mw"}), state)

    weather_frames = []
    for cache in (CACHE_OCTNOV, CACHE_JANSEP):
        path = cache / f"{state}_weather.csv"
        if path.exists():
            w = pd.read_csv(path).rename(
                columns={"UTC_DATE": "time_utc", "TEMP": "temperature_c",
                         "RELATIVE_HUMIDITY": "relative_humidity", "WIND_SPEED": "wind_speed"})
            w["time_utc"] = pd.to_datetime(w.time_utc, utc=True).dt.tz_localize(None)
            for field in ["temperature_c", "relative_humidity", "wind_speed"]:
                w[field] = pd.to_numeric(w[field], errors="coerce")
            weather_frames.append(w)
    if not weather_frames:
        raise FileNotFoundError(f"No 2026 weather file for {state} in either cache folder")
    if len(weather_frames) == 2:
        a, b = weather_frames
        merged = a.merge(b, on="time_utc", suffixes=("_octnov", "_jansep"), how="inner")
        overlap["weather_overlap_hours"] = int(len(merged))
        overlap["weather_value_mismatches"] = int(
            ((merged["temperature_c_octnov"] != merged["temperature_c_jansep"])
             | (merged["relative_humidity_octnov"] != merged["relative_humidity_jansep"])
             | (merged["wind_speed_octnov"] != merged["wind_speed_jansep"])).sum())
    weather = pd.concat(weather_frames, ignore_index=True).drop_duplicates(
        subset=["time_utc"], keep="first")
    if len(weather) >= 20000:
        raise ValueError("Weather response may be truncated")
    weather = weather.groupby("time_utc")[["temperature_c", "relative_humidity", "wind_speed"]].mean()
    return demand, weather, overlap


def build_2026_samples(data):
    """Build full-year 2026 samples from the two cached folders only."""
    config = load_config(ROOT / "config" / "config.yaml")
    holidays = fetch_holidays([2026], cache_path=CACHE_OCTNOV / "holidays.json")
    if not holidays.get(2026):
        raise ValueError("Official cached holiday response is unavailable; do not replace with guessed dates")
    holiday_frame = build_holiday_dataframe(holidays, hfed_regions=data["states"])
    samples, records, coverage, failures, overlaps = [], [], [], [], {}
    for state in data["states"]:
        print(f"2026 source: {state}", flush=True)
        try:
            variable = config["download"]["demand_variables"][state]
            demand, weather, overlap = load_combined_series(state, variable)
            overlaps[state] = overlap
            dates = set(holiday_frame.loc[holiday_frame.region.eq(state), "date"])
            count = 0
            for date in full_dates():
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
                             "requested_days": len(full_dates()),
                             "observed_target_hours": count * 24})
        except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError) as error:
            failures.append({"state": state, "error": str(error)})
            coverage.append({"state": state, "eligible_days": 0,
                             "requested_days": len(full_dates()),
                             "observed_target_hours": 0})
    if not samples:
        raise ValueError("No complete 2026 curves available; inspect failures rather than inventing results")
    for name in ["dynamic", "future", "actual", "anchor", "nodes"]:
        data[name] = np.stack([row[name] for row in samples])
    data["nodes"] = np.asarray(data["nodes"]).reshape(-1).astype("int64")
    assert data["nodes"].ndim == 1 and data["dynamic"].shape == (len(samples), 24, 28)
    assert data["future"].shape == (len(samples), 24, 15)
    data["anchor_weekly"] = data["anchor"].copy()  # fallback; ignored by predict_dynamic
    data["records"] = pd.DataFrame(records)
    data["splits"] = {"test2026full": np.arange(len(samples))}
    return data, coverage, failures, overlaps


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def main():
    import torch
    print(json.dumps({"stage": "loading_v5_cache", "cache": str(V5_CACHE)}), flush=True)
    data = prepare_v5(ROOT, "canada", V5_CACHE)
    assert data["dataset"] == "canada" and list(data["states"]) == list(TIMEZONES), data["states"]
    print(json.dumps({"stage": "v5_cache_loaded", "states": data["states"]}), flush=True)

    data, coverage, failures, overlaps = build_2026_samples(data)
    n = len(data["records"])
    print(json.dumps({"stage": "samples_built", "n_samples": n, "coverage": coverage,
                      "failures": failures, "overlaps": overlaps}), flush=True)

    # Cross-check 1: Oct-Nov subset per-region counts must match the Dec 2 run.
    rec = data["records"]
    octnov_mask = rec["forecast_date"] >= pd.Timestamp("2026-10-01")
    got_octnov = {s: int((rec["state"].eq(s) & octnov_mask).sum()) for s in data["states"]}
    assert got_octnov == OCTNOV_EXPECTED, f"Oct-Nov coverage mismatch: got {got_octnov}, expected {OCTNOV_EXPECTED}"
    print(json.dumps({"stage": "octnov_coverage_matches_dec2", "octnov_counts": got_octnov,
                      "n_octnov": int(octnov_mask.sum()),
                      "n_jansep": int((~octnov_mask).sum())}), flush=True)

    # Frozen winner config, read from the v7 plan (not retyped).
    plan = json.loads((V7_OUT / "plan.json").read_text(encoding="utf-8"))
    config = next(c for c in plan["search_space"] if c["name"] == MODEL)
    assert config["graph_mode"] == "dynamic" and config["mp_adj"] == "intertie"
    assert config["eve_interact"] is True and config["weekly_lag"] is False and config["roll_stats"] is False

    from scripts.run_coherent_benchmark_v7 import predict, predictions_frame, load_graphs, location
    load_graphs(V7_OUT)
    print(json.dumps({"stage": "v7_graphs_loaded", "config": config}), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    ids = data["splits"]["test2026full"]
    actual = data["actual"][ids]

    naive_values = data["anchor"][ids]
    naive_mae = mae(naive_values, actual)
    naive_folder = OUT / "canada" / "naive" / "-" / "seed_0"
    naive_folder.mkdir(parents=True, exist_ok=True)
    predictions_frame(data, ids, naive_values).to_parquet(
        naive_folder / "predictions_test2026full.parquet", index=False)
    print(json.dumps({"stage": "naive_done", "test2026full_mae": naive_mae}), flush=True)

    per_seed, per_region, per_month = {}, {}, {}
    months = rec["forecast_date"].dt.to_period("M").astype(str).to_numpy()
    states = rec["state"].to_numpy()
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
            dest / "predictions_test2026full.parquet", index=False)
        for state in sorted(set(states)):
            sel = states == state
            per_region.setdefault(state, {})[seed] = mae(values[sel], actual[sel])
        for month in sorted(set(months)):
            sel = months == month
            per_month.setdefault(month, {})[seed] = {
                "mae": mae(values[sel], actual[sel]),
                "rmse": float(np.sqrt(np.mean((values[sel] - actual[sel]) ** 2))),
                "n_samples": int(sel.sum()),
                "naive_mae": mae(naive_values[sel], actual[sel])}
        print(json.dumps({"stage": "seed_done", "seed": seed, "test2026full_mae": m,
                          "rmse": rmse, "checkpoint_sha256": ckpt_sha[:12]}), flush=True)
        del values
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Cross-check 2: Oct-Nov subset of THIS run must reproduce the Dec 2 run.
    # Sample-weighted mean of the Oct/Nov monthly MAEs equals the pooled
    # Oct-Nov MAE exactly (MAE is a mean over hours; every sample has 24).
    oct_months = [mo for mo in per_month if mo in ("2026-10", "2026-11")]
    octnov_maes = [float(sum(per_month[mo][s]["mae"] * per_month[mo][s]["n_samples"]
                             for mo in oct_months) / sum(per_month[mo][s]["n_samples"] for mo in oct_months))
                   for s in SEEDS]
    octnov_mean = float(np.mean(octnov_maes))
    print(json.dumps({"stage": "octnov_reproduction_check",
                      "octnov_mae_by_seed": octnov_maes,
                      "octnov_mae_mean": octnov_mean,
                      "expected_octnov_mae_mean": OCTNOV_MAE_MEAN,
                      "abs_diff": abs(octnov_mean - OCTNOV_MAE_MEAN)}), flush=True)
    assert abs(octnov_mean - OCTNOV_MAE_MEAN) < 0.1, (
        f"Oct-Nov subset MAE {octnov_mean} does not reproduce Dec 2 run {OCTNOV_MAE_MEAN}; "
        "combined data changed Oct-Nov inputs -- investigate before trusting the full-year numbers")

    maes = np.array([per_seed[s]["mae"] for s in SEEDS], dtype=float)
    rmes = np.array([per_seed[s]["rmse"] for s in SEEDS], dtype=float)
    jansep_maes = [float(sum(per_month[mo][s]["mae"] * per_month[mo][s]["n_samples"]
                             for mo in per_month if mo < "2026-10") / sum(
        per_month[mo][s]["n_samples"] for mo in per_month if mo < "2026-10")) for s in SEEDS]
    monthly_rows, monthly_summary = [], {}
    for month in sorted(per_month):
        m_mean = float(np.mean([per_month[month][s]["mae"] for s in SEEDS]))
        m_std = float(np.std([per_month[month][s]["mae"] for s in SEEDS], ddof=1))
        n_mean = float(np.mean([per_month[month][s]["naive_mae"] for s in SEEDS]))
        monthly_summary[month] = {"mae_seedmean": m_mean, "mae_seed_std_ddof1": m_std,
                                  "naive_mae_seedmean": n_mean,
                                  "n_samples": per_month[month][SEEDS[0]]["n_samples"],
                                  "mae_by_seed": {str(s): per_month[month][s]["mae"] for s in SEEDS}}
        monthly_rows.append({"month": month, "n_samples": per_month[month][SEEDS[0]]["n_samples"],
                             "winner_mae_seedmean": m_mean, "winner_mae_seed_std_ddof1": m_std,
                             "naive_mae": per_month[month][SEEDS[0]]["naive_mae"],
                             **{f"winner_mae_seed_{s}": per_month[month][s]["mae"] for s in SEEDS}})
    summary = {
        "model": MODEL, "level": LEVEL, "dataset": "canada", "period": "test2026full",
        "reserved_period": {"start": RESERVED_START, "end": RESERVED_END,
                            "excluded_dates": sorted(EXCLUDED),
                            "exclusion_reason": "2026-11-15 is a previously inspected live-forecast date (same rule as the Oct-Nov run)",
                            "requested_days_per_region": len(full_dates())},
        "n_samples": int(n), "n_observations": int(n * 24),
        "n_samples_jan_sep": int((~octnov_mask).sum()),
        "n_samples_oct_nov": int(octnov_mask.sum()),
        "coverage": coverage, "failures": failures, "overlaps_sep29_30": overlaps,
        "coverage_notes": {
            "BC": "HFED demand exists 2026-01-01..2026-09-01 06:00 only; Oct-Nov 2026 probe returns 404 NoRecordsFound. BC contributes Jan-Aug targets only.",
            "NS": "HFED LOAD series starts 2026-06-16 21:01; Jan and Mar 2026 probes return 404 NoRecordsFound. NS contributes ~Jun 18..Nov 30 only.",
            "DST": "Mar 8 and Nov 1 2026 are daylight-saving transition days (23/25 hours); day_grid raises and the eligibility rule skips them, same as the Oct-Nov run.",
            "BC_excluded_octnov": "BC has no Oct-Nov 2026 data (404); BC excluded for Oct-Nov, never manufactured."},
        "retraining": "NONE. Frozen Stage-B checkpoints loaded with load_state_dict only; no training, fine-tuning, or weight updates. Weights: results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42|123|456/best.pt.",
        "config": config,
        "scaling": "v5 cache center/scale/weather_center/weather_scale (data/processed/coherent_daily_v5/canada); never recomputed on 2026.",
        "sample_format_note": "make_request in src/data/coherent_forecast.py produces v1-format samples (20 dynamic cols, 12-col future). This script re-implements it with the v5 15-col calendar and extends dynamic to 28 cols (23-26 zero, col 27 = evening flag x standardized demand), matching the v5 training format. anchor_weekly = anchor (fallback, ignored by predict_dynamic).",
        "data_sources": {
            "jan_sep": "data/external/coherent_confirmation_2026_jansep/ (downloaded Dec 4 2026; HFED startPeriod=2025-12-31 endPeriod=2026-09-30; ECCC datetime 2025-12-31T00:00:00Z/2026-09-30T00:00:00Z)",
            "oct_nov": "data/external/coherent_confirmation_2026/ (downloaded Dec 2 2026; unchanged)",
            "holidays": "data/external/coherent_confirmation_2026/holidays.json (full-year 2026; Jan-Sep re-fetch hash-identical)",
            "overlap_rule": "On the Sep 29-30 overlap the Oct-Nov files win (drop_duplicates keep first, Oct-Nov concatenated first), so Oct-Nov samples are bit-identical to the earlier run."},
        "per_seed": {str(s): per_seed[s] for s in SEEDS},
        "winner_test2026full_mae_mean": float(maes.mean()),
        "winner_test2026full_mae_std_ddof1": float(maes.std(ddof=1)),
        "winner_test2026full_rmse_mean": float(rmes.mean()),
        "winner_test2026full_rmse_std_ddof1": float(rmes.std(ddof=1)),
        "naive_test2026full_mae": naive_mae,
        "naive_test2026full_rmse": float(np.sqrt(np.mean((naive_values - actual) ** 2))),
        "winner_jan_sep_mae_seedmean": float(np.mean(jansep_maes)),
        "winner_jan_sep_mae_by_seed": {str(s): jansep_maes[i] for i, s in enumerate(SEEDS)},
        "winner_oct_nov_mae_seedmean_reproduced": octnov_mean,
        "winner_oct_nov_mae_by_seed_reproduced": {str(s): octnov_maes[i] for i, s in enumerate(SEEDS)},
        "winner_oct_nov_mae_seedmean_dec2_run": OCTNOV_MAE_MEAN,
        "comparison": {
            "winner_test2024_mae_seedmean": 175.45,
            "winner_test2025_mae_seedmean": 227.70,
            "winner_test2026_oct_nov_mae_seedmean": 216.87,
            "winner_test2026full_jan_nov_mae_seedmean": float(maes.mean()),
            "delta_full_vs_test2024": float(maes.mean() - 175.45),
            "delta_full_vs_test2025": float(maes.mean() - 227.70),
            "delta_full_vs_oct_nov_2026": float(maes.mean() - 216.87),
            "naive_test2026full_mae": naive_mae,
            "winner_vs_naive_test2026full": float(maes.mean() - naive_mae)},
        "per_region_mae_seedmean": {s: float(np.mean([per_region[s][seed] for seed in SEEDS]))
                                    for s in sorted(per_region)},
        "per_region_mae_by_seed": per_region,
        "per_month_mae": monthly_summary,
        "source_sha256_jansep": json.loads((CACHE_JANSEP / "source_sha256.json").read_text(encoding="utf-8")),
        "source_sha256_octnov": json.loads((CACHE_OCTNOV / "source_sha256.json").read_text(encoding="utf-8")),
        "device": DEVICE,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [{"model": MODEL, "level": LEVEL, "period": "test2026full", "seed": s,
             "mae": per_seed[s]["mae"], "rmse": per_seed[s]["rmse"]} for s in SEEDS]
    rows.append({"model": MODEL, "level": LEVEL, "period": "test2026full", "seed": "mean",
                 "mae": float(maes.mean()), "rmse": float(rmes.mean())})
    rows.append({"model": MODEL, "level": LEVEL, "period": "test2026full", "seed": "std_ddof1",
                 "mae": float(maes.std(ddof=1)), "rmse": float(rmes.std(ddof=1))})
    rows.append({"model": "naive", "level": "-", "period": "test2026full", "seed": 0,
                 "mae": naive_mae,
                 "rmse": float(np.sqrt(np.mean((naive_values - actual) ** 2)))})
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(OUT / "monthly.csv", index=False)
    print(json.dumps({"stage": "done", "winner_test2026full_mae_mean": float(maes.mean()),
                      "winner_test2026full_mae_std": float(maes.std(ddof=1)),
                      "naive_test2026full_mae": naive_mae, "n_samples": int(n),
                      "octnov_reproduced_mae_mean": octnov_mean}), flush=True)


if __name__ == "__main__":
    main()
