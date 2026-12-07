"""Verify matched forecasts and report metrics, peaks, paired intervals and hypotheses.

Protocol-v7 report: stage-B matrix (finalist configs + arch_control + v5_arch
+ naive), levels B/D. Same metric and paired-interval definitions as the
v1/v2/v3/v4/v5 reports. Judges the predeclared primary criterion (vs the
architecture control arch_control, >=10 MW on both Canada test periods),
secondary criterion (vs v5_arch, the best existing architecture) and the
Ontario-evening criterion (vs arch_control without losing overall vs v5_arch),
plus per-hour / Ontario-evening breakdowns (Canada, level D) and the 2x2
(both models x both datasets) for the best finalist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.peak_time import daily_peaks, peak_time_metrics

NAMES = {"naive": "Daily naive",
         "arch_control": "Base-paper STGNN (GAT-GRU), MAE, v7 inputs — architecture control",
         "v5_arch": "STGNN v5 winner architecture (multiscale, MAE, eve-interact)"}


def metrics(y, p):
    error = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    valid = np.abs(y) >= 10
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "mape": float(np.mean(np.abs(error[valid] / y[valid])) * 100) if valid.any() else None,
            "n_obs": len(y), "mape_n_excluded": int((~valid).sum())}


def averaged_errors(frames):
    result = frames[0].drop(columns="predicted").copy()
    result["absolute_error"] = np.mean([np.abs(g.predicted - g.actual) for g in frames], axis=0)
    return result


def conclusion(result, wins):
    return "Exploratory support" if result["upper_95"] < 0 and wins else "Not supported" if result["lower_95"] > 0 else "Inconclusive"


def paired_comparison(candidate, reference):
    keys = ["forecast_date", "state", "horizon"]
    reference = reference.set_index(keys).sort_index()
    candidate = candidate.set_index(keys).sort_index()
    if not candidate.index.equals(reference.index):
        raise ValueError("Unmatched comparison keys")
    np.testing.assert_array_equal(candidate.actual, reference.actual)
    a = candidate.absolute_error if "absolute_error" in candidate else np.abs(candidate.predicted - candidate.actual)
    b = reference.absolute_error if "absolute_error" in reference else np.abs(reference.predicted - reference.actual)
    difference = a - b
    daily = difference.groupby(level="forecast_date").agg(["sum", "count"])
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, len(daily), size=(4000, int(np.ceil(len(daily) / 7))))
    indexes = ((starts[:, :, None] + np.arange(7)) % len(daily)).reshape(4000, -1)[:, :len(daily)]
    estimates = daily["sum"].to_numpy()[indexes].sum(1) / daily["count"].to_numpy()[indexes].sum(1)
    return {"difference_mw": float(difference.mean()), "lower_95": float(np.quantile(estimates, .025)),
            "upper_95": float(np.quantile(estimates, .975)), "n_obs": len(difference)}


def report(output):
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    screening = json.loads((output / "screening.json").read_text(encoding="utf-8"))
    finalists = screening["finalists"]
    models = list(dict.fromkeys(list(finalists) + ["arch_control", "v5_arch"]))
    for name in finalists:
        if name not in ("arch_control", "v5_arch"):
            NAMES[name] = f"STGNN v7: {name}"
    seed_rows, regional, peaks, comparisons, coverage, feature_effects, selected_comparisons, ramps = [], [], [], [], [], [], [], []
    thresholds = {}
    selection = json.loads((output / "validation_selection.json").read_text(encoding="utf-8"))["datasets"]
    frames = {}
    for dataset in plan["datasets"]:
        cache = Path(plan["datasets"][dataset]["cache"])
        meta = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
        with np.load(cache / "arrays.npz", allow_pickle=False) as archive:
            truth, nodes, tr = archive["actual"], archive["nodes"], archive["split_train"]
        thresholds[dataset] = {}
        for node, state in enumerate(meta["states"]):
            own = truth[tr[nodes[tr] == node]]
            thresholds[dataset][state] = {"high_demand_90pct_mw": float(np.quantile(own, .9)),
                                          "absolute_hourly_ramp_90pct_mw": float(np.quantile(np.abs(np.diff(own, axis=1)), .9))}
        for path in sorted((output / dataset).glob("*/*/seed_*/predictions_test*.parquet")):
            model, level, seed = path.parent.parent.parent.name, path.parent.parent.name, int(path.parent.name.removeprefix("seed_"))
            period = path.stem.removeprefix("predictions_")
            frame = pd.read_parquet(path).sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
            if frame.duplicated(["forecast_date", "state", "horizon"]).any() or not np.isfinite(frame[["actual", "predicted"]].to_numpy()).all():
                raise ValueError(f"Invalid forecast file {path}")
            groupkey = (dataset, period)
            if groupkey not in frames:
                frames[groupkey] = {}
            if frames[groupkey]:
                reference = next(iter(frames[groupkey].values()))
                pd.testing.assert_frame_equal(frame[["forecast_date", "state", "horizon", "issued_at", "target_at"]], reference[["forecast_date", "state", "horizon", "issued_at", "target_at"]])
                np.testing.assert_array_equal(frame.actual, reference.actual)
            frames[groupkey][(model, level, seed)] = frame
            identity = {"dataset": dataset, "period": period, "model": model, "level": level, "seed": seed}
            seed_rows.append({**identity, **metrics(frame.actual.to_numpy(), frame.predicted.to_numpy())})
            for state, g in frame.groupby("state"):
                regional.append({**identity, "state": state, **metrics(g.actual.to_numpy(), g.predicted.to_numpy())})
            peak = peak_time_metrics(daily_peaks(frame))
            days = daily_peaks(frame)
            if len(days):
                error = days.predicted_peak_mw - days.actual_peak_mw
                peak["peak_size_rmse_mw"] = float(np.sqrt(np.square(error).mean()))
            high = frame.state.map({s: r["high_demand_90pct_mw"] for s, r in thresholds[dataset].items()})
            observed = frame.actual >= high; forecasted = frame.predicted >= high
            tp = int((observed & forecasted).sum())
            peak.update(high_demand_actual_hours=int(observed.sum()), high_demand_flagged_hours=int(forecasted.sum()),
                        high_demand_precision=tp / int(forecasted.sum()) if forecasted.any() else None,
                        high_demand_recall=tp / int(observed.sum()) if observed.any() else None)
            peaks.append({**identity, **peak})
            ramp = frame.groupby(["state", "forecast_date"]).actual.diff().abs()
            cutoff = frame.state.map({s: r["absolute_hourly_ramp_90pct_mw"] for s, r in thresholds[dataset].items()})
            chosen = frame.loc[ramp >= cutoff]
            if len(chosen):
                ramps.append({**identity, **metrics(chosen.actual.to_numpy(), chosen.predicted.to_numpy())})
            if model == "naive":
                for state, g in frame.groupby("state"):
                    coverage.append({"dataset": dataset, "period": period, "state": state, "forecast_days": g.forecast_date.nunique(), "observed_hours": len(g)})
    table = pd.DataFrame(seed_rows)
    if table.empty:
        raise ValueError("No completed predictions")
    table.to_csv(output / "metrics_by_seed.csv", index=False)
    summary = table.groupby(["dataset", "period", "model", "level"])[["mae", "rmse", "mape"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    summary.to_csv(output / "metrics_mean_std.csv", index=False)
    pd.DataFrame(regional).to_csv(output / "regional_metrics.csv", index=False)
    pd.DataFrame(peaks).to_csv(output / "peak_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(ramps).to_csv(output / "ramp_metrics.csv", index=False)
    (output / "training_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    for (dataset, period), groups in frames.items():
        def members(model, level):
            return [groups[(model, level, s)] for s in plan["seeds"]] if model != "naive" else [groups[("naive", "-", 0)]]
        def contrast(a, b):
            result = paired_comparison(averaged_errors(a), averaged_errors(b))
            comparisons_by_seed = [float(np.abs(c.predicted - c.actual).mean()) < float(np.abs(r.predicted - r.actual).mean()) for c, r in zip(a, b if len(b) > 1 else b * len(a))]
            return {**result, "wins_every_seed": all(comparisons_by_seed), "status": conclusion(result, all(comparisons_by_seed))}
        refs = ["arch_control"] + (["v5_arch"] if any(m == "v5_arch" for (m, _l, _s) in groups) else []) + ["naive"]
        for level in ["B", "D"]:
            for cand in finalists:
                for model in refs:
                    if cand == model:
                        continue
                    result = contrast(members(cand, level), members(model, level if model != "naive" else "-"))
                    comparisons.append({"dataset": dataset, "period": period, "level": level, "candidate": cand,
                                        "reference": model, **result})
        for model in models:
            for before, after, addition in [("B", "D", "Weather given calendars")]:
                feature_effects.append({"dataset": dataset, "period": period, "model": model, "before": before, "after": after, "addition": addition,
                                        **contrast(members(model, after), members(model, before))})
        for cand in finalists:
            candidate_level = selection[dataset][cand]["selected_level"]
            for model in ["arch_control", "naive"]:
                reference_level = "-" if model == "naive" else selection[dataset][model]["selected_level"]
                selected_comparisons.append({"dataset": dataset, "period": period, "candidate": cand,
                                             "candidate_level": candidate_level, "reference": model,
                                             "reference_level": reference_level,
                                             **contrast(members(cand, candidate_level), members(model, reference_level))})
        for metric in ["mae", "rmse", "mape"]:
            grid = summary.loc[summary.dataset.eq(dataset) & summary.period.eq(period)].pivot(index="level", columns="model", values=f"{metric}_mean")
            grid = grid.reindex(["-", "B", "D"])
            grid.to_csv(output / f"{dataset}_{period}_{metric}_matrix.csv")
    paired_table = pd.DataFrame(comparisons)
    paired_table.to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame(feature_effects).to_csv(output / "feature_effects.csv", index=False)
    pd.DataFrame(selected_comparisons).to_csv(output / "selected_comparisons.csv", index=False)
    hypotheses = []
    for cand in finalists:
        for dataset, question in [("brazil", f"H1: {cand} improves on the base STGNN in Brazil"),
                                  ("canada", f"H2: {cand} improvement persists on HFED"),
                                  ("brazil", f"H1b: {cand} improves on v5_arch in Brazil"),
                                  ("canada", f"H2b: {cand} improvement over v5_arch persists on HFED")]:
            ref = "v5_arch" if question.startswith(("H1b", "H2b")) else "arch_control"
            periods = paired_table.loc[paired_table.dataset.eq(dataset) & paired_table.level.eq("D")
                                       & paired_table.reference.eq(ref) & paired_table.candidate.eq(cand)]
            for row in periods.itertuples():
                status = "Exploratory support" if row.upper_95 < 0 and row.wins_every_seed else "Not supported" if row.lower_95 > 0 else "Inconclusive"
                hypotheses.append({"hypothesis": question, "dataset": dataset, "period": row.period, "status": status,
                                   "difference_mw": row.difference_mw, "lower_95": row.lower_95, "upper_95": row.upper_95})
    # --- Per-hour and Ontario-evening breakdowns (Canada, level D). Computed
    # BEFORE the verdicts because the secondary criterion needs them. ---
    hourly_rows, ontario_rows = [], []
    for (dataset, period), groups in frames.items():
        if dataset != "canada":
            continue
        for (model, level, seed), frame in groups.items():
            if level != "D":
                continue
            f = frame.copy()
            f["hour"] = pd.to_datetime(f["target_at"]).dt.hour
            f["ae"] = (f["predicted"] - f["actual"]).abs()
            for hour, g in f.groupby("hour"):
                hourly_rows.append({"dataset": dataset, "period": period, "model": model, "seed": seed,
                                    "hour": int(hour), "mae": float(g["ae"].mean()), "n": len(g)})
            eve = f[f["hour"].between(15, 19)]
            ont = f[f["state"] == "ON"]
            ont_eve = ont[ont["hour"].between(15, 19)]
            ontario_rows.append({"dataset": dataset, "period": period, "model": model, "seed": seed,
                                 "hours_15_19_all_provinces_mae": float(eve["ae"].mean()),
                                 "hours_15_19_ontario_mae": float(ont_eve["ae"].mean()),
                                 "all_hours_ontario_mae": float(ont["ae"].mean())})
    pd.DataFrame(hourly_rows).to_csv(output / "hourly_metrics.csv", index=False)
    pd.DataFrame(ontario_rows).to_csv(output / "ontario_evening.csv", index=False)
    ontario = pd.DataFrame(ontario_rows)
    overall = summary.loc[summary.level.eq("D")].set_index(["dataset", "period", "model"])["mae_mean"]

    def ont_eve_mean(model, period):
        rows = ontario.loc[ontario.period.eq(period) & ontario.model.eq(model)]
        return float(rows["hours_15_19_ontario_mae"].mean()) if len(rows) else None

    # --- Predeclared success criteria, judged per finalist from the D-level
    # paired comparisons (vs arch_control for the primary, >=10 MW both Canada
    # periods; vs v5_arch for the secondary) and the Ontario-evening /
    # overall tables. ---
    verdicts = []
    for cand in finalists:
        if cand in ("arch_control", "v5_arch"):
            continue  # a control cannot beat itself
        def diff(dataset, period, ref):
            row = paired_table.loc[paired_table.dataset.eq(dataset) & paired_table.period.eq(period)
                                   & paired_table.level.eq("D") & paired_table.candidate.eq(cand)
                                   & paired_table.reference.eq(ref)]
            return row.iloc[0] if len(row) else None
        c24, c25 = diff("canada", "test2024", "arch_control"), diff("canada", "test2025", "arch_control")
        v24, v25 = diff("canada", "test2024", "v5_arch"), diff("canada", "test2025", "v5_arch")
        b19, b20 = diff("brazil", "test2019", "arch_control"), diff("brazil", "test2020", "arch_control")
        b19v, b20v = diff("brazil", "test2019", "v5_arch"), diff("brazil", "test2020", "v5_arch")
        primary = (c24 is not None and c25 is not None
                   and c24["difference_mw"] <= -10 and c25["difference_mw"] <= -10
                   and c24["upper_95"] < 0 and c25["upper_95"] < 0)
        brazil_ok = (b19 is not None and b20 is not None
                     and b19["difference_mw"] <= 3 and b20["difference_mw"] <= 3)
        secondary = (v24 is not None and v25 is not None
                     and v24["difference_mw"] < 0 and v25["difference_mw"] < 0
                     and v24["upper_95"] < 0 and v25["upper_95"] < 0)
        brazil_ok_v5 = (b19v is not None and b20v is not None
                        and b19v["difference_mw"] <= 3 and b20v["difference_mw"] <= 3)
        secondary_periods = []
        for period in ["test2024", "test2025"]:
            cand_eve, base_eve = ont_eve_mean(cand, period), ont_eve_mean("arch_control", period)
            cand_all = overall.loc[("canada", period, cand)]
            v5_all = overall.loc[("canada", period, "v5_arch")]
            if cand_eve is not None and base_eve is not None and cand_eve < base_eve and cand_all <= v5_all:
                secondary_periods.append(period)
        verdicts.append({"candidate": cand,
                         "canada_test2024_D_vs_arch_control_mw": None if c24 is None else float(c24["difference_mw"]),
                         "canada_test2024_D_vs_arch_control_ci": None if c24 is None else [float(c24["lower_95"]), float(c24["upper_95"])],
                         "canada_test2025_D_vs_arch_control_mw": None if c25 is None else float(c25["difference_mw"]),
                         "canada_test2025_D_vs_arch_control_ci": None if c25 is None else [float(c25["lower_95"]), float(c25["upper_95"])],
                         "canada_test2024_D_vs_v5_arch_mw": None if v24 is None else float(v24["difference_mw"]),
                         "canada_test2024_D_vs_v5_arch_ci": None if v24 is None else [float(v24["lower_95"]), float(v24["upper_95"])],
                         "canada_test2025_D_vs_v5_arch_mw": None if v25 is None else float(v25["difference_mw"]),
                         "canada_test2025_D_vs_v5_arch_ci": None if v25 is None else [float(v25["lower_95"]), float(v25["upper_95"])],
                         "brazil_test2019_D_vs_arch_control_mw": None if b19 is None else float(b19["difference_mw"]),
                         "brazil_test2020_D_vs_arch_control_mw": None if b20 is None else float(b20["difference_mw"]),
                         "brazil_test2019_D_vs_v5_arch_mw": None if b19v is None else float(b19v["difference_mw"]),
                         "brazil_test2020_D_vs_v5_arch_mw": None if b20v is None else float(b20v["difference_mw"]),
                         "ontario_15_19_test2024_mae": ont_eve_mean(cand, "test2024"),
                         "ontario_15_19_test2024_arch_control_mae": ont_eve_mean("arch_control", "test2024"),
                         "ontario_15_19_test2025_mae": ont_eve_mean(cand, "test2025"),
                         "ontario_15_19_test2025_arch_control_mae": ont_eve_mean("arch_control", "test2025"),
                         "primary_criterion_met": bool(primary and brazil_ok),
                         "brazil_guardrail_met": bool(brazil_ok),
                         "secondary_criterion_met": bool(secondary and brazil_ok_v5),
                         "brazil_guardrail_vs_v5_arch_met": bool(brazil_ok_v5),
                         "ontario_evening_periods": secondary_periods,
                         "ontario_evening_criterion_met": bool(secondary_periods)})
    (output / "success_criterion.json").write_text(json.dumps(
        {"criterion": plan["success_criterion"], "verdicts": verdicts}, indent=2), encoding="utf-8")
    # --- 2x2: best finalist vs architecture control, both models x both
    # datasets (level D, seed-mean MAE). Best = lowest mean Canada test MAE
    # across test2024+test2025 at level D; mechanical, no test-driven choice
    # beyond the predeclared Stage-B finalists. ---
    cand_rows = summary.loc[summary.level.eq("D") & summary.model.isin(finalists)]
    canada_means = cand_rows.loc[cand_rows.dataset.eq("canada")].groupby("model")["mae_mean"].mean()
    best = str(canada_means.idxmin()) if len(canada_means) else None
    two_by_two = []
    for model in [best, "arch_control"]:
        if model is None:
            continue
        for dataset, period in [("canada", "test2024"), ("canada", "test2025"),
                                ("brazil", "test2019"), ("brazil", "test2020")]:
            row = summary.loc[summary.dataset.eq(dataset) & summary.period.eq(period)
                              & summary.level.eq("D") & summary.model.eq(model)]
            if len(row):
                two_by_two.append({"model": model, "dataset": dataset, "period": period,
                                   "mae_mean": float(row.iloc[0]["mae_mean"]),
                                   "mae_std": float(row.iloc[0]["mae_std"])})
    pd.DataFrame(two_by_two).to_csv(output / "two_by_two.csv", index=False)
    (output / "two_by_two.json").write_text(json.dumps(
        {"best_candidate": best, "rule": "Lowest mean Canada test MAE (test2024+test2025, level D, seed-mean) among Stage-B finalists",
         "rows": two_by_two}, indent=2), encoding="utf-8")
    save = {"scope": "Historical periods were previously inspected; intervals are descriptive, unadjusted date-block comparisons conditional on three fixed seeds",
            "H1_H2": hypotheses, "H3_selected_configuration_baselines": [r for r in selected_comparisons if r["reference"] != "single_scale_stgnn"],
            "H4_input_contributions": feature_effects,
            "confirmation": "Untouched confirmation data remains required for new confirmatory claims"}
    (output / "hypotheses.json").write_text(json.dumps(save, indent=2), encoding="utf-8")
    (output / "verification.json").write_text(json.dumps({"matched_keys_and_actuals": True, "files_verified": len(table), "seed_metrics_recomputed": True}, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    report(parser.parse_args().results)
