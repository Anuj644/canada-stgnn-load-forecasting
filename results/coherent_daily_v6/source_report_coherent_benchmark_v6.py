"""Stage C (v6): apply the frozen corrector(s) to test predictions and judge
the predeclared success criterion.

Refuses to run unless selection.json exists (corrector selection was computed
on validation before any test prediction was touched). Reads test predictions
for mae_eve_interact and base_stgnn from results/coherent_daily_v5
(read-only) and the train/validation seed-mean frames for the lag-feature
history. Writes corrected test frames under
results/coherent_daily_v6/<dataset>/hybrid_<variant>/D/seed_<n>/, plus
metrics_by_seed.csv, paired_comparisons.csv, ontario_evening.csv,
correction_by_region.csv, success_criterion.json and verification.json.

The corrector is seed-independent (features never depend on the seed), so the
same correction is added to each seed's prediction; the seed-mean corrected
prediction is therefore the seed-mean prediction plus the correction, and the
paired comparison uses the same seed-mean absolute-error + 7-day block
bootstrap definition as the v1-v5 reports.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path("C:/Users/ragha/OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import v6_common as C
from build_corrector_v6 import load_seedmean

SEEDS = [42, 123, 456]
DATASETS = ["canada", "brazil"]
PERIODS = {"canada": ["test2024", "test2025"], "brazil": ["test2019", "test2020"]}
OUT = ROOT / "results" / "coherent_daily_v6"
V5 = ROOT / "results" / "coherent_daily_v5"


def load_test_frames(dataset, model):
    """{period: [per-seed frames]} for a v5 model, level D."""
    out = {}
    for period in PERIODS[dataset]:
        frames = []
        for seed in SEEDS:
            path = V5 / dataset / model / "D" / f"seed_{seed}" / f"predictions_{period}.parquet"
            assert path.exists(), f"missing test predictions: {path}"
            frames.append(pd.read_parquet(path))
        keys = ["forecast_date", "state", "horizon"]
        for f in frames[1:]:
            assert (f[keys].to_numpy() == frames[0][keys].to_numpy()).all(), "seed frames misaligned"
            np.testing.assert_array_equal(f["actual"].to_numpy(), frames[0]["actual"].to_numpy())
        out[period] = frames
    return out


def seedmean_frame(frames):
    base = frames[0].copy()
    base["predicted"] = np.mean([f["predicted"].to_numpy() for f in frames], axis=0)
    return base


def apply_corrector(frames, correction):
    """Return per-seed frames with the (seed-independent) correction added.
    Frames are sorted by (forecast_date, state, horizon) first: `correction`
    is aligned to that order (it is predicted on the sorted feature slice)."""
    out = []
    for f in frames:
        g = f.sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
        g["predicted"] = g["predicted"].to_numpy() + correction
        out.append(g)
    return out


def report(output):
    output = Path(output)
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))["datasets"]
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    seed_rows, regional, comparisons, ontario_rows, hourly_rows, corr_rows = [], [], [], [], [], []
    verdicts = {}
    for dataset in DATASETS:
        sel = selection[dataset]
        # History for lag features: train + validation + test seed-mean frames.
        hist_parts = [load_seedmean(dataset, "train"), load_seedmean(dataset, "validation")]
        test = load_test_frames(dataset, "mae_eve_interact")
        test_base = load_test_frames(dataset, "base_stgnn")
        for period in PERIODS[dataset]:
            hist_parts.append(seedmean_frame(test[period]))
        hist = pd.concat(hist_parts, ignore_index=True)
        hist = C.add_calendar_features(hist)
        lookup = C.daily_residual_lookup(hist)
        hist = C.add_lag_features(hist, lookup, dataset)
        # Corrector bundles to evaluate on test: selected variant + bias-only
        # (for comparison), skipping duplicates and "none".
        variants = []
        if sel["variant"] != "none":
            variants.append(sel["variant"])
        if "bias_only" not in variants:
            variants.append("bias_only")
        bundles = {}
        for variant in variants:
            with open(output / "corrector" / f"{dataset}_{variant}.pkl", "rb") as f:
                bundles[variant] = pickle.load(f)
        for period in PERIODS[dataset]:
            frames = test[period]
            base_frames = test_base[period]
            sm = seedmean_frame(frames)
            # Features for this period's rows, from the concatenated history.
            # Restrict to exactly this period's keys, then sort to match the
            # correction alignment.
            period_hist = hist[(hist["forecast_date"] >= sm["forecast_date"].min())
                               & (hist["forecast_date"] <= sm["forecast_date"].max())].copy()
            period_hist = period_hist.merge(
                sm[["forecast_date", "state", "horizon"]],
                on=["forecast_date", "state", "horizon"], how="inner")
            assert len(period_hist) == len(sm), "feature slice mismatch"
            period_hist = period_hist.sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
            sm_sorted = sm.sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
            assert (period_hist[["forecast_date", "state", "horizon"]].to_numpy()
                    == sm_sorted[["forecast_date", "state", "horizon"]].to_numpy()).all()
            corrected = {}
            for variant, bundle in bundles.items():
                X, names, _ = C.feature_matrix(period_hist, variant, dataset, bundle["states"],
                                               medians=bundle["medians"])
                assert names == bundle["feature_names"], f"feature order mismatch: {variant}"
                corr = bundle["model"].predict(X)
                corrected[variant] = apply_corrector(frames, corr)
                model_name = f"hybrid_{variant}"
                folder = output / dataset / model_name / "D"
                for seed, g in zip(SEEDS, corrected[variant]):
                    d = folder / f"seed_{seed}"
                    d.mkdir(parents=True, exist_ok=True)
                    g.to_parquet(d / f"predictions_{period}.parquet", index=False)
                # Per-region correction breakdown (seed-mean).
                for state, idx in sm_sorted.groupby("state").groups.items():
                    idx = np.asarray(list(idx))
                    before = float(np.abs(sm_sorted["actual"].to_numpy()[idx]
                                          - sm_sorted["predicted"].to_numpy()[idx]).mean())
                    after = float(np.abs(sm_sorted["actual"].to_numpy()[idx]
                                         - (sm_sorted["predicted"].to_numpy()[idx] + corr[idx])).mean())
                    corr_rows.append({"dataset": dataset, "period": period, "variant": variant,
                                      "state": state, "mean_correction_mw": float(corr[idx].mean()),
                                      "mae_before": before, "mae_after": after,
                                      "delta_mw": after - before})
            # Metrics rows for every model in this period.
            all_models = {"mae_eve_interact": frames, "base_stgnn": base_frames}
            all_models.update({f"hybrid_{v}": corrected[v] for v in corrected})
            for model, fr in all_models.items():
                for seed, g in zip(SEEDS, fr):
                    seed_rows.append({"dataset": dataset, "period": period, "model": model,
                                      "level": "D", "seed": seed,
                                      **C.metrics(g["actual"].to_numpy(), g["predicted"].to_numpy())})
                    for state, gg in g.groupby("state"):
                        regional.append({"dataset": dataset, "period": period, "model": model,
                                         "level": "D", "seed": seed, "state": state,
                                         **C.metrics(gg["actual"].to_numpy(), gg["predicted"].to_numpy())})
                # Paired comparisons vs mae_eve_interact and vs base.
                for ref_name, ref_frames in [("mae_eve_interact", frames), ("base_stgnn", base_frames)]:
                    if model == ref_name:
                        continue
                    r = C.paired_comparison(C.averaged_errors(fr), C.averaged_errors(ref_frames))
                    wins = [float(np.abs(c["predicted"].to_numpy() - c["actual"].to_numpy()).mean())
                            < float(np.abs(rr["predicted"].to_numpy() - rr["actual"].to_numpy()).mean())
                            for c, rr in zip(fr, ref_frames)]
                    comparisons.append({"dataset": dataset, "period": period, "level": "D",
                                        "candidate": model, "reference": ref_name, **r,
                                        "wins_every_seed": bool(all(wins)),
                                        "status": ("Exploratory support" if r["upper_95"] < 0 and all(wins)
                                                   else "Not supported" if r["lower_95"] > 0 else "Inconclusive")})
                # Hourly + Ontario-evening rows (seed-mean across seeds via per-seed rows).
                for seed, g in zip(SEEDS, fr):
                    f = g.copy()
                    f["hour"] = pd.to_datetime(f["target_at"]).dt.hour
                    f["ae"] = (f["predicted"] - f["actual"]).abs()
                    for hour, gg in f.groupby("hour"):
                        hourly_rows.append({"dataset": dataset, "period": period, "model": model,
                                            "seed": seed, "hour": int(hour),
                                            "mae": float(gg["ae"].mean()), "n": len(gg)})
                    eve = f[f["hour"].between(15, 19)]
                    ont = f[f["state"] == "ON"]
                    ont_eve = ont[ont["hour"].between(15, 19)]
                    ontario_rows.append({"dataset": dataset, "period": period, "model": model,
                                         "seed": seed,
                                         "hours_15_19_all_provinces_mae": float(eve["ae"].mean()),
                                         "hours_15_19_ontario_mae": float(ont_eve["ae"].mean()),
                                         "all_hours_ontario_mae": float(ont["ae"].mean())})
        # Verdict for this dataset's selected variant.
        table = pd.DataFrame(comparisons)
        sel_model = f"hybrid_{sel['variant']}" if sel["variant"] != "none" else None
        verdicts[dataset] = {"selected_variant": sel["variant"], "selected_model": sel_model}
        if sel_model is not None:
            for period in PERIODS[dataset]:
                row = table.loc[table.dataset.eq(dataset) & table.period.eq(period)
                                & table.candidate.eq(sel_model)
                                & table.reference.eq("mae_eve_interact")]
                verdicts[dataset][period] = (None if not len(row) else
                                             {"difference_mw": float(row.iloc[0]["difference_mw"]),
                                              "ci": [float(row.iloc[0]["lower_95"]), float(row.iloc[0]["upper_95"])],
                                              "status": str(row.iloc[0]["status"])})
    pd.DataFrame(seed_rows).to_csv(output / "metrics_by_seed.csv", index=False)
    summary = pd.DataFrame(seed_rows).groupby(["dataset", "period", "model", "level"])[["mae", "rmse", "mape"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    summary.to_csv(output / "metrics_mean_std.csv", index=False)
    pd.DataFrame(regional).to_csv(output / "regional_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame(ontario_rows).to_csv(output / "ontario_evening.csv", index=False)
    pd.DataFrame(hourly_rows).to_csv(output / "hourly_metrics.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(output / "correction_by_region.csv", index=False)
    # --- Predeclared success criterion, judged on the SELECTED variant. ---
    can = verdicts["canada"]
    bra = verdicts["brazil"]
    primary = False
    if can["selected_model"] is not None:
        m24, m25 = can.get("test2024"), can.get("test2025")
        b19, b20 = bra.get("test2019"), bra.get("test2020")
        brazil_ok = True
        if bra["selected_model"] is not None:
            brazil_ok = (b19 is not None and b20 is not None
                         and b19["difference_mw"] <= 3 and b20["difference_mw"] <= 3)
        primary = (m24 is not None and m25 is not None
                   and m24["difference_mw"] < 0 and m25["difference_mw"] < 0
                   and m24["ci"][1] < 0 and m25["ci"][1] < 0 and brazil_ok)
    ont = pd.DataFrame(ontario_rows)
    overall = summary.loc[summary.level.eq("D")].set_index(["dataset", "period", "model"])["mae_mean"]

    def ont_eve_mean(model, period):
        rows = ont.loc[ont.period.eq(period) & ont.model.eq(model)]
        return float(rows["hours_15_19_ontario_mae"].mean()) if len(rows) else None

    criterion = {"criterion": plan["success_criterion"],
                 "selected": {d: verdicts[d]["selected_variant"] for d in DATASETS},
                 "canada": can, "brazil": bra, "primary_criterion_met": bool(primary),
                 "brazil_guardrail_met": bool(brazil_ok) if can["selected_model"] is not None else True,
                 "ontario_15_19": {p: {"hybrid": ont_eve_mean(can["selected_model"], p) if can["selected_model"] else None,
                                        "mae_eve_interact": ont_eve_mean("mae_eve_interact", p),
                                        "base": ont_eve_mean("base_stgnn", p)}
                                   for p in PERIODS["canada"]}}
    (output / "success_criterion.json").write_text(json.dumps(criterion, indent=2), encoding="utf-8")
    # --- Verification: matched keys/actuals across every corrected frame. ---
    n_verified = 0
    for dataset in DATASETS:
        test = load_test_frames(dataset, "mae_eve_interact")
        for period in PERIODS[dataset]:
            ref = test[period][0]
            for variant in [v for v in [selection[dataset]["variant"], "bias_only"]
                            if v != "none"]:
                model_name = f"hybrid_{variant}"
                for seed in SEEDS:
                    g = pd.read_parquet(output / dataset / model_name / "D" / f"seed_{seed}"
                                        / f"predictions_{period}.parquet")
                    gk = g.sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
                    rk = ref.sort_values(["forecast_date", "state", "horizon"]).reset_index(drop=True)
                    assert (gk[["forecast_date", "state", "horizon"]].to_numpy()
                            == rk[["forecast_date", "state", "horizon"]].to_numpy()).all()
                    np.testing.assert_array_equal(gk["actual"].to_numpy(), rk["actual"].to_numpy())
                    assert np.isfinite(g[["actual", "predicted"]].to_numpy()).all()
                    n_verified += 1
    (output / "verification.json").write_text(json.dumps(
        {"matched_keys_and_actuals": True, "files_verified": n_verified,
         "seed_metrics_recomputed": True,
         "scope": "Historical periods were previously inspected; intervals are descriptive, "
                  "unadjusted date-block comparisons conditional on three fixed seeds"}, indent=2),
        encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(criterion, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if not (args.results / "selection.json").exists():
        raise ValueError("No selection.json: run the corrector stage (validation selection) "
                         "before any test evaluation")
    if not (args.results / "plan.json").exists():
        raise ValueError("No plan.json: run the prepare stage first")
    report(args.results)
