"""Run the ITEC 5205 protocol-v6 residual-way hybrid; preserve v1-v5 and the
v6 signal round.

v6 = the v5-best STGNN (mae_eve_interact) forecasts first; an XGBoost
corrector then predicts and corrects its errors (actual - predicted, MW).
Corrector variants (Stage B, all XGBoost, level D, seeds 42/123/456):
1. bias_only — region one-hot + horizon (no new signal).
2. bias_calendar — + day-of-week + is_weekend (dow x hour interaction).
3. bias_calendar_atlantic — + lagged partner-residual features (Canada only;
   Atlantic NB/NS/PE pocket + ON-QC, lag-1 and lag-3 daily-mean residuals over
   horizons 1-23 of previous days, strictly issue-time-safe).

STAGED PROTOCOL (predeclared in plan.json before any test evaluation):
- prepare: freeze plan.json (corrector variants, hyperparameter grid,
  selection rule, success criterion) + copy sources.
- train_pred (Stage A): train-split predictions for mae_eve_interact by
  inference only (no STGNN retraining).
- corrector (Stage B): fit variants x 8 hyperparameter configs on train
  residuals; select per dataset on validation; "none" if nothing beats the
  uncorrected validation MAE. Never reads test data.
- report (Stage C): apply the frozen corrector(s) to test predictions,
  compute metrics / paired CIs / Ontario-evening breakdowns, judge the
  predeclared criterion. Refuses to run until selection.json exists.

SUCCESS CRITERION (predeclared): the selected hybrid beats mae_eve_interact
alone on BOTH Canada test periods at level D (seed-mean raw-MW MAE), paired
95% CI entirely below zero (same 7-day block bootstrap as v5, seed 2026),
and does not lose in Brazil beyond noise (not worse than mae_eve_interact by
more than +3 MW in either Brazil test period at level D). Expected magnitude
is small (~2 MW) per the signal round; report the actual number. If the
criterion is not met, report the best found with exact margins; the bar is
not lowered after seeing results.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path("C:/Users/ragha/OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

import v6_common as C
from src.data.coherent_benchmark_v5 import hash_file

OUT = ROOT / "results" / "coherent_daily_v6"
SEEDS = [42, 123, 456]

SUCCESS_CRITERION = (
    "PRIMARY: the selected hybrid (STGNN mae_eve_interact + XGBoost residual "
    "corrector, level D) beats mae_eve_interact alone on BOTH Canada test "
    "periods at level D (seed-mean raw-MW MAE), paired 95% CI entirely below "
    "zero (same 7-day block bootstrap as v5, seed 2026), and does not lose in "
    "Brazil beyond noise (not worse than mae_eve_interact by more than +3 MW "
    "in either Brazil test period at level D). The bias-only variant is also "
    "evaluated on test for comparison. Expected magnitude is small (~2 MW) "
    "per the signal round; report the actual number. If the criterion is not "
    "met, report the best found with exact margins; do not lower the bar."
)

BASELINES = {
    "canada_test2024_D": {"base": 208.22, "mae_eve_interact": 184.79},
    "canada_test2025_D": {"base": 265.51, "mae_eve_interact": 236.60},
    "brazil_test2019_D": {"base": 44.49, "mae_eve_interact": 39.51},
    "brazil_test2020_D": {"base": 71.25, "mae_eve_interact": 63.87},
}


def build_plan():
    sources = [ROOT / "scripts/gen_train_predictions_v6.py",
               ROOT / "scripts/build_corrector_v6.py",
               ROOT / "scripts/report_coherent_benchmark_v6.py",
               ROOT / "scripts/run_coherent_benchmark_v6.py",
               ROOT / "scripts/v6_common.py",
               ROOT / "scripts/run_coherent_benchmark_v5.py",
               ROOT / "src/data/coherent_benchmark_v5.py",
               ROOT / "src/models/stgnn_v5.py"]
    plan = {
        "protocol": {
            "version": 6,
            "base_model": "mae_eve_interact (v5 winner: MAE loss + evening-interaction input)",
            "level": "D",
            "seeds": SEEDS,
            "issue_hour": 23,
            "history_hours": 24,
            "target_hours": 24,
            "availability": "Intervals [t,t+1h) must complete before issuance; newest start is 22:00 local",
            "target_policy": "All 24 actual hours required for matched training/evaluation; no target imputation",
            "corrector_target": "residual = actual - seed-mean STGNN prediction, MW, per (forecast_date, state, horizon)",
            "corrector_model": "XGBoost (XGBRegressor, tree_method='hist', random_state=0, n_jobs=4), squared-error loss on residuals",
            "selection": "Per dataset: lowest validation MAE (seed-mean, level D) across variants x 8 hyperparameter configs; 'none' if no variant beats the uncorrected validation MAE. Selection computed before any test prediction is touched; no test-driven selection",
            "metrics": "MAE/RMSE MW; MAPE excludes |actual| < 10 MW equally on both datasets",
            "evaluation_status": "2019/2020 Brazil and 2024/2025 HFED were previously inspected; further development is exploratory, not newly blinded confirmation",
        },
        "corrector_variants": {
            "bias_only": "region one-hot + horizon (no new signal; signal-round floor, -1.55 MW on Canada validation)",
            "bias_calendar": "bias_only + day-of-week (0-6) + is_weekend of the target date (dow x hour interaction via the tree)",
            "bias_calendar_atlantic": "bias_calendar + lag1_partner + lag3_partner (Canada only): mean over partner regions of the lag-1 / mean-of-lag-1..3 daily-mean STGNN residuals, daily mean over horizons 1-23 only (horizon 24 = 23:00-24:00 has not completed by the 23:00 issue time). Partners = measured residual-correlation pocket: NB/NS/PE mutually, ON-QC. Same-day partner residuals would be leakage and are never used. AB/BC/NL have no partners (NaN, median-filled).",
        },
        "hyperparameter_grid": C.XGB_GRID,
        "cross_fitting_note": (
            "True out-of-fold train residuals would require retraining the STGNN once per fold; "
            "per the v6 brief no STGNN retraining is done, so the corrector is trained on train "
            "residuals generated by inference from the v5 checkpoints (in-sample for the STGNN). "
            "The signal round measured train MAE 228.34 MW > validation MAE 207.99 MW, i.e. the "
            "STGNN does not overfit its training set, so the in-sample bias in the corrector's "
            "training target is small; the corrector is regularized, all variant/hyperparameter "
            "selection is on validation, and test is untouched until the report stage."),
        "success_criterion": SUCCESS_CRITERION,
        "baselines": BASELINES,
        "datasets": {
            "canada": {"cache": str(ROOT / "data/processed/coherent_daily_v5/canada"),
                       "hash": "fe4cdb55fc170caee9febc17376faaf844b76795e0ddd4458258b7f1140f8758",
                       "split_sizes": {"train": 10098, "validation": 1380,
                                       "test2024": 1267, "test2025": 2337}},
            "brazil": {"cache": str(ROOT / "data/processed/coherent_daily_v5/brazil"),
                       "hash": "3d369f2a0371c431c6cebe821d1c9d02968a713a9f250f9571829964f7dca3f7",
                       "split_sizes": {"train": 19629, "validation": 4860,
                                       "test2019": 4941, "test2020": 9882}},
        },
        "source_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sources},
        "device": "cuda",
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "v1_v2_v3_v4_v5_reference": "results/coherent_daily_v1, v2, v3, v4, v5 (untouched); "
                                   "results/coherent_daily_v6_signals (signal round, untouched)",
        "status": "Exploratory matched historical evaluation; new untouched confirmation still required",
    }
    return plan, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train_pred", "corrector", "report", "all"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if args.stage in ("prepare", "all"):
        plan, sources = build_plan()
        if plan_path.exists():
            existing = json.loads(plan_path.read_text(encoding="utf-8"))
            if existing != plan:
                raise ValueError("plan.json already frozen with different contents; refusing to overwrite")
            print(json.dumps({"stage": "prepare", "plan": "already_frozen"}), flush=True)
        else:
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            for source in sources:
                shutil.copyfile(source, args.output / f"source_{source.name}")
            print(json.dumps({"stage": "prepare", "plan": "frozen",
                              "path": str(plan_path)}), flush=True)
    elif not plan_path.exists():
        raise ValueError("No plan.json: run the prepare stage first")
    if args.stage in ("train_pred", "all"):
        import gen_train_predictions_v6 as G
        print(json.dumps({"stage": "train_pred", "started": time.strftime("%H:%M:%S")}), flush=True)
        G.main()
        gc.collect()
    if args.stage in ("corrector", "all"):
        import build_corrector_v6 as B
        print(json.dumps({"stage": "corrector", "started": time.strftime("%H:%M:%S")}), flush=True)
        B.main()
        gc.collect()
    if args.stage in ("report", "all"):
        if not (args.output / "selection.json").exists():
            raise ValueError("No selection.json: run the corrector stage (validation selection) "
                             "before any test evaluation")
        import report_coherent_benchmark_v6 as R6
        print(json.dumps({"stage": "report", "started": time.strftime("%H:%M:%S")}), flush=True)
        R6.report(args.output)
    print(json.dumps({"stage": args.stage, "status": "done"}), flush=True)


if __name__ == "__main__":
    main()
