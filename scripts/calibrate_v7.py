"""Fit candidate-specific calibration on validation residuals; score coverage
and CRPS on an untouched period (improvement 3, dev branch only).

Reads saved predictions parquet files in the repo contract
(state, issued_at, forecast_date, horizon, target_at, actual, predicted).
Calibration is fitted ONLY on --validation predictions and evaluated ONLY on
--evaluate predictions; pointing both at the same period is refused. No
results are produced here beyond what the supplied prediction files support:
if validation predictions do not exist yet, generate them first (see
docs/improvements_runbook.md) -- this script never fabricates residuals.

Example:
    python scripts/calibrate_v7.py \
        --validation results/improvements_v8/canada/dyn_gcn_intertie_avail/D/seed_42/predictions_validation.parquet \
        --evaluate   results/improvements_v8/canada/dyn_gcn_intertie_avail/D/seed_42/predictions_test2025.parquet \
        --model dyn_gcn_intertie_avail --evaluation-period test2025 \
        --output results/improvements_v8/calibration/dyn_gcn_intertie_avail_seed42.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.evaluation.calibration import (
    evaluate_calibration, fit_calibration, save_calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True,
                        help="Validation predictions parquet (calibration fit ONLY)")
    parser.add_argument("--evaluate", type=Path, required=True,
                        help="Untouched-period predictions parquet (scoring ONLY)")
    parser.add_argument("--model", required=True,
                        help="Candidate name the calibration belongs to")
    parser.add_argument("--evaluation-period", required=True,
                        help="Label of the evaluation period, e.g. test2025")
    parser.add_argument("--per-region", action="store_true",
                        help="Fit per (region, horizon) instead of per horizon")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for path, role in [(args.validation, "validation"), (args.evaluate, "evaluate")]:
        if not path.exists():
            raise SystemExit(
                f"{role} predictions not found: {path}\n"
                "Generate them first (docs/improvements_runbook.md); "
                "calibration residuals are never fabricated.")
    if args.validation.resolve() == args.evaluate.resolve():
        raise SystemExit("Refusing to fit and evaluate calibration on the same file.")

    validation = pd.read_parquet(args.validation)
    evaluation = pd.read_parquet(args.evaluate)
    calibration = fit_calibration(validation, per_region=args.per_region,
                                  model_name=args.model,
                                  calibration_period="validation")
    report = evaluate_calibration(calibration, evaluation,
                                  evaluation_period=args.evaluation_period)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(calibration, args.output.with_suffix(".calibration.json"))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
