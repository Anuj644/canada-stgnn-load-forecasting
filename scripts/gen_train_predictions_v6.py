"""Stage A (v6): generate TRAIN-split predictions for mae_eve_interact by
inference only (no STGNN retraining), reusing the v5 best.pt checkpoints.

Reuses predict()/predictions_frame() from scripts/run_coherent_benchmark_v5.py,
exactly like the v6-signals part-1 generator did for validation. Writes
predictions_train.parquet under results/coherent_daily_v6/train_predictions/
<dataset>/D/seed_<n>/. Never touches results/coherent_daily_v5 (read-only).

The corrector is trained on these train residuals. Note (also recorded in
plan.json): these residuals are in-sample for the STGNN, since the v5
checkpoints were fit on the training split; true out-of-fold residuals would
require retraining the STGNN per fold, which the v6 brief forbids. The signal
round measured train MAE 228.34 MW > validation MAE 207.99 MW, i.e. the STGNN
does not overfit its training set, so the in-sample bias in the corrector's
training target is small. This script verifies the regenerated train MAE
against that signal-round number.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path("C:/Users/ragha/OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import run_coherent_benchmark_v5 as R  # noqa: E402
from src.data.coherent_benchmark_v5 import prepare  # noqa: E402

MODELS = ["mae_eve_interact"]
SEEDS = [42, 123, 456]
DATASETS = ["canada", "brazil"]
OUT = ROOT / "results" / "coherent_daily_v6" / "train_predictions"
# Signal-round train MAE (seed-mean, level D) for the verification check.
EXPECTED_TRAIN_MAE = {"canada": 228.34, "brazil": None}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(json.dumps({"device": device,
                      "cuda": torch.cuda.get_device_name(0) if device == "cuda" else None}), flush=True)
    configs = {c["name"]: c for c in R.SCREEN_CONFIGS}
    for dataset in DATASETS:
        cache = ROOT / "data" / "processed" / "coherent_daily_v5" / dataset
        data = prepare(ROOT, dataset, cache)
        ids = data["splits"]["train"]
        print(json.dumps({"dataset": dataset, "train_samples": len(ids),
                          "split_sizes": {k: len(v) for k, v in data["splits"].items()}}), flush=True)
        maes = {}
        for model in MODELS:
            for seed in SEEDS:
                folder = ROOT / "results" / "coherent_daily_v5" / dataset / model / "D" / f"seed_{seed}"
                out_dir = OUT / dataset / "D" / f"seed_{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out = out_dir / "predictions_train.parquet"
                if out.exists():
                    frame = __import__("pandas").read_parquet(out)
                    print(json.dumps({"dataset": dataset, "model": model, "seed": seed,
                                      "status": "exists_skip", "rows": len(frame)}), flush=True)
                else:
                    assert (folder / "best.pt").exists(), f"missing best.pt: {folder}"
                    values = R.predict(data, configs[model], "D", seed, folder, ids, device)
                    frame = R.predictions_frame(data, ids, values)
                    frame.to_parquet(out, index=False)
                    print(json.dumps({"dataset": dataset, "model": model, "seed": seed,
                                      "rows": len(frame), "status": "written",
                                      "path": str(out)}), flush=True)
                maes[seed] = float((frame["actual"] - frame["predicted"]).abs().mean())
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
        seed_mean = float(sum(maes.values()) / len(maes))
        check = {"dataset": dataset, "train_mae_by_seed": {str(k): round(v, 3) for k, v in maes.items()},
                 "train_mae_seed_mean": round(seed_mean, 3)}
        expected = EXPECTED_TRAIN_MAE[dataset]
        if expected is not None:
            check["expected_signal_round_train_mae"] = expected
            check["abs_diff"] = round(abs(seed_mean - expected), 3)
            check["matches_signal_round"] = abs(seed_mean - expected) < 1.0
        print(json.dumps(check), flush=True)
        del data
        gc.collect()
    print(json.dumps({"status": "done"}), flush=True)


if __name__ == "__main__":
    main()
