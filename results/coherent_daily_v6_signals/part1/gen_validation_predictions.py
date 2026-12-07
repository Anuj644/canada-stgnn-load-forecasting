"""Part 1 (v6 signals): generate VALIDATION predictions by inference only (no training).

Reuses predict()/predictions_frame() from scripts/run_coherent_benchmark_v5.py,
loading each stage-B best.pt. Writes predictions_validation.parquet under
results/coherent_daily_v6_signals/part1/<dataset>/<model>/D/seed_<n>/.
Never touches results/coherent_daily_v5 (read-only).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

# Repo root: build the OneDrive path with explicit unicode (Documents = U+30C9 U+30AD U+30E5 U+30E1 U+30F3 U+30C8).
JP = "".join(chr(c) for c in (0x30C9, 0x30AD, 0x30E5, 0x30E1, 0x30F3, 0x30C8))
ROOT = Path("C:/Users/ragha/OneDrive") / JP / "Projects" / "canada-stgnn-load-forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import run_coherent_benchmark_v5 as R  # noqa: E402
from src.data.coherent_benchmark_v5 import prepare  # noqa: E402

MODELS = ["mae_eve_interact", "mae_loss", "base_stgnn"]
SEEDS = [42, 123, 456]
DATASETS = ["canada", "brazil"]
OUT = ROOT / "results" / "coherent_daily_v6_signals" / "part1"

def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(json.dumps({"device": device, "cuda": torch.cuda.get_device_name(0) if device == "cuda" else None}), flush=True)
    configs = {c["name"]: c for c in R.SCREEN_CONFIGS}
    configs["base_stgnn"] = {"name": "base_stgnn"}
    for dataset in DATASETS:
        cache = ROOT / "data" / "processed" / "coherent_daily_v5" / dataset
        data = prepare(ROOT, dataset, cache)
        ids = data["splits"]["validation"]
        print(json.dumps({"dataset": dataset, "validation_samples": len(ids),
                          "split_sizes": {k: len(v) for k, v in data["splits"].items()}}), flush=True)
        for model in MODELS:
            for seed in SEEDS:
                folder = ROOT / "results" / "coherent_daily_v5" / dataset / model / "D" / f"seed_{seed}"
                out_dir = OUT / dataset / model / "D" / f"seed_{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out = out_dir / "predictions_validation.parquet"
                if out.exists():
                    print(json.dumps({"dataset": dataset, "model": model, "seed": seed, "status": "exists_skip"}), flush=True)
                    continue
                assert (folder / "best.pt").exists(), f"missing best.pt: {folder}"
                values = R.predict(data, configs[model], "D", seed, folder, ids, device)
                frame = R.predictions_frame(data, ids, values)
                frame.to_parquet(out, index=False)
                mae = float((frame["actual"] - frame["predicted"]).abs().mean())
                print(json.dumps({"dataset": dataset, "model": model, "seed": seed,
                                  "rows": len(frame), "validation_mae": round(mae, 3),
                                  "status": "written", "path": str(out)}), flush=True)
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
        del data
        gc.collect()
    print(json.dumps({"status": "done"}), flush=True)

if __name__ == "__main__":
    main()
