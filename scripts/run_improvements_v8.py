"""Run the dev-branch improvement round on protocol-v8 caches.

Trains the matrix in scripts/improvements_matrix.py (availability-safe
intertie model, quality channel, 168-hour window, geographic and
demand-correlation graphs -- each with identity and no-message-passing
controls) at level D, seeds 42/123/456, both datasets, reusing the v7
training/prediction machinery unchanged. Writes a frozen plan.json before
any training, then fit.json + validation/test prediction parquets per run
under results/improvements_v8/. Validation predictions exist so calibration
(scripts/calibrate_v7.py) can fit on validation residuals only.

Published v7 results, caches and code paths are untouched: v8 caches live
under data/processed/coherent_daily_v8_* and outputs under
results/improvements_v8/. Dev branch only; never run against main.

Stages:
    python scripts/run_improvements_v8.py list      # dry-run matrix (no torch needed via matrix module)
    python scripts/run_improvements_v8.py prepare   # build v8 caches
    python scripts/run_improvements_v8.py fit       # train missing runs
    python scripts/run_improvements_v8.py evaluate  # validation+test predictions
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.improvements_matrix import CACHES, improvement_matrix

SEEDS = [42, 123, 456]
DATASETS = ["canada", "brazil"]
LEVEL = "D"


def cache_dir(cache_name, dataset):
    return ROOT / "data/processed" / f"coherent_daily_{cache_name}" / dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["list", "prepare", "fit", "evaluate", "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/improvements_v8")
    parser.add_argument("--device", default=None,
                        help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--only", default=None,
                        help="Substring filter on config name")
    args = parser.parse_args()

    matrix = improvement_matrix()
    if args.only:
        matrix = [e for e in matrix if args.only in e["name"]]
    if args.stage == "list":
        for entry in matrix:
            print(json.dumps({"name": entry["name"], "cache": entry["cache"],
                              "config": entry["config"]}))
        print(f"{len(matrix)} configs x {len(DATASETS)} datasets x {len(SEEDS)} seeds "
              f"= {len(matrix) * len(DATASETS) * len(SEEDS)} fits at level {LEVEL}")
        return

    import torch
    from src.data.coherent_benchmark_v8 import prepare
    from scripts.run_coherent_benchmark_v7 import (
        load_embeddings, load_graphs, predict, predictions_frame, train_one)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if not plan_path.exists():
        plan_path.write_text(json.dumps(
            {"rule": "Each graph variant is judged against its identity and "
                     "no-message-passing controls under the same protocol; a "
                     "component earns its place only if removing it worsens "
                     "Canada test MAE. Plan frozen before training.",
             "level": LEVEL, "seeds": SEEDS, "datasets": DATASETS,
             "caches": CACHES, "matrix": matrix}, indent=2), encoding="utf-8")

    prepared = {}
    if args.stage in ("prepare", "fit", "evaluate", "all"):
        for cache_name, options in CACHES.items():
            for dataset in DATASETS:
                prepared[(cache_name, dataset)] = prepare(
                    ROOT, dataset, cache_dir(cache_name, dataset), **options)
                print(json.dumps({"stage": "prepared", "cache": cache_name,
                                  "dataset": dataset,
                                  "split_sizes": prepared[(cache_name, dataset)]["split_sizes"]}),
                      flush=True)
    if args.stage == "prepare":
        return

    load_embeddings()
    load_graphs(ROOT / "results/coherent_daily_v7")
    run_args = SimpleNamespace(device=device)
    for entry in matrix:
        for dataset in DATASETS:
            data = prepared[(entry["cache"], dataset)]
            for seed in SEEDS:
                folder = args.output / dataset / entry["name"] / LEVEL / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if args.stage in ("fit", "all") and not (folder / "fit.json").exists():
                    print(json.dumps({"dataset": dataset, "model": entry["name"],
                                      "seed": seed, "stage": "fitting"}), flush=True)
                    fit = train_one(data, entry["config"], LEVEL, seed, folder, run_args)
                    (folder / "fit.json").write_text(
                        json.dumps(fit, indent=2), encoding="utf-8")
                    print(json.dumps({"dataset": dataset, "model": entry["name"],
                                      "seed": seed,
                                      "validation_mae": fit["validation_mae"]}), flush=True)
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                if args.stage in ("evaluate", "all"):
                    for period, ids in data["splits"].items():
                        if period == "train":
                            continue
                        pfile = folder / f"predictions_{period}.parquet"
                        if not pfile.exists():
                            values = predict(data, entry["config"], LEVEL, seed,
                                             folder, ids, device)
                            predictions_frame(data, ids, values).to_parquet(
                                pfile, index=False)
                            print(json.dumps({"dataset": dataset,
                                              "model": entry["name"], "seed": seed,
                                              "period": period,
                                              "stage": "predicted"}), flush=True)


if __name__ == "__main__":
    main()
