"""Reference-only reproduction of Orji et al. using the available V2 dataset.

Uses the paper's Table 2 settings, full author dynamic feature list and MSE
checkpoint selection. Does not add seasonal lags, fit extension models or tune on
test results. The author's Optuna search and original upstream imputation cannot
be recreated from the available assets and are explicitly not claimed.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.benchmark_grid_aware import HORIZONS, SPLITS, device_data, load_data
from scripts.confirm_grid_aware import train, evaluate
from src.evaluation.experiment_plan import validate_frozen_plan
from src.models.checkpoint_io import save_json

MODELS = ["grid_aware_lstm", "grid_aware_gru"]
PAPER_URL = "https://repository.naturalis.nl/pub/801694/Orji-2025-Grid-aware-spatio-temporal-graph-A.pdf"
PINNED_MD5 = {"Updated_dynamic_data.csv": "f5003d072297deea746f63ff59ed4e47",
              "static_data.csv": "8c0cbb9ceeb4fcf9754c5de11debf3be",
              "grid_df.csv": "3ffab5b78e17a9a972236cc1a31817d8"}


def paper_windows(index, start, end):
    """Keep all 24 history hours and all 1/6/24h targets within their split.

    Unlike extension comparisons, reference-only fitting has no seven-day lag
    warm-up. A sample issued at t contains [t-23,t] and labels t+[1,6,24].
    """
    positions = np.arange(len(index))
    first, stop = index.searchsorted(pd.Timestamp(start)), index.searchsorted(pd.Timestamp(end))
    return positions[(positions - 23 >= first) & (positions + 24 < stop)]


def author_features(folder):
    """Read the declared list without executing third-party source."""
    tree = ast.parse((folder / "data_preprocessing.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "features_to_scale" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Author feature list is absent")


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def audit(args):
    checks = {name: file_hash(args.data / name, "md5") for name in PINNED_MD5}
    if checks != PINNED_MD5:
        raise ValueError("Dataset differs from pinned published releases")
    declared = author_features(args.data)
    return {
        "paper_url": PAPER_URL, "doi": "10.1145/3777518.3777523",
        "scope": "V2 controlled reimplementation of the two retained main recurrent references; not exact published-score replication",
        "models": MODELS, "seeds": args.seeds, "temporal_features": declared,
        "data_md5": checks, "splits": SPLITS, "lookback_hours": 24, "horizons": HORIZONS.tolist(),
        "batch_size_individual_state_examples": 32, "max_epochs": args.epochs, "early_stopping_patience": 10,
        "loss_and_checkpoint_selection": "Validation MSE, matching the paper; separate from future validation-MAE selection protocol",
        "optimizer": "Adam", "scheduler": "ReduceLROnPlateau factor 0.1 patience 5; LR tensor storage preserved under CUDA replay",
        "settings": {"grid_aware_lstm": {"gat_channels": 64, "gat_heads": 2, "hidden": 256, "layers": 1, "lr": 1.19e-4, "weight_decay": 3.21e-6},
                     "grid_aware_gru": {"gat_channels": 64, "gat_heads": 2, "hidden": 128, "layers": 1, "lr": 2.11e-4, "weight_decay": 3.62e-5}},
        "cuda_graphs": args.device == "cuda", "capture_steps": args.capture_steps, "device": args.device,
        "paper_architectural_ablations": ["Train GAT end-to-end", "Remove edge attributes", "One-hop GAT only", "Late fusion"],
        "paper_ablation_source": "Section 4.4, Table 4; four GAT_LSTM variants plus main model",
        "paper_input_ablations": "No separate demand/weather/calendar removal study reported in Section 4.4",
        "known_differences_and_ambiguities": [
            "Use updated 2017–2020 V2 dynamic file; original downloadable V1 cannot provide paper's 2017–2018 training years.",
            "Use paper's selected Table 2 hyperparameters; do not rerun 30-trial, three-fold Optuna search.",
            "Correct unusable author indexing: cache one graph embedding per state; serialize cache with checkpoint; source snippets otherwise contain inconsistent indexes and missing helpers.",
            "Cache frozen embeddings in evaluation mode with dropout disabled; author snippet computes its cache with dropout active. Paper does not fully specify this one-off stochastic choice.",
            "Single-layer LSTM recurrent dropout is inactive under PyTorch semantics. Table 2 GRU dropout 0.1404 has no specified placement in the available GRU source; no extra output dropout is invented.",
            "Reference-only windows start after 24h history rather than removing seven training days for unused residual seasonal lags.",
            "Published dates include full last days; boundary histories/targets are kept strictly inside each nominal split.",
            "Clip negative PV/onshore/offshore generation as in the existing loader; paper explicitly mentions PV and author source clips all three.",
            "Curator's original weather missingness (~21%), interpolation, KNN and boundary-median steps are described in the paper but original missingness flags and fitted imputers are unavailable.",
            "GPU sequential replay preserves individual batch-32 Adam updates; it is an execution optimization, not gradient accumulation. Hardware/runtime differ from the paper.",
            "Previously inspected test2019 period remains descriptive for ongoing development; no new blinded confirmation is claimed.",
        ],
        "environment": {"torch": torch.__version__, "python": sys.version,
                        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
    }


def prepared(args):
    print(json.dumps({"stage": "loading_dataset"}), flush=True)
    data = load_data(args.data)
    if data["features"] != author_features(args.data):
        raise ValueError("Loaded temporal feature order differs from author's explicit list")
    data["splits"] = {name: paper_windows(data["index"], *bounds) for name, bounds in SPLITS.items()}
    arrays = device_data(data, args.device)
    for name in ["dynamic", "history", "normalized", "calendar", "holiday", "demand"]:
        del data[name]
    gc.collect()
    print(json.dumps({"stage": "dataset_ready", "states": len(data["states"]),
                      "features": len(data["features"]), "issue_counts": {k: len(v) for k, v in data["splits"].items()}}), flush=True)
    return data, arrays


def report(folder, plan):
    evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    expected = {(model, seed) for model in MODELS for seed in plan["seeds"]}
    if {(r["model"], r["seed"]) for r in evaluation} != expected:
        raise ValueError("Reference training/evaluation matrix is incomplete")
    rows = [{"model": r["model"], "seed": r["seed"], "period": r["period"], "horizon": int(h), **values}
            for r in evaluation for h, values in r["metrics"].items()]
    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics_by_seed.csv", index=False)
    summary = table.groupby(["model", "horizon"])[["mae", "rmse", "mape"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(folder / "metrics_mean_std.csv", index=False)
    published = json.loads((ROOT / "dashboard/published_grid_aware.json").read_text(encoding="utf-8"))
    pub = pd.DataFrame(published["scores"]).replace({"model": {"Published GAT_LSTM": "grid_aware_lstm", "Published GAT_GRU": "grid_aware_gru"}})
    comparison = summary.merge(pub, on=["model", "horizon"], validate="one_to_one")
    comparison["mae_difference_from_published"] = comparison.mae_mean - comparison["MAE (MW)"]
    comparison["interpretation"] = "Numerical context only: updated data / implementation ambiguities prevent exact replication claim"
    comparison.to_csv(folder / "published_comparison.csv", index=False)
    print(comparison.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "fit", "evaluate", "report", "all"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/external/grid_aware")
    parser.add_argument("--output", type=Path, default=ROOT / "results/base_paper_reproduction_v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--capture-steps", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    # Adapter fields consumed by the tested shared reference trainer/evaluator.
    args.patience, args.sample_batch, args.residual_batch_times = 10, 32, 32
    args.cuda_graphs, args.include_2020 = args.device == "cuda", False
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT / "scripts/confirm_grid_aware.py", ROOT / "scripts/benchmark_grid_aware.py",
               ROOT / "src/models/stgnn/grid_aware.py", ROOT / "src/models/stgnn/cuda_training.py", ROOT / "src/models/checkpoint_io.py"]
    plan = audit(args)
    plan["source_sha256"] = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources}
    path = args.output / "plan.json"
    if path.exists():
        validate_frozen_plan(json.loads(path.read_text(encoding="utf-8")), plan)
    else:
        if args.stage in ["evaluate", "report"]:
            raise FileNotFoundError("Create and fit a frozen plan before evaluation")
        save_json(plan, path)
        for source in sources:
            shutil.copyfile(source, args.output / f"source_{source.name}")
    if args.stage == "audit":
        print(json.dumps(plan, indent=2), flush=True)
        return
    if args.stage in ["fit", "all"]:
        data, arrays = prepared(args)
        fits = []
        for seed in args.seeds:
            for name in MODELS:
                fits.append(train(name, seed, data, arrays, args))
                save_json(fits, args.output / "fit_summary.json")
        del data, arrays
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if args.stage in ["evaluate", "all"]:
        if (args.output / "evaluation.json").exists():
            raise FileExistsError("Frozen evaluation already exists; use report to inspect it")
        fits = json.loads((args.output / "fit_summary.json").read_text(encoding="utf-8"))
        if {(r["model"], r["seed"]) for r in fits} != {(m, s) for m in MODELS for s in args.seeds}:
            raise ValueError("Finish every declared reference fit before test evaluation")
        data, arrays = prepared(args)
        results = []
        for seed in args.seeds:
            for name in MODELS:
                results.extend(evaluate(name, seed, data, arrays, args))
        save_json(results, args.output / "evaluation.json")
    if args.stage in ["report", "all"]:
        report(args.output, plan)


if __name__ == "__main__":
    main()
