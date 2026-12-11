"""Standalone LSTM and XGBoost baselines for ITEC 5205 (H3), coherent protocol.

Runs AFTER v7 Stage B2. Answers: does the v7 winner (dyn_gcn_intertie)
outperform a temporal-only LSTM and a standalone XGBoost on the same inputs?

Fairness (architecture is the only difference):
- Same inputs as the winner: level D (demand + historical weather + calendar)
  PLUS the v5 evening-interaction feature (column 27). The v5 cache is
  reused byte-identical; nothing in v1-v7 is modified.
- Same test periods: Canada test2024/test2025, Brazil test2019/test2020.
- Same 3 seeds: 42, 123, 456. Seed-mean MAE (and std) per dataset/period,
  same as Stage B, so numbers are directly comparable to dyn_gcn_intertie,
  arch_control and naive.
- Level D only (the judged level).

LSTM (temporal-only, no graph, no message passing, no frozen embedding):
- Reads the 24h history (24 features: level D + col 27) with a 1-layer LSTM
  (hidden 128). Final hidden state + flattened future calendar + anchor go
  through a 2-layer head to a 24h correction; output = anchor + correction.
  The anchor and future calendar are issue-time information (not graph
  information), so the LSTM gets them — the comparison isolates the encoder
  (plain LSTM vs dilated-conv + GRU + GCN). MAE loss, batch 32, Adam,
  early stopping by validation raw-MW MAE, checkpoint by validation MAE.

XGBoost (standalone tabular predictor, NOT the v6 residual corrector):
- One XGBoost model per dataset per seed. Each training row is one
  (sample, target hour): the flattened 24h history (24 features x 24h),
  the future calendar at that hour, the anchor at that hour, a region
  one-hot, and the target hour. Target is the correction to the
  standardized anchor at that hour. Hyperparameters: the v6 "A_std"
  config (300 trees, depth 4, lr 0.05), fixed (not tuned) — an
  off-the-shelf baseline.

Writes results/coherent_daily_baselines/<dataset>/<model>/D/seed_<n>/
  fit.json + predictions_<period>.parquet (same format as Stage B),
  plus baseline_table.csv / baseline_table.json with seed-mean test MAE
  and paired 95% CIs vs the winner (dyn_gcn_intertie, read from the
  Stage-B tree, never retrained). v1-v7 results are untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.run_coherent_benchmark_v7 import (
    SEEDS, prepare, config_columns, arrays, tensor_inputs, loss_value,
    predictions_frame)
from scripts.report_coherent_benchmark_v7 import (
    metrics, paired_comparison, averaged_errors)

LEVEL = "D"
DATASETS = ["canada", "brazil"]
MODELS = ["lstm", "xgboost"]
PERIODS = {"canada": ["test2024", "test2025"], "brazil": ["test2019", "test2020"]}

# Same training protocol as the v7 static path.
LR = 0.000211
WEIGHT_DECAY = 3.62e-05
EPOCHS = 100
EARLY_STOP = 10
BATCH = 32
LSTM_HIDDEN = 128

XGB_PARAMS = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
              "min_child_weight": 1, "reg_lambda": 1.0, "subsample": 0.8,
              "colsample_bytree": 0.8}


def log(obj):
    print(json.dumps(obj), flush=True)


# ---------------------------------------------------------------------------
# LSTM baseline
# ---------------------------------------------------------------------------

class LSTMModel(nn.Module):
    """Temporal-only LSTM: reads the 24h history, corrects the daily anchor.

    No graph, no message passing, no frozen embedding. The anchor and the
    future calendar are issue-time inputs (not graph information), so they
    are given to the head exactly as in the STGNN — the comparison isolates
    the encoder.
    """

    def __init__(self, input_dim, future_dim, hidden=128, horizon=24):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden,
                            num_layers=1, batch_first=True)
        head_in = hidden + future_dim * horizon + horizon
        self.head = nn.Sequential(nn.Linear(head_in, 128), nn.GELU(),
                                  nn.Linear(128, horizon))

    def forward(self, x, future, anchor):
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        head_in = torch.cat([h, future.reshape(future.shape[0], -1), anchor], dim=-1)
        return anchor + self.head(head_in)


def train_lstm(data, level, seed, path, device):
    torch.manual_seed(seed)
    config = {"name": "lstm", "eve_interact": True, "weekly_lag": False, "roll_stats": False}
    tensors, names = tensor_inputs(data, level, config, device)
    x, future, y, anchor, anchor_w, nodes = tensors
    model = LSTMModel(x.shape[-1], future.shape[-1], hidden=LSTM_HIDDEN).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.1, patience=5)
    tr = torch.as_tensor(data["splits"]["train"], device=device)
    va = torch.as_tensor(data["splits"]["validation"], device=device)
    scale = torch.as_tensor(data["scale"], device=device, dtype=torch.float32)
    history, best, best_epoch, first = [], float("inf"), 0, 0
    latest = path / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, best, best_epoch, history = (state["epoch"], state["best"],
                                            state["best_epoch"], state["history"])
        torch.set_rng_state(state["rng_cpu"].cpu())
    started = time.monotonic()
    for epoch in range(first, EPOCHS):
        model.train()
        order = tr[torch.randperm(len(tr), device=device)]
        train_sum = 0.0
        for offset in range(0, len(order), BATCH):
            batch = order[offset:offset + BATCH]
            optimizer.zero_grad(set_to_none=False)
            pred = model(x[batch], future[batch], anchor[batch])
            loss = loss_value(pred, y[batch], torch.ones(len(batch), device=device))
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(batch)
        model.eval()
        absolute = 0.0
        with torch.inference_mode():
            for offset in range(0, len(va), 256):
                ids = va[offset:offset + 256]
                pred = model(x[ids], future[ids], anchor[ids])
                absolute += ((pred - y[ids]).abs() * scale[nodes[ids], None]).sum().item()
        validation = absolute / (len(va) * 24)
        scheduler.step(validation)
        row = {"epoch": epoch + 1, "train_loss": train_sum / len(tr),
               "validation_mae": validation, "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        if validation < best:
            best, best_epoch = validation, epoch + 1
            torch.save({"state_dict": model.state_dict(), "model": "lstm", "level": level,
                        "seed": seed, "best_epoch": best_epoch, "validation_mae": best,
                        "input_features": names, "future_dim": future.shape[-1],
                        "config": config}, path / "best.pt")
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best": best,
                    "best_epoch": best_epoch, "history": history,
                    "rng_cpu": torch.get_rng_state()}, latest)
        (path / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if (epoch + 1) % 10 == 0:
            log({"model": "lstm", "level": level, "seed": seed, **row})
        if epoch + 1 - best_epoch >= EARLY_STOP:
            break
    parameters = {"batch_size": BATCH, "epochs": EPOCHS, "early_stopping": EARLY_STOP,
                  "scheduler_factor": 0.1, "scheduler_patience": 5, "optimizer": "Adam",
                  "checkpoint": "raw-MW validation MAE", "loss": "mae", "learning_rate": LR,
                  "weight_decay": WEIGHT_DECAY, "lstm_hidden": LSTM_HIDDEN, "lstm_layers": 1,
                  "eve_interact": True, "anchor": "daily", "future_calendar": True,
                  "graph": "none", "config": config}
    return {"model": "lstm", "level": level, "seed": seed, "best_epoch": best_epoch,
            "epochs": len(history), "validation_mae": best, "input_features": names,
            "future_calendar": future.shape[-1] > 0, "parameters": parameters,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds": time.monotonic() - started}


def predict_lstm(data, level, seed, path, ids, device):
    config = {"name": "lstm", "eve_interact": True, "weekly_lag": False, "roll_stats": False}
    tensors, _ = tensor_inputs(data, level, config, device)
    x, future, _, anchor, _, nodes = tensors
    model = LSTMModel(x.shape[-1], future.shape[-1], hidden=LSTM_HIDDEN).to(device)
    saved = torch.load(path / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    values = []
    with torch.inference_mode():
        for offset in range(0, len(ids), 256):
            idx = ids[offset:offset + 256]
            values.append(model(x[idx], future[idx], anchor[idx]).cpu().numpy())
    p = np.concatenate(values)
    nodes_np = data["nodes"][ids]
    return p * data["scale"][nodes_np, None] + data["center"][nodes_np, None]


# ---------------------------------------------------------------------------
# XGBoost baseline (standalone tabular predictor)
# ---------------------------------------------------------------------------

def build_xgb_matrix(data, ids):
    """One row per (sample, target hour). Features: flattened 24h history
    (level D + col 27), future calendar at that hour, anchor at that hour,
    region one-hot, target hour. Target: correction to the standardized
    anchor at that hour. Also returns the standardized anchor and node ids
    for the requested samples (for un-standardizing predictions)."""
    config = {"name": "xgboost", "eve_interact": True, "weekly_lag": False, "roll_stats": False}
    x, future, y, anchor, _, names = arrays(data, LEVEL, config)
    x_sub = x[ids]
    fut_sub = future[ids]
    y_sub = y[ids]
    anc_sub = anchor[ids]
    nodes_sub = data["nodes"][ids]
    n = len(ids)
    n_regions = len(data["states"])
    hist_flat = x_sub.reshape(n, -1).astype(np.float32)
    onehot = np.zeros((n, n_regions), dtype=np.float32)
    onehot[np.arange(n), nodes_sub] = 1.0
    X_parts, y_parts = [], []
    for h in range(24):
        feat = np.concatenate(
            [hist_flat, fut_sub[:, h, :].astype(np.float32),
             anc_sub[:, h:h + 1].astype(np.float32), onehot,
             np.full((n, 1), h, dtype=np.float32)], axis=1)
        X_parts.append(feat)
        y_parts.append((y_sub[:, h] - anc_sub[:, h]).astype(np.float32))
    X = np.concatenate(X_parts, axis=0)
    y_corr = np.concatenate(y_parts, axis=0)
    feat_names = ([f"hist_{i}" for i in range(hist_flat.shape[1])]
                  + [f"future_h_{i}" for i in range(15)]
                  + ["anchor_h"] + [f"region_{s}" for s in data["states"]] + ["hour"])
    return X, y_corr, feat_names, anc_sub, nodes_sub


def train_xgboost(data, seed, path):
    import xgboost as xgb
    started = time.monotonic()
    tr_ids = data["splits"]["train"]
    va_ids = data["splits"]["validation"]
    Xtr, ytr, feat_names, _, _ = build_xgb_matrix(data, tr_ids)
    Xva, yva, _, _, _ = build_xgb_matrix(data, va_ids)
    log({"model": "xgboost", "stage": "matrix_built", "train_rows": int(Xtr.shape[0]),
         "val_rows": int(Xva.shape[0]), "n_features": int(Xtr.shape[1])})
    model = xgb.XGBRegressor(tree_method="hist", random_state=seed, n_jobs=4, **XGB_PARAMS)
    model.fit(Xtr, ytr)
    # Validation MAE in raw MW (same definition as the neural baselines).
    pred_va = predict_xgb_values(data, model, va_ids)
    nodes_va = data["nodes"][va_ids]
    actual_va = data["actual"][va_ids]
    val_mae = float(np.abs(pred_va - actual_va).mean())
    model.save_model(str(path / "model.ubj"))
    (path / "feature_names.json").write_text(json.dumps(feat_names, indent=2), encoding="utf-8")
    return {"model": "xgboost", "level": LEVEL, "seed": seed, "best_epoch": None,
            "epochs": int(XGB_PARAMS["n_estimators"]), "validation_mae": val_mae,
            "input_features": feat_names, "future_calendar": True,
            "parameters": {"n_estimators": XGB_PARAMS["n_estimators"],
                           "max_depth": XGB_PARAMS["max_depth"],
                           "learning_rate": XGB_PARAMS["learning_rate"],
                           "min_child_weight": XGB_PARAMS["min_child_weight"],
                           "reg_lambda": XGB_PARAMS["reg_lambda"],
                           "subsample": XGB_PARAMS["subsample"],
                           "colsample_bytree": XGB_PARAMS["colsample_bytree"],
                           "tree_method": "hist", "n_jobs": 4, "eve_interact": True,
                           "anchor": "daily", "loss": "mae_on_correction"},
            "trainable_parameters": None,
            "seconds": time.monotonic() - started}


def predict_xgb_values(data, model, ids):
    """Predict 24h demand (raw MW) for the given split ids."""
    X, _, _, anc, nodes_np = build_xgb_matrix(data, ids)
    corr = model.predict(X).astype(np.float64)
    n = len(ids)
    corr = corr.reshape(24, n).T  # (n, 24): rows were stacked hour-major
    pred_std = anc + corr
    return pred_std * data["scale"][nodes_np, None] + data["center"][nodes_np, None]


def load_xgb_model(path):
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model(str(path / "model.ubj"))
    return model


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/coherent_daily_baselines")
    parser.add_argument("--v7results", type=Path, default=ROOT / "results/coherent_daily_v7")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.results
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.v7results / "plan.json").read_text(encoding="utf-8"))
    prepared = {d: plan["datasets"][d] for d in plan["datasets"]}
    record = {"task": "Standalone LSTM and XGBoost baselines (H3), coherent protocol",
              "level": LEVEL, "seeds": args.seeds, "datasets": args.datasets, "models": args.models,
              "inputs": "level D (demand + historical weather + calendar) + v5 evening-interaction column 27",
              "rule": "Same inputs, same splits, same seeds as the v7 winner. LSTM: temporal-only, MAE loss, batch 32, Adam, early stop 10, checkpoint by validation raw-MW MAE. XGBoost: single model per dataset per seed, one row per (sample, target hour), v6 A_std hyperparameters (fixed, not tuned). Each baseline compared to dyn_gcn_intertie on the test periods (seed-mean MAE + paired 95% CI).",
              "winner_reference": {"model": "dyn_gcn_intertie",
                                   "canada_test2024": 175.45, "canada_test2025": 227.70,
                                   "brazil_test2019": 40.86, "brazil_test2020": 58.79},
              "naive_reference": {"canada_test2024": 314.41, "canada_test2025": 386.55,
                                  "brazil_test2019": 151.84, "brazil_test2020": 144.40},
              "arch_control_reference": {"canada_test2024": 189.12, "canada_test2025": 249.62,
                                         "brazil_test2019": 43.32, "brazil_test2020": 71.75}}
    (out / "baseline_plan.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log({"stage": "plan_written", "out": str(out)})

    for model_name in args.models:
        for dataset in args.datasets:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for seed in args.seeds:
                folder = out / dataset / model_name / LEVEL / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / "fit.json").exists():
                    log({"dataset": dataset, "model": model_name, "seed": seed,
                         "stage": "fitting"})
                    if model_name == "lstm":
                        fit = train_lstm(data, LEVEL, seed, folder, args.device)
                    else:
                        fit = train_xgboost(data, seed, folder)
                    (folder / "fit.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")
                    log({"dataset": dataset, "model": model_name, "seed": seed,
                         "validation_mae": fit["validation_mae"]})
                    gc.collect()
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                for period in PERIODS[dataset]:
                    pfile = folder / f"predictions_{period}.parquet"
                    if not pfile.exists():
                        ids = data["splits"][period]
                        if model_name == "lstm":
                            values = predict_lstm(data, LEVEL, seed, folder, ids, args.device)
                        else:
                            model = load_xgb_model(folder)
                            values = predict_xgb_values(data, model, ids)
                        predictions_frame(data, ids, values).to_parquet(pfile, index=False)
                        log({"dataset": dataset, "model": model_name, "seed": seed,
                             "period": period, "stage": "predictions_written"})
            del data
            gc.collect()

    # Summary: seed-mean test MAE per model/dataset/period + paired CI vs winner.
    rows = []
    for model_name in args.models:
        for dataset in args.datasets:
            for period in PERIODS[dataset]:
                def frames(base, model):
                    fs = []
                    for seed in args.seeds:
                        p = base / dataset / model / LEVEL / f"seed_{seed}" / f"predictions_{period}.parquet"
                        fs.append(pd.read_parquet(p).sort_values(
                            ["forecast_date", "state", "horizon"]).reset_index(drop=True))
                    return fs
                cand = frames(out, model_name)
                ref = frames(args.v7results, "dyn_gcn_intertie")
                cand_mae = float(np.mean([metrics(f.actual.to_numpy(), f.predicted.to_numpy())["mae"] for f in cand]))
                cand_std = float(np.std([metrics(f.actual.to_numpy(), f.predicted.to_numpy())["mae"] for f in cand], ddof=1))
                ref_mae = float(np.mean([metrics(f.actual.to_numpy(), f.predicted.to_numpy())["mae"] for f in ref]))
                comp = paired_comparison(averaged_errors(cand), averaged_errors(ref))
                rows.append({"model": model_name, "dataset": dataset, "period": period,
                             "level": LEVEL, "baseline_mae": cand_mae, "baseline_mae_std": cand_std,
                             "winner_mae": ref_mae,
                             "baseline_minus_winner_mw": cand_mae - ref_mae,
                             "paired_difference_mw": comp["difference_mw"],
                             "paired_ci_95": [comp["lower_95"], comp["upper_95"]],
                             "winner_beats_baseline": bool(comp["lower_95"] > 0)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "baseline_table.csv", index=False)
    (out / "baseline_table.json").write_text(json.dumps(
        {"rule": record["rule"], "rows": rows}, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    log({"status": "done", "rows": len(rows)})


if __name__ == "__main__":
    main()
