"""Smoke test for run_baselines.py: verify shapes, one forward pass, tiny fits.

Run on the laptop. Does NOT write to results/. Uses Canada data only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.run_coherent_benchmark_v7 import prepare, SEEDS
from scripts.run_baselines import (
    LSTMModel, build_xgb_matrix, config_columns, arrays, tensor_inputs, loss_value)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(json.dumps({"device": device, "seeds": SEEDS}), flush=True)
    plan = json.loads((ROOT / "results/coherent_daily_v7/plan.json").read_text(encoding="utf-8"))
    cache = Path(plan["datasets"]["canada"]["cache"])
    data = prepare(ROOT, "canada", cache)
    print(json.dumps({"dataset": "canada", "states": data["states"],
                      "splits": {k: len(v) for k, v in data["splits"].items()}}), flush=True)
    # --- LSTM shapes ---
    config = {"name": "lstm", "eve_interact": True, "weekly_lag": False, "roll_stats": False}
    tensors, names = tensor_inputs(data, "D", config, device)
    x, future, y, anchor, anchor_w, nodes = tensors
    print(json.dumps({"x_shape": list(x.shape), "future_shape": list(future.shape),
                      "y_shape": list(y.shape), "anchor_shape": list(anchor.shape),
                      "n_features": len(names), "feature_names": names}), flush=True)
    assert x.shape[-1] == 24, f"expected 24 input features (level D + col 27), got {x.shape[-1]}"
    assert names[-1] == "evening_x_demand", f"last feature should be evening_x_demand, got {names[-1]}"
    model = LSTMModel(x.shape[-1], future.shape[-1]).to(device)
    model.train()
    idx = torch.arange(8, device=device)
    pred = model(x[idx], future[idx], anchor[idx])
    print(json.dumps({"lstm_pred_shape": list(pred.shape)}), flush=True)
    assert pred.shape == (8, 24)
    loss = loss_value(pred, y[idx], torch.ones(8, device=device))
    print(json.dumps({"lstm_loss": float(loss.item())}), flush=True)
    loss.backward()
    print(json.dumps({"lstm_backward": "ok",
                      "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}), flush=True)
    # --- XGBoost matrix shapes (small subset) ---
    ids = data["splits"]["train"][:50]
    X, y_corr, feat_names, anc, nodes_sub = build_xgb_matrix(data, ids)
    print(json.dumps({"xgb_X_shape": list(X.shape), "xgb_y_shape": list(y_corr.shape),
                      "n_features": len(feat_names)}), flush=True)
    assert X.shape == (50 * 24, 601), f"unexpected XGB matrix shape {X.shape}"
    assert y_corr.shape == (50 * 24,)
    # Tiny XGBoost fit to verify it trains and predicts.
    import xgboost as xgb
    m = xgb.XGBRegressor(tree_method="hist", random_state=42, n_jobs=4,
                         n_estimators=5, max_depth=3, learning_rate=0.1)
    m.fit(X, y_corr)
    preds = m.predict(X)
    print(json.dumps({"xgb_tiny_fit": "ok", "pred_shape": list(preds.shape),
                      "pred_mean": float(preds.mean())}), flush=True)
    # Full-matrix build timing for the real train split (no fit, just shapes).
    Xtr, ytr, _, _, _ = build_xgb_matrix(data, data["splits"]["train"])
    print(json.dumps({"xgb_full_train_shape": list(Xtr.shape)}), flush=True)
    print(json.dumps({"status": "smoke_ok"}), flush=True)


if __name__ == "__main__":
    main()
