"""Run the protocol-v7 ARCHITECTURE-ONLY sweep; preserve v1-v6 and v6_signals.

v7 = architecture-only round (user, Dec 3, ~14:36 EST). Everything except
architecture is FIXED for every model: same inputs (level D + v5
evening-interaction column 27; level B + column 27 in Stage B), same loss
(MAE), same training protocol (batch 32, epochs 100, early stop 10, Adam,
checkpoint by validation raw-MW MAE), same splits and seeds (42/123/456).
The v5 cache (data/processed/coherent_daily_v5) is REUSED byte-identical, so
the input data is literally the same data v5 trained on.

Controls:
- arch_control: the BASE architecture (DailyGridAware, v2) trained identically
  (same inputs, MAE loss). THE bar: any win over it is purely architectural.
- v5_arch: the v5 winner's architecture (multiscale [1,2,4], early fusion,
  frozen embedding) retrained identically — the best existing architecture.

STAGED PROTOCOL (predeclared in plan.json before any training):
- Stage A screening: every config below on Canada level D, seed 42 only, plus
  Brazil level D seed 42 for the top 6 (sanity check, reported not selective).
  Finalists = top 3 by Canada validation MAE, chosen mechanically.
- Stage B confirmation: finalists + arch_control + v5_arch, levels B and D,
  seeds 42/123/456, both datasets. Validation selection computed BEFORE any
  test prediction; test numbers only for stage-B models.
- Stage B2 ablations (scripts/run_ablations_v7.py): for the winning candidate,
  one variant per component with that component removed; level D, 3 seeds,
  both datasets. Any component without a measured contribution is dropped.
- Stage C (only if nothing meets the bar): ONE second wave combining the best
  ideas from Stage A/B, re-screened and confirmed the same way, recorded in
  stage_c.json before training. If the bar still is not met, report the
  closest candidate with exact margins; do not lower the bar.

SUCCESS CRITERION (predeclared, judged in report_coherent_benchmark_v7.py):
- PRIMARY: one v7 config beats the architecture control arch_control by
  >=10 MW on BOTH Canada test periods at level D (seed-mean raw-MW MAE),
  paired 95% CI entirely below zero, and does not lose in Brazil beyond seed
  noise (not worse than arch_control by more than +3 MW in either Brazil test
  period at level D).
- SECONDARY: a v7 config beats v5_arch (the best existing architecture) on
  BOTH Canada test periods at level D (seed-mean), paired 95% CI entirely
  below zero, without losing in Brazil beyond +3 MW vs v5_arch.
- ONTARIO EVENING: a v7 config beats arch_control on Ontario hours 15-19 in
  at least one Canada test period WITHOUT losing overall vs v5_arch on that
  period (overall Canada test MAE, seed-mean, level D, not worse than v5_arch).
If no config meets any of these, report the best found with exact margins.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data.coherent_benchmark_v5 import PROTOCOL, LEVELS, prepare, inputs, hash_file
from src.models.stgnn_v7 import (create_model_v7, DEFAULT_CONFIG, build_adjacency,
                                 build_edge_tensor)
from src.models.multiscale_stgnn import DailyGridAware
from src.models.stgnn.cuda_training import CapturedSequenceStep, TensorPreservingPlateau
from src.models.checkpoint_io import save_checkpoint, save_json, atomic_bytes
from src.evaluation.experiment_plan import validate_frozen_plan
from src.data.availability import issue_times_utc, presence_from_history, source_cutoffs
from src.data.regional_timezones import TIMEZONES

SEEDS = [42, 123, 456]
V7_LEVELS = ["B", "D"]
BASE_SETTINGS = {"batch_size": 32, "epochs": 100, "early_stopping": 10,
                 "scheduler_factor": .1, "scheduler_patience": 5,
                 "optimizer": "Adam", "loss": "MAE on per-region standardized demand",
                 "checkpoint": "raw-MW validation MAE"}
# v3 trained-encoder embeddings (stage-1, Table 4 end-to-end ablation procedure;
# our labelled choice, not a paper pretraining step). Verified by SHA-256 on load.
V3_EMBEDDING_SHA = {
    "brazil": "72876ef2b29e79629a5171d2234ab02340168ade9d024f04736e2d34182b0f91",
    "canada": "6b050327a7752d74aaf0f212ae9ef92bab7332b7500c981572ea3069ff2e0410"}
V3_EMBEDDINGS = {}
V7_GRAPHS = {}
BASE_LR = 2.11e-4
BASE_WD = 3.62e-5
# Day-grouped training: days per optimizer step, sized so each step sees
# ~32 region-samples (Canada: 4 days x 8 regions; Brazil: 1 day x 27 regions).
DAY_BATCH = {"canada": 4, "brazil": 1}


def _cfg(name, **over):
    c = dict(DEFAULT_CONFIG)
    c.update(over)
    c["name"] = name
    return c


# --- Stage A screening configs. All start from the v5 winner's setup and
# change architecture ONLY. Every config uses MAE loss and the eve_interact
# input (the fixed v7 feature set); nothing here is a feature or loss axis. ---
SCREEN_CONFIGS = [
    # Controls.
    _cfg("arch_control", model="base_stgnn"),
    _cfg("v5_arch"),
    # Static graph-embedding axes (sample-wise, v5 layout).
    _cfg("no_graph", graph="none"),
    _cfg("learned_emb", embedding_source="learned"),
    _cfg("trained_enc", embedding_source="v3_trained"),
    _cfg("dil1248", dilations=[1, 2, 4, 8]),
    _cfg("dil1248_trainedenc", dilations=[1, 2, 4, 8], embedding_source="v3_trained"),
    _cfg("film", fusion="film"),
    _cfg("h0", fusion="h0"),
    _cfg("attn", attention=True),
    # Dynamic message passing (day-grouped batches; regions interact at
    # forecast time). mp_adj selects the adjacency; mp_layer the layer.
    _cfg("dyn_gcn_geo", graph_mode="dynamic", mp_layer="gcn", mp_adj="geo"),
    _cfg("dyn_gcn_intertie", graph_mode="dynamic", mp_layer="gcn", mp_adj="intertie"),
    _cfg("dyn_gcn_resid", graph_mode="dynamic", mp_layer="gcn", mp_adj="resid"),
    _cfg("dyn_gcn_learned", graph_mode="dynamic", mp_layer="gcn", mp_adj="learned"),
    _cfg("dyn_gcn_identity", graph_mode="dynamic", mp_layer="gcn", mp_adj="identity"),
    _cfg("dyn_gat_geo", graph_mode="dynamic", mp_layer="gat", mp_adj="geo"),
    _cfg("dyn_gine_geo", graph_mode="dynamic", mp_layer="gine", mp_adj="geo"),
    _cfg("dyn_gcn_geo_dil1248", graph_mode="dynamic", mp_layer="gcn", mp_adj="geo",
         dilations=[1, 2, 4, 8]),
    _cfg("dyn_gcn_geo_trainedenc", graph_mode="dynamic", mp_layer="gcn", mp_adj="geo",
         embedding_source="v3_trained"),
    _cfg("dyn_gcn_geo_attn", graph_mode="dynamic", mp_layer="gcn", mp_adj="geo",
         attention=True),
]
N_FINALISTS = 3

BASELINES = {
    "v1": {"canada_test2024_D": {"base": 201.71, "multiscale": None, "single": None},
           "canada_test2025_D": {"base": 256.31, "multiscale": None, "single": None},
           "brazil_test2019_D": {"base": 46.26, "multiscale": 40.23, "single": None},
           "brazil_test2020_D": {"base": 71.16, "multiscale": None, "single": None}},
    "v2": {"canada_test2024_D": {"base": 208.22, "multiscale": 193.30, "single": 193.06},
           "canada_test2025_D": {"base": 265.51, "multiscale": 250.90, "single": 249.46},
           "brazil_test2019_D": {"base": 44.49, "multiscale": 40.71, "single": 40.84},
           "brazil_test2020_D": {"base": 71.25, "multiscale": 62.06, "single": 62.31}},
    "v3": {"canada_test2024_D": {"base": 203.87, "multiscale": 194.79, "single": 192.55},
           "canada_test2025_D": {"base": 265.87, "multiscale": 250.26, "single": 246.35},
           "brazil_test2019_D": {"base": 45.79, "multiscale": 40.75, "single": 41.02},
           "brazil_test2020_D": {"base": 74.08, "multiscale": 62.58, "single": 61.67}},
    "v4": {"canada_test2024_D": {"base": 208.22, "mae_loss": 187.00, "v2_repro": 193.30},
           "canada_test2025_D": {"base": 265.51, "mae_loss": 239.80, "v2_repro": 250.90},
           "brazil_test2019_D": {"base": 44.49, "mae_loss": 39.00, "v2_repro": 40.71},
           "brazil_test2020_D": {"base": 71.25, "mae_loss": 62.88, "v2_repro": 62.06}},
    "v5": {"canada_test2024_D": {"base": 208.22, "mae_loss": 187.00, "mae_eve_interact": 184.79},
           "canada_test2025_D": {"base": 265.51, "mae_loss": 239.80, "mae_eve_interact": 236.60},
           "brazil_test2019_D": {"base": 44.49, "mae_loss": 39.00, "mae_eve_interact": 39.51},
           "brazil_test2020_D": {"base": 71.25, "mae_loss": 62.88, "mae_eve_interact": 63.87}},
}


def stage_b_models(finalists):
    """Stage-B model list: top-3 finalists + arch_control + v5_arch,
    deduplicated, order preserved."""
    return list(dict.fromkeys(list(finalists) + ["arch_control", "v5_arch"]))


def stage_b_matrix(models):
    entries = []
    for name in models:
        entries += [(name, level, s) for level in V7_LEVELS for s in SEEDS]
    return entries


def location(output, dataset, model, level, seed):
    return output / dataset / model / level / f"seed_{seed}"


def config_columns(data, level, config):
    """Column selection for one config: v2 level columns + v4 extras + col 27.

    v7 fixes the feature set: eve_interact (column 27) is ON for every model,
    including the controls. weekly_lag / roll_stats stay OFF (v5 defaults)."""
    x, future, names = inputs(data, level)
    extra_names = []
    cols = []
    if config.get("weekly_lag"):
        cols += [23, 24]
        extra_names += ["weekly_lag_demand", "weekly_lag_observed"]
    if config.get("roll_stats"):
        cols += [25, 26]
        extra_names += ["rolling_mean_demand", "rolling_std_demand"]
    if config.get("eve_interact"):
        cols += [27]
        extra_names += ["evening_x_demand"]
    if config.get("quality_channel"):
        # Improvement 2: graded quality column exists only in v8 caches
        # built with quality_channel=True; fail loudly on v5 caches.
        if data["dynamic"].shape[-1] <= 28:
            raise ValueError("quality_channel=True needs a v8 cache built "
                             "with quality_channel=True (column 28 missing)")
        cols += [28]
        extra_names += ["demand_quality"]
    if cols:
        x = np.concatenate([x, data["dynamic"][:, :, cols]], axis=-1).astype("float32")
        names = names + extra_names
    return x, future, names


def arrays(data, level, config):
    x, future, names = config_columns(data, level, config)
    nodes = data["nodes"]
    y = ((data["actual"] - data["center"][nodes, None]) / data["scale"][nodes, None]).astype("float32")
    anchor = ((data["anchor"] - data["center"][nodes, None]) / data["scale"][nodes, None]).astype("float32")
    anchor_w = ((data["anchor_weekly"] - data["center"][nodes, None]) / data["scale"][nodes, None]).astype("float32")
    return x, future, y, anchor, anchor_w, names


def tensor_inputs(data, level, config, device):
    x, future, y, anchor, anchor_w, names = arrays(data, level, config)
    values = [x, future, y, anchor, anchor_w, data["nodes"]]
    tensors = [torch.as_tensor(a, device=device, dtype=torch.long if i == 5 else torch.float32)
               for i, a in enumerate(values)]
    return tensors, names


def loss_value(prediction, target, mask, outcome=None):
    """MAE on per-region standardized demand. mask: (B,) sample weights for
    the static path, or (B, N) presence for the dynamic path. ``outcome``
    (improvement 1) optionally masks missing target hours (B, N, 24) or
    (B, 24); NaN targets contribute nothing. Default None = published path."""
    diff = prediction - target
    if outcome is not None:
        diff = torch.where(outcome > 0, diff, torch.zeros_like(diff))
        if mask.dim() == 2:
            weight = mask[:, :, None] * outcome
        else:
            weight = mask[:, None] * outcome
        return (diff.abs() * weight).sum() / weight.sum().clamp(min=1)
    if mask.dim() == 2:  # dynamic: (B, N) presence over (B, N, 24) predictions
        return (diff.abs() * mask[:, :, None]).sum() / (mask.sum() * 24)
    return (diff.abs() * mask[:, None]).sum() / (mask.sum() * 24)


def availability_batch(data, dates, day_rows, xb, names, device):
    """Cutoffs + per-recipient presence for one day batch (improvement 1).

    dates: forecast dates for all day rows (from make_day_index); day_rows:
    batch indices into them; xb: (B, N, T, F) gathered inputs on device;
    names: input feature names (to locate the demand-observed channel).
    Returns (cutoffs, present_by_recipient) torch tensors (B, N, N).
    Presence is history-only: >= half the available history demand observed.
    """
    states = data["states"]
    timezones = TIMEZONES if data["dataset"] == "canada" else {s: "Etc/GMT+3" for s in states}
    history_hours = xb.shape[2]
    obs_col = names.index("demand_mw_observed")
    observed = xb[:, :, :, obs_col].detach().cpu().numpy() > 0  # (B, N, T)
    cutoffs, present = [], []
    for bi, row in enumerate(day_rows):
        issues = issue_times_utc(dates[row], states, timezones)
        cut = source_cutoffs(issues, history_hours=history_hours)
        cutoffs.append(cut)
        present.append(presence_from_history(
            observed[bi], cut, min_observed=history_hours // 2))
    return (torch.as_tensor(np.stack(cutoffs), device=device, dtype=torch.long),
            torch.as_tensor(np.stack(present), device=device, dtype=torch.float32))


def outcome_batch(data, ids, day_pos, day_rows, present, device):
    """(B, N, 24) outcome mask for a day batch, or None if all targets exist
    (published path). ids: split sample ids; day_pos from make_day_index."""
    mask = data.get("outcome_mask")
    if mask is None or bool(np.asarray(mask).all()):
        return None
    local = np.asarray(mask)[np.asarray(ids)]            # split-local rows
    idx = day_pos[day_rows]                              # (B, N) local rows/-1
    gathered = local[np.clip(idx, 0, None)]              # (B, N, 24)
    gathered = gathered * (idx >= 0)[:, :, None]
    return torch.as_tensor(gathered, device=device, dtype=torch.float32)


def load_embeddings():
    for dataset in ["brazil", "canada"]:
        emb_path = ROOT / "results/coherent_daily_v3/embeddings" / dataset / "trained_embedding.pt"
        if not emb_path.exists():
            emb_path = ROOT / "reproducibility/assets" / dataset / "trained_embedding.pt"
        if not emb_path.exists():
            raise FileNotFoundError(f"v3 trained embedding missing: {emb_path}")
        if hash_file(emb_path) != V3_EMBEDDING_SHA[dataset]:
            raise ValueError(f"v3 trained embedding hash mismatch: {dataset}")
        V3_EMBEDDINGS[dataset] = torch.load(emb_path, map_location="cpu", weights_only=True)
        print(json.dumps({"dataset": dataset, "stage": "v3_embedding_loaded",
                          "shape": list(V3_EMBEDDINGS[dataset].shape),
                          "sha256": V3_EMBEDDING_SHA[dataset][:12]}), flush=True)


def load_graphs(output):
    global V7_GRAPHS
    path = Path(output) / "graphs" / "graphs.json"
    if not path.exists():
        raise FileNotFoundError(f"v7 graphs missing (run prepare first): {path}")
    V7_GRAPHS = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({"stage": "v7_graphs_loaded", "sha256": hash_file(path)[:12]}), flush=True)
    return V7_GRAPHS


def build_model(config, data, input_dim, future_dim, device):
    """Build a v7 model (static or dynamic) on the device."""
    is_base = config.get("model") == "base_stgnn"
    if is_base:
        return DailyGridAware(data, input_dim, future_dim).to(device)
    embedding = None
    if config.get("embedding_source") == "v3_trained":
        embedding = V3_EMBEDDINGS[data["dataset"]]
    adjacency = edge = None
    if config.get("graph_mode") == "dynamic":
        kind = config.get("mp_adj", "geo")
        if kind in ("geo", "intertie", "resid"):
            adjacency = build_adjacency(data, kind, V7_GRAPHS)
        else:  # learned / identity: no stored matrix (model builds/zeros it)
            adjacency = torch.zeros(len(data["states"]), len(data["states"]))
        edge = build_edge_tensor(data)
    return create_model_v7(config, data, input_dim, future_dim,
                           embedding=embedding, adjacency=adjacency, edge=edge).to(device)


def train_neural(data, config, level, seed, path, args):
    """Train one STATIC config (or the base) on one dataset/level/seed.
    Same loop as v5, except the base also trains with MAE (fixed v7 loss)."""
    torch.manual_seed(seed)
    name = config["name"]
    is_base = name == "arch_control"
    tensors, names = tensor_inputs(data, level, config, args.device)
    x, future, y, anchor, anchor_w, nodes = tensors
    if is_base:
        model = DailyGridAware(data, x.shape[-1], future.shape[-1]).to(args.device)
        lr, wd, loss_kind = BASE_LR, BASE_WD, "mae"
        captured = args.device == "cuda"
    else:
        model = build_model(config, data, x.shape[-1], future.shape[-1], args.device)
        lr, wd, loss_kind = config["lr"], config["weight_decay"], config["loss"]
        captured = args.device == "cuda" and float(config.get("dropout", 0.0)) == 0.0
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=torch.tensor(lr, device=args.device) if captured else lr,
                                 weight_decay=wd, capturable=captured, foreach=False)
    scheduler = TensorPreservingPlateau(optimizer, factor=.1, patience=5)
    tr = torch.as_tensor(data["splits"]["train"], device=args.device)
    va = torch.as_tensor(data["splits"]["validation"], device=args.device)
    history = []; first = 0; best = float("inf"); best_epoch = 0
    latest = path / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=args.device, weights_only=False)
        model.load_state_dict(state["state_dict"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first = state["epoch"]; best = state["best"]; best_epoch = state["best_epoch"]; history = state["history"]
        torch.set_rng_state(state["rng_cpu"].cpu())
        if captured:
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())

    def call_model(ids):
        if is_base:
            return model(x[ids], nodes[ids], future[ids], anchor[ids])
        return model(x[ids], nodes[ids], future[ids], anchor[ids], anchor_w[ids])

    def loss_builder(ids, mask):
        prediction = call_model(ids)
        return loss_value(prediction, y[ids], mask)

    step = CapturedSequenceStep(model, optimizer, loss_builder, 32, 16, args.device, initial_ids=tr) if captured else None
    scale = torch.as_tensor(data["scale"], device=args.device, dtype=torch.float32)
    started = time.monotonic()
    for epoch in range(first, BASE_SETTINGS["epochs"]):
        if epoch - best_epoch >= BASE_SETTINGS["early_stopping"] and first:
            break
        model.train()
        train_sum = torch.zeros((), device=args.device)
        order = tr[torch.randperm(len(tr), device=args.device)]
        stride = 512 if step is not None else 32
        for offset in range(0, len(order), stride):
            ids = order[offset:offset + stride]
            if step is not None and len(ids) == stride:
                train_sum += step(ids) * len(ids)
            else:
                for small in range(0, len(ids), 32):
                    batch = ids[small:small + 32]
                    optimizer.zero_grad(set_to_none=False)
                    loss = loss_builder(batch, torch.ones(len(batch), device=args.device))
                    loss.backward(); optimizer.step()
                    train_sum += loss.detach() * len(batch)
        model.eval()
        absolute = torch.zeros((), device=args.device)
        with torch.inference_mode():
            for offset in range(0, len(va), 256):
                ids = va[offset:offset + 256]
                pred = call_model(ids)
                absolute += ((pred - y[ids]).abs() * scale[nodes[ids], None]).sum()
        validation = float(absolute.item() / (len(va) * 24))
        scheduler.step(validation)
        row = {"epoch": epoch + 1, "train_loss": float(train_sum.item() / len(tr)),
               "validation_mae": validation, "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        if validation < best:
            best, best_epoch = validation, epoch + 1
            save_checkpoint({"state_dict": model.state_dict(), "model": name, "level": level, "seed": seed,
                             "best_epoch": best_epoch, "validation_mae": best, "input_features": names,
                             "future_dim": future.shape[-1], "config": config}, path / "best.pt")
        save_checkpoint({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best": best,
                         "best_epoch": best_epoch, "history": history, "rng_cpu": torch.get_rng_state(),
                         "rng_cuda": torch.cuda.get_rng_state() if captured else None}, latest)
        save_json(history, path / "history.json")
        if (epoch + 1) % 10 == 0:
            print(json.dumps({"model": name, "level": level, "seed": seed, **row}), flush=True)
        if epoch + 1 - best_epoch >= BASE_SETTINGS["early_stopping"]:
            break
    parameters = {k: BASE_SETTINGS[k] for k in ["batch_size", "epochs", "early_stopping",
                                                "scheduler_factor", "scheduler_patience", "optimizer", "checkpoint"]}
    parameters.update(loss=loss_kind, learning_rate=lr, weight_decay=wd, config=config)
    if not is_base:
        parameters.update(temporal_hidden=config["gru_hidden"], gru_layers=config["gru_layers"],
                          temporal=config.get("temporal", "gru"), fusion=config.get("fusion", "early"),
                          dilations=config["dilations"], kernel=config["kernel"],
                          attention=config["attention"], anchor_mode=config["anchor_mode"],
                          head=config["head"], dropout=config["dropout"], graph=config["graph"],
                          embedding_source=config.get("embedding_source", "frozen"),
                          weekly_lag=config["weekly_lag"], roll_stats=config["roll_stats"],
                          eve_interact=config.get("eve_interact", False),
                          graph_mode=config.get("graph_mode", "static"),
                          mp_layer=config.get("mp_layer"), mp_adj=config.get("mp_adj"),
                          mp_layers=config.get("mp_layers"))
    return {"model": name, "level": level, "seed": seed, "best_epoch": best_epoch, "epochs": len(history),
            "validation_mae": best, "input_features": names, "future_calendar": future.shape[-1] > 0,
            "parameters": parameters, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds": time.monotonic() - started}

# ---------------------------------------------------------------------------
# Day-grouped (dynamic) training and prediction
# ---------------------------------------------------------------------------

def make_day_index(data, ids):
    """Group split sample positions by forecast date.

    Returns (day_pos, dates): day_pos is (n_days, N) int64 with the split-local
    row of each region's sample that day, or -1 where the region has no sample.
    Raises if a (date, region) pair ever repeats (one sample per region-day).
    """
    ids = np.asarray(ids)
    rec = data["records"].iloc[ids]
    frame = pd.DataFrame({"pos": np.arange(len(ids)),
                          "date": pd.to_datetime(rec["forecast_date"]).dt.date,
                          "node": np.asarray(data["nodes"])[ids]})
    if frame.duplicated(["date", "node"]).any():
        raise ValueError("Duplicate (forecast_date, region) sample in day index")
    n = len(data["states"])
    day_pos, dates = [], []
    for date, g in frame.groupby("date", sort=True):
        arr = np.full(n, -1, dtype=np.int64)
        arr[g["node"].to_numpy()] = g["pos"].to_numpy()
        day_pos.append(arr)
        dates.append(date)
    return np.stack(day_pos), dates


def gather_day_batch(tensors, day_pos, day_rows):
    """Gather one batch of days into (B, N, 24, ...) tensors + presence mask.

    tensors: (x, future, y, anchor) full split-local tensors on device;
    y may be None (inference), in which case yb is None.
    day_pos: (n_days, N) int64; day_rows: day indices for this batch."""
    x, future, y, anchor = tensors
    idx = torch.as_tensor(day_pos[day_rows], device=x.device)      # (B, N)
    present = (idx >= 0).to(torch.float32)
    safe = idx.clamp(min=0)
    xb = x[safe] * present[:, :, None, None]
    fb = future[safe] * present[:, :, None, None]
    yb = None if y is None else y[safe] * present[:, :, None]
    ab = anchor[safe] * present[:, :, None]
    return xb, fb, yb, ab, present


def train_dynamic(data, config, level, seed, path, args):
    """Train one DYNAMIC config (day-grouped message passing) on one
    dataset/level/seed. Eager loop (no CUDA-graph capture: day batches vary
    in size and carry a presence mask). Same checkpoint/fit.json contract as
    train_neural, same early stopping and validation metric."""
    torch.manual_seed(seed)
    name = config["name"]
    device = args.device
    tensors, names = tensor_inputs(data, level, config, device)
    x, future, y, anchor, anchor_w, nodes = tensors
    model = build_model(config, data, x.shape[-1], future.shape[-1], device)
    lr, wd = config["lr"], config["weight_decay"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, foreach=False)
    scheduler = TensorPreservingPlateau(optimizer, factor=.1, patience=5)
    tr_ids = np.asarray(data["splits"]["train"])
    va_ids = np.asarray(data["splits"]["validation"])
    tr_local = (x[torch.as_tensor(tr_ids, device=device)],
                future[torch.as_tensor(tr_ids, device=device)],
                y[torch.as_tensor(tr_ids, device=device)],
                anchor[torch.as_tensor(tr_ids, device=device)])
    va_local = (x[torch.as_tensor(va_ids, device=device)],
                future[torch.as_tensor(va_ids, device=device)],
                y[torch.as_tensor(va_ids, device=device)],
                anchor[torch.as_tensor(va_ids, device=device)])
    tr_days, tr_dates = make_day_index(data, tr_ids)
    va_days, va_dates = make_day_index(data, va_ids)
    scale = torch.as_tensor(data["scale"], device=device, dtype=torch.float32)
    va_nodes = torch.as_tensor(np.asarray(data["nodes"])[va_ids], device=device)
    days_per_step = DAY_BATCH[data["dataset"]]
    history = []; first = 0; best = float("inf"); best_epoch = 0
    latest = path / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first = state["epoch"]; best = state["best"]; best_epoch = state["best_epoch"]; history = state["history"]
        torch.set_rng_state(state["rng_cpu"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())
    started = time.monotonic()
    for epoch in range(first, BASE_SETTINGS["epochs"]):
        if epoch - best_epoch >= BASE_SETTINGS["early_stopping"] and first:
            break
        model.train()
        train_sum = torch.zeros((), device=device)
        n_train_present = 0
        order = torch.randperm(len(tr_days), device=device)
        for offset in range(0, len(order), days_per_step):
            rows = order[offset:offset + days_per_step].cpu().numpy()
            xb, fb, yb, ab, present = gather_day_batch(tr_local, tr_days, rows)
            optimizer.zero_grad(set_to_none=False)
            if config.get("availability_safe"):
                cutoffs, present_by_recipient = availability_batch(
                    data, tr_dates, rows, xb, names, device)
                pred = model(xb, fb, ab, present, cutoffs=cutoffs,
                             present_by_recipient=present_by_recipient)
            else:
                pred = model(xb, fb, ab, present)
            loss = loss_value(pred, yb, present,
                              outcome=outcome_batch(data, tr_ids, tr_days, rows, present, device))
            loss.backward(); optimizer.step()
            train_sum += loss.detach() * float(present.sum().item())
            n_train_present += int(present.sum().item())
        model.eval()
        absolute = torch.zeros((), device=device)
        n_val_present = 0
        with torch.inference_mode():
            for offset in range(0, len(va_days), days_per_step):
                rows = np.arange(offset, min(offset + days_per_step, len(va_days)))
                xb, fb, yb, ab, present = gather_day_batch(va_local, va_days, rows)
                if config.get("availability_safe"):
                    cutoffs, present_by_recipient = availability_batch(
                        data, va_dates, rows, xb, names, device)
                    pred = model(xb, fb, ab, present, cutoffs=cutoffs,
                                 present_by_recipient=present_by_recipient)
                else:
                    pred = model(xb, fb, ab, present)
                nodes_b = va_nodes[torch.as_tensor(va_days[rows], device=device).clamp(min=0)]
                outcome = outcome_batch(data, va_ids, va_days, rows, present, device)
                if outcome is None:
                    absolute += ((pred - yb).abs() * scale[nodes_b, None] * present[:, :, None]).sum()
                    n_val_present += int(present.sum().item())
                else:
                    diff = torch.where(outcome > 0, pred - yb, torch.zeros_like(pred))
                    absolute += (diff.abs() * scale[nodes_b, None] * present[:, :, None] * outcome).sum()
                    n_val_present += int((present[:, :, None] * outcome).sum().item())
        denom = n_val_present if data.get("outcome_mask") is not None and not bool(np.asarray(data["outcome_mask"]).all()) else n_val_present * 24
        validation = float(absolute.item() / denom)
        scheduler.step(validation)
        row = {"epoch": epoch + 1, "train_loss": float(train_sum.item() / max(n_train_present, 1)),
               "validation_mae": validation, "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        if validation < best:
            best, best_epoch = validation, epoch + 1
            save_checkpoint({"state_dict": model.state_dict(), "model": name, "level": level, "seed": seed,
                             "best_epoch": best_epoch, "validation_mae": best, "input_features": names,
                             "future_dim": future.shape[-1], "config": config}, path / "best.pt")
        save_checkpoint({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best": best,
                         "best_epoch": best_epoch, "history": history, "rng_cpu": torch.get_rng_state(),
                         "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None}, latest)
        save_json(history, path / "history.json")
        if (epoch + 1) % 10 == 0:
            print(json.dumps({"model": name, "level": level, "seed": seed, **row}), flush=True)
        if epoch + 1 - best_epoch >= BASE_SETTINGS["early_stopping"]:
            break
    parameters = {k: BASE_SETTINGS[k] for k in ["batch_size", "epochs", "early_stopping",
                                                "scheduler_factor", "scheduler_patience", "optimizer", "checkpoint"]}
    parameters.update(loss="mae", learning_rate=lr, weight_decay=wd, config=config,
                      days_per_step=days_per_step,
                      temporal_hidden=config["gru_hidden"], gru_layers=config["gru_layers"],
                      temporal=config.get("temporal", "gru"), fusion=config.get("fusion", "early"),
                      dilations=config["dilations"], kernel=config["kernel"],
                      attention=config["attention"], anchor_mode=config["anchor_mode"],
                      head=config["head"], dropout=config["dropout"], graph=config["graph"],
                      embedding_source=config.get("embedding_source", "frozen"),
                      weekly_lag=config["weekly_lag"], roll_stats=config["roll_stats"],
                      eve_interact=config.get("eve_interact", False),
                      graph_mode="dynamic", mp_layer=config.get("mp_layer"),
                      mp_adj=config.get("mp_adj"), mp_layers=config.get("mp_layers"))
    return {"model": name, "level": level, "seed": seed, "best_epoch": best_epoch, "epochs": len(history),
            "validation_mae": best, "input_features": names, "future_calendar": future.shape[-1] > 0,
            "parameters": parameters, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds": time.monotonic() - started}


def train_one(data, config, level, seed, path, args):
    """Dispatch to the static or dynamic trainer by config."""
    if config.get("graph_mode") == "dynamic":
        return train_dynamic(data, config, level, seed, path, args)
    return train_neural(data, config, level, seed, path, args)


def predict(data, config, level, seed, path, ids, device):
    if config["name"] == "naive":
        return data["anchor"][ids]
    if config.get("graph_mode") == "dynamic":
        return predict_dynamic(data, config, level, seed, path, ids, device)
    tensors, _ = tensor_inputs(data, level, config, device)
    x, future, _, anchor, anchor_w, nodes = tensors
    network = build_model(config, data, x.shape[-1], future.shape[-1], device)
    saved = torch.load(path / "best.pt", map_location=device, weights_only=False)
    network.load_state_dict(saved["state_dict"]); network.eval()
    values = []
    with torch.inference_mode():
        for offset in range(0, len(ids), 256):
            idx = ids[offset:offset + 256]
            if config["name"] == "arch_control":
                values.append(network(x[idx], nodes[idx], future[idx], anchor[idx]).cpu().numpy())
            else:
                values.append(network(x[idx], nodes[idx], future[idx], anchor[idx], anchor_w[idx]).cpu().numpy())
    p = np.concatenate(values)
    nodes_np = data["nodes"][ids]
    return p * data["scale"][nodes_np, None] + data["center"][nodes_np, None]


def predict_dynamic(data, config, level, seed, path, ids, device):
    """Day-grouped inference: group the requested samples by forecast date,
    run the dynamic model per day, scatter predictions back to input order."""
    ids = np.asarray(ids)
    tensors, names = tensor_inputs(data, level, config, device)
    x, future, _, anchor, _, _ = tensors
    network = build_model(config, data, x.shape[-1], future.shape[-1], device)
    saved = torch.load(path / "best.pt", map_location=device, weights_only=False)
    network.load_state_dict(saved["state_dict"]); network.eval()
    local = (x[torch.as_tensor(ids, device=device)],
             future[torch.as_tensor(ids, device=device)],
             None,
             anchor[torch.as_tensor(ids, device=device)])
    day_pos, dates = make_day_index(data, ids)
    out = np.zeros((len(ids), 24), dtype=np.float64)
    nodes_np = data["nodes"][ids]
    with torch.inference_mode():
        for offset in range(0, len(day_pos), DAY_BATCH[data["dataset"]]):
            rows = np.arange(offset, min(offset + DAY_BATCH[data["dataset"]], len(day_pos)))
            xb, fb, _, ab, present = gather_day_batch(local, day_pos, rows)
            if config.get("availability_safe"):
                cutoffs, present_by_recipient = availability_batch(
                    data, dates, rows, xb, names, device)
                pred = network(xb, fb, ab, present, cutoffs=cutoffs,
                               present_by_recipient=present_by_recipient)
            else:
                pred = network(xb, fb, ab, present)
            pred_np = pred.cpu().numpy()
            for bi, day_row in enumerate(rows):
                for region in range(len(data["states"])):
                    pos = day_pos[day_row, region]
                    if pos >= 0:
                        out[pos] = pred_np[bi, region]
    return out * data["scale"][nodes_np, None] + data["center"][nodes_np, None]


def predictions_frame(data, ids, values):
    records = data["records"].iloc[ids]
    return pd.DataFrame({"state": np.repeat(records.state.to_numpy(), 24), "issued_at": np.repeat(records.issued_at.to_numpy(), 24),
                         "forecast_date": np.repeat(records.forecast_date.to_numpy(), 24), "horizon": np.tile(np.arange(1, 25), len(ids)),
                         "target_at": np.repeat(records.target_start.to_numpy(), 24) + np.tile(np.arange(24), len(ids)) * np.timedelta64(1, "h"),
                         "actual": data["actual"][ids].ravel(), "predicted": values.ravel()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen", "fit", "evaluate", "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/coherent_daily_v7")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT / "src/data/coherent_benchmark_v5.py",
               ROOT / "src/models/stgnn_v7.py", ROOT / "scripts/build_graphs_v7.py",
               ROOT / "src/models/multiscale_stgnn.py",
               ROOT / "src/models/stgnn/grid_aware.py", ROOT / "src/models/stgnn/cuda_training.py",
               ROOT / "src/data/dataset_study.py", ROOT / "scripts/report_coherent_benchmark_v7.py",
               ROOT / "src/evaluation/peak_time.py"]
    load_embeddings()
    prepared = {}
    for dataset in ["brazil", "canada"]:
        print(json.dumps({"dataset": dataset, "stage": "preparing"}), flush=True)
        # REUSED v5 cache: identical builder, identical inputs, byte-identical data.
        cache = ROOT / f"data/processed/coherent_daily_v5/{dataset}"
        data = prepare(ROOT, dataset, cache)
        prepared[dataset] = {"cache": str(cache), "hash": data["arrays_sha256"], "split_sizes": data["split_sizes"]}
        del data; gc.collect()
    graphs_dir = args.output / "graphs"
    if not (graphs_dir / "graphs.json").exists():
        if args.stage != "prepare" and args.stage != "all":
            raise FileNotFoundError("Build the v7 graphs first (prepare stage)")
        from scripts.build_graphs_v7 import build as build_graphs
        build_graphs(graphs_dir)
    graphs = load_graphs(args.output)
    plan = {"protocol": PROTOCOL, "settings": BASE_SETTINGS, "seeds": SEEDS,
            "levels": {k: LEVELS[k] for k in V7_LEVELS},
            "v7_changes": {
                "model": "Two v7 model classes (src/models/stgnn_v7.py): ConfigurableSTGNNv7 (static, sample-wise; v5 architecture + FiLM/h0 fusion, learned end-to-end node embedding, temporal attention) and DynamicSTGNN (day-grouped batches; temporal encoding per region + message passing over regions at forecast time: GCN/GAT/GINE over geo/intertie/resid/learned/identity adjacency).",
                "fixed_not_architecture": "Same inputs for every model (level D + v5 evening-interaction column 27; level B + column 27), same loss (MAE), same training protocol (batch 32 / ~32 region-samples per day-grouped step, epochs 100, early stop 10, Adam, checkpoint by validation raw-MW MAE), same splits/seeds. The v5 cache is reused byte-identical.",
                "controls": "arch_control = base DailyGridAware architecture trained identically (same inputs, MAE loss) — THE bar. v5_arch = v5 winner's architecture retrained identically — the best existing architecture.",
                "graph_representation": "Static variants keep the frozen GAT embedding but change how it conditions the network (FiLM modulation, GRU initial hidden state). Dynamic variants group samples by forecast day and pass messages between regions' temporal states at each timestep. Adjacencies: geo (cache edge_index), intertie (real transmission: NRCan May 2026 Fig.5 capacities for Canada, paper transmission graph for Brazil), resid (train-residual correlations |r|>=0.3, TRAIN only), learned (adaptive, trained end to end), identity (no cross-region edges — the control separating message passing from extra parameters).",
                "matrix": "Stage A screening: 20 configs, Canada D seed 42 (+ Brazil D seed 42 for top 6). Stage B: top 3 by Canada validation MAE + arch_control + v5_arch, levels B/D, seeds 42/123/456, both datasets. Stage B2: ablations of the winner (one variant per component removed), level D, 3 seeds, both datasets. Stage C (only if the bar is not met): ONE second wave combining the best Stage A/B ideas, re-screened and confirmed the same way, recorded in stage_c.json before training.",
                "target": "Beat the architecture control arch_control by >=10 MW on BOTH Canada test periods at level D (see success_criterion); secondary: beat v5_arch on both Canada test periods; Ontario-evening secondary vs arch_control without losing overall vs v5_arch.",
                "v1_v2_v3_v4_v5_v6_reference": "results/coherent_daily_v1, v2, v3, v4, v5, v6, v6_signals (untouched)"},
            "search_space": SCREEN_CONFIGS,
            "screening_rule": f"Stage A: Canada level D, seed 42 only. Finalists = top {N_FINALISTS} configs by Canada validation raw-MW MAE, chosen mechanically from screening.json. Brazil level D seed 42 is computed for the top 6 as a sanity check and reported, not used to override the Canada ranking.",
            "success_criterion": "PRIMARY: one v7 config beats the architecture control arch_control by >=10 MW on BOTH Canada test periods at level D (seed-mean raw-MW MAE), paired 95% CI entirely below zero, and does not lose in Brazil beyond seed noise (not worse than arch_control by more than +3 MW in either Brazil test period at level D). SECONDARY: a v7 config beats v5_arch on BOTH Canada test periods at level D (seed-mean), paired 95% CI entirely below zero, without losing in Brazil beyond +3 MW vs v5_arch. ONTARIO EVENING: a v7 config beats arch_control on Ontario hours 15-19 in at least one Canada test period (seed-mean MAE, level D) WITHOUT losing overall vs v5_arch on that period (overall Canada test MAE, seed-mean, level D, not worse than v5_arch). Judged in report_coherent_benchmark_v7.py from the stage-B test predictions. If no config meets any of these, report the best found with exact margins; do not lower the bar.",
            "baselines": BASELINES,
            "datasets": prepared,
            "graphs": {"file": "results/coherent_daily_v7/graphs/graphs.json",
                       "sha256": hash_file(graphs_dir / "graphs.json"),
                       "summary": {d: {"states": graphs[d]["states"],
                                        "geo_edges": len(graphs[d]["geo"]["edges"]),
                                        "intertie_edges": len(graphs[d]["intertie"]["edges"]),
                                        "resid_edges": len(graphs[d]["resid"]["edges"]),
                                        "resid_threshold": graphs[d]["resid"]["threshold"]}
                                   for d in graphs}},
            "source_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sources},
            "device": args.device,
            "v3_trained_embeddings": {d: {"file": f"results/coherent_daily_v3/embeddings/{d}/trained_embedding.pt", "sha256": s} for d, s in V3_EMBEDDING_SHA.items()},
            "proposed_model": "v7 architecture (see search_space); winner selected by Stage A screening, confirmed in Stage B, justified by Stage B2 ablations",
            "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
            "selection": "Stage A screening on Canada validation only; Stage B validation selection per model/level computed before any test prediction; no test-driven selection",
            "budget": "Stage A 20 single-seed fits; Stage B up to 60 fits; Stage B2 ablations up to ~36 fits. No claim of exhaustive or equal Optuna search",
            "primary_architecture_comparison": "Matched B and D versus B and D, both countries; validation-first selection, then per-region (Ontario) and per-hour (15-19) breakdowns before any test claim",
            "status": "Exploratory matched historical evaluation; new untouched confirmation still required"}
    path = args.output / "plan.json"
    if path.exists():
        validate_frozen_plan(json.loads(path.read_text(encoding="utf-8")), plan)
    else:
        if args.stage in ("screen", "fit", "evaluate"):
            raise FileNotFoundError("Prepare the v7 plan and caches first")
        save_json(plan, path)
        for source in sources:
            shutil.copyfile(source, args.output / f"source_{source.name}")
    if args.stage == "prepare":
        return

    if args.stage in ("screen", "all"):
        screen_dir = args.output / "screening"
        screen_dir.mkdir(parents=True, exist_ok=True)
        data = prepare(ROOT, "canada", Path(prepared["canada"]["cache"]))
        rows = []
        for config in SCREEN_CONFIGS:
            folder = screen_dir / config["name"]
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "fit.json").exists():
                fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
            else:
                print(json.dumps({"stage": "screening", "dataset": "canada", "config": config["name"],
                                  "level": "D", "seed": 42}), flush=True)
                fit = train_one(data, config, "D", 42, folder, args)
                save_json(fit, folder / "fit.json")
            rows.append({"config": config["name"], "canada_D_validation_mae_seed42": fit["validation_mae"],
                         "best_epoch": fit["best_epoch"], "seconds": fit["seconds"]})
            print(json.dumps({"stage": "screen_complete", "config": config["name"],
                              "validation_mae": fit["validation_mae"]}), flush=True)
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
        rows.sort(key=lambda r: r["canada_D_validation_mae_seed42"])
        top6 = [r["config"] for r in rows[:6]]
        del data; gc.collect()
        # Brazil sanity check for the top 6 (reported, not selective).
        data = prepare(ROOT, "brazil", Path(prepared["brazil"]["cache"]))
        by_name = {c["name"]: c for c in SCREEN_CONFIGS}
        for name in top6:
            bfolder = screen_dir / name / "brazil"
            bfolder.mkdir(parents=True, exist_ok=True)
            if (bfolder / "fit.json").exists():
                fit = json.loads((bfolder / "fit.json").read_text(encoding="utf-8"))
            else:
                print(json.dumps({"stage": "screening_brazil", "config": name, "level": "D", "seed": 42}), flush=True)
                fit = train_one(data, by_name[name], "D", 42, bfolder, args)
                save_json(fit, bfolder / "fit.json")
            save_json(fit, screen_dir / name / "brazil_fit.json")
            for row in rows:
                if row["config"] == name:
                    row["brazil_D_validation_mae_seed42"] = fit["validation_mae"]
            print(json.dumps({"stage": "screen_brazil_complete", "config": name,
                              "validation_mae": fit["validation_mae"]}), flush=True)
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
        del data; gc.collect()
        finalists = [r["config"] for r in rows[:N_FINALISTS]]
        save_json({"rows": rows, "finalists": finalists,
                   "rule": f"Top {N_FINALISTS} by Canada level D validation MAE, seed 42, chosen mechanically"},
                  args.output / "screening.json")
        print(json.dumps({"stage": "screening_done", "finalists": finalists}), flush=True)
        if args.stage == "screen":
            return

    if args.stage in ("fit", "all"):
        finalists = json.loads((args.output / "screening.json").read_text(encoding="utf-8"))["finalists"]
        configs = {c["name"]: c for c in SCREEN_CONFIGS}
        configs["arch_control"] = {"name": "arch_control", "model": "base_stgnn", "eve_interact": True}
        models = stage_b_models(finalists)
        for dataset in prepared:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for model, level, seed in stage_b_matrix(models):
                folder = location(args.output, dataset, model, level, seed)
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "fit.json").exists():
                    continue
                print(json.dumps({"dataset": dataset, "model": model, "level": level, "seed": seed,
                                  "stage": "fitting"}), flush=True)
                fit = train_one(data, configs[model], level, seed, folder, args)
                save_json(fit, folder / "fit.json")
                print(json.dumps({"dataset": dataset, "stage": "fit_complete", "model": model, "level": level,
                                  "seed": seed, "validation_mae": fit["validation_mae"]}), flush=True)
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            del data; gc.collect()
    # Refuse any test prediction until the entire declared stage-B fit matrix is complete.
    finalists = json.loads((args.output / "screening.json").read_text(encoding="utf-8"))["finalists"]
    models = stage_b_models(finalists)
    for dataset in prepared:
        if not all((location(args.output, dataset, *entry) / "fit.json").exists()
                   for entry in stage_b_matrix(models)):
            raise ValueError("Training matrix incomplete: no test evaluation permitted")
    configs = {c["name"]: c for c in SCREEN_CONFIGS}
    configs["arch_control"] = {"name": "arch_control", "model": "base_stgnn", "eve_interact": True}
    configs["naive"] = {"name": "naive"}
    selected = {}
    for dataset in prepared:
        selected[dataset] = {}
        for model in models:
            means = {level: float(np.mean([json.loads((location(args.output, dataset, model, level, s) / "fit.json").read_text(encoding="utf-8"))["validation_mae"] for s in SEEDS])) for level in V7_LEVELS}
            selected[dataset][model] = {"selected_level": min(means, key=means.get), "mean_validation_mae": means}
    save_json({"rule": "Lowest mean validation raw-MW MAE across three seeds, B and D only; computed before test predictions",
               "datasets": selected}, args.output / "validation_selection.json")
    if args.stage in ("evaluate", "all"):
        for dataset in prepared:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for model, level, seed in [("naive", "-", 0), *stage_b_matrix(models)]:
                folder = location(args.output, dataset, model, level, seed)
                folder.mkdir(parents=True, exist_ok=True)
                for period, ids in data["splits"].items():
                    if not period.startswith("test"):
                        continue
                    out = folder / f"predictions_{period}.parquet"
                    if out.exists():
                        continue
                    values = predict(data, configs[model], level, seed, folder, ids, args.device)
                    predictions_frame(data, ids, values).to_parquet(out, index=False)
            del data; gc.collect()
        from scripts.report_coherent_benchmark_v7 import report
        report(args.output)


if __name__ == "__main__":
    main()
