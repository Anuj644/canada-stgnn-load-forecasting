"""Run the protocol-v4 brute-force STGNN sweep; preserve v1, v2, v3 and older experiments.

v4 = v2 features/settings/matrix discipline, with ONE parameterized STGNN
(src/models/stgnn_v4.py) swept over temporal / anchor / input / head / training
axes, plus the base_stgnn retrained in v4 as the matched reference.

STAGED PROTOCOL (predeclared in plan.json before any training):
- Stage A screening: every config below on Canada level D, seed 42 only, plus
  Brazil level D seed 42 for the top 6 (sanity check, reported not selective).
  Finalists = top 4 by Canada validation MAE, chosen mechanically.
- Stage B confirmation: finalists + base_stgnn, levels B and D, seeds
  42/123/456, both datasets. Validation selection computed BEFORE any test
  prediction; test numbers only for stage-B finalists.

SUCCESS CRITERION (predeclared, judged in report_coherent_benchmark_v4.py):
one v4 config beats the v4-retrained base_stgnn by >=10 MW on BOTH Canada test
periods at level D (seed-mean), paired 95% CI entirely below zero, and does not
lose in Brazil beyond seed noise (not worse than base by more than +3 MW in
either Brazil test period). If no config meets it, the best found is reported
with exact margins; the bar is not lowered after seeing results.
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

from src.data.coherent_benchmark_v4 import PROTOCOL, LEVELS, prepare, inputs, hash_file
from src.models.stgnn_v4 import create_model_v4, DEFAULT_CONFIG
from src.models.multiscale_stgnn import DailyGridAware
from src.models.stgnn.cuda_training import CapturedSequenceStep, TensorPreservingPlateau
from src.models.checkpoint_io import save_checkpoint, save_json, atomic_bytes
from src.evaluation.experiment_plan import validate_frozen_plan

SEEDS = [42, 123, 456]
V4_LEVELS = ["B", "D"]
BASE_SETTINGS = {"batch_size": 32, "epochs": 100, "early_stopping": 10,
                 "scheduler_factor": .1, "scheduler_patience": 5,
                 "optimizer": "Adam", "loss": "MSE on per-region standardized demand",
                 "checkpoint": "raw-MW validation MAE"}
BASE_LR = 2.11e-4
BASE_WD = 3.62e-5

# --- Stage A screening configs. All start from the v2 multiscale setup and
# change one axis (or one predeclared combination). Training params come from
# each config; anything not listed falls back to DEFAULT_CONFIG. ---
def _cfg(name, **over):
    c = dict(DEFAULT_CONFIG)
    c.update(over)
    c["name"] = name
    return c

SCREEN_CONFIGS = [
    _cfg("v2_repro"),
    _cfg("blocks_head", head="blocks"),
    _cfg("weekly_blend", anchor_mode="blend"),
    _cfg("weekly_lag", weekly_lag=True),
    _cfg("weekly_all", anchor_mode="blend", weekly_lag=True),
    _cfg("roll_stats", roll_stats=True),
    _cfg("attention", attention=True),
    _cfg("gru2", gru_layers=2),
    _cfg("wide", gru_hidden=256, width=128),
    _cfg("dil1248", dilations=[1, 2, 4, 8]),
    _cfg("dil136", dilations=[1, 3, 6]),
    _cfg("kernel5", kernel=5),
    _cfg("mae_loss", loss="mae"),
    _cfg("smoothl1", loss="smoothl1"),
    _cfg("lr5e4", lr=5e-4),
    _cfg("dropout01", dropout=0.1),
    _cfg("no_graph", graph="none"),
    _cfg("blocks_weekly", head="blocks", anchor_mode="blend", weekly_lag=True),
    _cfg("blocks_attn_weekly", head="blocks", attention=True, anchor_mode="blend", weekly_lag=True),
    _cfg("gru2_blocks", gru_layers=2, head="blocks"),
]
N_FINALISTS = 4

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
}


def stage_b_matrix(finalists):
    entries = []
    for name in finalists:
        entries += [(name, level, s) for level in V4_LEVELS for s in SEEDS]
    entries += [("base_stgnn", level, s) for level in V4_LEVELS for s in SEEDS]
    return entries


def location(output, dataset, model, level, seed):
    return output / dataset / model / level / f"seed_{seed}"


def config_columns(data, level, config):
    """Column selection for one config: v2 level columns + optional v4 extras."""
    x, future, names = inputs(data, level)
    extra_names = []
    cols = []
    if config.get("weekly_lag"):
        cols += [23, 24]
        extra_names += ["weekly_lag_demand", "weekly_lag_observed"]
    if config.get("roll_stats"):
        cols += [25, 26]
        extra_names += ["rolling_mean_demand", "rolling_std_demand"]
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


def loss_value(prediction, target, mask, kind):
    diff = prediction - target
    if kind == "mae":
        return (diff.abs() * mask[:, None]).sum() / (mask.sum() * 24)
    if kind == "smoothl1":
        return (F.smooth_l1_loss(prediction, target, reduction="none") * mask[:, None]).sum() / (mask.sum() * 24)
    return (diff.square() * mask[:, None]).sum() / (mask.sum() * 24)


def train_neural(data, config, level, seed, path, args):
    """Train one config (or the base) on one dataset/level/seed. Returns fit.json dict."""
    torch.manual_seed(seed)
    name = config["name"]
    is_base = name == "base_stgnn"
    tensors, names = tensor_inputs(data, level, config, args.device)
    x, future, y, anchor, anchor_w, nodes = tensors
    if is_base:
        model = DailyGridAware(data, x.shape[-1], future.shape[-1]).to(args.device)
        lr, wd, loss_kind = BASE_LR, BASE_WD, "mse"
        captured = args.device == "cuda"
    else:
        model = create_model_v4(config, data, x.shape[-1], future.shape[-1]).to(args.device)
        lr, wd, loss_kind = config["lr"], config["weight_decay"], config["loss"]
        # Dropout inside a captured CUDA graph replays the same mask every
        # replay; dropout configs therefore train eagerly.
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
        return loss_value(prediction, y[ids], mask, loss_kind)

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
                          dilations=config["dilations"], kernel=config["kernel"],
                          attention=config["attention"], anchor_mode=config["anchor_mode"],
                          head=config["head"], dropout=config["dropout"], graph=config["graph"],
                          weekly_lag=config["weekly_lag"], roll_stats=config["roll_stats"])
    return {"model": name, "level": level, "seed": seed, "best_epoch": best_epoch, "epochs": len(history),
            "validation_mae": best, "input_features": names, "future_calendar": future.shape[-1] > 0,
            "parameters": parameters, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds": time.monotonic() - started}


def predict(data, config, level, seed, path, ids, device):
    if config["name"] == "naive":
        return data["anchor"][ids]
    tensors, _ = tensor_inputs(data, level, config, device)
    x, future, _, anchor, anchor_w, nodes = tensors
    if config["name"] == "base_stgnn":
        network = DailyGridAware(data, x.shape[-1], future.shape[-1]).to(device)
    else:
        network = create_model_v4(config, data, x.shape[-1], future.shape[-1]).to(device)
    saved = torch.load(path / "best.pt", map_location=device, weights_only=False)
    network.load_state_dict(saved["state_dict"]); network.eval()
    values = []
    with torch.inference_mode():
        for offset in range(0, len(ids), 256):
            idx = ids[offset:offset + 256]
            if config["name"] == "base_stgnn":
                values.append(network(x[idx], nodes[idx], future[idx], anchor[idx]).cpu().numpy())
            else:
                values.append(network(x[idx], nodes[idx], future[idx], anchor[idx], anchor_w[idx]).cpu().numpy())
    p = np.concatenate(values)
    nodes_np = data["nodes"][ids]
    return p * data["scale"][nodes_np, None] + data["center"][nodes_np, None]


def predictions_frame(data, ids, values):
    records = data["records"].iloc[ids]
    return pd.DataFrame({"state": np.repeat(records.state.to_numpy(), 24), "issued_at": np.repeat(records.issued_at.to_numpy(), 24),
                         "forecast_date": np.repeat(records.forecast_date.to_numpy(), 24), "horizon": np.tile(np.arange(1, 25), len(ids)),
                         "target_at": np.repeat(records.target_start.to_numpy(), 24) + np.tile(np.arange(24), len(ids)) * np.timedelta64(1, "h"),
                         "actual": data["actual"][ids].ravel(), "predicted": values.ravel()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen", "fit", "evaluate", "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/coherent_daily_v4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT / "src/data/coherent_benchmark_v4.py",
               ROOT / "src/models/stgnn_v4.py", ROOT / "src/models/multiscale_stgnn.py",
               ROOT / "src/models/stgnn/grid_aware.py", ROOT / "src/models/stgnn/cuda_training.py",
               ROOT / "src/data/dataset_study.py", ROOT / "scripts/report_coherent_benchmark_v4.py",
               ROOT / "src/evaluation/peak_time.py"]
    prepared = {}
    for dataset in ["brazil", "canada"]:
        print(json.dumps({"dataset": dataset, "stage": "preparing"}), flush=True)
        cache = ROOT / f"data/processed/coherent_daily_v4/{dataset}"
        data = prepare(ROOT, dataset, cache)
        prepared[dataset] = {"cache": str(cache), "hash": data["arrays_sha256"], "split_sizes": data["split_sizes"]}
        del data; gc.collect()
    plan = {"protocol": PROTOCOL, "settings": BASE_SETTINGS, "seeds": SEEDS,
            "levels": {k: LEVELS[k] for k in V4_LEVELS},
            "v4_changes": {
                "model": "One parameterized STGNN (src/models/stgnn_v4.py) modifying the v2 MultiScaleTemporalSTGNN: frozen graph embedding, dilated branches, gated fusion, GRU, daily-naive anchor + correction head. Switches: dilations, kernel, GRU depth/width, temporal attention, anchor daily vs daily+weekly blend, weekly-lag inputs, rolling history stats, shared vs per-block heads, dropout, graph frozen vs none, lr/wd/loss.",
                "features": "v2 calendar kept (15 values). Weekly context appended (dynamic cols 23-26): same-hour-last-week demand + mask, rolling history mean/std; weekly anchor array with daily-anchor fallback. Sample eligibility identical to v2.",
                "matrix": "Stage A screening: 20 configs, Canada D seed 42 (+ Brazil D seed 42 for top 6). Stage B: top 4 by Canada validation MAE + base_stgnn retrained in v4, levels B/D, seeds 42/123/456, both datasets.",
                "target": "Beat the v4-retrained base_stgnn by >=10 MW on both Canada test periods at level D (see success_criterion).",
                "v1_v2_v3_reference": "results/coherent_daily_v1, v2, v3 (untouched)"},
            "search_space": SCREEN_CONFIGS,
            "screening_rule": f"Stage A: Canada level D, seed 42 only. Finalists = top {N_FINALISTS} configs by Canada validation raw-MW MAE, chosen mechanically from screening.json. Brazil level D seed 42 is computed for the top 6 as a sanity check and reported, not used to override the Canada ranking.",
            "success_criterion": "One v4 config beats the v4-retrained base_stgnn by >=10 MW on BOTH Canada test periods at level D (seed-mean raw-MW MAE), paired 95% CI entirely below zero, and does not lose in Brazil beyond seed noise (not worse than base by more than +3 MW in either Brazil test period at level D). Judged in report_coherent_benchmark_v4.py from the stage-B test predictions. If no config meets it, report the best found with exact margins; do not lower the bar.",
            "baselines": BASELINES,
            "datasets": prepared, "source_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sources},
            "device": args.device,
            "proposed_model": "Parameterized STGNN v4 (see search_space); winner selected by Stage A screening, confirmed in Stage B",
            "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None},
            "controls": "base_stgnn retrained in v4 on identical cache/levels/seeds; not another primary model family",
            "selection": "Stage A screening on Canada validation only; Stage B validation selection per model/level computed before any test prediction; no test-driven selection",
            "budget": "Stage A ~20 single-seed fits; Stage B 60 fits. No claim of exhaustive or equal Optuna search",
            "primary_architecture_comparison": "Matched B and D versus B and D, both countries; validation-first selection, then per-region (Ontario) and per-hour (15-19) breakdowns before any test claim",
            "status": "Exploratory matched historical evaluation; new untouched confirmation still required"}
    path = args.output / "plan.json"
    if path.exists():
        validate_frozen_plan(json.loads(path.read_text(encoding="utf-8")), plan)
    else:
        if args.stage in ("screen", "fit", "evaluate"):
            raise FileNotFoundError("Prepare the v4 plan and caches first")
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
                fit = train_neural(data, config, "D", 42, folder, args)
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
            # Fresh subfolder: the Canada fit in screening/<name>/ already has a
            # latest.pt there, and train_neural resumes from it. Reusing that
            # folder would warm-start the Brazil fit from Canada-trained
            # weights instead of training fresh.
            bfolder = screen_dir / name / "brazil"
            bfolder.mkdir(parents=True, exist_ok=True)
            if (bfolder / "fit.json").exists():
                fit = json.loads((bfolder / "fit.json").read_text(encoding="utf-8"))
            else:
                print(json.dumps({"stage": "screening_brazil", "config": name, "level": "D", "seed": 42}), flush=True)
                fit = train_neural(data, by_name[name], "D", 42, bfolder, args)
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
        configs["base_stgnn"] = {"name": "base_stgnn"}
        for dataset in prepared:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for model, level, seed in stage_b_matrix(finalists):
                folder = location(args.output, dataset, model, level, seed)
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "fit.json").exists():
                    continue
                print(json.dumps({"dataset": dataset, "model": model, "level": level, "seed": seed,
                                  "stage": "fitting"}), flush=True)
                fit = train_neural(data, configs[model], level, seed, folder, args)
                save_json(fit, folder / "fit.json")
                print(json.dumps({"dataset": dataset, "stage": "fit_complete", "model": model, "level": level,
                                  "seed": seed, "validation_mae": fit["validation_mae"]}), flush=True)
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            del data; gc.collect()
    # Refuse any test prediction until the entire declared stage-B fit matrix is complete.
    finalists = json.loads((args.output / "screening.json").read_text(encoding="utf-8"))["finalists"]
    for dataset in prepared:
        if not all((location(args.output, dataset, *entry) / "fit.json").exists()
                   for entry in stage_b_matrix(finalists)):
            raise ValueError("Training matrix incomplete: no test evaluation permitted")
    configs = {c["name"]: c for c in SCREEN_CONFIGS}
    configs["base_stgnn"] = {"name": "base_stgnn"}
    configs["naive"] = {"name": "naive"}
    selected = {}
    for dataset in prepared:
        selected[dataset] = {}
        for model in list(finalists) + ["base_stgnn"]:
            means = {level: float(np.mean([json.loads((location(args.output, dataset, model, level, s) / "fit.json").read_text(encoding="utf-8"))["validation_mae"] for s in SEEDS])) for level in V4_LEVELS}
            selected[dataset][model] = {"selected_level": min(means, key=means.get), "mean_validation_mae": means}
    save_json({"rule": "Lowest mean validation raw-MW MAE across three seeds, B and D only; computed before test predictions",
               "datasets": selected}, args.output / "validation_selection.json")
    if args.stage in ("evaluate", "all"):
        for dataset in prepared:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for model, level, seed in [("naive", "-", 0), *stage_b_matrix(finalists)]:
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
        from scripts.report_coherent_benchmark_v4 import report
        report(args.output)


if __name__ == "__main__":
    main()
