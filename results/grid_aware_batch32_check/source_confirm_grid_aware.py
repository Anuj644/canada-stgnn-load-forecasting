"""Train with validation-only selection, then evaluate a frozen repeated-seed plan.

fit never uses test labels for selection. evaluate loads frozen best checkpoints and does not
update weights, hyperparameters, or blending weights. Original pilot is preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_grid_aware import (
    GridAware, HORIZONS, ResidualAdapter, SPLITS, device_data, issue_indices,
    load_data, make_batch, score,
)

MODELS = ["grid_aware_lstm", "grid_aware_gru", "residual_identity", "residual_grid"]


def sample_batch(arrays, issues, nodes):
    history = issues[:, None] - torch.arange(23, -1, -1, device=issues.device)
    targets = issues[:, None] + torch.as_tensor(HORIZONS, device=issues.device)[None]
    return (arrays["dynamic"][history, nodes[:, None]],
            arrays["demand"][targets, nodes[:, None]])


def model_and_scalers(name, data, device):
    if name.startswith("grid_aware"):
        model = GridAware(data, backbone=name.removeprefix("grid_aware_"))
        return model.to(device), data["target_center"], data["target_scale"]
    graph = data["adjacency"] if name == "residual_grid" else np.eye(len(data["states"]))
    model = ResidualAdapter(graph).to(device)
    center = torch.tensor(data["center"], device=device, dtype=torch.float32)[None, :, None]
    scale = torch.tensor(data["scale"], device=device, dtype=torch.float32)[None, :, None]
    return model, center, scale


def validation(model, name, data, arrays, center, scale, device):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    squared, absolute, count = torch.zeros(3, device=device), torch.zeros(3, device=device), 0
    with torch.inference_mode():
        for offset in range(0, len(data["splits"]["validation"]), 64):
            idx = data["splits"]["validation"][offset:offset + 64]
            batch = make_batch(arrays, idx)
            target = (batch["actual"] - center) / scale
            pred = model(batch)
            loss = (nn.functional.mse_loss(pred, target, reduction="sum") if name.startswith("grid_aware")
                    else nn.functional.smooth_l1_loss(pred, target, beta=0.25, reduction="sum"))
            error = pred * scale + center - batch["actual"]
            absolute += error.abs().sum((0, 1))
            squared += error.square().sum((0, 1))
            count += error.shape[0] * error.shape[1]
            loss_sum += loss
    return (float(loss_sum.item() / (count * 3)), (absolute / count).cpu().tolist(),
            (squared / count).sqrt().cpu().tolist())


def train(name, seed, data, arrays, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, center, scale = model_and_scalers(name, data, args.device)
    recurrent = name.startswith("grid_aware")
    lr, wd = ((1.19e-4, 3.21e-6) if name.endswith("lstm") else (2.11e-4, 3.62e-5)) if recurrent else (1e-3, 0.01)
    optimizer_class = torch.optim.Adam if recurrent else torch.optim.AdamW
    optimizer = optimizer_class(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=5)
    key = f"{name}_{seed}"
    latest, best_path = args.output / f"{key}_latest.pt", args.output / f"{key}_best.pt"
    history, first_epoch, best, best_epoch = [], 0, float("inf"), -1
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f"Existing {latest}; use --resume to continue the same frozen plan")
        saved = torch.load(latest, map_location=args.device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, first_epoch = saved["history"], saved["epoch"] + 1
        best, best_epoch = saved["best"], saved["best_epoch"]
        torch.set_rng_state(saved["rng_cpu"].cpu())
        if args.device == "cuda":
            torch.cuda.set_rng_state(saved["rng_cuda"].cpu())
    train_issues = torch.as_tensor(data["splits"]["train"], device=args.device)
    states = len(data["states"])
    started = time.time()
    for epoch in range(first_epoch, args.epochs):
        if first_epoch and first_epoch - 1 - best_epoch >= args.patience:
            break
        model.train()
        loss_sum = torch.zeros((), device=args.device)
        count = 0
        if recurrent:
            order = torch.randperm(len(train_issues) * states, device=args.device)
            step_size = args.sample_batch
        else:
            order = torch.randperm(len(train_issues), device=args.device)
            step_size = args.residual_batch_times
        epoch_started = time.time()
        for offset in range(0, len(order), step_size):
            chosen = order[offset:offset + step_size]
            if recurrent:
                issues, nodes = train_issues[chosen // states], chosen % states
                seq, actual = sample_batch(arrays, issues, nodes)
                target = (actual - center) / scale
                pred = model.forward_samples(seq, nodes)
                loss = nn.functional.mse_loss(pred, target)
            else:
                batch = make_batch(arrays, train_issues[chosen])
                target = (batch["actual"] - center) / scale
                pred = model(batch)
                loss = nn.functional.smooth_l1_loss(pred, target, beta=0.25)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * target.numel()
            count += target.numel()
            if offset and offset // step_size % 4000 == 0:
                print(json.dumps({"model": name, "seed": seed, "epoch": epoch + 1,
                                  "progress": round(offset / len(order), 3)}), flush=True)
        val_loss, val_mae, val_rmse = validation(model, name, data, arrays, center, scale, args.device)
        scheduler.step(val_loss)
        row = {"epoch": epoch + 1, "train_loss": float(loss_sum.item() / count),
               "validation_loss": val_loss, "validation_mae_1_6_24": val_mae,
               "validation_rmse_1_6_24": val_rmse,
               "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": time.time() - epoch_started}
        history.append(row)
        improved = val_loss < best
        if improved:
            best, best_epoch = val_loss, epoch
            torch.save({"state_dict": model.state_dict(), "model": name, "seed": seed,
                        "best_epoch": best_epoch + 1, "validation_loss": best,
                        "validation_mae_1_6_24": val_mae,
                        "scalers": {k: np.asarray(data[k]).tolist() for k in
                         ["center", "scale", "feature_center", "feature_scale", "target_center", "target_scale"]},
                        "states": data["states"], "features": data["features"]}, best_path)
        torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history, "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if args.device == "cuda" else None}, latest)
        (args.output / f"{key}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps({"model": name, "seed": seed, **row, "best_epoch": best_epoch + 1}), flush=True)
        if epoch - best_epoch >= args.patience:
            break
    return {"model": name, "seed": seed, "epochs": len(history), "best_epoch": best_epoch + 1,
            "best_validation_loss": best, "session_seconds": time.time() - started}


def evaluate(name, seed, data, arrays, args):
    torch.manual_seed(seed)
    model, center, scale = model_and_scalers(name, data, args.device)
    key = f"{name}_{seed}"
    saved = torch.load(args.output / f"{key}_best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    rows = []
    periods = {"test2019": data["splits"]["test"]}
    if args.include_2020:
        periods["test2020"] = issue_indices(data["index"], "2020-01-01", "2021-01-01")
    for period, indices in periods.items():
        path = args.output / period / f"predictions_{key}.parquet"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        frames = []
        with torch.inference_mode():
            for offset in range(0, len(indices), 64):
                issues = indices[offset:offset + 64]
                batch = make_batch(arrays, issues)
                pred = (model(batch) * scale + center).cpu().numpy()
                actual = batch["actual"].cpu().numpy()
                for h, horizon in enumerate(HORIZONS):
                    frames.append(pd.DataFrame({
                        "issued_at": np.repeat(data["index"][issues].to_numpy(), len(data["states"])),
                        "state": np.tile(data["states"], len(issues)), "horizon": int(horizon),
                        "actual": actual[:, :, h].ravel(), "predicted": pred[:, :, h].ravel()}))
        frame = pd.concat(frames, ignore_index=True)
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path, index=False)
        rows.append({"period": period, "model": name, "seed": seed,
                     "best_epoch": saved["best_epoch"],
                     "metrics": {str(h): score(g.actual.to_numpy(), g.predicted.to_numpy())
                                 for h, g in frame.groupby("horizon")}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/external/grid_aware")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--sample-batch", type=int, default=32)
    parser.add_argument("--residual-batch-times", type=int, default=32)
    parser.add_argument("--include-2020", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = load_data(args.data)
    arrays = device_data(data, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "plan.json"
    if args.stage == "fit":
        plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ["resume", "stage"]}
        plan.update({"selection": "training objective on Jan-Jun 2019 only; no test evaluation during fit",
                     "data_md5": "f5003d072297deea746f63ff59ed4e47", "splits": SPLITS,
                     "information_difference": "Residual uses seven days of direct lags and known target calendar; paper baseline uses 24h history.",
                     "environment": {"torch": torch.__version__, "python": sys.version,
                                     "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None}})
        if plan_path.exists():
            prior = json.loads(plan_path.read_text(encoding="utf-8"))
            if prior != plan:
                raise ValueError("Resume must use the identical frozen plan")
        else:
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
            for source in [Path(__file__), ROOT / "scripts/benchmark_grid_aware.py", ROOT / "src/models/stgnn/residual.py"]:
                shutil.copyfile(source, args.output / f"source_{source.name}")
        results = []
        for seed in args.seeds:
            for name in args.models:
                results.append(train(name, seed, data, arrays, args))
                (args.output / "fit_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        if (args.output / "evaluation.json").exists():
            raise FileExistsError("Evaluation already exists")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if args.models != plan["models"] or args.seeds != plan["seeds"]:
            raise ValueError("Evaluate every model and seed in the frozen plan")
        results = []
        for seed in args.seeds:
            for name in args.models:
                results.extend(evaluate(name, seed, data, arrays, args))
        (args.output / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
