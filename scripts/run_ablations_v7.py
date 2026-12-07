"""Stage B2 ablations for the v7 winner (run AFTER Stage B evaluation).

Picks the winner mechanically: the Stage-B finalist with the lowest mean
Canada test MAE across test2024+test2025 at level D (two_by_two.json). Then,
for every component in the winner's config that differs from the v5_arch
default, trains ONE variant with that component removed/reset, level D,
seeds 42/123/456, both datasets, and compares each variant against the
winner on the test periods (seed-mean MAE + paired 95% CI).

A component earns its place only if removing it makes Canada test MAE worse
by a measured margin. Any component without a measured contribution is
dropped from the final solution. If the winner is a control (arch_control /
v5_arch), there is nothing to ablate and the script records that.

Writes results/coherent_daily_v7/ablation/ablation_plan.json BEFORE training
(the frozen variant list + rule), then ablation/ablation_table.csv and
ablation_table.json. The main v1-v6 results are untouched; the winner's own
predictions are READ from the Stage-B tree, never retrained.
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

import numpy as np
import pandas as pd
import torch

from scripts.run_coherent_benchmark_v7 import (
    SEEDS, prepare, load_embeddings, load_graphs, train_one, predict,
    predictions_frame)
from scripts.report_coherent_benchmark_v7 import (
    metrics, paired_comparison, averaged_errors)

# v5_arch defaults: a component is "present" in the winner iff it differs.
DEFAULTS = {"graph_mode": "static", "mp_adj": "geo", "dilations": [1, 2, 4],
            "embedding_source": "frozen", "fusion": "early", "attention": False,
            "graph": "frozen", "mp_layer": "gcn"}


def ablation_variants(winner_config):
    """One variant per differing component: (variant_name, reset_dict, what)."""
    variants = []
    w = winner_config
    if w.get("graph_mode") == "dynamic":
        variants.append((f"abl_{w['name']}_no_mp", {"graph_mode": "static"},
                         "Remove message passing entirely (static v5 architecture)"))
        if w.get("mp_adj", "geo") != "identity":
            variants.append((f"abl_{w['name']}_identity_graph",
                             {"mp_adj": "identity"},
                             "Message passing with identity adjacency (extra MP parameters, no cross-region flow)"))
        if w.get("mp_layer", "gcn") != "gcn":
            variants.append((f"abl_{w['name']}_gcn_layer", {"mp_layer": "gcn"},
                             "Layer choice: GCN instead of " + w.get("mp_layer", "")))
    if list(w.get("dilations", [1, 2, 4])) != [1, 2, 4]:
        variants.append((f"abl_{w['name']}_dil124", {"dilations": [1, 2, 4]},
                         "Reset dilations to [1,2,4]"))
    if w.get("embedding_source", "frozen") != "frozen":
        variants.append((f"abl_{w['name']}_frozen_enc", {"embedding_source": "frozen"},
                         "Reset encoder embedding to the frozen random GAT embedding"))
    if w.get("fusion", "early") != "early":
        variants.append((f"abl_{w['name']}_early_fusion", {"fusion": "early"},
                         "Reset fusion to early concatenation"))
    if w.get("attention", False) is True:
        variants.append((f"abl_{w['name']}_no_attn", {"attention": False},
                         "Remove temporal attention"))
    if w.get("graph", "frozen") != "frozen":
        variants.append((f"abl_{w['name']}_frozen_graph", {"graph": "frozen"},
                         "Restore the frozen graph embedding"))
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/coherent_daily_v7")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.results / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    two = json.loads((args.results / "two_by_two.json").read_text(encoding="utf-8"))
    winner = two["best_candidate"]
    plan = json.loads((args.results / "plan.json").read_text(encoding="utf-8"))
    configs = {c["name"]: c for c in plan["search_space"]}
    configs["arch_control"] = {"name": "arch_control", "model": "base_stgnn", "eve_interact": True}
    load_embeddings()
    load_graphs(args.results)
    run_args = SimpleNamespace(device=args.device)
    if winner in ("arch_control", "v5_arch"):
        record = {"winner": winner, "rule": two["rule"],
                  "variants": [],
                  "note": "Winner is a control architecture; there are no v7 components to ablate."}
        (out / "ablation_plan.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        (out / "ablation_table.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2))
        return
    winner_config = configs[winner]
    variants = ablation_variants(winner_config)
    record = {"winner": winner, "winner_config": winner_config,
              "rule": "One variant per component that differs from the v5_arch default; level D, seeds 42/123/456, both datasets; each variant compared to the winner on test periods (seed-mean MAE + paired 95% CI). A component earns its place only if removing it worsens Canada test MAE.",
              "variants": [{"name": n, "reset": r, "what": w} for n, r, w in variants]}
    (out / "ablation_plan.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    prepared = {d: plan["datasets"][d] for d in plan["datasets"]}
    rows = []
    for name, reset, what in variants:
        variant_config = dict(winner_config)
        variant_config.update(reset)
        variant_config["name"] = name
        for dataset in prepared:
            data = prepare(ROOT, dataset, Path(prepared[dataset]["cache"]))
            for seed in SEEDS:
                folder = out / dataset / name / "D" / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if not (folder / "fit.json").exists():
                    print(json.dumps({"dataset": dataset, "variant": name, "seed": seed,
                                      "stage": "ablation_fitting"}), flush=True)
                    fit = train_one(data, variant_config, "D", seed, folder, run_args)
                    (folder / "fit.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")
                    print(json.dumps({"dataset": dataset, "variant": name, "seed": seed,
                                      "validation_mae": fit["validation_mae"]}), flush=True)
                    gc.collect()
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                for period, ids in data["splits"].items():
                    if not period.startswith("test"):
                        continue
                    pfile = folder / f"predictions_{period}.parquet"
                    if not pfile.exists():
                        values = predict(data, variant_config, "D", seed, folder, ids, args.device)
                        predictions_frame(data, ids, values).to_parquet(pfile, index=False)
            del data; gc.collect()
    # Compare each variant against the winner on the test periods.
    for name, reset, what in variants:
        for dataset in prepared:
            for period in ["test2024", "test2025"] if dataset == "canada" else ["test2019", "test2020"]:
                def frames(model, folder_base):
                    fs = []
                    for seed in SEEDS:
                        p = folder_base / model / "D" / f"seed_{seed}" / f"predictions_{period}.parquet"
                        fs.append(pd.read_parquet(p).sort_values(
                            ["forecast_date", "state", "horizon"]).reset_index(drop=True))
                    return fs
                cand = frames(name, out / dataset)
                ref = frames(winner, args.results / dataset)
                comp = paired_comparison(averaged_errors(cand), averaged_errors(ref))
                cand_mae = float(np.mean([metrics(f.actual.to_numpy(), f.predicted.to_numpy())["mae"] for f in cand]))
                ref_mae = float(np.mean([metrics(f.actual.to_numpy(), f.predicted.to_numpy())["mae"] for f in ref]))
                rows.append({"variant": name, "removes": what, "dataset": dataset, "period": period,
                             "winner_mae": ref_mae, "variant_mae": cand_mae,
                             "variant_minus_winner_mw": cand_mae - ref_mae,
                             "paired_difference_mw": comp["difference_mw"],
                             "paired_ci_95": [comp["lower_95"], comp["upper_95"]],
                             "component_earns_place": bool(comp["lower_95"] > 0)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "ablation_table.csv", index=False)
    (out / "ablation_table.json").write_text(json.dumps(
        {"winner": winner, "rows": rows}, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
