"""Standalone stage-1 encoder pretraining for protocol v3 (test/launch helper).

Runs pretrain_encoder() from scripts/run_coherent_benchmark_v3.py for one or
both datasets. The full detached run (launch_v3_breakaway.py) calls the same
function internally; this script is only for verifying stage 1 works before
launching the 36-fit matrix.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.run_coherent_benchmark_v3 import pretrain_encoder
from src.data.coherent_benchmark_v3 import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=["brazil", "canada"],
                        default=["brazil", "canada"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/coherent_daily_v3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)

    class RunArgs:
        device = args.device

    for dataset in args.dataset:
        cache = ROOT / f"data/processed/coherent_daily_v3/{dataset}"
        print(json.dumps({"dataset": dataset, "stage": "preparing"}), flush=True)
        data = prepare(ROOT, dataset, cache)
        embedding = pretrain_encoder(data, dataset, args.output, RunArgs())
        print(json.dumps({"dataset": dataset, "stage": "stage1_done",
                          "embedding_shape": list(embedding.shape),
                          "embedding_mean": float(embedding.mean()),
                          "embedding_std": float(embedding.std())}), flush=True)


if __name__ == "__main__":
    main()
