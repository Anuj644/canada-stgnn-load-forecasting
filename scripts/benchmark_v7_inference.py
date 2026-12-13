"""Inference latency / throughput / peak-memory benchmark for the v7 model.

Improvement 8 (dev branch only). Measures the day-grouped dynamic model the
way it would be served: one grouped forecast date (all regions) per call,
plus a batched variant. Reports median/p95 latency per grouped date,
region-days per second, parameter count, checkpoint size, and peak memory
(CUDA max allocated on GPU; process RSS delta on CPU). Availability-safe
mode can be benchmarked too -- it costs N encodings per batch, and that cost
should be measured, not assumed.

Requires torch and a trained checkpoint; exits with the honest fallback
message when no checkpoint exists. No numbers are hard-coded anywhere.

    python scripts/benchmark_v7_inference.py --device cuda
    python scripts/benchmark_v7_inference.py --device cuda --availability-safe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="D")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-days", type=int, default=4,
                        help="Grouped dates per call (Canada training used 4)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--availability-safe", action="store_true",
                        help="Benchmark the per-recipient cutoff path")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from src.data.v7_forecast import find_v7_checkpoint, missing_checkpoint_message
    checkpoint = find_v7_checkpoint(ROOT, level=args.level, seed=args.seed)
    if checkpoint is None:
        raise SystemExit(missing_checkpoint_message(ROOT, level=args.level,
                                                    seed=args.seed))
    cache = ROOT / "data/processed/coherent_daily_v5/canada"
    if not (cache / "metadata.json").exists():
        raise SystemExit(f"v5 cache missing: {cache} (build via reproduce workflow)")

    import numpy as np
    import torch
    from scripts.run_coherent_benchmark_v7 import build_model, load_graphs
    from src.data.coherent_benchmark_v5 import load
    from src.models.stgnn_v7 import DEFAULT_CONFIG

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = load(cache)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    config = dict(DEFAULT_CONFIG)
    config.update(saved.get("config", {}))
    config["name"] = "dyn_gcn_intertie"
    load_graphs(ROOT / "results/coherent_daily_v7")
    input_dim = len(saved.get("input_features", [])) or 24
    future_dim = int(saved.get("future_dim", 15))
    network = build_model(config, data, input_dim, future_dim, device)
    network.load_state_dict(saved["state_dict"])
    network.eval()

    n_regions = len(data["states"])
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(args.batch_days, n_regions, 24, input_dim)),
                        dtype=torch.float32, device=device)
    future = torch.zeros(args.batch_days, n_regions, 24, future_dim, device=device)
    anchor = torch.zeros(args.batch_days, n_regions, 24, device=device)
    present = torch.ones(args.batch_days, n_regions, device=device)
    kwargs = {}
    if args.availability_safe:
        from src.data.availability import issue_times_utc, source_cutoffs
        from src.data.regional_timezones import TIMEZONES
        cutoffs = source_cutoffs(
            issue_times_utc("2025-06-15", data["states"], TIMEZONES),
            history_hours=24)
        kwargs = {"cutoffs": torch.as_tensor(
            np.repeat(cutoffs[None], args.batch_days, axis=0), device=device),
            "present_by_recipient": torch.ones(
                args.batch_days, n_regions, n_regions, device=device)}

    def run_once():
        with torch.inference_mode():
            return network(x, future, anchor, present, **kwargs)

    rss_before = _rss_mb()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(args.warmup):
        run_once()
    if device == "cuda":
        torch.cuda.synchronize()
    latencies = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        run_once()
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)

    median_s = statistics.median(latencies)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "device": device,
        "availability_safe": bool(args.availability_safe),
        "batch_days": args.batch_days,
        "regions": n_regions,
        "warmup": args.warmup, "repeats": args.repeats,
        "trainable_parameters": sum(p.numel() for p in network.parameters()
                                    if p.requires_grad),
        "latency_ms_per_call_median": median_s * 1000,
        "latency_ms_per_call_p95": float(np.percentile(latencies, 95) * 1000),
        "latency_ms_per_grouped_date": median_s * 1000 / args.batch_days,
        "region_days_per_second": args.batch_days * n_regions / median_s,
        "peak_cuda_memory_mb": (torch.cuda.max_memory_allocated() / 1e6
                                if device == "cuda" else None),
        "process_peak_rss_mb": _rss_mb(),
        "rss_before_mb": rss_before,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
