"""Offline/online parity check for dashboard v7 serving (improvement 7).

Builds one day-grouped request from the frozen archive observations, runs it
through the dashboard serving assembly and through the offline
predict_dynamic path, and fails if they differ beyond float tolerance.
Also verifies the dashboard calendar encoding matches the v5 builder's.

Requires a trained v7 checkpoint and the v5 cache; exits with the honest
fallback message when either is absent. Dev branch only.

    python scripts/check_dashboard_parity.py --date 2025-06-15 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2025-06-15")
    parser.add_argument("--level", default="D")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from src.data.v7_forecast import (
        encode_calendar_v5, find_v7_checkpoint, missing_checkpoint_message,
        parity_check)
    if find_v7_checkpoint(ROOT, level=args.level, seed=args.seed) is None:
        raise SystemExit(missing_checkpoint_message(ROOT, level=args.level,
                                                    seed=args.seed))
    cache = ROOT / "data/processed/coherent_daily_v5/canada"
    if not (cache / "metadata.json").exists():
        raise SystemExit(f"v5 cache missing: {cache} (build via reproduce workflow)")

    import pandas as pd
    import torch
    from src.data.benchmark_forecast import request_observations
    from src.data.coherent_benchmark_v5 import encode_calendar, load

    # Calendar encoding parity: dashboard copy vs builder original.
    times = pd.date_range("2025-06-14", periods=48, freq="h")
    holidays = {pd.Timestamp("2025-07-01").date()}
    import numpy as np
    diff = np.abs(encode_calendar_v5(times, "America/Toronto", holidays)
                  - encode_calendar(times, "America/Toronto", holidays)).max()
    if diff > 0:
        raise SystemExit(f"Calendar encoding mismatch: max diff {diff}")

    data = load(cache)
    demand_by_state, weather_by_state, holidays_by_state = {}, {}, {}
    for state in data["states"]:
        demand, weather, holidays, _, _ = request_observations(
            ROOT, state, args.date, use_api=False)
        demand_by_state[state] = demand
        weather_by_state[state] = weather
        holidays_by_state[state] = holidays
    report = parity_check(
        ROOT, data, args.date, demand_by_state, weather_by_state,
        holidays_by_state, level=args.level, seed=args.seed,
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(json.dumps(report, indent=2))
    if not report["parity_ok"]:
        raise SystemExit("PARITY FAILED: dashboard serving differs from offline path")


if __name__ == "__main__":
    main()
