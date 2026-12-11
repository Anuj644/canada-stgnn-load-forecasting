"""Probe the mid-Sep 2026 gap: request AB + ON demand for Sep 9-14 (gap) and
Sep 1-8 (control) and report row counts + TIME_PERIOD coverage."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from hfed_dataset_downloader import make_session, discover_regions, BASE
from src.data.hfed_loader import _read_hfed_csv, load_config
import io

PROBES = [("AB", "2026-09-01", "2026-09-08"),
          ("AB", "2026-09-09", "2026-09-14"),
          ("AB", "2026-09-18", "2026-09-22"),
          ("ON", "2026-09-09", "2026-09-14"),
          ("QC", "2026-09-09", "2026-09-14")]


def main():
    config = load_config(ROOT / "config" / "config.yaml")
    session = make_session()
    inventory = {r["region"]: r for r in discover_regions(session, 60)}
    for state, start, end in PROBES:
        flow = inventory[state]
        variable = config["download"]["demand_variables"][state]
        url = f"{BASE}/data/{flow['agency']},{flow['flow']},{flow['version']}/.CA_{state}._Z.{variable}"
        resp = session.get(url, params={"startPeriod": start, "endPeriod": end,
                                        "format": "csv", "dimensionAtObservation": "AllDimensions"},
                           headers={"Accept": "text/csv"}, timeout=(30, 120))
        if resp.status_code != 200:
            print(json.dumps({"state": state, "start": start, "end": end,
                              "status": resp.status_code,
                              "body": resp.content[:80].decode("utf-8", errors="replace")}), flush=True)
            continue
        raw = _read_hfed_csv(io.BytesIO(resp.content))
        tp = pd.to_datetime(raw["TIME_PERIOD"])
        print(json.dumps({"state": state, "start": start, "end": end, "status": 200,
                          "rows": int(len(raw)), "time_min": str(tp.min()),
                          "time_max": str(tp.max()),
                          "distinct_days": int(tp.dt.date.nunique()),
                          "n_negative_or_missing": int((raw["OBS_VALUE"] < 0).sum() + raw["OBS_VALUE"].isna().sum())}), flush=True)


if __name__ == "__main__":
    main()
