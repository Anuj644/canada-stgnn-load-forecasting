"""Read-only probes (no files written) to characterise two gaps in the Jan-Sep pull:
1. NS demand starts 2026-06-16 in the Jan-Sep file -- probe Jan and Mar 2026
   to confirm the gap is in the HFED series, not a request artifact.
2. BC demand ends 2026-09-01 in the Jan-Sep file -- probe Sep 2026 and the
   Oct-Nov range to see whether BC data resumes / exists later.
Uses the same HFED URLs as confirm_coherent_2026.py. Prints status + row counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hfed_dataset_downloader import make_session, discover_regions, BASE
from src.data.hfed_loader import load_config

PROBES = [
    ("NS", "2026-01-01", "2026-01-31"),
    ("NS", "2026-03-01", "2026-03-31"),
    ("NS", "2026-06-01", "2026-06-30"),
    ("BC", "2026-09-01", "2026-09-30"),
    ("BC", "2026-10-01", "2026-11-30"),
    ("BC", "2026-01-01", "2026-01-31"),
]


def main():
    config = load_config(ROOT / "config" / "config.yaml")
    session = make_session()
    inventory = {r["region"]: r for r in discover_regions(session, 60)}
    for state, start, end in PROBES:
        flow = inventory[state]
        variable = config["download"]["demand_variables"][state]
        url = f"{BASE}/data/{flow['agency']},{flow['flow']},{flow['version']}/.CA_{state}._Z.{variable}"
        try:
            resp = session.get(url, params={"startPeriod": start, "endPeriod": end,
                                            "format": "csv", "dimensionAtObservation": "AllDimensions"},
                               headers={"Accept": "text/csv"}, timeout=(30, 120))
            body = resp.content[:120].decode("utf-8", errors="replace") if resp.content else ""
            print(json.dumps({"state": state, "start": start, "end": end,
                              "status": resp.status_code, "bytes": len(resp.content),
                              "body_head": body}), flush=True)
        except Exception as exc:  # noqa: BLE001 - probe reporting only
            print(json.dumps({"state": state, "start": start, "end": end, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
