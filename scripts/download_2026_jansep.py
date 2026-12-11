"""Download Jan-Sep 2026 Canada HFED demand + ECCC weather (full-year 2026 test).

Mirrors scripts/confirm_coherent_2026.py download logic exactly, but for the
Jan-Sep 2026 gap the Dec 2 pull never covered:
  demand: startPeriod=2025-12-31, endPeriod=2026-09-30 (Dec 31 2025 history
    so Jan 1 samples have their 24h input window)
  weather (ECCC climate-hourly): datetime 2025-12-31T00:00:00Z/2026-09-30T00:00:00Z
  holidays: fetch_holidays([2026]) -- the Oct-Nov holidays.json already covers
    the full year (2026-01-01..2026-12-26); re-fetched here and hash-checked
    against it. No holiday dates are guessed.

Output: data/external/coherent_confirmation_2026_jansep/ (NEW folder -- the
Oct-Nov files in data/external/coherent_confirmation_2026/ are NOT touched).
BC is retried; a 404 is recorded in source_failures.json and BC is excluded,
never manufactured. No samples are built here; the full-year run script
combines both folders.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import requests

from hfed_dataset_downloader import make_session, discover_regions, BASE
from src.data.hfed_loader import _read_hfed_csv, load_config
from src.data.holiday_client import fetch_holidays
from src.data.regional_timezones import TIMEZONES

CACHE = ROOT / "data" / "external" / "coherent_confirmation_2026_jansep"
OCTNOV = ROOT / "data" / "external" / "coherent_confirmation_2026"
START_PERIOD, END_PERIOD = "2025-12-31", "2026-09-30"
WEATHER_DT = "2025-12-31T00:00:00Z/2026-09-30T00:00:00Z"


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "config" / "config.yaml")
    weather_provenance = json.loads(
        (ROOT / "data" / "weather" / "eccc" / "provenance.json").read_text(encoding="utf-8"))

    # Holidays: full-year 2026 from the official source; must match Oct-Nov file.
    holiday_cache = CACHE / "holidays.json"
    holidays = fetch_holidays([2026], cache_path=holiday_cache)
    if not holidays.get(2026):
        raise ValueError("Official cached holiday response is unavailable; do not replace with guessed dates")
    dates_2026 = sorted({h["date"] for h in holidays[2026]})
    print(json.dumps({"stage": "holidays", "n_entries": len(holidays[2026]),
                      "date_min": dates_2026[0], "date_max": dates_2026[-1],
                      "n_jan_sep_dates": sum(1 for d in dates_2026 if d < "2026-10-01")}), flush=True)
    octnov_holidays = OCTNOV / "holidays.json"
    if octnov_holidays.exists():
        same = hash_file(holiday_cache) == hash_file(octnov_holidays)
        print(json.dumps({"stage": "holidays_hash_match_octnov", "same": same}), flush=True)
        if not same:
            print("WARNING: Jan-Sep holidays.json differs from Oct-Nov holidays.json", flush=True)

    session = make_session()
    inventory = {r["region"]: r for r in discover_regions(session, 60)}
    print(json.dumps({"stage": "inventory", "regions": sorted(inventory)}), flush=True)

    coverage, failures, manifest, source_files = [], [], [], [holiday_cache]
    for state in list(TIMEZONES):
        print(f"Jan-Sep source: {state}", flush=True)
        try:
            flow = inventory[state]
            variable = config["download"]["demand_variables"][state]
            path = CACHE / f"{state}_demand.csv"
            url = f"{BASE}/data/{flow['agency']},{flow['flow']},{flow['version']}/.CA_{state}._Z.{variable}"
            if not path.exists():
                response = session.get(url, params={"startPeriod": START_PERIOD, "endPeriod": END_PERIOD,
                                                    "format": "csv", "dimensionAtObservation": "AllDimensions"},
                                       headers={"Accept": "text/csv"}, timeout=(30, 120))
                if response.status_code == 204 or not response.content.strip():
                    raise ValueError("No demand observations returned")
                response.raise_for_status()
                path.write_bytes(response.content)
            raw = _read_hfed_csv(path)
            if not raw.ENERGY_FLOWS.eq(variable).all() or not raw.UNIT_MEASURE.eq("MW").all():
                raise ValueError("Unexpected demand variable or units")
            demand_range = {"rows": int(len(raw)), "time_min": str(raw.TIME_PERIOD.min()),
                            "time_max": str(raw.TIME_PERIOD.max())}
            station = next(row["station"] for row in weather_provenance["selections"] if row["region"] == state)
            weather_path = CACHE / f"{state}_weather.csv"
            if not weather_path.exists():
                response = session.get("https://api.weather.gc.ca/collections/climate-hourly/items", params={
                    "CLIMATE_IDENTIFIER": station["CLIMATE_IDENTIFIER"], "datetime": WEATHER_DT,
                    "properties": "UTC_DATE,TEMP,RELATIVE_HUMIDITY,WIND_SPEED", "limit": 10000, "f": "csv"},
                    timeout=(30, 120))
                response.raise_for_status()
                weather_path.write_bytes(response.content)
            weather = pd.read_csv(weather_path)
            if len(weather) >= 10000:
                raise ValueError("Weather response may be truncated")
            weather_range = {"rows": int(len(weather)), "time_min": str(weather.UTC_DATE.min()),
                             "time_max": str(weather.UTC_DATE.max())}
            coverage.append({"state": state, "demand": demand_range, "weather": weather_range,
                             "demand_url": url, "startPeriod": START_PERIOD, "endPeriod": END_PERIOD,
                             "weather_datetime": WEATHER_DT,
                             "station": station["STATION_NAME"],
                             "climate_identifier": str(station["CLIMATE_IDENTIFIER"])})
            manifest.append({"state": state, "demand_url": url, "startPeriod": START_PERIOD,
                             "endPeriod": END_PERIOD, "weather_datetime": WEATHER_DT,
                             "demand_sha256": hash_file(path), "weather_sha256": hash_file(weather_path)})
            source_files.extend([path, weather_path])
            print(json.dumps({"stage": "state_done", "state": state,
                              "demand": demand_range, "weather": weather_range}), flush=True)
        except (requests.RequestException, ValueError, KeyError, pd.errors.ParserError) as error:
            failures.append({"state": state, "error": str(error)})
            coverage.append({"state": state, "error": str(error)})
            print(json.dumps({"stage": "state_failed", "state": state, "error": str(error)}), flush=True)

    pd.DataFrame([{k: (v if not isinstance(v, dict) else json.dumps(v)) for k, v in row.items()}
                  for row in coverage]).to_csv(CACHE / "coverage.csv", index=False)
    (CACHE / "source_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    (CACHE / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sha = {p.relative_to(ROOT).as_posix(): hash_file(p) for p in source_files}
    (CACHE / "source_sha256.json").write_text(json.dumps(sha, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "done", "n_ok": len(manifest), "n_failed": len(failures),
                      "failures": failures}), flush=True)


if __name__ == "__main__":
    main()
