"""Evaluate frozen daily models on a reserved 2026 period, without fitting.

Reads only official HFED/ECCC/holiday APIs. The known previously inspected
2026-11-15 live-forecast date is excluded for every province. Missing regions
remain explicit coverage failures; they are never manufactured or interpolated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import requests

from hfed_dataset_downloader import make_session,discover_regions,BASE
from src.data.coherent_benchmark import load,hash_file
from src.data.coherent_forecast import make_request
from src.data.day_ahead_benchmark import hourly_native
from src.data.hfed_loader import _read_hfed_csv,load_config
from src.data.holiday_client import fetch_holidays,build_holiday_dataframe

RESERVED={"start":"2026-10-01","end":"2026-11-30","excluded_dates":["2026-11-15"],
          "reason":"Out-of-period check using existing frozen weights; excludes the documented earlier live-forecast date for every province",
          "scope":"Not an assertion that all prior human inspection is reconstructable; upstream as-of publication latency remains assumed"}


def reserve(output):
    path=Path(output)/"confirmation_protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=RESERVED:
        raise ValueError("A different confirmation period is already reserved")
    path.write_text(json.dumps(RESERVED,indent=2),encoding="utf-8")


def confirmation_dates():
    return [d for d in pd.date_range(RESERVED["start"],RESERVED["end"],freq="D") if str(d.date()) not in RESERVED["excluded_dates"]]


def download_and_build(output):
    from scripts.run_coherent_benchmark import matrix,location
    plan=json.loads((output/"plan.json").read_text(encoding="utf-8"))
    checkpoint_hashes={}
    for dataset in plan["datasets"]:
        for model,level,seed in matrix(dataset):
            folder=location(output,dataset,model,level,seed)
            if not (folder/"fit.json").exists():
                raise ValueError("Finish the entire declared matrix before accessing confirmation data")
            checkpoint=folder/("best.json" if model=="xgboost" else "best.pt")
            checkpoint_hashes[checkpoint.relative_to(output).as_posix()]=hash_file(checkpoint)
    cache=ROOT/"data/external/coherent_confirmation_2026"
    cache.mkdir(parents=True,exist_ok=True)
    provenance=cache/"reserved_inputs.json"
    immutable={"reservation":RESERVED,"checkpoint_sha256":checkpoint_hashes,"confirmation_code_sha256":hash_file(Path(__file__))}
    if provenance.exists() and json.loads(provenance.read_text(encoding="utf-8"))!=immutable:
        raise ValueError("Reserved confirmation weights/protocol changed")
    provenance.write_text(json.dumps(immutable,indent=2),encoding="utf-8")
    data=load(Path(plan["datasets"]["canada"]["cache"]))
    config=load_config(ROOT/"config/config.yaml")
    weather_provenance=json.loads((ROOT/"data/weather/eccc/provenance.json").read_text(encoding="utf-8"))
    holiday_cache=cache/"holidays.json"
    holidays=fetch_holidays([2026],cache_path=holiday_cache)
    if not holidays.get(2026):
        raise ValueError("Official cached holiday response is unavailable; do not replace with guessed dates")
    holiday_frame=build_holiday_dataframe(holidays,hfed_regions=data["states"])
    session=make_session()
    inventory={r["region"]:r for r in discover_regions(session,60)}
    samples,records,coverage,failures=[],[],[],[]
    source_files=[provenance,holiday_cache]
    for state in data["states"]:
        print(f"Confirmation source: {state}",flush=True)
        try:
            flow=inventory[state]
            variable=config["download"]["demand_variables"][state]
            path=cache/f"{state}_demand.csv"
            if not path.exists():
                url=f"{BASE}/data/{flow['agency']},{flow['flow']},{flow['version']}/.CA_{state}._Z.{variable}"
                response=session.get(url,params={"startPeriod":"2026-09-29","endPeriod":"2026-12-02","format":"csv","dimensionAtObservation":"AllDimensions"},
                                     headers={"Accept":"text/csv"},timeout=(30,120))
                if response.status_code==204 or not response.content.strip():
                    raise ValueError("No demand observations returned")
                response.raise_for_status()
                path.write_bytes(response.content)
            raw=_read_hfed_csv(path)
            if not raw.ENERGY_FLOWS.eq(variable).all() or not raw.UNIT_MEASURE.eq("MW").all():
                raise ValueError("Unexpected demand variable or units")
            demand=hourly_native(raw.rename(columns={"TIME_PERIOD":"time_utc","OBS_VALUE":"demand_mw"}),state)
            station=next(row["station"] for row in weather_provenance["selections"] if row["region"]==state)
            weather_path=cache/f"{state}_weather.csv"
            if not weather_path.exists():
                response=session.get("https://api.weather.gc.ca/collections/climate-hourly/items",params={
                    "CLIMATE_IDENTIFIER":station["CLIMATE_IDENTIFIER"],"datetime":"2026-09-29T00:00:00Z/2026-12-02T00:00:00Z",
                    "properties":"UTC_DATE,TEMP,RELATIVE_HUMIDITY,WIND_SPEED","limit":10000,"f":"csv"},timeout=(30,120))
                response.raise_for_status(); weather_path.write_bytes(response.content)
            weather=pd.read_csv(weather_path).rename(columns={"UTC_DATE":"time_utc","TEMP":"temperature_c","RELATIVE_HUMIDITY":"relative_humidity","WIND_SPEED":"wind_speed"})
            weather["time_utc"]=pd.to_datetime(weather.time_utc,utc=True).dt.tz_localize(None)
            for field in ["temperature_c","relative_humidity","wind_speed"]:
                weather[field]=pd.to_numeric(weather[field],errors="coerce")
            if len(weather)>=10000:
                raise ValueError("Weather response may be truncated")
            weather=weather.groupby("time_utc")[["temperature_c","relative_humidity","wind_speed"]].mean()
            dates=set(holiday_frame.loc[holiday_frame.region.eq(state),"date"])
            count=0
            for date in confirmation_dates():
                try:
                    request,context=make_request(data,state,date,demand,weather,dates)
                    if not np.isfinite(request["actual"]).all():
                        continue
                    samples.append({k:request[k][0] for k in ["dynamic","future","actual","anchor","nodes"]})
                    records.append({"state":state,"forecast_date":date,"issued_at":context["issued_at"],"target_start":context["targets"][0],
                                    "target_end":context["targets"][-1]+pd.Timedelta(hours=1)})
                    count+=1
                except ValueError:
                    continue
            coverage.append({"state":state,"eligible_days":count,"requested_days":len(confirmation_dates()),"observed_target_hours":count*24})
            source_files.extend([path,weather_path])
        except (requests.RequestException,ValueError,KeyError,pd.errors.ParserError) as error:
            failures.append({"state":state,"error":str(error)})
            coverage.append({"state":state,"eligible_days":0,"requested_days":len(confirmation_dates()),"observed_target_hours":0})
    pd.DataFrame(coverage).to_csv(cache/"coverage.csv",index=False)
    (cache/"source_failures.json").write_text(json.dumps(failures,indent=2),encoding="utf-8")
    if not samples:
        raise ValueError("No complete confirmation curves available; inspect source_failures.json rather than inventing results")
    for name in ["dynamic","future","actual","anchor","nodes"]:
        data[name]=np.stack([row[name] for row in samples])
    data["records"]=pd.DataFrame(records)
    data["splits"]={"test2026":np.arange(len(samples))}
    manifest={p.relative_to(ROOT).as_posix():hash_file(p) for p in source_files}
    (cache/"source_sha256.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return data,plan,checkpoint_hashes,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/coherent_daily_v1")
    args=parser.parse_args()
    reserve(args.output)
    data,plan,weights,sources=download_and_build(args.output)
    from scripts.run_coherent_benchmark import matrix,location,predict,predictions_frame
    from scripts.report_coherent_benchmark import report
    result=args.output/"confirmation_2026"
    result.mkdir(exist_ok=True)
    confirmation_plan=dict(plan,datasets={"canada":plan["datasets"]["canada"]},confirmation=RESERVED,checkpoint_sha256=weights,
                           training_source_sha256=plan["source_sha256"],source_sha256=sources,confirmation_code_sha256=hash_file(Path(__file__)))
    (result/"plan.json").write_text(json.dumps(confirmation_plan,indent=2),encoding="utf-8")
    (result/"validation_selection.json").write_bytes((args.output/"validation_selection.json").read_bytes())
    for model,level,seed in [("naive","-",0),*matrix("canada")]:
        fitted=location(args.output,"canada",model,level,seed)
        destination=location(result,"canada",model,level,seed)
        destination.mkdir(parents=True,exist_ok=True)
        path=destination/"predictions_test2026.parquet"
        if path.exists(): continue
        ids=data["splits"]["test2026"]
        values=predict(data,model,level,seed,fitted,ids,plan["device"])
        predictions_frame(data,ids,values).to_parquet(path,index=False)
    report(result)
    path=result/"hypotheses.json"
    hypotheses=json.loads(path.read_text(encoding="utf-8"))
    hypotheses["scope"]="Reserved Canadian October–November 2026 out-of-period check; known previously inspected 2026-11-15 excluded. All weights/features/validation selections frozen before access. Date-block intervals are conditional on three seeds; secondary comparisons remain unadjusted."
    hypotheses["confirmation"]="See confirmation_protocol.json and source/weight hashes. Regional coverage varies; no reconstruction of unrecorded prior human inspection or historical publication delays is claimed."
    path.write_text(json.dumps(hypotheses,indent=2),encoding="utf-8")
    print("Reserved confirmation completed",flush=True)


if __name__=="__main__":
    main()
