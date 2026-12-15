"""Matched 23:00 -> next-day curves with exactly 24 completed input hours.

Protocol v3. Same features, splits, settings and selection rule as v2 (calendar
block 15 values incl. day-before/day-after holiday flags and the evening 15-19
flag). The ONLY change from v2 is the graph embedding: v2 used the repo's
random-frozen GAT embedding; v3 uses a stage-1 TRAINED embedding (see
src/models/stgnn_v3.py). Paper fact: Orji et al. 2025 never trains the encoder
("initialize-and-freeze", §3 Block 1); the paper's only trained-encoder variant
is the Table 4 end-to-end ablation, which is exactly the procedure v3 stage 1
follows (encoder + base temporal model trained jointly on forecasting MSE).
v1/v2 files, caches and results are untouched; v3 uses its own cache/results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.data.dataset_study import load_brazil, load_canada, fingerprint
from src.data.regional_timezones import TIMEZONES
from src.models.stgnn.graph_builder import REGION_COORDS, _haversine_km

LEVELS = {"A": "Demand", "B": "Demand + calendar", "C": "Demand + historical weather", "D": "Demand + historical weather + calendar"}
CANONICAL = ["demand_mw", "temperature_c", "relative_humidity", "wind_speed_ms"]
PROTOCOL = {
    "version": 3, "issue_hour": 23, "history_hours": 24, "target_hours": 24,
    "availability": "Intervals [t,t+1h) must complete before issuance; newest start is 22:00 local",
    "naive": "Copy previous-calendar-day matching hour inside the 24h history; if unavailable (including 23:00), use the latest observed input value",
    "target_policy": "All 24 actual hours required for matched training/evaluation; no target imputation",
    "history_policy": "At least 12/24 observed demand values; missing inputs are zero only after scaling and accompanied by masks",
    "quality_policy": "Exclude negative/nonfinite demand; retain and audit zero/extreme readings rather than test-driven filtering",
    "calendar": "hour sin/cos; annual sin/cos with denominator 366; weekday one-hot; holiday flag; day-before-holiday flag; day-after-holiday flag; evening flag (local hour 15-19)",
    "v2_features": "Calendar block 12 -> 15 values. is_day_before_holiday / is_day_after_holiday derive from the same per-state holiday calendar as the holiday flag (known in advance; same causality class as the existing flag). Evening flag is 1 for local hours 15-19, the five highest-error hours in the v1 Canada test2025 per-hour breakdown (seed 42). Hourly sequence 20 -> 23 fields; future calendar 12 -> 15.",
    "v2_matrix": "B and D only; base_stgnn, multiscale_stgnn, single_scale_stgnn; seeds 42/123/456; both datasets",
    "v3_encoder": "Stage 1 trains the graph encoder end-to-end with the base temporal model on forecasting MSE (paper Table 4 end-to-end ablation procedure), one run per dataset at level D, seed 42; stage 2 freezes the trained encoder and retrains temporal models from scratch on its cached embeddings. The ONLY v2->v3 difference in stage-2 fits is the embedding tensor (random-frozen vs trained-frozen).",
    "paper_encoder_fact": "Orji et al. 2025 §3 Block 1: the GAT encoder is 'a fixed, non-trainable module... initialized once using Glorot (Xavier) uniform initialization and remain frozen throughout training and inference' (initialize-and-freeze). Public code model_definition.py precompute_embeddings() ends with self.emb = self.proj(m).detach(). There is NO stage-1 pretraining objective in the paper or the public code. The paper's only trained-encoder variant is the Table 4 'Trained End-to-End' ablation (1h MAE 30.93 vs frozen 31.79; 24h MAE 65.53 vs frozen 64.44; 5643 s vs 1662 s). v3 stage 1 follows that ablation's procedure; it is NOT a paper stage-1 pretraining step, because no such step exists.",
    "v3_stage1_vehicle": "TrainableDailyGridAware (src/models/stgnn_v3.py): repo GridAware encoder kept as live parameters (1-hop + 2-hop GATv2Conv, heads 2, channels 64, LayerNorm+Linear(128,32) projection; no dropout, mirroring the repo encoder, not the public code's Dropout(0.2) in precompute_embeddings) + GRU 128 + 24h head. Same settings as stage 2 (batch 32, epochs 100, early stop 10, Adam, MSE standardized, checkpoint by validation raw-MW MAE).",
    "brazil_clock": "Etc/GMT+3 (fixed UTC-03), inferred for curated load from documented upstream ONS/OBE load clock; not independently verified for the curator's weather/generation joins",
    "brazil_clock_source": "https://www.nature.com/articles/s41597-023-01992-9",
    "brazil_lineage": "Upstream state load is allocated from four regional ONS curves using annual EPE weights; states are not 27 independent metered load traces",
    "canada_clock": "UTC storage, province IANA local-day targets; Newfoundland :30 UTC",
    "weather_units": "Temperature degrees C, relative humidity %, wind m/s (ECCC km/h divided by 3.6)",
    "E": "Brazil only: full author-declared historical dynamic features, separate from matched A-D and original three-endpoint reproduction",
    "selection": "Per-run checkpoint by validation raw-MW MAE; seed mean for model/configuration comparison; no test-driven selection",
    "metrics": "MAE/RMSE MW; MAPE excludes |actual| <10 MW equally on both datasets; original reproduction retains its published metric convention",
    "evaluation_status": "2019/2020 Brazil and 2024/2025 HFED were previously inspected; further development is exploratory, not newly blinded confirmation",
}


def day_grid(date, timezone):
    date = pd.Timestamp(date).normalize()
    start = date.tz_localize(timezone)
    stop = (date + pd.Timedelta(days=1)).tz_localize(timezone)
    issue = (date - pd.Timedelta(hours=1)).tz_localize(timezone)
    target = pd.date_range(start, stop, freq="h", inclusive="left").tz_convert("UTC").tz_localize(None)
    issue = issue.tz_convert("UTC").tz_localize(None)
    history = pd.date_range(end=issue-pd.Timedelta(hours=1), periods=24, freq="h")
    return issue, history, target


def encode_calendar(times, timezone, holiday_dates):
    local = times.tz_localize("UTC").tz_convert(timezone)
    dates = pd.DatetimeIndex(local.date)
    holidays = pd.DatetimeIndex(sorted(holiday_dates))
    tomorrow = (dates + pd.Timedelta(days=1)).normalize()
    yesterday = (dates - pd.Timedelta(days=1)).normalize()
    return np.column_stack([np.sin(local.hour*np.pi/12), np.cos(local.hour*np.pi/12),
        np.sin(local.dayofyear*2*np.pi/366), np.cos(local.dayofyear*2*np.pi/366),
        np.eye(7)[local.dayofweek], np.isin(local.date, list(holiday_dates)),
        tomorrow.isin(holidays), yesterday.isin(holidays),
        ((local.hour >= 15) & (local.hour <= 19)).astype("float32")]).astype("float32")


def daily_naive(values, history, targets, timezone):
    values = np.asarray(values, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        raise ValueError("A daily naive forecast needs observed history")
    local_history = history.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
    local_target = targets.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
    desired=local_target.to_numpy()-np.timedelta64(1,"D")
    matching=(desired[:,None]==local_history.to_numpy()[None,:]) & np.isfinite(values)[None,:]
    present=matching.any(axis=1)
    positions=np.where(present,matching.argmax(axis=1),valid[-1])
    return values[positions].astype("float32"),~present


def assign_splits(records, dataset):
    dates = pd.to_datetime(records.forecast_date)
    bounds = ({"train": ("2017-01-01","2019-01-01"), "validation": ("2019-01-01","2019-07-01"),
               "test2019": ("2019-07-01","2020-01-01"), "test2020": ("2020-01-01","2021-01-01")}
              if dataset == "brazil" else
              {"train": ("2019-01-01","2024-01-01"), "validation": ("2024-01-01","2024-07-01"),
               "test2024": ("2024-07-01","2025-01-01"), "test2025": ("2025-01-01","2026-01-01")})
    masks = {name: (dates.ge(a) & dates.lt(b)).to_numpy() for name,(a,b) in bounds.items()}
    purged = {}
    order = list(masks)
    for i, name in enumerate(order[:-1]):
        later = masks[order[i+1]]
        if not later.any():
            raise ValueError(f"Missing split: {order[i+1]}")
        # Every target used to fit/select must finish before first later issuance.
        mature = pd.to_datetime(records.target_end) <= pd.to_datetime(records.loc[later,"issued_at"]).min()
        purged[name] = int((masks[name] & ~mature.to_numpy()).sum())
        masks[name] = masks[name] & mature.to_numpy()
    return {name: np.flatnonzero(mask) for name,mask in masks.items()}, purged


def find_weather(columns, prefix):
    matches = [c for c in columns if c.startswith(prefix+" (") and c.endswith("_mean")]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous weather field: {prefix}")
    return matches[0]


def prepare(root, dataset, cache):
    root, cache = Path(root), Path(cache)
    if (cache/"metadata.json").exists():
        return load(cache)
    bundle = load_brazil(root) if dataset == "brazil" else load_canada(root)
    frame = bundle["frame"].copy()
    extra_names = bundle.get("temporal", [])
    if dataset == "brazil":
        weather = [find_weather(frame, p) for p in ["AIR TEMPERATURE", "REL HUMIDITY FOR THE LAST HOUR", "WIND SPEED"]]
        frame = frame.rename(columns={"load":"demand_mw", **dict(zip(weather,CANONICAL[1:]))})
        # Keep source clock consistently, without imposing historical Sao Paulo DST
        # on a complete fixed-UTC-3 upstream hourly series.
        frame["time"] = pd.DatetimeIndex(frame.time).tz_localize("Etc/GMT+3").tz_convert("UTC").tz_localize(None)
        timezones = {s:"Etc/GMT+3" for s in frame.entity.unique()}
        extra_names = ["demand_mw" if c=="load" else dict(zip(weather,CANONICAL[1:])).get(c,c) for c in extra_names]
        for name in ["pv_value","on_wind_value","off_wind_value"]:
            frame[name] = frame[name].clip(lower=0)
        states = sorted(frame.entity.unique())
        static = bundle["static"].set_index("state").loc[states]
        node_x = RobustScaler().fit_transform(static[["x","y","pv_pot","onw_pot","ofw_pot"]])
        mapping = {s:i for i,s in enumerate(states)}
        edges, attributes = [], []
        for row in bundle["edges"].itertuples(index=False):
            a,b = mapping[row.Source],mapping[row.Target]
            edges += [[a,b],[b,a]]
            attributes += [[row.capacity,row.line_eff,row.line_len,row.line_carrier]]*2
    else:
        frame["wind_speed_ms"] = frame.wind_speed/3.6
        states, timezones = list(TIMEZONES), TIMEZONES
        node_x = RobustScaler().fit_transform([REGION_COORDS[s] for s in states])
        edges, attributes = [], []
        for i,a in enumerate(states):
            for j,b in enumerate(states):
                if i!=j:
                    distance = _haversine_km(*REGION_COORDS[a],*REGION_COORDS[b])
                    if distance<=2000:
                        edges.append([i,j]); attributes.append([distance])
    frame["demand_mw"] = frame.demand_mw.where(frame.demand_mw.ge(0))
    dynamic, future, actual, anchors, nodes, records, extra = [], [], [], [], [], [], []
    audit_rows = []
    for node,state in enumerate(states):
        own = frame.loc[frame.entity.eq(state)].sort_values("time").set_index("time")
        if own.index.has_duplicates:
            raise ValueError(f"Duplicate timestamps: {state}")
        timezone = timezones[state]
        local = own.index.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
        holiday_dates = set(local[own.is_holiday.eq(1)].date)
        index = pd.date_range(own.index.min(),own.index.max(),freq="h")
        own = own.reindex(index)
        raw = own[CANONICAL].to_numpy(dtype="float32")
        observed = np.isfinite(raw)
        extra_values = own[extra_names].to_numpy(dtype="float32") if extra_names else None
        local_index = index.tz_localize("UTC").tz_convert(timezone).tz_localize(None)
        calendar=encode_calendar(index,timezone,holiday_dates)
        audit_rows.append({"state":state,"source_rows":len(own),"zero_demand_hours":int(own.demand_mw.eq(0).sum()),
                           "missing_demand_hours":int(own.demand_mw.isna().sum()),
                           "first_observed":str(own.demand_mw.first_valid_index()),"last_observed":str(own.demand_mw.last_valid_index())})
        dates=local_index.normalize()
        day_sizes=pd.Series(dates).value_counts()
        starts=np.flatnonzero(local_index.hour==0)
        for start in starts:
            date=dates[start]
            if day_sizes[date]!=24 or start<25 or start+23>=len(index):
                continue
            hi=np.arange(start-25,start-1)
            ti=np.arange(start,start+24)
            history,targets=index[hi],index[ti]
            issue=index[start]-pd.Timedelta(hours=1)
            if observed[hi,0].sum()<12 or not observed[ti,0].all():
                continue
            naive,fallback = daily_naive(raw[hi,0],history,targets,timezone)
            dynamic.append(np.column_stack([raw[hi],observed[hi],calendar[hi]]))
            future.append(calendar[ti])
            actual.append(raw[ti,0]); anchors.append(naive); nodes.append(node)
            if extra_names:
                extra.append(extra_values[hi])
            records.append({"state":state,"forecast_date":date,"issued_at":issue,"target_start":targets[0],
                            "target_end":targets[-1]+pd.Timedelta(hours=1),"naive_fallback_hours":int(fallback.sum())})
    records = pd.DataFrame(records)
    splits,purges = assign_splits(records,dataset)
    dynamic,actual,anchors,nodes = np.asarray(dynamic,dtype="float32"),np.asarray(actual),np.asarray(anchors),np.asarray(nodes,dtype="int64")
    center,scale = [],[]
    for node,state in enumerate(states):
        y = actual[splits["train"][nodes[splits["train"]]==node]]
        if not y.size:
            raise ValueError(f"No train examples for {state}")
        center.append(float(y.mean())); scale.append(max(float(y.std()),1.))
    center,scale = np.asarray(center),np.asarray(scale)
    dynamic[:,:,0] = (dynamic[:,:,0]-center[nodes,None])/scale[nodes,None]
    weather_scaler = RobustScaler().fit(dynamic[splits["train"],:,:4].reshape(-1,4))
    # Demand was normalized per region above; transform weather only.
    dynamic[:,:,1:4] = (dynamic[:,:,1:4]-weather_scaler.center_[None,None,1:4])/weather_scaler.scale_[None,None,1:4]
    dynamic[:,:,:4] = np.where(dynamic[:,:,4:8]>0,dynamic[:,:,:4],0)
    dynamic = np.nan_to_num(dynamic).astype("float32")
    result = {"dynamic":dynamic,"future":np.asarray(future,dtype="float32"),"actual":actual,
              "anchor":anchors,"nodes":nodes,"center":center,"scale":scale,"node_x":node_x.astype("float32"),
              "edge_index":np.asarray(edges,dtype="int64").T,"edge_features":RobustScaler().fit_transform(attributes).astype("float32")}
    extra_scaler = None
    if extra_names:
        raw_extra = np.asarray(extra,dtype="float32")
        extra_scaler = RobustScaler().fit(raw_extra[splits["train"]].reshape(-1,len(extra_names)))
        result["extra"] = np.nan_to_num((raw_extra-extra_scaler.center_)/extra_scaler.scale_).astype("float32")
    cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache/"arrays.npz",**result,**{f"split_{k}":v for k,v in splits.items()})
    records.to_parquet(cache/"records.parquet",index=False)
    pd.DataFrame(audit_rows).to_csv(cache/"data_quality.csv",index=False)
    sources = fingerprint(root,bundle["paths"])
    sources.to_csv(cache/"source_manifest.csv",index=False)
    metadata = {"dataset":dataset,"states":states,"features":[*CANONICAL,*[f"{c}_observed" for c in CANONICAL],*[f"calendar_{i}" for i in range(15)]],
                "extra_features":extra_names,"horizons":list(range(1,25)),"split_names":list(splits),"protocol":PROTOCOL,
                "split_sizes":{k:len(v) for k,v in splits.items()},"purged_boundaries":purges,
                "builder_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "weather_center":weather_scaler.center_.tolist(),"weather_scale":weather_scaler.scale_.tolist(),
                "extra_center":extra_scaler.center_.tolist() if extra_scaler is not None else None,
                "extra_scale":extra_scaler.scale_.tolist() if extra_scaler is not None else None,
                "arrays_sha256":hash_file(cache/"arrays.npz")}
    (cache/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return load(cache)


def hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(cache):
    cache=Path(cache)
    meta=json.loads((cache/"metadata.json").read_text(encoding="utf-8"))
    if meta["builder_sha256"]!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Builder changed; use a new cache")
    if hash_file(cache/"arrays.npz")!=meta["arrays_sha256"]:
        raise ValueError("Prepared arrays changed after freezing")
    with np.load(cache/"arrays.npz",allow_pickle=False) as archive:
        data={k:archive[k] for k in archive if not k.startswith("split_")}
        data["splits"]={k:archive[f"split_{k}"] for k in meta["split_names"]}
    data.update(meta)
    data["records"]=pd.read_parquet(cache/"records.parquet")
    return data


def inputs(data,level):
    if level not in [*LEVELS,"E"] or (level=="E" and data["dataset"]!="brazil"):
        raise ValueError(level)
    cols=[0,4]
    if level in ["C","D"]:
        cols=[0,1,2,3,4,5,6,7]
    if level in ["B","D"]:
        cols += list(range(8,23))
    x=data["extra"].copy() if level=="E" else data["dynamic"][:,:,cols].copy()
    future=data["future"].copy() if level in ["B","D","E"] else np.empty((len(x),24,0),dtype="float32")
    return x,future,(data["extra_features"] if level=="E" else [data["features"][i] for i in cols])
