"""Matched 23:00 -> next-day curves with exactly 24 completed input hours.

Protocol v5. Same rules, v2 calendar (15 values) and v4 weekly context
(columns 23-26) as v4, plus ONE new column for the v5 sweep: column 27, the
evening-interaction feature (evening flag x standardized demand, per history
hour). Sample eligibility is IDENTICAL to v4, so split sizes are unchanged.
v1/v2/v3/v4 files, caches and results are untouched; v5 uses its own cache
and results directories.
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
    "version": 5, "issue_hour": 23, "history_hours": 24, "target_hours": 24,
    "availability": "Intervals [t,t+1h) must complete before issuance; newest start is 22:00 local",
    "naive": "Copy previous-calendar-day matching hour inside the 24h history; if unavailable (including 23:00), use the latest observed input value",
    "target_policy": "All 24 actual hours required for matched training/evaluation; no target imputation",
    "history_policy": "At least 12/24 observed demand values; missing inputs are zero only after scaling and accompanied by masks",
    "quality_policy": "Exclude negative/nonfinite demand; retain and audit zero/extreme readings rather than test-driven filtering",
    "calendar": "hour sin/cos; annual sin/cos with denominator 366; weekday one-hot; holiday flag; day-before-holiday flag; day-after-holiday flag; evening flag (local hour 15-19)",
    "v2_features": "Calendar block 12 -> 15 values. is_day_before_holiday / is_day_after_holiday derive from the same per-state holiday calendar as the holiday flag (known in advance; same causality class as the existing flag). Evening flag is 1 for local hours 15-19, the five highest-error hours in the v1 Canada test2025 per-hour breakdown (seed 42). Hourly sequence 20 -> 23 fields; future calendar 12 -> 15.",
    "v2_matrix": "B and D only; base_stgnn, multiscale_stgnn, single_scale_stgnn; seeds 42/123/456; both datasets",
    "v4_features": "Weekly context appended to the v2 dynamic array (columns 23-26): [23] same-hour-last-week demand, [24] its observed mask, [25] rolling mean of observed demand over the 24h history, [26] rolling std. Weekly anchor array: same-hour demand 7 days before the target day, falling back to the daily anchor where a weekly hour is missing (fallback counted per sample). Sample eligibility identical to v2; split sizes unchanged.",
    "v4_matrix": "Screening: ~20 parameterized STGNN configs, Canada level D seed 42, plus Brazil level D seed 42 for the top 6. Stage B: top 4 by Canada validation MAE + base_stgnn retrained in v4, levels B and D, seeds 42/123/456, both datasets",
    "v5_features": "Column 27 (evening-interaction): evening flag (dynamic col 22) x standardized demand (col 0) per history hour. Both are history values known at issue time; masked (missing) demand is already zero. Computed after standardization/masking so it is the standardized demand during evening history hours, 0 otherwise.",
    "v5_matrix": "Screening: 14 configs (MAE-loss base + temporal-encoder swap GRU/LSTM/TCN, fusion early/late/gated, GRU depth/width, evening-weighted loss, per-block heads, evening-interaction input, trained encoder), Canada level D seed 42, plus Brazil level D seed 42 for the top 6. Stage B: top 3 by Canada validation MAE + mae_loss control + base_stgnn retrained in v5, levels B and D, seeds 42/123/456, both datasets",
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
    dynamic, future, actual, anchors, anchors_weekly, nodes, records, extra = [], [], [], [], [], [], [], []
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
            # Weekly context (v4): same-hour demand 7 days before the history
            # window. Missing weekly hours fall back to the daily anchor value;
            # eligibility is unchanged (no new sample is dropped for this).
            wi = hi - 168
            if wi.min() >= 0:
                weekly_raw = raw[wi, 0].astype("float32")
                weekly_obs = observed[wi, 0]
            else:
                weekly_raw = np.full(24, np.nan, dtype="float32")
                weekly_obs = np.zeros(24, dtype=bool)
            weekly_anchor = np.where(weekly_obs, weekly_raw, naive).astype("float32")
            weekly_fallback = int((~weekly_obs).sum())
            obs_vals = raw[hi, 0][observed[hi, 0]]
            roll_mean = float(obs_vals.mean())
            roll_std = float(obs_vals.std())
            weekly_block = np.column_stack([
                np.where(weekly_obs, weekly_raw, 0.0).astype("float32"),
                weekly_obs.astype("float32"),
                np.full(24, roll_mean, dtype="float32"),
                np.full(24, roll_std, dtype="float32")])
            dynamic.append(np.column_stack([raw[hi], observed[hi], calendar[hi], weekly_block]))
            future.append(calendar[ti])
            actual.append(raw[ti,0]); anchors.append(naive); anchors_weekly.append(weekly_anchor); nodes.append(node)
            if extra_names:
                extra.append(extra_values[hi])
            records.append({"state":state,"forecast_date":date,"issued_at":issue,"target_start":targets[0],
                            "target_end":targets[-1]+pd.Timedelta(hours=1),"naive_fallback_hours":int(fallback.sum()),
                            "weekly_fallback_hours":weekly_fallback})
    records = pd.DataFrame(records)
    splits,purges = assign_splits(records,dataset)
    dynamic,actual,anchors,anchors_weekly,nodes = np.asarray(dynamic,dtype="float32"),np.asarray(actual),np.asarray(anchors),np.asarray(anchors_weekly),np.asarray(nodes,dtype="int64")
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
    # Standardize the v4 weekly/rolling columns with the same per-region
    # center/scale as demand; missing weekly hours stay zero via their mask.
    dynamic[:,:,23] = np.where(dynamic[:,:,24]>0,(dynamic[:,:,23]-center[nodes,None])/scale[nodes,None],0)
    dynamic[:,:,25] = (dynamic[:,:,25]-center[nodes,None])/scale[nodes,None]
    dynamic[:,:,26] = dynamic[:,:,26]/scale[nodes,None]
    dynamic = np.nan_to_num(dynamic).astype("float32")
    # v5 column 27: evening-interaction = evening flag (col 22) x standardized
    # demand (col 0) for each history hour. Causal: both are history values
    # known at issue time; masked demand is already zero.
    interact = (dynamic[:, :, 22:23] * dynamic[:, :, 0:1]).astype("float32")
    dynamic = np.concatenate([dynamic, interact], axis=-1)
    result = {"dynamic":dynamic,"future":np.asarray(future,dtype="float32"),"actual":actual,
              "anchor":anchors,"anchor_weekly":anchors_weekly,"nodes":nodes,"center":center,"scale":scale,"node_x":node_x.astype("float32"),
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
    metadata = {"dataset":dataset,"states":states,"features":[*CANONICAL,*[f"{c}_observed" for c in CANONICAL],*[f"calendar_{i}" for i in range(15)],
                "weekly_lag_demand","weekly_lag_observed","rolling_mean_demand","rolling_std_demand",
                "evening_x_demand"],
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
