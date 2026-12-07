"""Serve the matched daily models using the same 24-hour feature contract."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.data.coherent_benchmark import day_grid,encode_calendar,daily_naive,CANONICAL
from src.data.day_ahead_benchmark import align_weather
from src.data.regional_timezones import TIMEZONES


def make_request(data,state,date,demand,weather,holiday_dates):
    node=data["states"].index(state)
    timezone=TIMEZONES[state]
    issue,history,targets=day_grid(date,timezone)
    if len(targets)!=24:
        raise ValueError("The selected daylight-saving transition day has 23 or 25 hours; this protocol evaluates 24-hour days")
    demand=demand.where(demand.ge(0))
    observed=demand.reindex(history).to_numpy(dtype="float32")
    if np.isfinite(observed).sum()<12:
        raise ValueError("Fewer than 12 observed demand hours in the completed 24-hour input window")
    past_weather=align_weather(weather.sort_index(),history)
    raw=np.column_stack([observed,past_weather.temperature_c,past_weather.relative_humidity,past_weather.wind_speed/3.6]).astype("float32")
    masks=np.isfinite(raw)
    normalized=raw.copy()
    normalized[:,0]=(raw[:,0]-data["center"][node])/data["scale"][node]
    normalized[:,1:4]=(raw[:,1:4]-np.asarray(data["weather_center"])[None,1:4])/np.asarray(data["weather_scale"])[None,1:4]
    normalized=np.where(masks,normalized,0)
    anchor,fallback=daily_naive(observed,history,targets,timezone)
    request=dict(data,dynamic=np.column_stack([normalized,masks,encode_calendar(history,timezone,holiday_dates)])[None].astype("float32"),
                 future=encode_calendar(targets,timezone,holiday_dates)[None],actual=demand.reindex(targets).to_numpy(dtype="float32")[None],
                 anchor=anchor[None],nodes=np.array([node],dtype="int64"))
    return request,{"issued_at":issue,"history":history,"targets":targets,"fallback_hours":int(fallback.sum()),"past_weather":past_weather}


def serve(data,state,date,demand,weather,holidays,model,level,seed,output,device="cpu"):
    from scripts.run_coherent_benchmark import predict,location
    request,context=make_request(data,state,date,demand,weather,holidays)
    path=location(Path(output),"canada",model,level,seed)
    if model!="naive" and not (path/"fit.json").exists():
        raise ValueError("This model/input configuration has not finished training")
    if device=="cuda" and model not in ["naive","xgboost"]:
        # Models have no batch normalization/cross-sample mixing. Repeat a request
        # to reduce cuDNN evaluation-batch shape differences, retaining one curve.
        for name in ["dynamic","future","actual","anchor","nodes"]:
            request[name]=np.repeat(request[name],256,axis=0)
        values=predict(request,model,level,seed,path,np.arange(256),device)[0]
    else:
        values=predict(request,model,level,seed,path,np.array([0]),device)[0]
    node=data["states"].index(state)
    train=data["splits"]["train"]
    threshold=float(np.percentile(data["actual"][train[data["nodes"][train]==node]],90))
    frame=pd.DataFrame({"hour":np.arange(24),"target_at":context["targets"],"predicted":values,
                        "actual":request["actual"][0],"high_demand":values>=threshold})
    return frame,{**context,"high_demand_threshold_mw":threshold}
