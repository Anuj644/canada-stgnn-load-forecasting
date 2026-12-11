"""Verify matched forecasts and report metrics, peaks, paired intervals and hypotheses.

Protocol-v3 report: restricted to the v3 matrix (levels B/D; base_stgnn,
multiscale_stgnn, single_scale_stgnn, naive). Same metric and paired-interval
definitions as the v1/v2 reports. Stage-2 fits differ from v2 only in the
embedding tensor (stage-1 trained, frozen).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.peak_time import daily_peaks,peak_time_metrics

NAMES={"naive":"Daily naive","xgboost":"XGBoost","lstm":"LSTM","base_stgnn":"Base-paper STGNN (GAT-GRU)",
       "multiscale_stgnn":"Multi-Scale Temporal STGNN","single_scale_stgnn":"Single-scale STGNN control"}


def metrics(y,p):
    error=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    valid=np.abs(y)>=10
    return {"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt(np.square(error).mean())),
            "mape":float(np.mean(np.abs(error[valid]/y[valid]))*100) if valid.any() else None,
            "n_obs":len(y),"mape_n_excluded":int((~valid).sum())}


def averaged_errors(frames):
    result=frames[0].drop(columns="predicted").copy()
    result["absolute_error"]=np.mean([np.abs(g.predicted-g.actual) for g in frames],axis=0)
    return result


def conclusion(result,wins):
    return "Exploratory support" if result["upper_95"]<0 and wins else "Not supported" if result["lower_95"]>0 else "Inconclusive"


def paired_comparison(candidate,reference):
    keys=["forecast_date","state","horizon"]
    reference=reference.set_index(keys).sort_index()
    candidate=candidate.set_index(keys).sort_index()
    if not candidate.index.equals(reference.index):
        raise ValueError("Unmatched comparison keys")
    np.testing.assert_array_equal(candidate.actual,reference.actual)
    a=candidate.absolute_error if "absolute_error" in candidate else np.abs(candidate.predicted-candidate.actual)
    b=reference.absolute_error if "absolute_error" in reference else np.abs(reference.predicted-reference.actual)
    difference=a-b
    daily=difference.groupby(level="forecast_date").agg(["sum","count"])
    rng=np.random.default_rng(2026)
    starts=rng.integers(0,len(daily),size=(4000,int(np.ceil(len(daily)/7))))
    indexes=((starts[:,:,None]+np.arange(7))%len(daily)).reshape(4000,-1)[:,:len(daily)]
    estimates=daily["sum"].to_numpy()[indexes].sum(1)/daily["count"].to_numpy()[indexes].sum(1)
    return {"difference_mw":float(difference.mean()),"lower_95":float(np.quantile(estimates,.025)),"upper_95":float(np.quantile(estimates,.975)),"n_obs":len(difference)}


def report(output):
    output=Path(output)
    plan=json.loads((output/"plan.json").read_text(encoding="utf-8"))
    seed_rows,regional,peaks,comparisons,coverage,feature_effects,selected_comparisons,ramps=[],[],[],[],[],[],[],[]
    thresholds={}
    selection=json.loads((output/"validation_selection.json").read_text(encoding="utf-8"))["datasets"]
    frames={}
    for dataset in plan["datasets"]:
        cache=Path(plan["datasets"][dataset]["cache"])
        meta=json.loads((cache/"metadata.json").read_text(encoding="utf-8"))
        with np.load(cache/"arrays.npz",allow_pickle=False) as archive:
            truth,nodes,tr=archive["actual"],archive["nodes"],archive["split_train"]
        thresholds[dataset]={}
        for node,state in enumerate(meta["states"]):
            own=truth[tr[nodes[tr]==node]]
            thresholds[dataset][state]={"high_demand_90pct_mw":float(np.quantile(own,.9)),
                "absolute_hourly_ramp_90pct_mw":float(np.quantile(np.abs(np.diff(own,axis=1)),.9))}
        for path in sorted((output/dataset).glob("*/*/seed_*/predictions_test*.parquet")):
            model,level,seed=path.parent.parent.parent.name,path.parent.parent.name,int(path.parent.name.removeprefix("seed_"))
            period=path.stem.removeprefix("predictions_")
            frame=pd.read_parquet(path).sort_values(["forecast_date","state","horizon"]).reset_index(drop=True)
            if frame.duplicated(["forecast_date","state","horizon"]).any() or not np.isfinite(frame[["actual","predicted"]].to_numpy()).all():
                raise ValueError(f"Invalid forecast file {path}")
            groupkey=(dataset,period)
            if groupkey not in frames:
                frames[groupkey]={}
            if frames[groupkey]:
                reference=next(iter(frames[groupkey].values()))
                pd.testing.assert_frame_equal(frame[["forecast_date","state","horizon","issued_at","target_at"]],reference[["forecast_date","state","horizon","issued_at","target_at"]])
                np.testing.assert_array_equal(frame.actual,reference.actual)
            frames[groupkey][(model,level,seed)]=frame
            identity={"dataset":dataset,"period":period,"model":model,"level":level,"seed":seed}
            seed_rows.append({**identity,**metrics(frame.actual.to_numpy(),frame.predicted.to_numpy())})
            for state,g in frame.groupby("state"):
                regional.append({**identity,"state":state,**metrics(g.actual.to_numpy(),g.predicted.to_numpy())})
            peak=peak_time_metrics(daily_peaks(frame))
            days=daily_peaks(frame)
            if len(days):
                error=days.predicted_peak_mw-days.actual_peak_mw
                peak["peak_size_rmse_mw"]=float(np.sqrt(np.square(error).mean()))
            high=frame.state.map({s:r["high_demand_90pct_mw"] for s,r in thresholds[dataset].items()})
            observed=frame.actual>=high; forecasted=frame.predicted>=high
            tp=int((observed&forecasted).sum())
            peak.update(high_demand_actual_hours=int(observed.sum()),high_demand_flagged_hours=int(forecasted.sum()),
                        high_demand_precision=tp/int(forecasted.sum()) if forecasted.any() else None,
                        high_demand_recall=tp/int(observed.sum()) if observed.any() else None)
            peaks.append({**identity,**peak})
            ramp=frame.groupby(["state","forecast_date"]).actual.diff().abs()
            cutoff=frame.state.map({s:r["absolute_hourly_ramp_90pct_mw"] for s,r in thresholds[dataset].items()})
            chosen=frame.loc[ramp>=cutoff]
            if len(chosen):
                ramps.append({**identity,**metrics(chosen.actual.to_numpy(),chosen.predicted.to_numpy())})
            if model=="naive":
                for state,g in frame.groupby("state"):
                    coverage.append({"dataset":dataset,"period":period,"state":state,"forecast_days":g.forecast_date.nunique(),"observed_hours":len(g)})
    table=pd.DataFrame(seed_rows)
    if table.empty:
        raise ValueError("No completed predictions")
    table.to_csv(output/"metrics_by_seed.csv",index=False)
    summary=table.groupby(["dataset","period","model","level"])[["mae","rmse","mape"]].agg(["mean","std"]).reset_index()
    summary.columns=["_".join(c).rstrip("_") if isinstance(c,tuple) else c for c in summary.columns]
    summary.to_csv(output/"metrics_mean_std.csv",index=False)
    pd.DataFrame(regional).to_csv(output/"regional_metrics.csv",index=False)
    pd.DataFrame(peaks).to_csv(output/"peak_metrics.csv",index=False)
    pd.DataFrame(coverage).to_csv(output/"coverage.csv",index=False)
    pd.DataFrame(ramps).to_csv(output/"ramp_metrics.csv",index=False)
    (output/"training_thresholds.json").write_text(json.dumps(thresholds,indent=2),encoding="utf-8")
    for (dataset,period),groups in frames.items():
        def members(model,level):
            return [groups[(model,level,s)] for s in plan["seeds"]] if model!="naive" else [groups[("naive","-",0)]]
        def contrast(a,b):
            result=paired_comparison(averaged_errors(a),averaged_errors(b))
            comparisons_by_seed=[float(np.abs(c.predicted-c.actual).mean())<float(np.abs(r.predicted-r.actual).mean()) for c,r in zip(a,b if len(b)>1 else b*len(a))]
            return {**result,"wins_every_seed":all(comparisons_by_seed),"status":conclusion(result,all(comparisons_by_seed))}
        for level in ["B","D"]:
            cand=members("multiscale_stgnn",level)
            for model in ["base_stgnn","single_scale_stgnn","naive"]:
                result=contrast(cand,members(model,level))
                comparisons.append({"dataset":dataset,"period":period,"level":level,"candidate":"multiscale_stgnn","reference":model,
                                    **result})
        for model in ["base_stgnn","multiscale_stgnn","single_scale_stgnn"]:
            for before,after,addition in [("B","D","Weather given calendars")]:
                feature_effects.append({"dataset":dataset,"period":period,"model":model,"before":before,"after":after,"addition":addition,
                                       **contrast(members(model,after),members(model,before))})
        candidate_level=selection[dataset]["multiscale_stgnn"]["selected_level"]
        for model in ["base_stgnn","naive"]:
            reference_level="-" if model=="naive" else selection[dataset][model]["selected_level"]
            selected_comparisons.append({"dataset":dataset,"period":period,"candidate_level":candidate_level,"reference":model,
                "reference_level":reference_level,**contrast(members("multiscale_stgnn",candidate_level),members(model,reference_level))})
        selected_comparisons.append({"dataset":dataset,"period":period,"candidate_level":"D","reference":"single_scale_stgnn","reference_level":"D",
                                    **contrast(members("multiscale_stgnn","D"),members("single_scale_stgnn","D"))})
        for metric in ["mae","rmse","mape"]:
            grid=summary.loc[summary.dataset.eq(dataset)&summary.period.eq(period)&~summary.model.eq("single_scale_stgnn")].pivot(index="level",columns="model",values=f"{metric}_mean")
            grid=grid.reindex(["-","B","D"])
            grid.to_csv(output/f"{dataset}_{period}_{metric}_matrix.csv")
    paired_table=pd.DataFrame(comparisons)
    paired_table.to_csv(output/"paired_comparisons.csv",index=False)
    pd.DataFrame(feature_effects).to_csv(output/"feature_effects.csv",index=False)
    pd.DataFrame(selected_comparisons).to_csv(output/"selected_comparisons.csv",index=False)
    hypotheses=[]
    for dataset,question in [("brazil","H1: improve on the base STGNN in Brazil"),("canada","H2: improvement persists on HFED")]:
        periods=paired_table.loc[paired_table.dataset.eq(dataset)&paired_table.level.eq("D")&paired_table.reference.eq("base_stgnn")]
        for row in periods.itertuples():
            status="Exploratory support" if row.upper_95<0 and row.wins_every_seed else "Not supported" if row.lower_95>0 else "Inconclusive"
            hypotheses.append({"hypothesis":question,"dataset":dataset,"period":row.period,"status":status,
                               "difference_mw":row.difference_mw,"lower_95":row.lower_95,"upper_95":row.upper_95})
    save={"scope":"Historical periods were previously inspected; intervals are descriptive, unadjusted date-block comparisons conditional on three fixed seeds",
          "H1_H2":hypotheses,"H3_selected_configuration_baselines":[r for r in selected_comparisons if r["reference"]!="single_scale_stgnn"],
          "H4_input_contributions":feature_effects,
          "temporal_scale_control":[r for r in selected_comparisons if r["reference"]=="single_scale_stgnn"],
          "confirmation":"Untouched confirmation data remains required for new confirmatory claims"}
    (output/"hypotheses.json").write_text(json.dumps(save,indent=2),encoding="utf-8")
    (output/"verification.json").write_text(json.dumps({"matched_keys_and_actuals":True,"files_verified":len(table),"seed_metrics_recomputed":True},indent=2),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    report(parser.parse_args().results)
