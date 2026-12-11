import json
import numpy as np
import pandas as pd

from scripts.report_coherent_benchmark import paired_comparison,metrics


def test_paired_intervals_use_matching_keys_and_seed_averaged_absolute_errors():
    dates=pd.date_range("2025-01-01",periods=14,freq="D")
    actual=np.full(len(dates)*24,100.)
    keys=pd.DataFrame({"forecast_date":np.repeat(dates,24),"state":"ON","horizon":np.tile(np.arange(1,25),len(dates)),"actual":actual})
    a=keys.assign(absolute_error=2.)
    b=keys.assign(absolute_error=5.)
    result=paired_comparison(a,b)
    assert result["difference_mw"]==result["lower_95"]==result["upper_95"]==-3.
    assert result["n_obs"]==14*24


def test_shared_mape_exclusion_is_explicit_and_does_not_change_mae():
    result=metrics(np.array([0.,5.,100.]),np.array([1.,6.,110.]))
    assert result["mape_n_excluded"]==2
    assert result["mape"]==10.
    assert result["mae"]==4.


def test_complete_report_matrix_peaks_and_hypotheses(tmp_path):
    from scripts.report_coherent_benchmark import report
    seeds=[42,123,456]
    datasets={}
    selections={}
    for dataset,states,year in [("brazil",["AC","AL"],2019),("canada",["ON","QC"],2025)]:
        cache=tmp_path/f"cache_{dataset}"; cache.mkdir()
        truth=np.array([100+np.arange(24),200+np.arange(24)]*2,dtype=float)
        np.savez(cache/"arrays.npz",actual=truth,nodes=np.array([0,1,0,1]),split_train=np.arange(4))
        (cache/"metadata.json").write_text(json.dumps({"states":states}),encoding="utf-8")
        datasets[dataset]={"cache":str(cache)}
        selections[dataset]={m:{"selected_level":"D"} for m in ["xgboost","lstm","base_stgnn","multiscale_stgnn"]}
        dates=pd.date_range(f"{year}-07-01",periods=14,freq="D")
        rows=[]
        for date in dates:
            for node,state in enumerate(states):
                for hour in range(24):
                    rows.append({"forecast_date":date,"state":state,"horizon":hour+1,
                        "issued_at":date-pd.Timedelta(hours=1),"target_at":date+pd.Timedelta(hours=hour),"actual":100+node*100+hour})
        base=pd.DataFrame(rows)
        entries=[("naive","-",0,8.)]
        for model,error in [("xgboost",5.),("lstm",6.),("base_stgnn",4.),("multiscale_stgnn",2.)]:
            entries.extend((model,level,seed,error+3-i) for i,level in enumerate("ABCD") for seed in seeds)
        entries.extend(("single_scale_stgnn","D",s,3.) for s in seeds)
        if dataset=="brazil": entries.extend(("base_stgnn","E",s,3.) for s in seeds)
        for model,level,seed,error in entries:
            folder=tmp_path/dataset/model/level/f"seed_{seed}"; folder.mkdir(parents=True)
            base.assign(predicted=base.actual+error).to_parquet(folder/f"predictions_test{year}.parquet",index=False)
    (tmp_path/"plan.json").write_text(json.dumps({"datasets":datasets,"seeds":seeds}),encoding="utf-8")
    (tmp_path/"validation_selection.json").write_text(json.dumps({"datasets":selections}),encoding="utf-8")
    report(tmp_path)
    grid=pd.read_csv(tmp_path/"brazil_test2019_mae_matrix.csv",index_col=0)
    assert grid.loc["D","multiscale_stgnn"]==2.
    assert pd.isna(grid.loc["A","naive"])
    assert grid.loc["-","naive"]==8.
    assert len(pd.read_csv(tmp_path/"feature_effects.csv"))==32
    hypotheses=json.loads((tmp_path/"hypotheses.json").read_text(encoding="utf-8"))
    assert all(r["status"]=="Exploratory support" for r in hypotheses["H1_H2"])
    assert pd.read_csv(tmp_path/"peak_metrics.csv").peak_hour_mae.eq(0).all()
