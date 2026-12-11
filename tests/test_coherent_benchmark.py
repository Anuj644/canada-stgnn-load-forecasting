import numpy as np
import pandas as pd
import pytest
import torch

from src.data.coherent_benchmark import day_grid,daily_naive,assign_splits,inputs
from src.models.multiscale_stgnn import create_model


def toy_data(n=32):
    rng=np.random.default_rng(9)
    nodes=np.arange(n)%2
    actual=np.full((n,24),100,dtype="float32")+nodes[:,None]*100
    return {"dataset":"canada","states":["ON","QC"],"features":[f"f{i}" for i in range(20)],
        "dynamic":rng.normal(size=(n,24,20)).astype("float32"),"future":rng.normal(size=(n,24,12)).astype("float32"),
        "actual":actual,"anchor":actual-2,"nodes":nodes,"center":np.array([100.,200.]),"scale":np.array([10.,20.]),
        "node_x":np.array([[0.,1.],[1.,0.]],dtype="float32"),"edge_index":np.array([[0,1],[1,0]]),
        "edge_features":np.ones((2,1),dtype="float32"),"splits":{"train":np.arange(20),"validation":np.arange(20,28),"test":np.arange(28,32)}}


@pytest.mark.parametrize("zone",["Etc/GMT+3","America/Toronto","America/St_Johns"])
def test_only_24_completed_hours_and_next_day_targets(zone):
    issue,history,targets=day_grid("2024-02-03",zone)
    assert len(history)==len(targets)==24
    assert history[-1]+pd.Timedelta(hours=1)==issue
    assert targets[0]==issue+pd.Timedelta(hours=1)


def test_naive_final_hour_uses_latest_history_not_unfinished_or_older_daily_curve():
    _,history,targets=day_grid("2024-02-03","America/Toronto")
    values=np.arange(24,dtype=float)
    predicted,fallback=daily_naive(values,history,targets,"America/Toronto")
    np.testing.assert_array_equal(predicted[:23],values[1:])
    assert predicted[-1]==values[-1]
    assert fallback.sum()==1 and fallback[-1]
    values[4]=np.nan
    predicted,fallback=daily_naive(values,history,targets,"America/Toronto")
    assert np.isfinite(predicted).all() and fallback.sum()==2


def test_dst_and_fixed_brazil_clock_are_not_confused():
    assert len(day_grid("2024-03-10","America/Toronto")[2])==23
    assert len(day_grid("2024-11-03","America/Toronto")[2])==25
    assert len(day_grid("2018-11-04","Etc/GMT+3")[2])==24


def test_feature_ablations_remove_weather_masks_and_known_calendars():
    data=toy_data()
    before={level:inputs(data,level) for level in ["A","B","C","D"]}
    data["dynamic"][:,:,1:4]=999
    data["dynamic"][:,:,5:8]=999
    for level in ["A","B"]:
        np.testing.assert_array_equal(before[level][0],inputs(data,level)[0])
    assert before["A"][1].shape[-1]==before["C"][1].shape[-1]==0
    assert before["B"][1].shape[-1]==before["D"][1].shape[-1]==12
    assert [before[l][0].shape[-1] for l in ["A","B","C","D"]]==[2,14,8,20]


@pytest.mark.parametrize("model",["lstm","base_stgnn","multiscale_stgnn","single_scale_stgnn"])
def test_every_model_produces_full_curve_and_backpropagates(model):
    data=toy_data(4)
    network=create_model(model,data,2,12)
    prediction=network(torch.randn(4,24,2),torch.tensor(data["nodes"]),torch.randn(4,24,12),torch.randn(4,24))
    assert prediction.shape==(4,24)
    prediction.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in network.parameters())


def test_single_scale_control_matches_parameter_count_and_graph_is_present():
    data=toy_data(4)
    torch.manual_seed(42); full=create_model("multiscale_stgnn",data,2,0)
    torch.manual_seed(42); control=create_model("single_scale_stgnn",data,2,0)
    assert sum(p.numel() for p in full.parameters())==sum(p.numel() for p in control.parameters())
    torch.testing.assert_close(full.embedding,control.embedding)
    assert not full.embedding.requires_grad
    changed=dict(data,node_x=data["node_x"]+np.array([[2.,-1.],[0.,3.]]))
    torch.manual_seed(42); other=create_model("multiscale_stgnn",changed,2,0)
    assert not torch.allclose(full.embedding,other.embedding)


def test_xgboost_full_curve_checkpoint_roundtrip(tmp_path,monkeypatch):
    from scripts.run_coherent_benchmark import train_xgb,predict,SETTINGS
    import json
    monkeypatch.setitem(SETTINGS,"xgboost",dict(SETTINGS["xgboost"],n_estimators=5,early_stopping_rounds=2,max_depth=2))
    data=toy_data()
    result=train_xgb(data,"A",42,tmp_path,"cpu")
    (tmp_path/"fit.json").write_text(json.dumps(result),encoding="utf-8")
    values=predict(data,"xgboost","A",42,tmp_path,data["splits"]["test"],"cpu")
    assert values.shape==(4,24) and np.isfinite(values).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("model_name",["lstm","base_stgnn","multiscale_stgnn"])
def test_real_cuda_training_and_checkpoint_roundtrip(model_name,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts.run_coherent_benchmark import train_neural,predict,SETTINGS
    import json
    monkeypatch.setitem(SETTINGS,"epochs",2)
    data=toy_data(1100)
    data["splits"]={"train":np.arange(1024),"validation":np.arange(1024,1080),"test":np.arange(1080,1100)}
    result=train_neural(data,model_name,"D",42,tmp_path,SimpleNamespace(device="cuda"))
    assert result["epochs"]==2 and np.isfinite(result["validation_mae"])
    (tmp_path/"fit.json").write_text(json.dumps(result),encoding="utf-8")
    prediction=predict(data,model_name,"D",42,tmp_path,data["splits"]["test"],"cuda")
    assert prediction.shape==(20,24) and np.isfinite(prediction).all()


def test_live_request_does_not_consume_targets_or_more_than_24_input_hours():
    from src.data.coherent_forecast import make_request
    data=toy_data()
    data.update(weather_center=[0,0,0,0],weather_scale=[1,1,1,1])
    _,history,targets=day_grid("2025-01-15","America/Toronto")
    index=pd.date_range(history[0]-pd.Timedelta(days=7),targets[-1],freq="h")
    demand=pd.Series(100.,index=index)
    weather=pd.DataFrame({"temperature_c":5.,"relative_humidity":70.,"wind_speed":36.},index=index)
    first,_=make_request(data,"ON","2025-01-15",demand,weather,set())
    demand.loc[demand.index<history[0]]=99999
    demand.loc[targets]=np.nan
    weather.loc[targets]=99999
    second,_=make_request(data,"ON","2025-01-15",demand,weather,set())
    for key in ["dynamic","future","anchor","nodes"]:
        np.testing.assert_array_equal(first[key],second[key])
    assert np.isnan(second["actual"]).all()
    assert second["dynamic"][0,0,3]==10.


@pytest.mark.parametrize("state",["ON","NL"])
def test_serving_features_match_the_new_frozen_daily_cache(state):
    from pathlib import Path
    from src.data.coherent_benchmark import load
    from src.data.coherent_forecast import make_request
    from src.data.benchmark_forecast import request_observations
    root=Path(__file__).resolve().parents[1]
    cache=root/"data/processed/coherent_daily_v1/canada"
    if not (cache/"metadata.json").exists():
        pytest.skip("Prepared daily cache required")
    data=load(cache)
    records=data["records"]
    candidates=records.loc[records.state.eq(state)&records.forecast_date.between("2025-01-10","2025-01-25")]
    row=candidates.iloc[0]; idx=candidates.index[0]
    demand,weather,holidays,_,_=request_observations(root,state,row.forecast_date)
    request,context=make_request(data,state,row.forecast_date,demand,weather,holidays)
    for name in ["dynamic","future","anchor","actual","nodes"]:
        np.testing.assert_allclose(request[name][0],data[name][idx],rtol=1e-6,atol=1e-5)
    assert context["issued_at"]==row.issued_at
