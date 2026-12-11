"""Run the protocol-v2 matched daily-curve matrix (B/D only); preserve v1 and older experiments.

v2 adds day-before/day-after holiday flags and an evening (15-19 local) flag to
the calendar block. Same settings, seeds, splits and selection rule as v1.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.data.coherent_benchmark_v2 import PROTOCOL, LEVELS, prepare, inputs, hash_file
from src.models.multiscale_stgnn import create_model
from src.models.stgnn.cuda_training import CapturedSequenceStep, TensorPreservingPlateau
from src.models.checkpoint_io import save_checkpoint, save_json, atomic_bytes
from src.evaluation.experiment_plan import validate_frozen_plan

MODELS=["base_stgnn","multiscale_stgnn"]
V2_LEVELS=["B","D"]
SEEDS=[42,123,456]
SETTINGS={"batch_size":32,"epochs":100,"early_stopping":10,"scheduler_factor":.1,"scheduler_patience":5,
          "optimizer":"Adam","loss":"MSE on per-region standardized demand","checkpoint":"raw-MW validation MAE",
          "learning_rates":{"lstm":1.42e-4,"base_stgnn":2.11e-4,"multiscale_stgnn":2.11e-4,"single_scale_stgnn":2.11e-4},
          "weight_decay":{"lstm":5.76e-5,"base_stgnn":3.62e-5,"multiscale_stgnn":3.62e-5,"single_scale_stgnn":3.62e-5},
          "xgboost":{"n_estimators":500,"max_depth":6,"learning_rate":.05,"subsample":.8,"colsample_bytree":.8,"early_stopping_rounds":50}}


def matrix(dataset):
    entries=[(m,level,s) for m in MODELS for level in V2_LEVELS for s in SEEDS]
    entries += [("single_scale_stgnn",level,s) for level in V2_LEVELS for s in SEEDS]
    return entries


def location(output,dataset,model,level,seed):
    return output/dataset/model/level/f"seed_{seed}"


def arrays(data,level):
    x,future,names=inputs(data,level)
    nodes=data["nodes"]
    y=((data["actual"]-data["center"][nodes,None])/data["scale"][nodes,None]).astype("float32")
    anchor=((data["anchor"]-data["center"][nodes,None])/data["scale"][nodes,None]).astype("float32")
    return x,future,y,anchor,names


def tabular(data,x,future):
    region=np.eye(len(data["states"]),dtype="float32")[data["nodes"]]
    return np.concatenate([x.reshape(len(x),-1),future.reshape(len(x),-1),region],axis=1).astype("float32")


def train_xgb(data,level,seed,path,device):
    import xgboost as xgb
    x,future,y,_,names=arrays(data,level)
    features=tabular(data,x,future)
    tr,va=data["splits"]["train"],data["splits"]["validation"]
    settings=dict(SETTINGS["xgboost"])
    model=xgb.XGBRegressor(**settings,tree_method="hist",device=device,n_jobs=4,random_state=seed,
                           objective="reg:squarederror",eval_metric="mae")
    # A constant denominator separates weighted normalized MAE from raw MW MAE,
    # so sample weights=region scales select the same boosting iteration.
    weights=data["scale"][data["nodes"][va]]
    model.fit(features[tr],y[tr],eval_set=[(features[va],y[va])],sample_weight_eval_set=[weights],verbose=False)
    prediction=model.predict(features[va])*weights[:,None]+data["center"][data["nodes"][va],None]
    validation=float(np.abs(prediction-data["actual"][va]).mean())
    atomic_bytes(path/"best.json",model.get_booster().save_raw(raw_format="json"))
    save_json(model.evals_result(),path/"history.json")
    return {"model":"xgboost","level":level,"seed":seed,"best_epoch":int(model.best_iteration)+1,
            "validation_mae":validation,"input_features":names,"future_calendar":future.shape[-1]>0,
            "parameters":settings,"n_tabular_features":features.shape[1],
            "validation_weighting":"Region-scale weighted normalized MAE; proportional to pooled raw-MW MAE"}


def tensor_inputs(data,level,device):
    x,future,y,anchor,names=arrays(data,level)
    values=[x,future,y,anchor,data["nodes"]]
    tensors=[torch.as_tensor(a,device=device,dtype=torch.long if i==4 else torch.float32) for i,a in enumerate(values)]
    return tensors,names


def train_neural(data,model_name,level,seed,path,args):
    torch.manual_seed(seed)
    tensors,names=tensor_inputs(data,level,args.device)
    x,future,y,anchor,nodes=tensors
    model=create_model(model_name,data,x.shape[-1],future.shape[-1]).to(args.device)
    captured=args.device=="cuda"
    lr=SETTINGS["learning_rates"][model_name]
    optimizer=torch.optim.Adam(model.parameters(),lr=torch.tensor(lr,device=args.device) if captured else lr,
                               weight_decay=SETTINGS["weight_decay"][model_name],capturable=captured,foreach=False)
    scheduler=TensorPreservingPlateau(optimizer,factor=.1,patience=5)
    tr=torch.as_tensor(data["splits"]["train"],device=args.device)
    va=torch.as_tensor(data["splits"]["validation"],device=args.device)
    history=[]; first=0; best=float("inf"); best_epoch=0
    latest=path/"latest.pt"
    if latest.exists():
        state=torch.load(latest,map_location=args.device,weights_only=False)
        model.load_state_dict(state["state_dict"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first=state["epoch"]; best=state["best"]; best_epoch=state["best_epoch"]; history=state["history"]
        torch.set_rng_state(state["rng_cpu"].cpu())
        if captured:
            torch.cuda.set_rng_state(state["rng_cuda"].cpu())
    def loss_builder(ids,mask):
        prediction=model(x[ids],nodes[ids],future[ids],anchor[ids])
        return ((prediction-y[ids]).square()*mask[:,None]).sum()/(mask.sum()*24)
    step=CapturedSequenceStep(model,optimizer,loss_builder,32,16,args.device,initial_ids=tr) if captured else None
    scale=torch.as_tensor(data["scale"],device=args.device,dtype=torch.float32)
    started=time.monotonic()
    for epoch in range(first,SETTINGS["epochs"]):
        if epoch-best_epoch>=SETTINGS["early_stopping"] and first:
            break
        model.train()
        train_sum=torch.zeros((),device=args.device)
        order=tr[torch.randperm(len(tr),device=args.device)]
        stride=512 if step is not None else 32
        for offset in range(0,len(order),stride):
            ids=order[offset:offset+stride]
            if step is not None and len(ids)==stride:
                train_sum+=step(ids)*len(ids)
            else:
                for small in range(0,len(ids),32):
                    batch=ids[small:small+32]
                    optimizer.zero_grad(set_to_none=False)
                    loss=loss_builder(batch,torch.ones(len(batch),device=args.device))
                    loss.backward(); optimizer.step()
                    train_sum+=loss.detach()*len(batch)
        model.eval()
        absolute=torch.zeros((),device=args.device)
        with torch.inference_mode():
            for offset in range(0,len(va),256):
                ids=va[offset:offset+256]
                pred=model(x[ids],nodes[ids],future[ids],anchor[ids])
                absolute+=((pred-y[ids]).abs()*scale[nodes[ids],None]).sum()
        validation=float(absolute.item()/(len(va)*24))
        scheduler.step(validation)
        row={"epoch":epoch+1,"train_mse_standardized":float(train_sum.item()/len(tr)),"validation_mae":validation,"lr":float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        if validation<best:
            best,best_epoch=validation,epoch+1
            save_checkpoint({"state_dict":model.state_dict(),"model":model_name,"level":level,"seed":seed,
                "best_epoch":best_epoch,"validation_mae":best,"input_features":names,"future_dim":future.shape[-1]},path/"best.pt")
        save_checkpoint({"state_dict":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
            "epoch":epoch+1,"best":best,"best_epoch":best_epoch,"history":history,"rng_cpu":torch.get_rng_state(),
            "rng_cuda":torch.cuda.get_rng_state() if captured else None},latest)
        save_json(history,path/"history.json")
        if (epoch+1)%10==0:
            print(json.dumps({"model":model_name,"level":level,"seed":seed,**row}),flush=True)
        if epoch+1-best_epoch>=SETTINGS["early_stopping"]:
            break
    parameters={k:SETTINGS[k] for k in ["batch_size","epochs","early_stopping","scheduler_factor","scheduler_patience","optimizer","loss","checkpoint"]}
    parameters.update(learning_rate=lr,weight_decay=SETTINGS["weight_decay"][model_name],
        temporal_hidden=64 if model_name=="lstm" else 128,layers=1,
        graph="None" if model_name=="lstm" else "Frozen edge-aware GATv2, channels 64, heads 2, one-hop and two-hop branches; projection 32")
    if model_name.endswith("scale_stgnn"):
        parameters.update(temporal_channels=64,kernel_size=3,convolutions_per_branch=2,
                          dilations=[1,1,1] if model_name=="single_scale_stgnn" else [1,2,4],fusion="softmax gate",residual="available-history daily anchor")
    return {"model":model_name,"level":level,"seed":seed,"best_epoch":best_epoch,"epochs":len(history),
            "validation_mae":best,"input_features":names,"future_calendar":future.shape[-1]>0,
            "parameters":parameters,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds":time.monotonic()-started}


def predict(data,model,level,seed,path,ids,device):
    if model=="naive":
        return data["anchor"][ids]
    if model=="xgboost":
        import xgboost as xgb
        x,future,_,_,_=arrays(data,level)
        booster=xgb.Booster(params={"device":device})
        booster.load_model(bytearray((path/"best.json").read_bytes()))
        fitted=json.loads((path/"fit.json").read_text(encoding="utf-8"))
        p=booster.predict(xgb.DMatrix(tabular(data,x,future)[ids]),iteration_range=(0,fitted["best_epoch"]))
    else:
        tensors,_=tensor_inputs(data,level,device)
        x,future,_,anchor,nodes=tensors
        network=create_model(model,data,x.shape[-1],future.shape[-1]).to(device)
        saved=torch.load(path/"best.pt",map_location=device,weights_only=False)
        network.load_state_dict(saved["state_dict"]); network.eval()
        values=[]
        with torch.inference_mode():
            for offset in range(0,len(ids),256):
                idx=ids[offset:offset+256]
                values.append(network(x[idx],nodes[idx],future[idx],anchor[idx]).cpu().numpy())
        p=np.concatenate(values)
    nodes=data["nodes"][ids]
    return p*data["scale"][nodes,None]+data["center"][nodes,None]


def predictions_frame(data,ids,values):
    records=data["records"].iloc[ids]
    return pd.DataFrame({"state":np.repeat(records.state.to_numpy(),24),"issued_at":np.repeat(records.issued_at.to_numpy(),24),
        "forecast_date":np.repeat(records.forecast_date.to_numpy(),24),"horizon":np.tile(np.arange(1,25),len(ids)),
        "target_at":np.repeat(records.target_start.to_numpy(),24)+np.tile(np.arange(24),len(ids))*np.timedelta64(1,"h"),
        "actual":data["actual"][ids].ravel(),"predicted":values.ravel()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","fit","evaluate","all"])
    parser.add_argument("--output",type=Path,default=ROOT/"results/coherent_daily_v2")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__).resolve(),ROOT/"src/data/coherent_benchmark_v2.py",ROOT/"src/models/multiscale_stgnn.py",
             ROOT/"src/models/stgnn/grid_aware.py",ROOT/"src/models/stgnn/cuda_training.py",ROOT/"src/data/dataset_study.py",
             ROOT/"scripts/report_coherent_benchmark_v2.py",ROOT/"src/evaluation/peak_time.py"]
    prepared={}
    for dataset in ["brazil","canada"]:
        print(json.dumps({"dataset":dataset,"stage":"preparing"}),flush=True)
        cache=ROOT/f"data/processed/coherent_daily_v2/{dataset}"
        data=prepare(ROOT,dataset,cache)
        prepared[dataset]={"cache":str(cache),"hash":data["arrays_sha256"],"split_sizes":data["split_sizes"]}
        del data; gc.collect()
    plan={"protocol":PROTOCOL,"settings":SETTINGS,"seeds":SEEDS,"models":MODELS,"levels":{k:LEVELS[k] for k in V2_LEVELS},
          "v2_changes":{"calendar":"12 -> 15 values: +day-before-holiday, +day-after-holiday, +evening flag (local hours 15-19)",
                        "matrix":"B and D only; base_stgnn, multiscale_stgnn, single_scale_stgnn; no xgboost/lstm/E in v2",
                        "target":"Ontario evening hours (15-19), where v1 multiscale lost to base by 12.1 MW (Canada test2025, level D, seed-mean)",
                        "v1_reference":"results/coherent_daily_v1 (untouched)"},
          "datasets":prepared,"source_sha256":{p.relative_to(ROOT).as_posix():hash_file(p) for p in sources},
          "device":args.device,"proposed_model":"Multi-Scale Temporal STGNN (v2 calendar: +day-before/day-after holiday flags, +evening 15-19 flag); fixed graph embedding, 1/2/4 temporal dilations, gated fusion, GRU and daily residual",
          "environment":{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"pandas":pd.__version__,
                         "gpu":torch.cuda.get_device_name(0) if args.device=="cuda" else None},
          "controls":"Single-scale same-parameter STGNN at B and D; not another primary model family",
          "selection":"Proposed architecture is predeclared, not chosen from test winners. Reference GRU selected in the preceding endpoint-validation experiment.",
          "budget":"One fixed reported setting per baseline and predeclared extension; no claim of exhaustive or equal Optuna search",
          "primary_architecture_comparison":"Matched B and D versus B and D, both countries; validation-first selection, then per-region (Ontario) and per-hour (15-19) breakdowns before any test claim",
          "status":"Exploratory matched historical evaluation; new untouched confirmation still required"}
    path=args.output/"plan.json"
    if path.exists():
        validate_frozen_plan(json.loads(path.read_text(encoding="utf-8")),plan)
    else:
        if args.stage=="evaluate":
            raise FileNotFoundError("Fit the declared matrix first")
        save_json(plan,path)
        for source in sources:
            shutil.copyfile(source,args.output/f"source_{source.name}")
    if args.stage=="prepare":
        return
    if args.stage in ["fit","all"]:
        for dataset in prepared:
            data=prepare(ROOT,dataset,Path(prepared[dataset]["cache"]))
            for model,level,seed in matrix(dataset):
                folder=location(args.output,dataset,model,level,seed); folder.mkdir(parents=True,exist_ok=True)
                if (folder/"fit.json").exists():
                    continue
                print(json.dumps({"dataset":dataset,"model":model,"level":level,"seed":seed,"stage":"fitting"}),flush=True)
                fit=train_xgb(data,level,seed,folder,args.device) if model=="xgboost" else train_neural(data,model,level,seed,folder,args)
                save_json(fit,folder/"fit.json")
                print(json.dumps({"dataset":dataset,"stage":"fit_complete","model":model,"level":level,"seed":seed,"validation_mae":fit["validation_mae"]}),flush=True)
                gc.collect()
                if args.device=="cuda": torch.cuda.empty_cache()
            del data; gc.collect()
    # Refuse any test prediction until the entire declared two-dataset fit matrix is complete.
    for dataset in prepared:
        if not all((location(args.output,dataset,*entry)/"fit.json").exists() for entry in matrix(dataset)):
            raise ValueError("Training matrix incomplete: no test evaluation permitted")
    selected={}
    for dataset in prepared:
        selected[dataset]={}
        for model in MODELS:
            means={level:float(np.mean([json.loads((location(args.output,dataset,model,level,s)/"fit.json").read_text(encoding="utf-8"))["validation_mae"] for s in SEEDS])) for level in V2_LEVELS}
            selected[dataset][model]={"selected_level":min(means,key=means.get),"mean_validation_mae":means}
    save_json({"rule":"Lowest mean validation raw-MW MAE across three seeds, B and D only; computed before test predictions", "datasets":selected},args.output/"validation_selection.json")
    if args.stage in ["evaluate","all"]:
        for dataset in prepared:
            data=prepare(ROOT,dataset,Path(prepared[dataset]["cache"]))
            for model,level,seed in [("naive","-",0),*matrix(dataset)]:
                folder=location(args.output,dataset,model,level,seed); folder.mkdir(parents=True,exist_ok=True)
                for period,ids in data["splits"].items():
                    if not period.startswith("test"): continue
                    out=folder/f"predictions_{period}.parquet"
                    if out.exists(): continue
                    values=predict(data,model,level,seed,folder,ids,args.device)
                    predictions_frame(data,ids,values).to_parquet(out,index=False)
            del data; gc.collect()
        from scripts.report_coherent_benchmark_v2 import report
        report(args.output)


if __name__=="__main__":
    main()
