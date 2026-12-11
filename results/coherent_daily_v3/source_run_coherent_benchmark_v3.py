"""Run the protocol-v3 matched daily-curve matrix (B/D only); preserve v1, v2 and older experiments.

v3 = v2 features/settings/matrix, but the graph embedding is STAGE-1 TRAINED
instead of random-frozen. Paper fact: Orji et al. 2025 never trains the encoder
("initialize-and-freeze", §3 Block 1); the paper's only trained-encoder variant
is the Table 4 end-to-end ablation, which is exactly the procedure stage 1
follows: train encoder + base temporal model jointly on forecasting MSE, one
run per dataset at level D, seed 42. Stage 2 freezes the trained encoder and
retrains temporal models from scratch on its cached embeddings. The ONLY
v2->v3 difference in stage-2 fits is the embedding tensor.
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

from src.data.coherent_benchmark_v3 import PROTOCOL, LEVELS, prepare, inputs, hash_file
from src.models.stgnn_v3 import (create_model_v3, TrainableDailyGridAware,
                                  GraphEncoder, trained_embedding_from_state)
from src.models.stgnn.grid_aware import GridAware
from src.models.stgnn.cuda_training import CapturedSequenceStep, TensorPreservingPlateau
from src.models.checkpoint_io import save_checkpoint, save_json, atomic_bytes
from src.evaluation.experiment_plan import validate_frozen_plan

MODELS = ["base_stgnn", "multiscale_stgnn"]
V2_LEVELS = ["B", "D"]
V3_LEVELS = ["B", "D"]
STAGE1 = {"vehicle": "base_stgnn (TrainableDailyGridAware: live GAT encoder + GRU 128 + 24h head)",
          "level": "D", "seed": 42,
          "procedure": "Paper Table 4 end-to-end ablation: encoder + temporal model trained jointly on forecasting MSE. NOT a paper stage-1 pretraining step (no such step exists in the paper or public code); this is our labelled choice for 'trained encoder'.",
          "paper_reference": "Orji et al. 2025 §3 Block 1 (initialize-and-freeze) and §4.6; public code model_definition.py precompute_embeddings() detaches embeddings; Table 4 'Trained End-to-End' ablation."}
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


def train_neural(data, model_name, level, seed, path, args, embedding=None, trainable=False):
    torch.manual_seed(seed)
    tensors, names = tensor_inputs(data, level, args.device)
    x, future, y, anchor, nodes = tensors
    if trainable:
        model = TrainableDailyGridAware(data, x.shape[-1], future.shape[-1]).to(args.device)
    else:
        model = create_model_v3(model_name, data, x.shape[-1], future.shape[-1], embedding=embedding).to(args.device)
    captured = args.device == "cuda" and not trainable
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
    if trainable:
        graph_note="Stage-1 LIVE edge-aware GATv2 (trained end-to-end with temporal model; paper Table 4 ablation procedure)"
    elif embedding is not None:
        graph_note="Stage-1 TRAINED edge-aware GATv2 embedding (frozen for stage 2); channels 64, heads 2, one-hop and two-hop branches; projection 32"
    else:
        graph_note="Frozen edge-aware GATv2, channels 64, heads 2, one-hop and two-hop branches; projection 32"
    parameters.update(learning_rate=lr,weight_decay=SETTINGS["weight_decay"][model_name],
        temporal_hidden=64 if model_name=="lstm" else 128,layers=1,
        graph="None" if model_name=="lstm" else graph_note)
    if model_name.endswith("scale_stgnn"):
        parameters.update(temporal_channels=64,kernel_size=3,convolutions_per_branch=2,
                          dilations=[1,1,1] if model_name=="single_scale_stgnn" else [1,2,4],fusion="softmax gate",residual="available-history daily anchor")
    return {"model":model_name,"level":level,"seed":seed,"best_epoch":best_epoch,"epochs":len(history),
            "validation_mae":best,"input_features":names,"future_calendar":future.shape[-1]>0,
            "parameters":parameters,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds":time.monotonic()-started}


def pretrain_encoder(data, dataset, output, args):
    """Stage 1: train the graph encoder end-to-end (paper Table 4 ablation procedure).

    One run per dataset: base temporal model, level D, seed 42, same settings as
    stage 2. Returns the trained embedding tensor (CPU float32) and writes
    embeddings/<dataset>/stage1/{fit.json,best.pt,latest.pt,history.json},
    trained_embedding.pt, encoder_state.pt and stage1_summary.json.
    Resume-safe: if the embedding file and fit.json already exist, reloads them.
    """
    folder = output / "embeddings" / dataset / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    embedding_path = output / "embeddings" / dataset / "trained_embedding.pt"
    summary_path = output / "embeddings" / dataset / "stage1_summary.json"
    if embedding_path.exists() and (folder / "fit.json").exists():
        print(json.dumps({"dataset": dataset, "stage": "stage1_reuse",
                          "embedding": str(embedding_path)}), flush=True)
        return torch.load(embedding_path, map_location="cpu", weights_only=True)
    level, seed = STAGE1["level"], STAGE1["seed"]
    # Init-match check: stage-1 encoder must start from the same random weights
    # as v2's frozen embedding (same seed, same construction order). Recorded, not fatal.
    _tensors, _names = tensor_inputs(data, level, "cpu")
    _x, _future = _tensors[0], _tensors[1]
    torch.manual_seed(seed)
    probe = TrainableDailyGridAware(data, _x.shape[-1], _future.shape[-1])
    with torch.no_grad():
        probe_emb = probe.encoder().detach()
    torch.manual_seed(seed)
    spec = dict(data, features=list(range(_x.shape[-1])), horizons=list(range(1, 25)))
    frozen = GridAware(spec, backbone="gru")
    init_match = bool(torch.allclose(probe_emb, frozen.embedding, atol=0))
    init_max_diff = float((probe_emb - frozen.embedding).abs().max())
    del probe, frozen, _tensors
    print(json.dumps({"dataset": dataset, "stage": "stage1_fitting", "level": level, "seed": seed,
                      "init_match_v2_frozen": init_match, "init_max_diff": init_max_diff}), flush=True)
    fit = train_neural(data, "base_stgnn", level, seed, folder, args, trainable=True)
    save_json(fit, folder / "fit.json")
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    encoder_state = {k.removeprefix("encoder."): v.cpu() for k, v in saved["state_dict"].items()
                     if k.startswith("encoder.")}
    embedding = trained_embedding_from_state(encoder_state, data, device="cpu")
    torch.save(embedding, embedding_path)
    torch.save(encoder_state, output / "embeddings" / dataset / "encoder_state.pt")
    summary = {"dataset": dataset, "stage": 1, "vehicle": STAGE1["vehicle"], "level": level, "seed": seed,
               "procedure": STAGE1["procedure"], "paper_reference": STAGE1["paper_reference"],
               "init_match_v2_frozen": init_match, "init_max_diff": init_max_diff,
               "best_epoch": fit["best_epoch"], "validation_mae": fit["validation_mae"],
               "embedding_file": str(embedding_path), "embedding_sha256": hash_file(embedding_path),
               "embedding_shape": list(embedding.shape)}
    save_json(summary, summary_path)
    print(json.dumps({"dataset": dataset, "stage": "stage1_complete", "validation_mae": fit["validation_mae"],
                      "best_epoch": fit["best_epoch"]}), flush=True)
    return embedding


def predict(data, model, level, seed, path, ids, device, embedding=None):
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
        network=create_model_v3(model,data,x.shape[-1],future.shape[-1],embedding=embedding).to(device)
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
    parser.add_argument("--output",type=Path,default=ROOT/"results/coherent_daily_v3")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__).resolve(),ROOT/"src/data/coherent_benchmark_v3.py",ROOT/"src/models/stgnn_v3.py",
             ROOT/"src/models/multiscale_stgnn.py",
             ROOT/"src/models/stgnn/grid_aware.py",ROOT/"src/models/stgnn/cuda_training.py",ROOT/"src/data/dataset_study.py",
             ROOT/"scripts/report_coherent_benchmark_v3.py",ROOT/"src/evaluation/peak_time.py"]
    prepared={}
    for dataset in ["brazil","canada"]:
        print(json.dumps({"dataset":dataset,"stage":"preparing"}),flush=True)
        cache=ROOT/f"data/processed/coherent_daily_v3/{dataset}"
        data=prepare(ROOT,dataset,cache)
        prepared[dataset]={"cache":str(cache),"hash":data["arrays_sha256"],"split_sizes":data["split_sizes"]}
        del data; gc.collect()
    plan={"protocol":PROTOCOL,"settings":SETTINGS,"seeds":SEEDS,"models":MODELS,"levels":{k:LEVELS[k] for k in V2_LEVELS},
          "v3_changes":{"calendar":"v2 calendar kept: 15 values (day-before/day-after holiday flags, evening 15-19 flag)",
                        "matrix":"B and D only; base_stgnn, multiscale_stgnn, single_scale_stgnn; no xgboost/lstm/E in v3",
                        "encoder":"Stage 1 trains the GAT encoder end-to-end with the base temporal model on forecasting MSE (paper Table 4 ablation procedure), one run per dataset at level D, seed 42; stage 2 freezes the trained encoder and retrains temporal models from scratch on its cached embeddings. The ONLY v2->v3 difference in stage-2 fits is the embedding tensor (random-frozen vs trained-frozen).",
                        "paper_correction":"The paper does NOT pretrain the encoder. Orji et al. 2025 §3 Block 1: the GAT encoder is a fixed, non-trainable module, Xavier-initialized and frozen (initialize-and-freeze); public code detaches embeddings in precompute_embeddings(). The paper's only trained-encoder variant is the Table 4 end-to-end ablation. v3 stage 1 follows that ablation's procedure; it is our labelled choice, not a paper stage-1 step.",
                        "target":"Ontario evening hours (15-19), where v1 multiscale lost to base by 12.1 MW (Canada test2025, level D, seed-mean); v2 closed the gap (multiscale-base -8.3 MW). v3 asks whether a TRAINED encoder changes the multiscale-vs-single-scale tie (v2: tie everywhere).",
                        "v1_v2_reference":"results/coherent_daily_v1 and results/coherent_daily_v2 (untouched)"},
          "stage1":STAGE1,
          "datasets":prepared,"source_sha256":{p.relative_to(ROOT).as_posix():hash_file(p) for p in sources},
          "device":args.device,"proposed_model":"Multi-Scale Temporal STGNN with stage-1 TRAINED graph encoder (v2 calendar: +day-before/day-after holiday flags, +evening 15-19 flag); trained-frozen graph embedding, 1/2/4 temporal dilations, gated fusion, GRU and daily residual",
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
    embeddings={}
    def load_embedding(dataset):
        p=args.output/"embeddings"/dataset/"trained_embedding.pt"
        if not p.exists():
            raise FileNotFoundError(f"Stage-1 trained embedding missing for {dataset}: {p} (run stage 1 first)")
        return torch.load(p,map_location="cpu",weights_only=True)
    if args.stage in ["fit","all"]:
        for dataset in prepared:
            data=prepare(ROOT,dataset,Path(prepared[dataset]["cache"]))
            embeddings[dataset]=pretrain_encoder(data,dataset,args.output,args)
            del data; gc.collect()
    elif args.stage=="evaluate":
        for dataset in prepared:
            embeddings[dataset]=load_embedding(dataset)
    if args.stage in ["fit","all"]:
        for dataset in prepared:
            data=prepare(ROOT,dataset,Path(prepared[dataset]["cache"]))
            for model,level,seed in matrix(dataset):
                folder=location(args.output,dataset,model,level,seed); folder.mkdir(parents=True,exist_ok=True)
                if (folder/"fit.json").exists():
                    continue
                print(json.dumps({"dataset":dataset,"model":model,"level":level,"seed":seed,"stage":"fitting"}),flush=True)
                fit=train_xgb(data,level,seed,folder,args.device) if model=="xgboost" else train_neural(data,model,level,seed,folder,args,embedding=embeddings[dataset])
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
                    values=predict(data,model,level,seed,folder,ids,args.device,embedding=embeddings[dataset])
                    predictions_frame(data,ids,values).to_parquet(out,index=False)
            del data; gc.collect()
        from scripts.report_coherent_benchmark_v3 import report
        report(args.output)


if __name__=="__main__":
    main()
