"""Re-run frozen final-model inference for explicitly selected low-error days."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from src.data.coherent_benchmark_v5 import load
from scripts import run_coherent_benchmark_v7 as runner

OUT=Path(__file__).resolve().parent
MODEL=ROOT/'results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42'
saved=pd.read_parquet(MODEL/'predictions_test2025.parquet').dropna(subset=['actual','predicted']).copy()
saved['ae']=(saved.predicted-saved.actual).abs()
saved['ape']=saved.ae/saved.actual.abs()*100
rank=saved.groupby(['state','forecast_date']).agg(n=('horizon','count'),mae=('ae','mean'),mape=('ape','mean'))
rank=rank[rank.n==24]
rank.to_csv(OUT/'forecast_example_selection.csv')
selected=[('minimum_mae',rank.mae.idxmin()),('minimum_mape',rank.mape.idxmin())]
data=load(ROOT/'data/processed/coherent_daily_v5/canada')
runner.load_graphs(ROOT/'results/coherent_daily_v7')
config=json.loads((MODEL/'fit.json').read_text())['parameters']['config']
torch.set_num_threads(4)
examples=[]
for criterion,(state,day) in selected:
    date=str(pd.Timestamp(day).date())
    records=data['records']
    split=np.asarray(data['splits']['test2025'])
    same_day=pd.to_datetime(records.iloc[split].forecast_date).dt.date.eq(pd.Timestamp(day).date()).to_numpy()
    ids=split[same_day]
    prediction=runner.predict(data,config,'D',42,MODEL,ids,'cpu')
    frame=runner.predictions_frame(data,ids,prediction)
    frame=frame[frame.state.eq(state)].sort_values('horizon').copy()
    assert len(frame)==24 and frame.actual.notna().all()
    reference=saved[saved.state.eq(state)&pd.to_datetime(saved.forecast_date).eq(pd.Timestamp(day))].sort_values('horizon')
    max_delta=float(np.max(np.abs(frame.predicted.to_numpy()-reference.predicted.to_numpy())))
    # CPU replay of the CUDA evaluation can differ slightly with backend/batch shape.
    # Bound that difference explicitly and report metrics from the fresh forecast.
    assert max_delta<.25,('Checkpoint replay differs materially from recorded forecast',state,date,max_delta)
    # Confirm that target actuals do not influence the model's forecast.
    no_targets=dict(data,actual=np.full_like(data['actual'],np.nan))
    blind=runner.predict(no_targets,config,'D',42,MODEL,ids,'cpu')
    assert np.array_equal(prediction,blind),'Forecast depends on target actuals'
    error=frame.predicted-frame.actual
    mae=float(error.abs().mean());rmse=float(np.sqrt(np.mean(error**2)));mape=float((error.abs()/frame.actual.abs()*100).mean())
    csv_path=OUT/f'forecast_{state}_{date}.csv';frame.to_csv(csv_path,index=False)
    examples.append({'selection':criterion,'state':state,'forecast_date':date,'issued_at_utc':str(frame.issued_at.iloc[0]),'mae_mw':mae,'rmse_mw':rmse,'mape_percent':mape,'hours':24,'max_difference_vs_saved_mw':max_delta,'target_invariance_verified':True,'csv':csv_path.name,'actual':frame.actual.tolist(),'forecast':frame.predicted.tolist()})
summary={'model':'dyn_gcn_intertie','level':'D','seed':42,'checkpoint_sha256':hashlib.sha256((MODEL/'best.pt').read_bytes()).hexdigest(),'selection_pool':'2025 test forecasts, complete 24-hour province-days, same final model / Level D / seed 42','n_complete_province_days':len(rank),'selection_warning':'Retrospectively selected minimum-error examples. These are illustrative best cases, not aggregate or typical performance.','execution':'Fresh CPU inference from frozen weights and causal cached inputs; no training or updates. All eligible provinces for each forecast day participate in message passing. Actual targets checked only after forecasting.','examples':examples}
(OUT/'forecast_examples.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(json.dumps({**{k:v for k,v in summary.items() if k!='examples'},'examples':[{k:v for k,v in e.items() if k not in ['actual','forecast']} for e in examples]},indent=2))
