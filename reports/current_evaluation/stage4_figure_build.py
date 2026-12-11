"""Build an evidence-based report from saved experiments; never retrain models."""
from pathlib import Path
import ast
import base64
import hashlib
import html
import json
import re
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'stage4_figures'
FIG.mkdir(exist_ok=True)
R = ROOT / 'results/coherent_daily_v7'
M = pd.read_csv(R/'metrics_mean_std.csv')
B = pd.read_csv(ROOT/'results/coherent_daily_baselines/baseline_table.csv')
A = pd.read_csv(R/'ablation/ablation_table.csv')
F = pd.read_csv(R/'feature_effects.csv')
P = pd.read_csv(R/'peak_metrics.csv')
S = json.loads((ROOT/'results/coherent_daily_2026_full/summary.json').read_text())
MONTH = pd.read_csv(ROOT/'results/coherent_daily_2026_full/monthly.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
BLUE='#21618c'; TEAL='#117864'; ORANGE='#c06520'; GREY='#7b8691'
figures=[]
NUMBER = {1:2,2:8,3:9,4:10,5:11,6:1,7:4,8:3,9:6,10:5,11:7}
def renumber(text):
    return re.sub(r'Figure (\d+)\.',lambda m:'Figure '+str(NUMBER[int(m.group(1))])+'.',text)
def save(fig,name,title):
    for txt in fig.findobj(matplotlib.text.Text):
        txt.set_text(renumber(txt.get_text()))
    fig.savefig(FIG/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)
    figures.append({'name':name,'title':title,'path':str((FIG/(name+'.png')).resolve())})
def metric(ds,period,model,col='mae_mean',level='D'):
    row=M[(M.dataset==ds)&(M.period==period)&(M.model==model)&(M.level==('-' if model=='naive' else level))].iloc[0]
    return float(row[col])
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

# 1: architecture, a schematic rather than an empirical result.
fig,ax=plt.subplots(figsize=(12,4.8));ax.set_xlim(0,12);ax.set_ylim(0,5);ax.axis('off')
boxes=[(.1,3.1,2.2,1.25,'24 completed hours\nDemand, masks, calendars\nHistorical weather (D)'),(2.65,3.1,2.3,1.25,'Static region embedding\nInput projection\nMulti-scale convolutions'),(5.3,3.1,1.8,1.25,'GRU temporal states\n128 hidden units'),(7.45,3.1,2.1,1.25,'GCN over regions\nIntertie adjacency\nPresence masking'),(9.9,3.1,2,1.25,'Last temporal state\nShared correction head')]
for x,y,w,h,t in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor='#eaf2f8',edgecolor=BLUE)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
for a,b in zip(boxes,boxes[1:]):ax.annotate('',(b[0]-.1,3.72),(a[0]+a[2]+.08,3.72),arrowprops={'arrowstyle':'->','color':BLUE})
ax.text(6,1.8,'Known next-day calendar + daily naive anchor → correction head → anchor + learned correction',ha='center',fontsize=11,color=TEAL)
ax.text(6,.85,'24 hourly forecasts per eligible region-day; same local date groups the regions in the saved v7 implementation',ha='center',fontsize=10)
ax.text(6,.25,'Causality qualification: local issuance times differ across Canada. Grouping by date alone does not synchronize availability.',ha='center',fontsize=9,color=ORANGE)
ax.set_title('Figure 1. Implemented v7 forecasting architecture',loc='left',pad=15)
save(fig,'01_architecture','Implemented v7 forecasting architecture')

# 2: full matched baseline comparison.
fig,axs=plt.subplots(2,2,figsize=(12,8))
for ax,(ds,period,title) in zip(axs.flat,[('canada','test2024','Canada · Jul–Dec 2024'),('canada','test2025','Canada · 2025'),('brazil','test2019','Brazil · Jul–Dec 2019'),('brazil','test2020','Brazil · 2020')]):
    names=['Daily naive','XGBoost','LSTM','Architecture control','v5 architecture','v7 intertie']
    vals=[metric(ds,period,'naive')]+[float(B[(B.dataset==ds)&(B.period==period)&(B.model==m)].iloc[0].baseline_mae) for m in ['xgboost','lstm']]+[metric(ds,period,m) for m in ['arch_control','v5_arch','dyn_gcn_intertie']]
    bars=ax.barh(names,vals,color=[GREY,GREY,GREY,BLUE,BLUE,TEAL]);ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.19)
    ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9);ax.set_xlabel('MAE (MW), lower is better');ax.set_title(title)
fig.suptitle('Figure 2. Historical matched comparisons at feature level D',fontsize=14,fontweight='bold');fig.tight_layout(rect=[0,0,1,.95]);save(fig,'02_models','Historical matched model comparisons')

# 3: paired date-block intervals.
C=pd.read_csv(R/'selected_comparisons.csv'); C=C[(C.candidate=='dyn_gcn_intertie')&(C.reference=='arch_control')]
fig,ax=plt.subplots(figsize=(9,4.2))
for i,row in enumerate(C.itertuples()):
    ax.errorbar(row.difference_mw,i,xerr=[[row.difference_mw-row.lower_95],[row.upper_95-row.difference_mw]],fmt='o',color=TEAL,capsize=5)
ax.set_yticks(range(len(C)),[f'{x.dataset.title()} {x.period[4:]}' for x in C.itertuples()]);ax.axvline(0,color=GREY,ls='--');ax.set_xlabel('v7 intertie minus architecture control MAE (MW)\nNegative favours v7; descriptive 95% date-block intervals')
ax.set_title('Figure 3. Paired historical differences');fig.tight_layout();save(fig,'03_paired','Paired historical differences with uncertainty')

# 4: ablation, positive means intertie is better.
fig,ax=plt.subplots(figsize=(10,4.6)); labels=[]
for i,row in enumerate(A.itertuples()):
    lo,hi=ast.literal_eval(row.paired_ci_95);d=row.variant_minus_winner_mw
    ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',color=TEAL if d>0 else ORANGE,capsize=4)
    labels.append(f'{row.dataset.title()} {row.period[4:]} · '+('No message passing' if row.variant.endswith('no_mp') else 'Identity adjacency'))
ax.set_yticks(range(len(A)),labels);ax.invert_yaxis();ax.axvline(0,color=GREY,ls='--');ax.set_xlabel('Ablated variant minus v7 intertie MAE (MW)\nPositive favours intertie sharing; 95% descriptive date-block intervals');ax.set_title('Figure 4. Does cross-region sharing earn its place?');fig.tight_layout();save(fig,'04_ablation','Graph ablation results')

# 5: weather feature effects.
W=F[F.model=='dyn_gcn_intertie'];fig,ax=plt.subplots(figsize=(9,4))
for i,row in enumerate(W.itertuples()):ax.errorbar(row.difference_mw,i,xerr=[[row.difference_mw-row.lower_95],[row.upper_95-row.difference_mw]],fmt='o',capsize=5,color=BLUE)
ax.set_yticks(range(len(W)),[f'{x.dataset.title()} {x.period[4:]}' for x in W.itertuples()]);ax.axvline(0,color=GREY,ls='--');ax.set_xlabel('Level D minus B MAE (MW) · negative means historical weather helps');ax.set_title('Figure 5. Incremental value of historical weather');fig.tight_layout();save(fig,'05_weather','Incremental historical weather effects')

# 6: coverage.
CV=pd.read_csv(R/'coverage.csv');CV=CV[CV.dataset=='canada'];C26=pd.read_csv(ROOT/'results/coherent_daily_2026_full/coverage.csv');states=C26.state.tolist()
fig,ax=plt.subplots(figsize=(10,4.4));y=np.arange(8)
for j,(period,denom,color) in enumerate([('test2024',184,BLUE),('test2025',365,TEAL)]):
    vals=CV[CV.period==period].set_index('state').loc[states].forecast_days.to_numpy()/denom*100
    ax.barh(y+(j-1)*.24,vals,height=.23,label=period[4:],color=color)
ax.barh(y+.24,C26.eligible_days/C26.requested_days*100,height=.23,label='2026 Jan–Nov (excl. Nov 15)',color=ORANGE)
ax.set_yticks(y,states);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('Eligible region-days / calendar or reserved region-days (%)');ax.legend(loc='lower right',fontsize=8);ax.set_title('Figure 6. Canadian evaluation coverage');fig.tight_layout();save(fig,'06_coverage','Regional evaluation coverage')

# 7: hourly errors.
H=pd.read_csv(R/'hourly_metrics.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for ax,period in zip(axs,['test2024','test2025']):
    for model,label,color in [('arch_control','Architecture control',BLUE),('dyn_gcn_intertie','v7 intertie',TEAL)]:
        g=H[(H.dataset=='canada')&(H.period==period)&(H.model==model)].groupby('hour').mae.mean();ax.plot(g.index,g.values,label=label,color=color,lw=2)
    ax.axvspan(15,19,alpha=.09,color=ORANGE);ax.set_title('Canada '+period[4:]);ax.set_xlabel('Target local hour');ax.set_ylabel('MAE (MW)');ax.set_xticks([0,6,12,18,23]);ax.legend(fontsize=8)
fig.suptitle('Figure 7. Error over the next-day curve',fontweight='bold');fig.tight_layout();save(fig,'07_hourly','Hourly forecast errors')

# 8: regional results.
RG=pd.read_csv(R/'regional_metrics.csv');RG=RG[(RG.dataset=='canada')&(RG.model=='dyn_gcn_intertie')&(RG.level=='D')]
fig,axs=plt.subplots(1,2,figsize=(11,4.5));x=np.arange(8)
for i,period in enumerate(['test2024','test2025']):
    g=RG[RG.period==period].groupby('state')[['mae','mape']].mean().loc[states]
    for ax,key in zip(axs,['mae','mape']):ax.bar(x+(i-.5)*.32,g[key],.31,label=period[4:],color=[BLUE,TEAL][i])
for ax,unit in zip(axs,['MAE (MW)','MAPE (%)']):ax.set_xticks(x,states);ax.set_ylabel(unit);ax.legend();ax.set_title(unit)
fig.suptitle('Figure 8. Absolute and percentage regional error',fontweight='bold');fig.tight_layout();save(fig,'08_regions','Regional absolute and percentage error')

# 9: later-year results.
fig,axs=plt.subplots(2,1,figsize=(11,6.4),sharex=True,gridspec_kw={'height_ratios':[3,1]});x=np.arange(len(MONTH))
axs[0].plot(x,MONTH.naive_mae,'o-',label='Daily naive',color=GREY);axs[0].errorbar(x,MONTH.winner_mae_seedmean,yerr=MONTH.winner_mae_seed_std_ddof1,fmt='o-',capsize=4,label='Frozen v7 · mean ± seed SD',color=TEAL)
axs[0].set_ylabel('MAE (MW)');axs[0].legend();axs[0].set_title('Figure 9. January–November 2026 saved evaluation')
axs[1].bar(x,MONTH.n_samples,color=BLUE);axs[1].set_ylabel('Region-days');axs[1].set_xticks(x,[s[-2:] for s in MONTH.month]);axs[1].set_xlabel('Month of 2026 · November 15 excluded');fig.tight_layout();save(fig,'09_2026','Monthly 2026 accuracy and coverage')

# 10: peak warning tradeoff.
fig,axs=plt.subplots(1,2,figsize=(10,4.3))
for ax,period in zip(axs,['test2024','test2025']):
    g=P[(P.dataset=='canada')&(P.period==period)&(P.level=='D')&P.model.isin(['dyn_gcn_intertie','arch_control'])].groupby('model').mean(numeric_only=True)
    for j,(m,label,color) in enumerate([('arch_control','Control',BLUE),('dyn_gcn_intertie','v7 intertie',TEAL)]):ax.bar(np.arange(3)+(j-.5)*.32,[g.loc[m,'high_demand_precision']*100,g.loc[m,'high_demand_recall']*100,g.loc[m,'peak_hour_within_1h']*100],.31,label=label,color=color)
    ax.set_xticks(range(3),['Precision','Recall','Peak within 1 h']);ax.set_ylim(0,100);ax.set_ylabel('Percent');ax.set_title('Canada '+period[4:]);ax.legend(fontsize=8)
fig.suptitle('Figure 10. Warning precision, recall and peak timing',fontweight='bold');fig.tight_layout();save(fig,'10_peaks','Operational warning and peak timing tradeoffs')

# 11: timezone timeline, based on actual saved records.
REC=pd.read_parquet(ROOT/'data/processed/coherent_daily_v5/canada/records.parquet');ex=REC[REC.forecast_date.eq(pd.Timestamp('2024-07-10'))].copy();ex['utc_hour']=ex.issued_at.dt.hour+ex.issued_at.dt.minute/60;ex=ex.sort_values('utc_hour')
fig,ax=plt.subplots(figsize=(10,4));ax.scatter(ex.utc_hour,range(len(ex)),color=ORANGE,s=70)
for i,row in enumerate(ex.itertuples()):ax.text(row.utc_hour+.07,i,str(row.issued_at)[11:16]+' UTC',va='center',fontsize=9)
ax.set_yticks(range(len(ex)),ex.state);ax.invert_yaxis();ax.set_xlim(1,7.2);ax.set_xlabel('UTC hour on 10 July 2024 · all rows share forecast_date 2024-07-10');ax.set_title('Figure 11. A shared local forecast date has different issue times');ax.grid(axis='x',alpha=.2);fig.tight_layout();save(fig,'11_issuance','Canadian issuance times and synchronization risk')

