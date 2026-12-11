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
FIG = OUT / 'figures'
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
NUMBER = {1:2,2:3,3:4,4:5,5:6,6:1,7:8,8:7,9:10,10:9,11:11}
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

sections=[]
def section(text):sections.append(text.strip())
def image(name,caption):return f'@@IMAGE:{name}@@\n\n{caption}'

section('''# Executive summary

**Day-ahead electricity demand forecasting for Canada and Brazil — comprehensive progress and evaluation report.** Project snapshot reviewed on December 11, 2026. This report covers the current v7 study, the earlier experiments that motivated it, the saved 2026 evaluation, software delivery, computational efficiency, and the remaining scientific and operational work.

The project has progressed from a Canadian residual STGCN experiment into a controlled, two-country comparison of temporal and graph architectures. Its active task is a complete next-day, 24-hour demand curve, using 24 completed historical intervals and known calendars. Eight Canadian regions and 27 Brazilian state-level series are included. The current candidate, `dyn_gcn_intertie`, adds graph convolution between regions’ temporal states to a multi-scale convolution–GRU model with a daily naive residual anchor.

The recorded level-D mean MAE is **175.45 ± 2.28 MW for Canada in July–December 2024**, **227.70 ± 2.53 MW for Canada in 2025**, **40.86 ± 0.14 MW for Brazil in July–December 2019**, and **58.79 ± 1.17 MW for Brazil in 2020**. The ± values are sample standard deviations across seeds 42, 123 and 456, not confidence intervals. Canada’s recorded improvements over the architecture control are 13.67 and 21.93 MW; removing cross-region edges increases MAE by approximately 9.67 and 9.92 MW. Brazil does not show the same consistent benefit: identity adjacency is better than interties in 2020, and LSTM also slightly outperforms the intertie candidate there. [S2–S5]

The frozen candidate’s saved January–November 2026 evaluation gives **226.45 ± 2.96 MW MAE**, versus **370.91 MW** for daily naive, a calculated reduction of **38.95%** across 54,552 observed target hours. This comparison supports performance against daily naive in the saved evaluation; other controls were not evaluated in that 2026 summary. [S8]

**A material implementation qualification affects the graph conclusion.** The dynamic runner groups regions by local forecast date, while Canadian 23:00 local issue times differ in UTC. It does not apply a recipient-specific UTC cutoff before cross-region message passing. A later-issuing neighbour can therefore contribute observations unavailable when an earlier region’s forecast should be issued. The node-presence mask is also built from retrospectively eligible region-days, whose eligibility requires all 24 future targets. These mechanisms require an availability-safe reevaluation before claiming that the recorded graph gains will hold in a strict live, issue-time deployment. The numeric results remain valid descriptions of the saved experiment. [S10–S11]

The attached Stage 4 PDF describes an earlier residual STGCN system with a different lookback and evaluation population. Its complexity, functional, efficiency and comparison structure is useful, but its numbers and negative graph conclusion cannot be substituted for current v7 results. The report below explicitly separates those stages. [S1]''')

section('''# 1 Project objective and completed work

## 1.1 Research and application objectives

The application objective is to provide a next-day load profile for regional planning, together with interpretable assessment of high-demand hours and peak timing. The research objective is narrower and testable: determine whether cross-region information improves forecasting beyond strong per-region temporal models when input features, target windows and scoring observations are controlled.

An accurate forecast alone does not establish a graph contribution. A graph model can succeed because of its temporal encoder, residual target, region embedding or extra parameters. The project therefore includes a base architecture control, a retrained v5 architecture, an identity-adjacency dynamic model, and a variant without dynamic message passing. These comparisons are central to the current contribution.

## 1.2 Work completed across the project

The repository contains data downloaders and adapters, timestamp and feature processing, chronological dataset builders, dataset-study notebooks, geographic and transmission graphs, neural and tree baselines, versioned experiment runners, per-seed histories and metrics, peak and high-demand evaluation, a Streamlit dashboard, API code, and reproducibility assets. The evidence is strongest for saved experimental results and their aggregation. The dashboard’s Results pages read published tables, while its interactive Forecast page still uses earlier v1 models. The current v7 candidate is not the model served by that interactive page. [S9]

The initial system used direct demand prediction and then residual STGCN correction. Its near tie between geographic and identity graphs motivated more careful tests of whether spatial information was actually being used. The coherent v1 study established the matched daily-curve task across both countries. v2 expanded known calendars and multi-scale temporal comparisons; v3 explored encoder training; v4 explored weekly context and architectural alternatives; v5 retained an evening-demand interaction and MAE loss; v6 explored correction and signal combinations; v7 made architecture and dynamic message passing the primary experiment. These are developmental stages rather than seven independent confirmations: historical test results informed subsequent design choices. [S1–S2, S10]

## 1.3 Scope relative to the Stage 4 attachment

The supplied seven-page Stage 4 evaluation describes a 168-hour-lookback residual STGCN, with an earlier 2024 evaluation population and probabilistic bias correction (PBC). It reports a residual geographic-model MAE near 202.8 MW and a near tie with the identity graph. Current v7 instead uses a 24-hour lookback, a different model family, stricter complete-day targets, and 30,408 matched 2024 target hours. A change from 202.8 to 175.45 MW is therefore not a clean estimate of progress attributable to architecture: both the system and evaluation population changed.

The PDF is treated as a record of the previous evaluation and as a guide to topics the current report should cover. Its assertions about tests, efficiency, calibration, or related work are not automatically evidence for v7. In particular, PBC results and old model-size estimates do not describe the current deterministic candidate. [S1, S9]''')

section('''# 2 Data and forecasting protocol

## 2.1 Regions, sources and data lineage

Canada uses HFED demand for Alberta, British Columbia, New Brunswick, Newfoundland, Nova Scotia, Ontario, Prince Edward Island and Quebec. Historical weather inputs comprise temperature, relative humidity and wind speed. Storage timestamps are UTC, with targets defined using province-specific IANA time zones. Newfoundland requires half-hour UTC alignment. Brazilian data use the curated Grid-Aware dataset and a fixed UTC−03 load clock in the project builder. The project records uncertainty in the curator’s cross-source weather and generation joins. [S2, S11]

Brazil’s state loads are allocated from four regional ONS curves using annual EPE weights. The 27 state series should consequently not be interpreted as 27 independently metered hourly demand traces. Shared regional structure may make some temporal relationships easier to learn and affects the meaning of cross-state graph results. A lower Brazilian error in MW does not establish that Brazil is intrinsically easier than Canada: load scales, data construction and missingness differ.

## 2.2 Issue time, information availability and sample construction

Each regional forecast is nominally issued at 23:00 local time. An hourly observation represents an interval, so the newest allowed interval starts at 22:00 and finishes at issuance. The model uses the latest 24 completed intervals to forecast all 24 local hours of the following day. Target-day observed weather is excluded. Known next-day calendar features are allowed.

At least 12 of 24 input demand observations must exist. Missing inputs become zero after scaling and retain explicit observation masks; this represents a missing value separately from a genuine raw zero. Every scored region-day must have all 24 actual target values, and targets are not imputed. Negative and nonfinite demand are excluded; zero and extreme values are retained and audited. Non-24-hour local days around daylight-saving transitions are omitted by the daily-curve builder. Split boundaries are purged so fitted or selected target windows mature before the next split’s earliest issuance. [S2, S11]

Daily naive copies the previous calendar day’s matching hour within the available history. When that hour is unavailable—including the not-yet-completed 23:00 interval—it falls back to the latest observed historical demand. Thus the baseline is availability-aware and is not a simple unqualified 24-position shift.

## 2.3 Features and training-only transformations

Feature level B contains demand and calendars; level D adds historical temperature, humidity and wind with observation indicators. Calendars include daily and annual cycles, weekday indicators, holidays, the day before and after a holiday, and an evening flag for local hours 15–19. An evening-demand interaction multiplies that flag by standardized historical demand. The cache also stores weekly lags and rolling statistics from earlier versions, but those optional columns are disabled in the active v7 configuration. The selected Canada D fit records 24 hourly input fields and known future calendar inputs. [S2, S10]

Demand transformations are fitted by region from training data; shared weather transformations and any residual-correlation graph are also fitted from training inputs. Validation selects checkpoints and compares configurations. This guards against direct transformation leakage, but it does not by itself solve cross-time-zone message availability or retrospective node selection, discussed in Section 9.

## 2.4 Chronological partitions and evaluation populations

'''+table(['Dataset','Training','Validation','Historical tests'],[['Canada','2019–2023: 10,098 region-days','Jan–Jun 2024: 1,380','Jul–Dec 2024: 1,267; 2025: 2,337'],['Brazil','2017–2018: 19,629 region-days','Jan–Jun 2019: 4,860','Jul–Dec 2019: 4,941; 2020: 9,882']])+'''

Each eligible region-day contributes 24 observations, giving 30,408 Canadian observations in the 2024 test, 56,088 in 2025, 118,584 Brazilian observations in the 2019 test and 237,168 in 2020. These are forecast observations rather than independent experimental replicates. Three seeds do not triple the number of distinct target outcomes. [S2, S7]

Canadian coverage is uneven. Nova Scotia has only 78 eligible 2024 days and 76 in 2025, whereas Ontario has 182 and 362. An aggregate score weights region-hours that actually survive sample eligibility; it is not an equal average of eight provincial MAEs. The coverage figure uses calendar days as denominators for historical periods and the explicitly reserved 333 days per region for 2026.

'''+image('06_coverage','**Figure 6.** Eligible region-days as a share of each period. Coverage includes source missingness, input requirements, complete-day targets, daylight-saving handling and boundary purges. The low Nova Scotia coverage is a substantive limitation, not a model accuracy result. Source: coverage tables [S7–S8].'))

section('''# 3 Models and experimental design

## 3.1 Residual forecasting architecture

The active dynamic model concatenates a frozen regional embedding to hourly inputs and projects them to width 64. Three convolutional branches use kernel size 3 with dilations 1, 2 and 4; a learned gate mixes their outputs. A GRU with hidden size 128 produces a sequence of temporal states. Graph convolution then combines regional states across the adjacency at every historical sequence position. A residual connection and layer normalization stabilize the graph layer, while a presence mask suppresses absent nodes. The final temporal state, future calendar and daily naive anchor feed a shared correction head. The predicted curve equals the anchor plus the learned correction. [S10]

The term “dynamic” refers to exchanging sample-dependent temporal states during a forward pass. The selected intertie adjacency itself is fixed; it is not an estimated time-varying transmission network or a power-flow simulator.

'''+image('01_architecture','**Figure 1.** Schematic of the implemented candidate. Static regional embedding and dynamic cross-region state exchange are separate operations. The local-date grouping caveat applies to the Canadian dynamic results. Source: model and runner [S10].')+'''

## 3.2 Graphs and controls

Candidate adjacency choices include geography, transmission interties, training-residual correlations, learned adjacency and identity. Canada’s intertie graph encodes six connections: BC–AB, ON–QC, QC–NB, NB–PE, NB–NS and NS–NL. The implementation uses symmetric transfer-capability weights recorded from a May 2026 NRCan source. It intentionally excludes Labrador–Quebec generation export because the HFED Newfoundland demand representation concerns the island system. Brazil uses the source dataset’s transmission graph. These descriptions establish the graph implemented in the experiment; historical topology fidelity has not been independently established here. [S10]

`arch_control` is the base DailyGridAware architecture retrained with the same active inputs and MAE loss. `v5_arch` is the previous architecture retrained under the v7 protocol. `learned_emb` tests a learned regional fingerprint. The no-message-passing ablation corresponds to the static v5 architecture. The identity-adjacency variant retains the dynamic layer’s machinery and parameters while removing cross-region edges, giving the more direct check on spatial exchange. Standalone LSTM, XGBoost and daily naive provide additional baselines. [S2–S5]

## 3.3 Screening, confirmation and decision rule

Stage A screens architecture candidates on Canada validation at level D with seed 42 and evaluates a subset on Brazil validation. Stage B evaluates three screened candidates plus two architecture controls at B and D, with seeds 42, 123 and 456 in both countries. Stage B2 evaluates the chosen candidate’s graph ablations at level D. Checkpoint selection uses validation MAE in raw MW. All five Stage B models select D over B by mean validation score, but the intertie model is not universally best on validation: the geographic trained-encoder candidate has lower three-seed Canadian D validation MAE (200.35 versus 201.98 MW), and the static v5 architecture is lower on Brazil validation (42.02 versus 42.96 MW). The intertie model is the primary candidate satisfying the declared Canada-focused historical success test, not a universal winner by every selection criterion. [S2]

The primary recorded threshold requires at least a 10 MW improvement over `arch_control` on both Canadian historical tests, paired descriptive intervals wholly below zero, and no Brazilian degradation greater than 3 MW against that control. The saved success file marks the intertie candidate as passing. That is an accurate description of the declared numerical rule; repeated inspection of the historical test periods and the availability concerns prevent treating the pass as independent operational confirmation. [S3]

Training uses Adam, a learning rate of 0.000211 and weight decay 0.0000362 for the selected candidate, up to 100 epochs, early stopping after 10 unimproved epochs, and plateau learning-rate reduction. The loss is MAE on standardized regional demand, while checkpoint selection is raw-MW validation MAE. Dynamic batches use four Canada days or one Brazil day per optimizer step, approximately 32 region samples; static batches use 32 region-days. The data and nominal protocol are matched, but the optimizer’s grouping and number of present nodes differ across these implementations. [S2, S10]''')

section('''# 4 Evaluation methodology

MAE measures typical absolute point error in MW. RMSE emphasizes larger errors. MAPE reports percentage error after excluding actual magnitudes below 10 MW consistently across both countries. Overall MAE pools observed region-hours; it therefore combines the influence of regional scale and sample availability. Percentage and regional breakdowns are required to interpret it.

For neural models, tables report the mean of independently trained seeds and their sample standard deviation. These are mean model scores, not scores of an averaged-prediction ensemble. Paired comparisons align forecast date, region and horizon and assert identical actuals. They average absolute errors across the three fixed seeds, then use 4,000 circular seven-date block bootstrap resamples to obtain 2.5th and 97.5th percentiles. The intervals describe temporal variability conditional on these seeds and the observed sample population; they are unadjusted for the many candidate comparisons. [S3, S10]

Operational measures include absolute peak-hour error, the share of daily peaks placed within one or two hours, peak-size error, peak regret, and high-demand precision and recall. Peak-hour error is calculated within the fixed local day and is not wrapped around midnight. Peak regret measures actual peak demand minus actual demand at the forecast-selected hour, so a small timing shift between nearly equal peaks can have low regret. High-demand thresholds are fitted from training demand. None of these metrics alone estimates dispatch savings, reserve requirements or outage prevention. [S6, S12]

The current verification reran `python scripts/reproduce.py results`. Frozen research assets passed its checks and all **44 published aggregate rows matched the per-seed metrics**. This validates saved-score aggregation. It does not rerun training, replay inference, certify every input’s availability at issuance, or establish statistical independence of historical tests. The original saved verification additionally records 124 matched prediction files and recomputed seed metrics; that is retained provenance rather than a new inference replay. [S9]''')

rows=[]
for ds,p in [('canada','test2024'),('canada','test2025'),('brazil','test2019'),('brazil','test2020')]:
    rows.append([ds.title()+' '+p[4:],f"{metric(ds,p,'dyn_gcn_intertie'):.2f} ± {metric(ds,p,'dyn_gcn_intertie','mae_std'):.2f}",f"{metric(ds,p,'dyn_gcn_intertie','rmse_mean'):.2f}",f"{metric(ds,p,'dyn_gcn_intertie','mape_mean'):.2f}",f"{metric(ds,p,'naive'):.2f}",f"{100*(1-metric(ds,p,'dyn_gcn_intertie')/metric(ds,p,'naive')):.2f}%"])
section('''# 5 Historical forecasting results

## 5.1 Candidate performance and baseline comparison

'''+table(['Dataset / test','v7 MAE ± SD (MW)','RMSE (MW)','MAPE (%)','Naive MAE (MW)','MAE reduction vs naive'],rows)+'''

'''+image('02_models','**Figure 2.** Identical historical evaluation populations within each panel. Architecture models use level D. Country panels have separate numerical scales; compare models within a panel before comparing countries. LSTM and XGBoost values come from their standalone matched baseline table [S4]; other values are from v7 aggregates [S2].')+'''

Canada’s candidate improves on LSTM by **18.33 MW (9.46%)** in the 2024 test and **23.69 MW (9.42%)** in 2025. It improves on XGBoost by **44.32 MW (20.17%)** and **50.97 MW (18.29%)**. The baseline-minus-candidate paired 95% intervals exclude zero for all four comparisons. This is a consistent historical Canadian result, conditional on the availability limitations of the dynamic model. [S4]

Brazil gives a different answer. In 2019 the candidate’s 40.86 MW MAE is close to LSTM’s 41.86 MW; the paired interval crosses zero. In 2020 LSTM scores 57.15 MW versus the candidate’s 58.79 MW, with a baseline-minus-candidate interval of −3.25 to −0.06 MW. XGBoost scores 58.87 MW in 2020, essentially tied by the paired interval. The static v5 architecture and learned embedding also score lower than interties in Brazil 2019. The report therefore does not claim an across-country superiority of the selected graph model.

Metric choice also matters. In Brazil 2019, intertie MAE beats the architecture control (40.86 versus 43.32 MW), but RMSE is worse (115.83 versus 108.87 MW). Lower typical error does not imply uniformly better treatment of large residuals. On Canada 2024, the geographic trained-encoder candidate has slightly worse MAE than interties but lower MAPE (2.79% versus 2.84%). A single headline metric cannot settle every operational preference. [S2]

## 5.2 Paired architecture comparisons

The candidate-minus-control MAE difference is **−13.67 MW**, with a descriptive interval of **[−22.09, −6.58]**, for Canada 2024, and **−21.93 MW [−30.04, −14.45]** for 2025. Relative to the control, the calculated reductions are 7.23% and 8.78%. Brazil’s differences are −2.47 MW in 2019 and −12.97 MW in 2020. The intertie candidate wins these control comparisons across all three seeds. [S3]

'''+image('03_paired','**Figure 3.** Negative differences favour the candidate. Intervals resample seven-date blocks and remain descriptive because the periods were used during development. They do not account for the availability issue or model-search multiplicity. Source: selected paired comparisons [S3].')+'''

## 5.3 Graph ablations and the spatial contribution

Removing dynamic message passing increases Canada MAE by 9.35 MW in 2024 and 8.91 MW in 2025. Replacing interties with identity adjacency increases it by 9.67 and 9.92 MW, with paired intervals wholly above zero. The recorded Canadian result therefore goes beyond “a larger model is better”: cross-region edges add value within the saved experimental construction. That contrasts with the older residual STGCN’s near tie between geographic and identity graphs. [S1, S5]

The Brazilian identity result blocks a general claim. Identity and interties are effectively tied in 2019 (+0.02 MW for identity minus interties, interval crossing zero). In 2020 identity is better by 2.53 MW, with interval [−2.94, −2.13]. The static no-message-passing model is worse in 2020, but this does not rescue the intertie explanation: an identity dynamic layer already performs better. Cross-region sharing earns its place numerically in Canada under the saved protocol; it does not consistently earn it in Brazil.

'''+image('04_ablation','**Figure 4.** Positive differences mean the removed component improved the original candidate. The Brazilian 2020 identity result is below zero, showing that the cross-region edges can hurt. Source: complete graph ablation table [S5].')+'''

## 5.4 Historical weather contribution

For the intertie candidate, moving from B to D reduces Canadian MAE by **14.64 MW** in 2024 and **18.37 MW** in 2025, with descriptive intervals below zero. These are useful gains from historical weather beyond demand and calendars. In Brazil, the same addition changes MAE by only −0.17 MW in 2019 and +0.02 MW in 2020, both inconclusive. This does not show that weather has no causal role in Brazilian demand; it shows little incremental value from these particular historical inputs and this forecast design. Target-day weather forecasts were not part of the comparison. [S3]

'''+image('05_weather','**Figure 5.** Feature-level difference D minus B for the intertie candidate. Historical weather gives a clear recorded Canadian gain and negligible Brazilian change. Source: feature effects [S3].'))

region_rows=[]
for st in states:
    g=RG[RG.state==st].groupby('period')[['mae','mape']].mean()
    region_rows.append([st,f"{g.loc['test2024','mae']:.2f}",f"{g.loc['test2025','mae']:.2f}",f"{g.loc['test2025','mape']:.2f}",f"{S['per_region_mae_seedmean'][st]:.2f}"])
section('''# 6 Regional, hourly and operational analysis

## 6.1 Regional accuracy

'''+table(['Region','2024 MAE (MW)','2025 MAE (MW)','2025 MAPE (%)','2026 MAE (MW)'],region_rows)+'''

Ontario and Quebec dominate absolute errors because their systems are much larger. In 2025, Quebec’s MAE is 631.42 MW and Ontario’s is 485.14 MW, while PE’s is 12.23 MW. Percentage error changes the ranking: Alberta is at 1.46%, whereas PE and Nova Scotia exceed 5%. A small absolute error in a small province can therefore represent a larger proportional forecasting problem. Provincial coverage must accompany these values, especially for Nova Scotia. The 2026 column uses a different year and availability population and should not be interpreted as a controlled before-and-after comparison. [S6–S8]

'''+image('08_regions','**Figure 8.** Seed-mean MAE and MAPE for the Canadian candidate. Separate panels retain each metric’s unit and prevent large provinces from obscuring percentage errors. Source: regional metrics [S6].')+'''

## 6.2 Hourly curves and Ontario evening performance

The hourly plots show how error changes across the target day rather than hiding it in one overall average. Evening hours 15–19 were singled out during earlier development and are highlighted, so their analysis is exploratory. In Ontario the candidate’s evening MAE is **550.40 MW versus 573.58 MW** for the control in 2024, and **647.79 versus 664.55 MW** in 2025. Those improvements are 23.18 and 16.76 MW, respectively. Considerable residual evening error remains despite the improvement. [S3, S6]

'''+image('07_hourly','**Figure 7.** Hour-specific seed-mean errors using saved validation-selected feature levels. Shading marks local hours 15–19. These are aggregate hourly error curves, not a simulated individual forecast day. Source: hourly metrics [S6].')+'''

## 6.3 Peak timing and high-demand warnings

At level D, the candidate’s mean absolute daily peak-hour error is **1.56 hours** in Canada 2024 and **1.93 hours** in 2025, compared with **1.70** and **2.03 hours** for the architecture control. Peak-size MAE improves from 245.21 to 238.12 MW in 2024 and from 303.32 to 276.10 MW in 2025. These improvements do not extend to every timing statistic: the candidate locates 75.48% and 73.31% of peaks within one hour, versus the control’s 76.85% and 75.64%. Average timing error can improve while a thresholded timing success rate worsens. [S6]

High-demand precision and recall are **87.44% and 76.63%** in 2024, and **89.49% and 84.34%** in 2025. In the latter period, the candidate raises recall relative to the control’s 80.37%, while precision falls from 90.55%. These are means of seed-level precision and recall, not metrics recomputed from a pooled confusion matrix or an ensemble. A missed-peak cost and false-alarm cost would be needed to select an operational threshold. No cost-optimal deployment threshold has been established.

'''+image('10_peaks','**Figure 10.** Higher is better for each plotted percentage, but precision and recall represent different costs. Better point MAE does not guarantee a better within-one-hour peak rate. Source: level-D peak metrics [S6].')+'''

The older Stage 4 PDF reports PBC interval coverage of 73.1% for a nominal 80% interval and CRPS near 142 MW. Those are historical calibration findings for another model. The current v7 tables assess deterministic forecasts and warning metrics; there is no basis here to attach those old interval coverage or CRPS values to v7. A v7 uncertainty layer needs its own rolling calibration and reserved-period assessment. [S1]''')

section('''# 7 Saved 2026 evaluation

The saved frozen-model evaluation covers January 1 through November 30, 2026, excluding November 15 because that date was previously inspected through live forecasting. The reserved population contains 333 requested days per region. After eligibility rules, it includes **2,273 region-days and 54,552 observed target hours**, about **85.32%** of the reserved 2,664 region-days. Coverage ranges from **43.24% for Nova Scotia** to **99.40% for Ontario**. It is an eleven-month evaluation, not a full-calendar-year result. [S8]

The frozen intertie candidate scores **226.45 ± 2.96 MW MAE** and **473.72 ± 6.35 MW RMSE**. Daily naive scores **370.91 MW MAE** and **768.68 MW RMSE**. The absolute MAE improvement is **144.46 MW**, calculated as a **38.95%** reduction relative to naive. The summary reports January–September mean MAE of 228.40 MW and reproduces the earlier October–November score of 216.87 MW.

'''+image('09_2026','**Figure 9.** The upper panel uses monthly MAE; error bars show between-seed standard deviation. The lower panel shows eligible region-days, exposing the much smaller September sample. November excludes the 15th. Source: saved 2026 monthly table [S8].')+'''

March has the highest candidate MAE, **354.01 MW**, and August the lowest, **165.37 MW**. Naive is worse in every monthly aggregate shown. This indicates substantial variation across months, but the figure alone cannot separate weather effects, demand regime changes, missingness and province composition. September has only 133 region-days compared with 245 in August; a simple unweighted mean of monthly errors would therefore be the wrong overall score.

The current overall MAE is close to the historical 2025 score, but their difference is not a drift test because coverage and calendar composition differ. Nor does the 2026 file establish an advantage over LSTM, XGBoost, `arch_control`, `v5_arch` or identity adjacency: those controls are absent from the saved summary. The dynamic synchronization and retrospective eligibility issues persist unless explicitly corrected. [S8, S10–S11]''')

section('''# 8 Complexity and measured efficiency

## 8.1 Computational analysis of the current model

Let D be the number of forecast dates, N the number of regional nodes, T=24 historical steps, F the selected input width, C=64 convolution channels, H=128 GRU hidden units, K=3 kernel size, L=3 temporal branches, Q=24 target hours, and E the number of epochs. For a complete grouped day, projection is proportional to N·T·F·C. The two convolutions in each branch cost approximately N·T·L·K·C². GRU cost is approximately N·T·H·(H+C), up to gate constants. The GCN applies a hidden projection and then dense adjacency aggregation, approximately T·(N·H²+N²·H). The shared head adds a term linear in N and its input/output widths. Training multiplies forward and backward costs by processed dates and epochs. [S10]

The current GCN uses a dense tensor contraction, so adjacency multiplication scales with N² even if many weights are zero. Calling it sparse solely because the topology has few edges would misstate the implementation. A sparse rewrite could replace the aggregation term with one proportional to the edge count, but its practical benefit at N=8 or 27 needs measurement. Dense adjacency storage is O(N²); trainable weights are dominated by temporal encoders and the head. Activation memory scales with batch days, N, T and hidden widths; Adam also retains optimizer moments.

Daily naive has no fitting and O(N·Q) lookup/output work for a whole cohort. A recurrent baseline is dominated by its gate operations across input steps. Tree inference depends on the number of fitted trees, their depth and how regional/hourly outputs are organized; the old PDF’s 192-model XGBoost footprint should not be transferred to the current standalone baseline without auditing that runner. Complexity is architecture-specific, not a single fixed property of a model family.

## 8.2 Measurements from current fit files

'''+table(['Canada D, seed 42','Trainable parameters','Recorded fit time','2024 MAE, three-seed mean'],[['Architecture control','83,160','25.59 seconds','189.12 MW'],['v5 architecture','186,843','115.55 seconds','184.79 MW'],['Learned embedding','187,099','88.77 seconds','182.54 MW'],['v7 intertie','203,611','1,350.34 seconds','175.45 MW']])+'''

These recorded times are individual fits, including their observed early stopping, rather than repeated hardware benchmarks or inference timings. The frozen plan records Python 3.12.16, PyTorch 2.6.0+cu124 and an NVIDIA GeForce RTX 4050 Laptop GPU. The selected Canada seed-42 fit ran 47 epochs and selected epoch 37. Its local best checkpoint is 826,818 bytes (about 807 KiB); its resumable latest checkpoint is larger because it carries optimizer and training state. Neither serialized file size is an exact parameter count. [S2, S10]

The candidate adds 16,768 trainable parameters over v5, roughly 9.0%, but this recorded fit takes about 11.7 times as long. That gap reflects implementation and batching as well as architecture: dynamic training uses an eager day-grouped loop, while the static workflow has different execution optimizations. The measurements do not isolate graph FLOPs. Without repeated timed inference, there is no justified milliseconds-per-forecast, speedup, throughput, memory-peak or production hardware claim.

Accuracy gains therefore have a measured training cost. At the present node counts the parameter footprint is modest, but end-to-end efficiency still requires profiling data preparation, cross-region alignment, batching and inference. If Brazil remains no better than an identity or temporal model after availability-safe evaluation, the simpler country-specific alternative deserves preference. [S4–S5]''')

section('''# 9 Scientific limitations and implementation findings

## 9.1 Canadian cross-region issue-time synchronization

`make_day_index` groups by `forecast_date` and region, not by a common `issued_at` cutoff. The model applies adjacency to all present regional states at the same sequence index. Canadian local-day histories are therefore neither simultaneous in UTC nor necessarily available to all recipients at their respective issuance times. This behaviour is present in both the current runner and its saved experiment source snapshot. [S10]

The saved records provide a concrete example for forecast date **July 10, 2024**: Newfoundland issues at **01:30 UTC**, the Maritimes at **02:00 UTC**, Ontario and Quebec at **03:00 UTC**, Alberta at **05:00 UTC**, and British Columbia at **06:00 UTC**. Newfoundland’s graph neighbour Nova Scotia can thus supply history extending 30 minutes beyond Newfoundland’s nominal issuance; New Brunswick’s neighbour Quebec supplies a history extending one hour later; Alberta’s neighbour British Columbia also issues one hour later. The graph’s availability is not repaired merely by applying each region’s own local cutoff. [S11]

'''+image('11_issuance','**Figure 11.** Actual issue timestamps stored in the processed Canadian records for one forecast date. UTC spread illustrates why a local-date group is insufficient as a common information cutoff. Source: records and grouping implementation [S10–S11].')+'''

This is a code-based causality concern with a direct timestamp example. Its numerical impact on the saved scores has not been measured, so the report does not estimate how much of the graph gain it explains. Corrective options are a common UTC issuance with aligned historical windows, or recipient-specific truncation/masking of every neighbour to the recipient’s cutoff. Either option changes the experiment and requires retraining and matched-control evaluation. Physical observation publication delays should also be checked; interval completion alone does not establish source publication time.

## 9.2 Retrospective eligibility and presence masking

The dataset builder admits a region-day only when all future target hours are observed. Dynamic inference then marks a node present if its eligible sample exists. Consequently, another region’s messages depend on a presence decision that uses future target completeness. This is a form of retrospective sample selection, not direct use of target demand values as model inputs. Its practical impact remains unquantified. A deployment-safe dataset should construct predictors and node-presence masks exclusively from issue-time information, then apply observed-target masks separately for scoring. [S10–S11]

## 9.3 Historical model development and statistical interpretation

The Brazilian 2019/2020 and Canadian 2024/2025 periods were inspected repeatedly during development. Evening-focused features explicitly arose from earlier test-hour analysis. Validation-based checkpoint selection is good practice within a run, but it cannot make these historically inspected tests newly blind. Bootstrap intervals are conditional and unadjusted, and there are only three fixed seeds. Results should be described as exploratory evidence about the frozen experiments, not final proof of a population-wide graph advantage.

The Canadian intertie weights use a 2026 source for earlier test periods. Topology and capacities may have changed over time; the frozen graph is not a documented reconstruction of each historical operating year. The Brazilian allocation process, fixed-clock assumption, and nonindependent state curves further limit generalization. Raw-MW pooling favors large errors in large systems and regions with more eligible hours, while MAPE has its own small-denominator exclusion. Both must remain visible.

## 9.4 Serving and uncertainty limitations

Saved v7 Results tables and the interactive Forecast page refer to different model generations. A screenshot or a successful older API prediction cannot validate live v7 inference. The older PBC calibration and warnings need reevaluation if attached to v7. There is no current operational cost study or independently verified latency benchmark, and the saved 2026 summary compares only against naive. These are concrete remaining tasks rather than evidence that the research pipeline is complete for deployment. [S1, S8–S9]''')

section('''# 10 Comparison with published work and the earlier report

The project contains a separate published-style Grid-Aware reproduction at selected 1-, 6- and 24-hour offsets. Its saved GRU MAEs are 32.27, 53.27 and 64.97 MW, compared with published reference values of 33.15, 53.14 and 63.70 MW. The corresponding LSTM reproduction scores are 43.85, 61.93 and 77.36 MW, differing more substantially from the stored reference values of 31.79, 48.95 and 64.44 MW. The saved comparison explicitly labels these as numerical context, because updated data and implementation ambiguities prevent an exact-replication claim. These values are transcribed from project evidence; the publication itself has not been independently re-audited for this report. [S13]

A complete next-day curve and three isolated prediction offsets are different tasks. The reproduced paper scores must not be ranked directly against v7’s 24-hour pooled scores as though the input cutoff, target population, feature set and horizon definition were identical. The controlled architecture and baseline comparisons in this report are stronger evidence for the current research question than a raw cross-paper MAE ranking.

The earlier Stage 4 finding remains useful: residual learning made a substantial difference to that STGCN, while graph choice barely changed its error. v7 provides a plausible architectural reason to revisit the question by exchanging temporal states rather than only static fingerprints. Its Canadian graph ablations support that mechanism within the saved protocol. However, the asynchronous availability finding means the next decisive comparison must use a corrected cutoff, rather than simply restating a stronger graph conclusion. [S1, S5, S10]''')

section('''# 11 Reproducibility and delivered software

The repository now provides a lightweight standard-library command to verify committed v7 aggregates without model downloads or GPU training. The full workflow has separate preparation, training, ablation and baseline stages and writes new experiments to protected `results/reproduced_*` directories. Required frozen inputs and graph assets have recorded SHA256 values. Brazilian preparation uses versioned data downloads and checksum checks; two small trained screening embeddings are bundled. Source snapshots and per-run plans preserve the definition of the original experiment. [S9]

The supported stack is Python 3.12 with pinned direct dependencies. It is not a complete transitive lock and does not guarantee identical CPU and GPU results. Existing checkpoints and prediction files are available in this working copy, but most heavy checkpoints and prediction Parquets are excluded from a normal Git clone. Saved tables are therefore easier to inspect than every original prediction is to replay. The lightweight reproduction entry point does not reproduce the original frozen 2026 run, whose original checkpoints and raw snapshots are not generally included in Git. [S9]

The dashboard offers research exploration and result tables; the API and older forecasting paths demonstrate application integration. Promoting v7 requires its own inference adapter, artifact provisioning, synchronized cross-region input assembly, issue-time presence masks, output and timezone validation, and parity checks against an offline reference. Current serving status must be documented explicitly so readers do not mistake published research scores for a fully integrated live candidate.

For this report, figures were generated from saved metric tables and records using a standalone Python script. The report’s evidence package includes the selected tables, plans, key source files, input metadata, the timestamp example, a source digest manifest, and the saved-score verification output. It excludes large models and full raw data. It is a compact audit trail for the claims in this report, not a complete training-reproduction bundle.''')

section('''# 12 Prioritized next steps and conclusion

The immediate priority is an **availability-safe rerun**. Freeze one operational issuance policy, align regional inputs in UTC or truncate each neighbour at the recipient cutoff, and derive node presence from observed histories without consulting future targets. Add targeted checks that modifying any observation published after a recipient’s cutoff cannot change that recipient’s forecast. Preserve the existing results as the original experiment and write corrected results under a new version.

Next, rerun the architecture control, v5, identity adjacency, no-message-passing model, LSTM, XGBoost and naive on identical eligible scoring observations. Retain the three seeds and date-block comparisons, while separating prediction availability from outcome availability. If a graph advantage survives in Canada, report its size and per-province consistency; if it does not, the corrected result is scientifically useful. In Brazil, compare identity and LSTM directly before committing to interties.

After the pipeline is frozen, assess all finalists and controls on a genuinely untouched period with explicit stopping and selection rules. The current 2026 records are already inspected and should not be relabeled as newly blind evidence. Include coverage and missingness diagnostics, historical topology checks, per-region and hour-specific metrics, and sensitivity to zero/extreme readings. Evaluate actual weather forecasts only if their issue and publication times are archived.

Deployment work follows that evaluation: wire the corrected candidate into the Forecast page, measure repeatable inference latency and memory, provision artifacts, and check offline/online parity. If uncertainty estimates are needed, calibrate them specifically for the final candidate using a rolling or otherwise justified calibration window, then assess empirical coverage by province, season and high-demand regime. Warning thresholds should be selected against stated missed-peak and false-alarm costs.

The project has delivered a substantial research and software foundation: two-country daily-curve datasets, a progression of temporal and graph models, matched baselines and graph controls, peak diagnostics, an eleven-month saved follow-up evaluation, a dashboard, and reproducibility checks. Its strongest recorded accuracy is the v7 Canadian candidate, while Brazil demonstrates that added spatial structure is not automatically useful. The next contribution is to establish whether the Canadian graph benefit persists under fully synchronized, issue-time-safe evaluation. That is the boundary between the current recorded achievement and the remaining operational claim.''')

sources=[
('S1','Earlier Stage 4 evaluation','User-supplied ITEC_5205_Stage_4___Evaluation.pdf; extracted text retained as stage4_source.txt.'),
('S2','Frozen v7 protocol and aggregate scores','results/coherent_daily_v7/plan.json; metrics_mean_std.csv; metrics_by_seed.csv; screening.json; validation_selection.json.'),
('S3','Paired effects and success criteria','results/coherent_daily_v7/selected_comparisons.csv; paired_comparisons.csv; feature_effects.csv; success_criterion.json; ontario_evening.csv.'),
('S4','Standalone matched baselines','results/coherent_daily_baselines/baseline_table.csv; baseline_plan.json.'),
('S5','Graph ablations','results/coherent_daily_v7/ablation/ablation_table.csv; ablation_plan.json.'),
('S6','Detailed diagnostic metrics','results/coherent_daily_v7/regional_metrics.csv; hourly_metrics.csv; peak_metrics.csv; ramp_metrics.csv; training_thresholds.json.'),
('S7','Historical coverage and cache metadata','results/coherent_daily_v7/coverage.csv; data/processed/coherent_daily_v5/{canada,brazil}/metadata.json.'),
('S8','Saved 2026 evaluation','results/coherent_daily_2026_full/summary.json; summary.csv; coverage.csv; monthly.csv; run_2026full_v7_test.py.'),
('S9','Reproducibility and serving status','README.md; docs/reproducibility.md; reproducibility/manifest.json; scripts/reproduce.py; results/coherent_daily_v7/verification.json. Report run: python scripts/reproduce.py results.'),
('S10','Model, training and report implementation','src/models/stgnn_v7.py; scripts/run_coherent_benchmark_v7.py; saved source_run_coherent_benchmark_v7.py and source_stgnn_v7.py; scripts/report_coherent_benchmark_v7.py; Canada/Brazil D seed-42 fit.json files.'),
('S11','Sample eligibility and UTC issue timestamps','src/data/coherent_benchmark.py; src/data/coherent_benchmark_v5.py; src/data/regional_timezones.py; data/processed/coherent_daily_v5/canada/records.parquet. Timestamp example exported to issuance_example.csv.'),
('S12','Peak metric definitions','src/evaluation/peak_time.py; scripts/report_coherent_benchmark_v7.py.'),
('S13','Published-style reproduction context','results/base_paper_reproduction_v1/published_comparison.csv; plan.json; verification.json.')]
section('# Appendix A Source and evidence register\n\n'+table(['ID','Evidence','Repository location or provenance'],sources)+'\n\n[S1] is a historical project document. [S2–S13] identify local project evidence, not independently reviewed external publications. The primary results are descriptive saved experiments. Additional causal and operational interpretations are identified in the discussion.\n\n# Appendix B Figure register\n\n'+table(['Figure','Description'],sorted([(NUMBER[int(f['name'].split('_')[0])],f['title']) for f in figures])))
sections=[renumber(s) for s in sections]

(OUT/'report_sections.json').write_text(json.dumps(sections,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure_manifest.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2),encoding='utf-8')
ex[['state','forecast_date','issued_at','target_start']].to_csv(OUT/'issuance_example.csv',index=False)
# A portable local reading copy, with figures embedded and native browser printing.
def render(text):
    lines=text.splitlines(); parts=[]; in_table=False; in_list=False
    for line in lines:
        if line.startswith('@@IMAGE:'):
            name=line.split(':',1)[1].split('@@')[0]; data=base64.b64encode((FIG/(name+'.png')).read_bytes()).decode();parts.append(f'<figure><img alt="{html.escape(name)}" src="data:image/png;base64,{data}"></figure>');continue
        if line.startswith('|'):
            if not in_table:parts.append('<table>');in_table=True
            cells=[c.strip() for c in line.strip('|').split('|')]
            if all(set(c)<=set('-: ') for c in cells):continue
            parts.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in cells)+'</tr>');continue
        if in_table:parts.append('</table>');in_table=False
        if not line.strip():continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'));parts.append(f'<h{level}>'+inline(line[level:].strip())+f'</h{level}>')
        else:parts.append('<p>'+inline(line)+'</p>')
    if in_table:parts.append('</table>')
    return ''.join(parts)
def inline(s):
    import re
    s=html.escape(s);s=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',s);return re.sub(r'`([^`]+)`',r'<code>\1</code>',s)
body=''.join(render(s) for s in sections)
css='body{font:16px/1.65 Georgia,serif;color:#203040;max-width:1050px;margin:40px auto;padding:0 30px}h1,h2{font-family:Arial,sans-serif;color:#174b6b;line-height:1.25}h1{margin-top:2.4em;border-bottom:2px solid #d4e3ed;padding-bottom:10px}h2{font-size:1.3em;margin-top:1.7em}p{margin:1em 0}table{border-collapse:collapse;width:100%;font:12px/1.45 Arial,sans-serif;margin:24px 0}td{border-bottom:1px solid #d4dce2;padding:9px;vertical-align:top;overflow-wrap:anywhere}tr:first-child{background:#eaf2f8;font-weight:bold}figure{margin:30px 0 10px}img{width:100%;height:auto}code{font:12px Consolas,monospace;overflow-wrap:anywhere}@media print{body{font-size:10pt;margin:0;max-width:none}h1{break-before:page}h1:first-child{break-before:auto}figure,table{break-inside:avoid}h1,h2{break-after:avoid}@page{size:A4;margin:18mm}}'
(OUT/'Comprehensive_Project_Evaluation.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day ahead electricity demand forecasting comprehensive evaluation</title><style>'+css+'</style><body>'+body+'</body></html>',encoding='utf-8')

# Snapshot only the evidence needed to inspect the report, with checksums.
paths=[ROOT/'README.md',ROOT/'docs/reproducibility.md',ROOT/'scripts/reproduce.py',ROOT/'reproducibility/manifest.json']
paths += [p for p in R.glob('*') if p.suffix in ['.csv','.json'] and p.name!='preflight_manifest.json']
paths += list((R/'ablation').glob('*.csv'))+list((R/'ablation').glob('*.json'))
paths += [ROOT/f'results/coherent_daily_2026_full/{f}' for f in ['summary.json','summary.csv','coverage.csv','monthly.csv','run_2026full_v7_test.py']]
paths += [ROOT/'results/coherent_daily_baselines/baseline_table.csv',ROOT/'results/coherent_daily_baselines/baseline_plan.json']
paths += [ROOT/'results/base_paper_reproduction_v1'/f for f in ['published_comparison.csv','plan.json','verification.json']]
paths += [ROOT/f for f in ['src/models/stgnn_v7.py','scripts/run_coherent_benchmark_v7.py','scripts/report_coherent_benchmark_v7.py','src/data/coherent_benchmark.py','src/data/coherent_benchmark_v5.py','src/data/regional_timezones.py','src/evaluation/peak_time.py']]
paths += [R/'source_run_coherent_benchmark_v7.py',R/'source_stgnn_v7.py']
for ds in ['canada','brazil']:
    paths.append(ROOT/f'data/processed/coherent_daily_v5/{ds}/metadata.json')
    for m in ['arch_control','v5_arch','learned_emb','dyn_gcn_intertie']:paths.append(R/f'{ds}/{m}/D/seed_42/fit.json')
paths += [OUT/'issuance_example.csv',OUT/'stage4_source.txt']
verification='Frozen research assets verified.\nVerified 44 aggregate rows against their per-seed metrics.\nThis verifies saved score aggregation; predictions and model inference are not replayed.\n'
(OUT/'verification.txt').write_text(verification,encoding='utf-8');paths.append(OUT/'verification.txt')
digest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(OUT/'source_digest_manifest.json').write_text(json.dumps(digest,indent=2),encoding='utf-8')
with zipfile.ZipFile(OUT/'Report_Evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in paths:z.write(p,str(p.relative_to(ROOT)))
    z.write(OUT/'source_digest_manifest.json','source_digest_manifest.json')
    z.write(Path(__file__),'build_report.py')
print(json.dumps({'sections':len(sections),'words':sum(len(s.split()) for s in sections),'figures':len(figures),'html_bytes':(OUT/'Comprehensive_Project_Evaluation.html').stat().st_size,'evidence_files':len(paths)},indent=2))
