"""Update the user's original OOXML in place, preserving its design parts."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
import json, re, posixpath, csv, io
from defusedxml.minidom import parseString

ROOT=Path(__file__).resolve().parents[2]
BUILD=Path(__file__).resolve().parent
SOURCE=Path(r'C:\Users\ragha\Downloads\STGNN_Presentation pre final.pptx')
OUT=BUILD/'candidate.pptx'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
C='http://schemas.openxmlformats.org/drawingml/2006/chart'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'

def nodes(el,ns,local): return list(el.getElementsByTagNameNS(ns,local))
def direct(el,ns,local): return [n for n in el.childNodes if n.nodeType==n.ELEMENT_NODE and n.namespaceURI==ns and n.localName==local]
def make(doc,ns,name,attrs=None):
    n=doc.createElementNS(ns,name)
    for k,v in (attrs or {}).items(): n.setAttribute(k,str(v))
    return n
def replace_text(el,text):
    while el.firstChild: el.removeChild(el.firstChild)
    el.appendChild(el.ownerDocument.createTextNode(str(text)))

with ZipFile(SOURCE) as z: files={n:z.read(n) for n in z.namelist()}
parts=sorted([n for n in files if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)],key=lambda n:int(re.search(r'slide(\d+)',n)[1]))
docs={i+1:parseString(files[n]) for i,n in enumerate(parts)}

def shape(slide,id):
    for n in nodes(docs[slide],P,'cNvPr'):
        if n.getAttribute('id')==str(id):
            p=n
            while p.parentNode and p.localName not in ['sp','pic','graphicFrame','cxnSp']: p=p.parentNode
            return p
    raise KeyError((slide,id))

changes={
1:{5:['for Canadian Regions with a Spatio-Temporal\nGraph Neural Network'],6:['Canadian full-day forecasts, controlled graph tests, and evidence from a frozen 2026 evaluation']},
2:{4:['Problem, literature and project goals'],
 9:['The problem. ','Operators need every region\'s next-day demand curve, issued the evening before.'],
 12:['Literature reference. ','We use Orji et al.\'s Grid-Aware work as the base-paper reference and adapt it to full-day forecasting.'],
 15:['Project goals. ','Canadian HFED evidence, fair comparisons with strong baselines, and weather-linked high-demand alerts.'],
 18:['Graph question. ','Does sharing regional demand histories improve forecasts beyond the same model with identity adjacency?'],
 21:['Current scope. ','The Canadian dataset and baseline comparisons are complete. Weather/disaster-linked alerts remain open.'],
 29:['3 goals','Canadian data and baseline tests delivered. Weather-event alerts need event records.']},
3:{4:['Our final STGNN: design and build'],
 9:['Forecast task. ','Use 24 completed input hours at 23:00 local to predict the next day\'s 24 hours for 8 Canadian regions.'],
 12:['Inputs. ','Demand, historical temperature/humidity/wind and known calendars. Training data defines scaling.'],
 15:['Temporal encoder. ','Dilated convolutions and a GRU encode each region\'s history, with a frozen region embedding.'],
 18:['Regional sharing. ','One GCN layer exchanges temporal states over real transmission interties. A daily anchor supports the forecast head.'],
 21:['Matched controls. ','Compare the same model with identity adjacency or no message passing, across three seeds.'],
 27:['Interties and controls'],29:['Intertie graph'],31:['Identity graph'],33:['No message passing'],35:['3 seeds']},
4:{4:['How the research changed'],
 9:['From early STGCN to the final STGNN. ','Residual learning improved the early model. The final extension adds regional message passing after temporal encoding.'],
 14:['Observed weather replaced proxies.\n','Historical temperature, humidity and wind now supply the matched core inputs.'],
 19:['From endpoint scores to a daily task. ','Both datasets now use 24 input hours and a full next-day curve. Original +1/+6/+24 reproduction stays separate.'],
 24:['From static fingerprints to shared states. ','The frozen embedding identifies regions. The new GCN shares their changing demand representations over interties.'],
 29:['Evaluation now uses matched targets.\n','Three seeds, validation checkpoints and paired date-block intervals. Frozen weights face 2026 data.']},
5:{4:['Failures, corrections and remaining gaps'],
 9:['Early graphs gave little benefit.\n','Static embeddings barely helped. The final model\nshares regional temporal states explicitly.'],
 14:['The graph benefit is Canada-specific. ','On Brazil 2020, identity adjacency beats interties by 2.53 MW. LSTM also beats our model by 1.63 MW.'],
 19:['Coverage limits the evidence.\n',"Canadian provinces have missing periods. Brazil's\nstate loads come from four regional curves."],
 24:['Decision alerts remain open.\n','Weather-event alerts need event records and\nvalidation against actual planning decisions.'],
 32:['9.7–9.9','MW Canadian MAE benefit over identity adjacency, 2024/2025']},
6:{4:['What our extension contributes'],
 9:['A direct graph-value test','Identity adjacency keeps the message-passing parameters but removes regional sharing. A second control removes message passing.'],
 14:['Demand states shared over interties','A GCN exchanges GRU representations over the transmission map. Frozen embeddings remain region fingerprints.'],
 19:['A matched two-dataset daily task','Both countries use next-day curves. Models share target keys, input levels and seed protocols within each comparison.'],
 24:['Causal feature construction','Training-only scaling and completed input intervals. Historical weather and known calendars respect the issue cutoff.'],
 29:['Transparent model selection','Validation selects checkpoints and finalists. Historical test ranking informed the final choice, so those results are exploratory.'],
 32:['Boundaries of the claim','The graph helps on Canadian historical tests. Brazil is mixed, and 2026 compares the frozen winner with naive only.']},
7:{4:['Matched full-day results: MAE in MW'],11:['−44.2%'],12:['vs daily naive, Canada 2024'],16:['−9.5%'],17:['vs LSTM, Canada 2024'],21:['3 seeds'],22:['Means shown. Historical tests are exploratory.']},
8:{4:['Where the gains hold, and where they do not'],
 13:['Ontario evenings','Hours 15–19 MAE (MW):\n2024: 573.58 to 550.40\n2025: 664.55 to 647.79'],
 16:['Brazil is mixed','Our MAE is 40.86 / 58.79 MW in 2019 / 2020. LSTM wins 2020 by 1.63 MW. Graph value varies by dataset.'],
 19:['Canada graph controls','Identity adjacency adds 9.67 / 9.92 MW in 2024 / 2025. Both paired 95% intervals exclude zero.']},
9:{3:['05 · 2026 CHECK'],4:['Later-period evidence: frozen model in 2026'],
 8:['226.45'],9:['MW MAE for our frozen STGNN, Jan–Nov 2026'],
 13:['370.91'],14:['MW MAE for daily naive on the same observed targets'],
 18:['54,552'],19:['observed target hours across 2,273 province-days'],
 23:['0 updates'],24:['Three frozen seed models. No retraining or fine-tuning.'],
 27:['Coverage limits. ','BC contributes Jan–Aug and NS Jun–Nov. Nov 15 and DST-transition days are excluded. Only naive is a 2026 comparator.'],
 35:['−38.9%','MAE vs daily naive on matched Jan–Nov 2026 targets']},
10:{4:['How our study extends the base paper']},
11:{4:['Dashboard: research evidence and serving scope'],
 10:['Current research results','Results and Conclusion show the final STGNN, baselines and graph controls.'],
 13:['Earlier models serve forecasts','The Forecast page still uses earlier checkpoints. Serving the final winner remains next work.'],
 16:['Honest delivery scope','Streamlit shows the evidence. Legacy API code does not establish final-model API delivery.'],
 18:['Datasets'],21:['Methods'],24:['EDA'],27:['Models'],30:['Results'],33:['Conclusion']},
12:{9:['The graph helps in Canada'],10:['The intertie graph lowers MAE by 9.67 / 9.92 MW versus identity adjacency on the matched 2024 / 2025 tests.'],
 15:['Evidence from 2026'],16:['Frozen 2026 MAE is 226.45 MW versus 370.91 MW for daily naive. Provincial coverage remains uneven.'],
 21:['The limits remain visible'],22:['Brazil 2020 favours LSTM. Weather-event alerts and final-model serving remain open. No calibrated intervals are claimed.'],
 26:['Next steps','Serve the final STGNN, add weather-event records and validate alerts. Package original checkpoints and 2026 snapshots for a complete replay.']}
}

def set_shape_text(s,values):
    ts=nodes(s,A,'t')
    if len(ts)!=len(values): raise ValueError(('run count',len(ts),len(values),values))
    for t,value in zip(ts,values):
        replace_text(t,value)
        if value.startswith(' ') or value.endswith(' '): t.setAttribute('xml:space','preserve')

for slide,items in changes.items():
    for id,values in items.items(): set_shape_text(shape(slide,id),values)

# Explicit line breaks avoid an Office wrap/render defect in the supplied fonts.
for doc in docs.values():
    for t in list(nodes(doc,A,'t')):
        text=''.join(n.data for n in t.childNodes if n.nodeType==n.TEXT_NODE)
        if '\n' not in text:continue
        run=t.parentNode;para=run.parentNode;segments=text.split('\n')
        replace_text(t,segments[0]);anchor=run
        for segment in segments[1:]:
            br=make(doc,A,'a:br')
            for rp in direct(run,A,'rPr'):br.appendChild(rp.cloneNode(True))
            para.insertBefore(br,anchor.nextSibling);anchor=br
            if segment:
                added=run.cloneNode(True);replace_text(nodes(added,A,'t')[0],segment)
                para.insertBefore(added,anchor.nextSibling);anchor=added

evidence=json.loads((BUILD/'evidence.json').read_text(encoding='utf8'))
metrics=evidence['metrics']; baselines=evidence['baselines']; ablations=evidence['ablations']
periods=[('canada','test2024'),('canada','test2025'),('brazil','test2019'),('brazil','test2020')]
def mae(model,dataset,period):
    return float(next(r for r in metrics if r['model']==model and r['dataset']==dataset and r['period']==period and r['level']=='D')['mae_mean'])
def base(model,dataset,period):
    return float(next(r for r in baselines if r['model']==model and r['dataset']==dataset and r['period']==period)['baseline_mae'])
def abl(variant,dataset,period):
    return float(next(r for r in ablations if r['variant']==variant and r['dataset']==dataset and r['period']==period)['variant_mae'])
table=[['Model / control','Canada 2024','Canada 2025','Brazil 2019','Brazil 2020']]
for label,model in [('Our STGNN','dyn_gcn_intertie'),('Same model, identity graph','identity'),('Same model, no message passing','no_mp'),('Matched base-paper model','arch_control'),('LSTM','lstm'),('XGBoost','xgboost'),('Daily naive','naive')]:
    vals=[]
    for dataset,period in periods:
        if model=='identity': v=abl('abl_dyn_gcn_intertie_identity_graph',dataset,period)
        elif model=='no_mp': v=abl('abl_dyn_gcn_intertie_no_mp',dataset,period)
        elif model in ['lstm','xgboost']: v=base(model,dataset,period)
        elif model=='naive': v=float(next(r for r in metrics if r['model']=='naive' and r['dataset']==dataset and r['period']==period)['mae_mean'])
        else: v=mae(model,dataset,period)
        vals.append(f'{v:.2f}')
    table.append([label,*vals])

def update_table(slide,id,values):
    tbl=nodes(shape(slide,id),A,'tbl')[0]
    rows=direct(tbl,A,'tr'); total=sum(int(r.getAttribute('h')) for r in rows)
    while len(rows)>len(values): tbl.removeChild(rows.pop())
    while len(rows)<len(values):
        row=rows[-1].cloneNode(True);tbl.appendChild(row);rows.append(row)
    for r,row_values in zip(rows,values):
        r.setAttribute('h',str(total//len(values)))
        cells=direct(r,A,'tc')
        for cell,value in zip(cells,row_values):
            tx=direct(cell,A,'txBody')[0]
            ps=direct(tx,A,'p')
            for p in ps[1:]: tx.removeChild(p)
            para=ps[0];ts=nodes(para,A,'t')
            replace_text(ts[0],value)
            for t in ts[1:]: replace_text(t,'')
    return tbl
update_table(7,9,table)

comparison=[
 ['Aspect','Orji et al. reference','This study'],
 ['Forecast target','Separate +1 / +6 / +24 hour endpoints','Next-day 24-hour curve at 23:00'],
 ['Spatial computation','Static graph embedding in the main model','GRU states shared through intertie GCN'],
 ['Graph-value test','Published architecture variants','Same-model identity and no-sharing controls'],
 ['Data and baselines','Brazilian Grid-Aware benchmark','Brazil + Canadian HFED, LSTM and XGBoost'],
 ['Evaluation','Original endpoint reproduction kept separate','Matched daily tests, 3 seeds, frozen 2026 check'],
 ['Trainable parameters','Matched base: 83,160','Our extension: 203,611 (+145%)'],
]
update_table(10,12,comparison)

# Native donor charts/shapes replace only the obsolete image exhibits.
donor_map=json.loads((BUILD/'donor-map.json').read_text())
with ZipFile(BUILD/'donor.pptx') as z: donor={n:z.read(n) for n in z.namelist()}
donor={n.replace('ppt/slides/charts/','ppt/charts/'):(b.replace(b'/ppt/slides/charts/',b'/ppt/charts/') if n.endswith(('.xml','.rels')) else b) for n,b in donor.items()}
workbook_sources=[
 'Source: Canadian graph benefit, identity minus intertie; results/coherent_daily_v7/ablation/ablation_table.csv, test2024/test2025, seed means, MW.',
 'Source: Canadian graph controls; results/coherent_daily_v7/ablation/ablation_table.csv, test2024/test2025, seed-mean MAE in MW.',
 'Source: Canada test2025, results/coherent_daily_v7/metrics_mean_std.csv and results/coherent_daily_baselines/baseline_table.csv, seed-mean MAE in MW.',
 'Source: Canada test2025, results/coherent_daily_v7/hourly_metrics.csv. Arithmetic mean across seed scores for each local forecast hour, MAE in MW.',
 'Source: Canada Jan-Nov 2026, results/coherent_daily_2026_full/summary.json. Frozen winner and daily naive, matched observed target hours, MAE in MW.'
]
S='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
for index,name in enumerate(sorted(n for n in donor if n.endswith('.xlsx'))):
    with ZipFile(io.BytesIO(donor[name])) as z: wb={n:z.read(n) for n in z.namelist()}
    for wn in [n for n in wb if n.startswith('xl/worksheets/') and n.endswith('.xml')]:
        doc=parseString(wb[wn]);sheetdata=nodes(doc,S,'sheetData')[0]
        rownum=max([int(n.getAttribute('r')) for n in nodes(sheetdata,S,'row')]+[0])+2
        row=make(doc,S,'x:row',{'r':rownum});cell=make(doc,S,'x:c',{'r':f'A{rownum}','t':'inlineStr'})
        inline=make(doc,S,'x:is');text=make(doc,S,'x:t');text.appendChild(doc.createTextNode(workbook_sources[index]));inline.appendChild(text);cell.appendChild(inline);row.appendChild(cell);sheetdata.appendChild(row)
        for dim in nodes(doc,S,'dimension'):dim.setAttribute('ref',f'A1:D{rownum}')
        wb[wn]=doc.toxml(encoding='UTF-8')
    sd=parseString(wb['xl/styles.xml'])
    for font in nodes(sd,S,'font'):
        if not direct(font,S,'name'):font.appendChild(make(sd,S,'x:name',{'val':'Nunito'}))
        for n in direct(font,S,'name'):n.setAttribute('val','Nunito')
    wb['xl/styles.xml']=sd.toxml(encoding='UTF-8')
    buffer=io.BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
        for n,b in wb.items():z.writestr(n,b)
    donor[name]=buffer.getvalue()
ct=parseString(files['[Content_Types].xml'])
source_overrides={n.getAttribute('PartName') for n in nodes(ct,CT,'Override')}
source_defaults={n.getAttribute('Extension') for n in nodes(ct,CT,'Default')}
dct=parseString(donor['[Content_Types].xml'])
for n in direct(dct.documentElement,CT,'Override'):
    pn=n.getAttribute('PartName')
    if pn.startswith('/ppt/charts/') or pn.startswith('/ppt/embeddings/'):
        if pn not in source_overrides: ct.documentElement.appendChild(ct.importNode(n,True)); source_overrides.add(pn)
for n in direct(dct.documentElement,CT,'Default'):
    if n.getAttribute('Extension') not in source_defaults:
        ct.documentElement.appendChild(ct.importNode(n,True)); source_defaults.add(n.getAttribute('Extension'))
for n,b in donor.items():
    if n.startswith('ppt/charts/') or n.startswith('ppt/embeddings/'): files[n]=b

# Keep the full hourly series while spacing the visible axis labels.
for name in [n for n in files if re.fullmatch(r'ppt/charts/chart\d+\.xml',n)]:
    chart=parseString(files[name])
    if nodes(chart,C,'lineChart'):
        for axis in nodes(chart,C,'catAx'):
            skip=make(chart,C,'c:tickLblSkip',{'val':'3'})
            before=next((n for n in axis.childNodes if n.nodeType==n.ELEMENT_NODE and n.localName in ['tickMarkSkip','noMultiLvlLbl','extLst']),None)
            axis.insertBefore(skip,before)
        files[name]=chart.toxml(encoding='UTF-8')

for entry in donor_map:
    slide=entry['slide']; target=shape(slide,entry['shapeId']); parent=target.parentNode
    dd=parseString(donor[f"ppt/slides/slide{entry['donor']}.xml"])
    for attr in dd.documentElement.attributes.values():
        if attr.name.startswith('xmlns:') and not docs[slide].documentElement.hasAttribute(attr.name):
            docs[slide].documentElement.setAttribute(attr.name,attr.value)
    tree=nodes(dd,P,'spTree')[0]
    elements=[n for n in tree.childNodes if n.nodeType==n.ELEMENT_NODE and n.localName in ['sp','graphicFrame','cxnSp','pic','grpSp']]
    relpart=posixpath.join(posixpath.dirname(parts[slide-1]),'_rels',posixpath.basename(parts[slide-1])+'.rels')
    rels=parseString(files[relpart]); used={n.getAttribute('Id') for n in nodes(rels,REL,'Relationship')}
    donorrel=f"ppt/slides/_rels/slide{entry['donor']}.xml.rels"
    mapping={}
    for rel in nodes(parseString(donor[donorrel]),REL,'Relationship'):
        if rel.getAttribute('Type').endswith('/chart'):
            idx=1
            while 'rId'+str(idx) in used: idx+=1
            rid='rId'+str(idx);used.add(rid);mapping[rel.getAttribute('Id')]=rid
            new=rels.importNode(rel,True);new.setAttribute('Id',rid)
            new.setAttribute('Target','../charts/'+posixpath.basename(rel.getAttribute('Target')))
            rels.documentElement.appendChild(new)
    maxid=max(int(n.getAttribute('id')) for n in nodes(docs[slide],P,'cNvPr'))
    for i,el in enumerate(elements):
        copied=docs[slide].importNode(el,True)
        for j,n in enumerate(nodes(copied,P,'cNvPr')):
            n.setAttribute('id',str(entry['shapeId'] if i==0 and j==0 else maxid+i+j+1))
        for c in nodes(copied,C,'chart'):
            c.setAttributeNS(R,'r:id',mapping[c.getAttributeNS(R,'id')])
        parent.insertBefore(copied,target)
    parent.removeChild(target)
    files[relpart]=rels.toxml(encoding='UTF-8')

# Replace the obsolete screenshot with an actual capture from the supplied URL.
screen=BUILD/'solution-results.png'
if not screen.exists(): raise FileNotFoundError('Live solution screenshot is required')
files['ppt/media/image-12-1.png']=screen.read_bytes()
pic=shape(11,7)
nodes(pic,P,'cNvPr')[0].setAttribute('descr','Actual Canadian Results page, captured from the user-provided solution URL on 2026-12-07')
# Fit 16:9 screenshot inside the existing picture frame, without stretching.
xfrm=nodes(pic,A,'xfrm')[0]; off=direct(xfrm,A,'off')[0]; ext=direct(xfrm,A,'ext')[0]
oldw=int(ext.getAttribute('cx'));h=int(ext.getAttribute('cy'));neww=round(h*16/9)
off.setAttribute('x',str(int(off.getAttribute('x'))+(oldw-neww)//2));ext.setAttribute('cx',str(neww))

notes={
1:('Introduce the question: can a graph add useful information beyond strong temporal forecasts? Explain that the Canadian conclusion changed as the architecture improved.', ['src/models/stgnn_v7.py; results/coherent_daily_v7/plan.json']),
2:('The three project goals come from the current agreed scope. Do not claim that the literature proves no Canadian full-day study exists. The figure reports the measured graph benefit, not a literature count.', ['muse-chat.txt, Muse reply: project scope; results/coherent_daily_v7/ablation/ablation_table.csv']),
3:('Final configuration: dyn_gcn_intertie, Level D, seeds 42/123/456. Frozen region embeddings are static fingerprints. Dilated temporal convolutions use 1/2/4 dilations; a GRU encodes each region and one GCN layer shares temporal states. The forecast head corrects a daily anchor. No weekly history or rolling statistics are part of this matched configuration.', ['src/models/stgnn_v7.py, DynamicSTGNN; results/coherent_daily_v7/plan.json; results/coherent_daily_2026_full/summary.json config']),
4:('This is a development history, not a claim that old and new scores use identical keys. Original +1/+6/+24 endpoint reproduction is a separate reference task. Current benchmark checkpoints and finalists use validation, but historical results were inspected across development.', ['results/coherent_daily_v7/plan.json; docs/cross_dataset_validation.md; docs/reproducibility.md']),
5:('Identity minus intertie: Canada 2024 +9.6664 MW, interval [5.9284,13.9177]; Canada 2025 +9.9242 MW, interval [5.0604,14.8287]. Brazil 2020 identity minus intertie is -2.5271 MW. LSTM minus winner there is -1.6331 MW, interval [-3.2490,-0.0633]. Historical intervals are descriptive and unadjusted.', ['results/coherent_daily_v7/ablation/ablation_table.csv; results/coherent_daily_baselines/baseline_table.csv']),
6:('Separate architectural improvement against arch_control from the pure graph effect against identity adjacency. three seeds do not eliminate model-selection uncertainty. two_by_two.json ranks Stage-B finalists using historical test averages, so do not claim untouched confirmation from the historical periods. Source observation publication delays and revisions are not reconstructed; the evaluation assumes interval-end availability.', ['results/coherent_daily_v7/plan.json; results/coherent_daily_v7/two_by_two.json; results/coherent_daily_v7/selected_comparisons.csv; dashboard/study_pages.py: information availability']),
7:('Table values are raw-MW MAE, averaged over independent seed scores, not an ensemble. Inputs are Level D for learned models. Daily naive is deterministic. Same-model controls hold the temporal architecture fixed. Canada has 30,408 and 56,088 observed targets; Brazil has 118,584 and 237,168. Historical periods were inspected; no cross-protocol comparison to the old 202.8 MW score is intended. Callouts: (314.4061713-175.4450952)/314.4061713=44.2%; (193.7747095-175.4450952)/193.7747095=9.5%.', ['results/coherent_daily_v7/metrics_mean_std.csv; results/coherent_daily_v7/ablation/ablation_table.csv; results/coherent_daily_baselines/baseline_table.csv; results/coherent_daily_v7/verification.json']),
8:('Ontario evening scores are for hours 15-19 and are not the training-threshold peak metric. Left chart: Canadian 2025 matched model means. Right chart: seed-average MAE by local forecast hour for winner and matched base. Brazil is a weaker test of geography because state curves are allocated from four regional profiles. No claim of universal superiority is made.', ['results/coherent_daily_v7/ontario_evening.csv; results/coherent_daily_v7/success_criterion.json; results/coherent_daily_v7/hourly_metrics.csv; results/coherent_daily_baselines/baseline_table.csv; results/coherent_daily_v7/ablation/ablation_table.csv']),
9:('Reserved dates span Jan 1-Nov 30 2026, excluding Nov 15 (previously inspected) and ineligible DST-transition days. Requested coverage is not complete coverage. BC contributes Jan-Aug; NS roughly June-Nov. 2,273 province-days provide 54,552 hourly targets. Seed mean MAE 226.4541, sample SD 2.9586 MW. Naive MAE 370.9141. Reduction is 38.94699%. These three frozen checkpoints use training scaling without any 2026 updates. Only daily naive is a comparator, so the later-period check does not independently isolate graph value or prove a win over LSTM/XGBoost.', ['results/coherent_daily_2026_full/summary.json: reserved_period, coverage_notes, retraining, per_seed, aggregate scores; results/coherent_daily_2026/summary.json']),
10:('Reference is Orji, Guven and Stowell (2025), Grid-Aware spatio-temporal graph work. Original endpoint reproduction and adapted full-day matched base are different experiments. Parameter counts compare the matched base architecture with the final extension: 83,160 versus 203,611; 144.84% more, rounded to 145%. This is not a model-size or compute saving claim. The parameter gap also includes wider temporal convolutions/head, not just the GCN.', ['src/models/stgnn_v7.py; dashboard/coherent_pages.py parameter-count calculation; muse-chat.txt verified parameter correction; docs/cross_dataset_validation.md']),
11:('Screenshot is an actual Canadian Results view from the provided public tunnel. The current seven-page dashboard separates research evidence from forecasting. Forecast loads coherent_daily_v1, not the final winner. The legacy FastAPI module exists but does not substantiate final-model API deployment. Do not present the screenshot as final-winner serving.', ['https://pirates-continuous-poll-persian.trycloudflare.com/results_page (screenshot captured 2026-12-07 America/New_York); dashboard/coherent_pages.py; dashboard/app.py; src/api/app.py; docs/reproducibility.md']),
12:('The historical Canadian controls support incremental graph benefit. Brazil 2020 prefers LSTM and identity adjacency. PBC is excluded from the active scope, and no calibrated uncertainty intervals are claimed. Decision alerts require event data and operational validation. Clone-based reproducibility remains incomplete because original checkpoints and 2026 raw snapshots are not included in Git.', ['results/coherent_daily_v7/ablation/ablation_table.csv; results/coherent_daily_baselines/baseline_table.csv; results/coherent_daily_2026_full/summary.json; docs/reproducibility.md; muse-chat.txt']),
13:('Invite questions about graph attribution, mixed Brazilian results, and the difference between research evaluation and model serving.', ['Current experiment sources are listed in the notes of the corresponding slides.'])
}

def pnote(doc,text,bold=False,bullet=False):
    p=make(doc,A,'a:p')
    pp=make(doc,A,'a:pPr',{'marL':228600 if bullet else 0,'indent':-171450 if bullet else 0})
    pp.appendChild(make(doc,A,'a:buChar',{'char':'•'}) if bullet else make(doc,A,'a:buNone'))
    p.appendChild(pp)
    if text:
        r=make(doc,A,'a:r');rp=make(doc,A,'a:rPr',{'sz':'1200','b':'1' if bold else '0'})
        rp.appendChild(make(doc,A,'a:latin',{'typeface':'Nunito'}));r.appendChild(rp)
        t=make(doc,A,'a:t');t.appendChild(doc.createTextNode(text));r.appendChild(t);p.appendChild(r)
    return p

for slide,(cue,sources) in notes.items():
    part=parts[slide-1];relpart=posixpath.join(posixpath.dirname(part),'_rels',posixpath.basename(part)+'.rels')
    rels=parseString(files[relpart]);nr=[r for r in nodes(rels,REL,'Relationship') if r.getAttribute('Type').endswith('/notesSlide')]
    if not nr: raise ValueError(('Missing existing notes',slide))
    note_part=posixpath.normpath(posixpath.join(posixpath.dirname(part),nr[0].getAttribute('Target')))
    nd=parseString(files[note_part])
    body=None
    for sp in nodes(nd,P,'sp'):
        if any(ph.getAttribute('type')=='body' for ph in nodes(sp,P,'ph')): body=nodes(sp,P,'txBody')[0];break
    if body is None: raise ValueError(('Missing notes body',slide))
    for p in direct(body,A,'p'): body.removeChild(p)
    for p in [pnote(nd,'Notes',True),pnote(nd,cue,bullet=True),pnote(nd,''),pnote(nd,''),pnote(nd,'Sources',True),*[pnote(nd,s,bullet=True) for s in sources]]: body.appendChild(p)
    files[note_part]=nd.toxml(encoding='UTF-8')

# Repair a pre-existing duplicate drawing ID on the source results-table slide.
for i,doc in docs.items():
    for para in nodes(doc,A,'p'):
        for duplicate in direct(para,A,'pPr')[1:]:para.removeChild(duplicate)
    seen=set();largest=max(int(n.getAttribute('id')) for n in nodes(doc,P,'cNvPr'))
    for n in nodes(doc,P,'cNvPr'):
        ident=n.getAttribute('id')
        if ident in seen: largest+=1;n.setAttribute('id',str(largest))
        seen.add(n.getAttribute('id'))
    files[parts[i-1]]=doc.toxml(encoding='UTF-8')

# Remove the source deck's dangling section reference to a deleted slide.
presentation=parseString(files['ppt/presentation.xml'])
valid={n.getAttribute('id') for n in nodes(presentation,P,'sldId')}
for n in list(presentation.getElementsByTagName('*')):
    if n.localName=='sldId' and n.namespaceURI!=P and n.getAttribute('id') not in valid: n.parentNode.removeChild(n)
files['ppt/presentation.xml']=presentation.toxml(encoding='UTF-8')
# The source has unused content-type overrides for masters removed by its author.
for n in list(direct(ct.documentElement,CT,'Override')):
    if n.getAttribute('PartName').lstrip('/') not in files: ct.documentElement.removeChild(n)
files['[Content_Types].xml']=ct.toxml(encoding='UTF-8')
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
(BUILD/'slide-content.json').write_text(json.dumps({'changes':changes,'results_table':table,'comparison_table':comparison,'notes':notes},ensure_ascii=False,indent=2),encoding='utf8')
print(OUT)
print('13 slides; 5 native charts; 1 native process diagram; current solution screenshot; notes on every slide')
