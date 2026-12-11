from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from defusedxml.minidom import parseString
import json,io,posixpath

base=Path(__file__).resolve().parent
source=base.parent/'presentation/STGNN_Presentation_With_Project_Pictures.pptx'
with ZipFile(source) as z:files={n:z.read(n) for n in z.namelist()}
with ZipFile(base/'forecast-donor.pptx') as z:donor={n:z.read(n) for n in z.namelist()}
donor={n.replace('ppt/slides/charts/','ppt/forecastcharts/'):(b.replace(b'/ppt/slides/charts/',b'/ppt/forecastcharts/') if n.endswith(('.xml','.rels')) else b) for n,b in donor.items()}
evidence=json.loads((base/'forecast_examples.json').read_text())
P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';C='http://schemas.openxmlformats.org/drawingml/2006/chart';REL='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types';S='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
def ns(n,uri,local):return list(n.getElementsByTagNameNS(uri,local))
def direct(n,uri,local):return [c for c in n.childNodes if c.nodeType==c.ELEMENT_NODE and c.namespaceURI==uri and c.localName==local]
def mk(doc,uri,name,attrs=None):
    n=doc.createElementNS(uri,name)
    for k,v in (attrs or {}).items():n.setAttribute(k,str(v))
    return n
def text(n,value):
    while n.firstChild:n.removeChild(n.firstChild)
    n.appendChild(n.ownerDocument.createTextNode(value))

# Preserve native chart data and add provenance inside each embedded workbook.
for i,name in enumerate(sorted(n for n in donor if n.endswith('.xlsx'))):
    with ZipFile(io.BytesIO(donor[name])) as z:wb={n:z.read(n) for n in z.namelist()}
    for wn in [n for n in wb if n.startswith('xl/worksheets/') and n.endswith('.xml')]:
        d=parseString(wb[wn]);sd=ns(d,S,'sheetData')[0];rownum=max(int(n.getAttribute('r')) for n in ns(sd,S,'row'))+2
        row=mk(d,S,'x:row',{'r':rownum});cell=mk(d,S,'x:c',{'r':f'A{rownum}','t':'inlineStr'});inline=mk(d,S,'x:is');t=mk(d,S,'x:t')
        t.appendChild(d.createTextNode('Source: '+evidence['examples'][i]['csv']+'; fresh frozen dyn_gcn_intertie inference, D, seed 42. Retrospectively selected low-error example from 2,337 complete 2025 province-days; not representative aggregate accuracy.'))
        inline.appendChild(t);cell.appendChild(inline);row.appendChild(cell);sd.appendChild(row);wb[wn]=d.toxml(encoding='UTF-8')
    d=parseString(wb['xl/styles.xml'])
    for f in ns(d,S,'font'):
        names=direct(f,S,'name')
        if not names:f.appendChild(mk(d,S,'x:name',{'val':'Nunito'}))
        for n in names:n.setAttribute('val','Nunito')
    wb['xl/styles.xml']=d.toxml(encoding='UTF-8');buffer=io.BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
        for n,b in wb.items():z.writestr(n,b)
    donor[name]=buffer.getvalue()
for name in [n for n in donor if n.startswith('ppt/forecastcharts/') and n.endswith('.xml') and '/_rels/' not in n]:
    d=parseString(donor[name])
    for axis in ns(d,C,'catAx'):
        before=next((n for n in axis.childNodes if n.nodeType==n.ELEMENT_NODE and n.localName in ['tickMarkSkip','noMultiLvlLbl','extLst']),None)
        axis.insertBefore(mk(d,C,'c:tickLblSkip',{'val':'3'}),before)
    donor[name]=d.toxml(encoding='UTF-8')
for n,b in donor.items():
    if n.startswith('ppt/forecastcharts/'):files[n]=b
ct=parseString(files['[Content_Types].xml']);dct=parseString(donor['[Content_Types].xml'])
for n in ns(dct,CT,'Override'):
    if n.getAttribute('PartName').startswith('/ppt/forecastcharts/'):ct.documentElement.appendChild(ct.importNode(n,True))
files['[Content_Types].xml']=ct.toxml(encoding='UTF-8')

part='ppt/slides/slide9.xml';d=parseString(files[part]);tree=ns(d,P,'spTree')[0]
relpart='ppt/slides/_rels/slide9.xml.rels';rels=parseString(files[relpart])
def shape(id):
    return next(n for n in ns(d,P,'sp') if ns(n,P,'cNvPr')[0].getAttribute('id')==str(id))
for i,id in enumerate([7,10]):
    old=next(n for n in ns(d,P,'pic') if ns(n,P,'cNvPr')[0].getAttribute('id')==str(id))
    dd=parseString(donor[f'ppt/slides/slide{i+1}.xml']);graphic=d.importNode(ns(dd,P,'graphicFrame')[0],True)
    ns(graphic,P,'cNvPr')[0].setAttribute('id',str(id));ns(graphic,P,'cNvPr')[0].setAttribute('name','Actual versus freshly generated forecast')
    rid='rIdForecastResult'+str(i+1);ns(graphic,C,'chart')[0].setAttributeNS(R,'r:id',rid)
    rel=mk(rels,REL,'Relationship',{'Id':rid,'Type':R+'/chart','Target':'../forecastcharts/chart'+str(i+1)+'.xml'});rels.documentElement.appendChild(rel)
    oldrid=ns(old,A,'blip')[0].getAttributeNS(R,'embed')
    for rel in list(ns(rels,REL,'Relationship')):
        if rel.getAttribute('Id')==oldrid:rels.documentElement.removeChild(rel)
    tree.replaceChild(graphic,old)
for sp in list(ns(d,P,'sp')):
    if ns(sp,P,'cNvPr')[0].getAttribute('name')=='Panel heading':tree.removeChild(sp)
text(ns(shape(4),A,'t')[0],'Forecasts closely match demand on selected days')

def card(id,heading,lines):
    sp=shape(id);body=ns(sp,P,'txBody')[0];paras=direct(body,A,'p');hp=paras[0];bp=paras[1]
    text(ns(hp,A,'t')[0],heading)
    runs=direct(bp,A,'r');template=runs[0].cloneNode(True)
    for child in list(bp.childNodes):
        if child.nodeType==child.ELEMENT_NODE and child.localName not in ['pPr','endParaRPr']:bp.removeChild(child)
    for i,line in enumerate(lines):
        if i:bp.appendChild(mk(d,A,'a:br'))
        r=template.cloneNode(True);text(ns(r,A,'t')[0],line);bp.appendChild(r)
    for extra in paras[2:]:body.removeChild(extra)
    # Keep endParaRPr last in valid DrawingML order.
    for end in direct(bp,A,'endParaRPr'):bp.appendChild(end)

pe,ab=evidence['examples']
card(13,'PE: minimum MAE',['19 October 2025',f"MAE: {pe['mae_mw']:.2f} MW",f"MAPE: {pe['mape_percent']:.2f}%",'24 hourly predictions'])
card(16,'Alberta: minimum MAPE',['23 November 2025',f"MAPE: {ab['mape_percent']:.2f}%",f"MAE: {ab['mae_mw']:.2f} MW",'24 hourly predictions'])
card(19,'Selected low-error examples',['Final STGNN, D inputs, seed 42.',f"Selected from {evidence['n_complete_province_days']:,} complete",'province-days in the 2025 test.', 'These are illustrative best cases.'])
files[part]=d.toxml(encoding='UTF-8');files[relpart]=rels.toxml(encoding='UTF-8')

nr=next(n for n in ns(rels,REL,'Relationship') if n.getAttribute('Type').endswith('/notesSlide'))
notepart=posixpath.normpath(posixpath.join('ppt/slides',nr.getAttribute('Target')))
nd=parseString(files[notepart]);body=next(ns(sp,P,'txBody')[0] for sp in ns(nd,P,'sp') if any(ph.getAttribute('type')=='body' for ph in ns(sp,P,'ph')))
for para in direct(body,A,'p'):body.removeChild(para)
for value in ['Notes',evidence['selection_warning'],evidence['execution'],f"Selection pool: {evidence['n_complete_province_days']} complete province-days for the fixed final model, Level D, seed 42, test2025. Left minimizes recorded daily MAE; right minimizes recorded daily MAPE. Displayed errors are from fresh CPU inference, which has small numerical differences from the saved CUDA evaluation. Errors use all 24 actual hourly observations. No weights or predictions were altered to improve the match.",'The public dashboard URL no longer resolved during this update. These are fresh offline predictions from the final research model, not screenshots claiming that its online serving is implemented.','Sources','reports/presentation_build/forecast_examples.json; forecast_example_selection.csv; '+pe['csv']+'; '+ab['csv'],'scripts/run_coherent_benchmark_v7.py: predict_dynamic; data/processed/coherent_daily_v5/canada frozen cache; results/coherent_daily_v7/canada/dyn_gcn_intertie/D/seed_42/best.pt','Checkpoint SHA256: '+evidence['checkpoint_sha256'],f"Maximum CPU-versus-saved point differences: PE {pe['max_difference_vs_saved_mw']:.6f} MW, Alberta {ab['max_difference_vs_saved_mw']:.6f} MW. Both predictions remain identical when all target actuals are replaced by NaN, verifying that actuals did not enter inference."]:
    para=mk(nd,A,'a:p');run=mk(nd,A,'a:r');rp=mk(nd,A,'a:rPr',{'sz':'1200','b':'1' if value in ['Notes','Sources'] else '0'});rp.appendChild(mk(nd,A,'a:latin',{'typeface':'Nunito'}));run.appendChild(rp);t=mk(nd,A,'a:t');t.appendChild(nd.createTextNode(value));run.appendChild(t);para.appendChild(run);body.appendChild(para)
files[notepart]=nd.toxml(encoding='UTF-8')
with ZipFile(base/'candidate-forecast.pptx','w',ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
print('Updated slide 8 with two freshly generated final-STGNN forecasts.')
