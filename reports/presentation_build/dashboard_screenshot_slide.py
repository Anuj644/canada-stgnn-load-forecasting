"""Put genuine Streamlit forecast screenshots on slide 8, without redrawing them."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from defusedxml.minidom import parseString
import json,posixpath
base=Path(__file__).resolve().parent
source=base.parent/'presentation/STGNN_Presentation_Forecast_Results.pptx'
with ZipFile(source) as z:files={n:z.read(n) for n in z.namelist()}
P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';C='http://schemas.openxmlformats.org/drawingml/2006/chart';REL='http://schemas.openxmlformats.org/package/2006/relationships'
def ns(n,u,l):return list(n.getElementsByTagNameNS(u,l))
def dr(n,u,l):return [c for c in n.childNodes if c.nodeType==c.ELEMENT_NODE and c.namespaceURI==u and c.localName==l]
def text(n,s):
    while n.firstChild:n.removeChild(n.firstChild)
    n.appendChild(n.ownerDocument.createTextNode(s))
part='ppt/slides/slide9.xml';d=parseString(files[part]);tree=ns(d,P,'spTree')[0]
rp='ppt/slides/_rels/slide9.xml.rels';rels=parseString(files[rp])
template=ns(parseString(files['ppt/slides/slide12.xml']),P,'pic')[0]
meta=json.loads((base/'dashboard_forecasts.json').read_text())
for i,(id,item) in enumerate(zip([7,10],meta)):
    old=next(n for n in ns(d,P,'graphicFrame') if ns(n,P,'cNvPr')[0].getAttribute('id')==str(id))
    xf=ns(old,P,'xfrm')[0];off=ns(xf,A,'off')[0];ext=ns(xf,A,'ext')[0]
    x,y=int(off.getAttribute('x')),int(off.getAttribute('y'));w,h=int(ext.getAttribute('cx')),int(ext.getAttribute('cy'))
    # Exact screenshot bytes. Geometry alone fits the existing panel.
    ratio=item['image_width']/item['image_height'];nw=min(w,round(h*ratio));nh=round(nw/ratio)
    pic=d.importNode(template,True);nv=ns(pic,P,'cNvPr')[0];nv.setAttribute('id',str(id));nv.setAttribute('name','Actual Streamlit forecast screenshot')
    nv.setAttribute('descr',f"Streamlit screenshot: {item['state']}, {item['date']}, Multi-Scale Temporal STGNN, D, seed 42")
    px=ns(pic,A,'xfrm')[0];po=ns(px,A,'off')[0];pe=ns(px,A,'ext')[0]
    po.setAttribute('x',str(x+(w-nw)//2));po.setAttribute('y',str(y+(h-nh)//2));pe.setAttribute('cx',str(nw));pe.setAttribute('cy',str(nh))
    for crop in ns(pic,A,'srcRect'):crop.parentNode.removeChild(crop)
    rid='rIdActualDashboard'+str(i+1);ns(pic,A,'blip')[0].setAttributeNS(R,'r:embed',rid)
    oldrid=ns(old,C,'chart')[0].getAttributeNS(R,'id')
    for rel in list(ns(rels,REL,'Relationship')):
        if rel.getAttribute('Id')==oldrid:rels.documentElement.removeChild(rel)
    rel=rels.createElementNS(REL,'Relationship');rel.setAttribute('Id',rid);rel.setAttribute('Type',R+'/image');rel.setAttribute('Target',f'../media/dashboard-forecast-{i+1}.png');rels.documentElement.appendChild(rel)
    files[f'ppt/media/dashboard-forecast-{i+1}.png']=(base/item['image']).read_bytes();tree.replaceChild(pic,old)
def shape(id):return next(n for n in ns(d,P,'sp') if ns(n,P,'cNvPr')[0].getAttribute('id')==str(id))
text(ns(shape(4),A,'t')[0],'Forecast results captured from our dashboard')
def card(id,title,lines):
    body=ns(shape(id),P,'txBody')[0];paras=dr(body,A,'p');text(ns(paras[0],A,'t')[0],title);para=paras[1];run=dr(para,A,'r')[0].cloneNode(True)
    for child in list(para.childNodes):
        if child.nodeType==child.ELEMENT_NODE and child.localName not in ['pPr','endParaRPr']:para.removeChild(child)
    for j,line in enumerate(lines):
        if j:para.appendChild(d.createElementNS(A,'a:br'))
        r=run.cloneNode(True);text(ns(r,A,'t')[0],line);para.appendChild(r)
    for end in dr(para,A,'endParaRPr'):para.appendChild(end)
for id,item in zip([13,16],meta):card(id,item['label'],[item['display_date'],f"MAE: {item['mae']:.2f} MW",f"MAPE: {item['mape']:.2f}%",'24 hourly predictions'])
card(19,'Actual Streamlit captures',['Multi-Scale Temporal STGNN', 'D inputs, seed 42, frozen archive.', 'Selected low-error forecast days.', 'Earlier dashboard model.'])
files[part]=d.toxml(encoding='UTF-8');files[rp]=rels.toxml(encoding='UTF-8')
notes='ppt/notesSlides/notesSlide9.xml';nd=parseString(files[notes]);body=next(ns(sp,P,'txBody')[0] for sp in ns(nd,P,'sp') if any(ph.getAttribute('type')=='body' for ph in ns(sp,P,'ph')))
for para in dr(body,A,'p'):body.removeChild(para)
for value in ['Notes','Both images are direct screenshots of forecast graphs generated interactively in the running Streamlit dashboard at http://127.0.0.1:8501/. These are the earlier served Multi-Scale Temporal STGNN, Level D, seed 42, not the final intertie winner. Each error is computed from the CSV downloaded from that same dashboard result. The selected days are retrospectively low-error examples, not an overall performance claim. No screenshot curves or forecast values were altered.','Sources','reports/presentation_build/dashboard_forecasts.json; corresponding dashboard downloaded CSV files. Local Streamlit Forecast page, actual Generate forecast action.',json.dumps(meta)]:
    p=nd.createElementNS(A,'a:p');r=nd.createElementNS(A,'a:r');t=nd.createElementNS(A,'a:t');t.appendChild(nd.createTextNode(value));r.appendChild(t);p.appendChild(r);body.appendChild(p)
files[notes]=nd.toxml(encoding='UTF-8')
with ZipFile(base/'candidate-dashboard.pptx','w',ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
print('Placed actual dashboard forecast screenshots on slide 8.')
