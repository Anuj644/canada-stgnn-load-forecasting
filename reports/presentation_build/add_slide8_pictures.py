from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from defusedxml.minidom import parseString
import posixpath

base=Path(__file__).resolve().parent
source=base.parent/'presentation/STGNN_Presentation_Research_Updated.pptx'
with ZipFile(source) as z: files={n:z.read(n) for n in z.namelist()}
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'

def ns(n,uri,local):return list(n.getElementsByTagNameNS(uri,local))
def direct(n,uri,local):return [c for c in n.childNodes if c.nodeType==c.ELEMENT_NODE and c.namespaceURI==uri and c.localName==local]
def text(node,value):
    while node.firstChild:node.removeChild(node.firstChild)
    node.appendChild(node.ownerDocument.createTextNode(value))

part='ppt/slides/slide9.xml' # eighth slide in presentation order
doc=parseString(files[part]);tree=ns(doc,P,'spTree')[0]
rels_part='ppt/slides/_rels/slide9.xml.rels';rels=parseString(files[rels_part])
picture_template=ns(parseString(files['ppt/slides/slide12.xml']),P,'pic')[0]
maxid=max(int(n.getAttribute('id')) for n in ns(doc,P,'cNvPr'))
captions=[]
for i,(id,filename,caption) in enumerate([
    (7,'solution-forecast.png','Forecast interface (earlier models)'),
    (10,'solution-results.png','Canadian research results'),
]):
    old=next(n for n in ns(doc,P,'graphicFrame') if ns(n,P,'cNvPr')[0].getAttribute('id')==str(id))
    xf=ns(old,P,'xfrm')[0];off=ns(xf,A,'off')[0];ext=ns(xf,A,'ext')[0]
    x,y=int(off.getAttribute('x')),int(off.getAttribute('y'))
    w,h=int(ext.getAttribute('cx')),int(ext.getAttribute('cy'))
    # Fit each complete screenshot into the existing top panel without stretching.
    caption_height=245000
    image_h=h-caption_height-35000;image_w=round(image_h*16/9)
    pic=doc.importNode(picture_template,True)
    props=ns(pic,P,'cNvPr')[0];props.setAttribute('id',str(id));props.setAttribute('name',caption)
    props.setAttribute('descr','Actual project screenshot from the user-provided solution URL, captured 2026-12-07')
    px=ns(pic,A,'xfrm')[0];po=ns(px,A,'off')[0];pe=ns(px,A,'ext')[0]
    po.setAttribute('x',str(x+(w-image_w)//2));po.setAttribute('y',str(y+caption_height))
    pe.setAttribute('cx',str(image_w));pe.setAttribute('cy',str(image_h))
    for crop in ns(pic,A,'srcRect'):crop.parentNode.removeChild(crop)
    rid='rIdProjectPhoto'+str(i+1)
    ns(pic,A,'blip')[0].setAttributeNS(R,'r:embed',rid)
    rel=rels.createElementNS(REL,'Relationship');rel.setAttribute('Id',rid)
    rel.setAttribute('Type',R+'/image');rel.setAttribute('Target','../media/slide8-project-'+str(i+1)+'.png')
    rels.documentElement.appendChild(rel)
    files['ppt/media/slide8-project-'+str(i+1)+'.png']=(base/filename).read_bytes()
    oldrid=ns(old,'http://schemas.openxmlformats.org/drawingml/2006/chart','chart')[0].getAttributeNS(R,'id')
    for rel in list(ns(rels,REL,'Relationship')):
        if rel.getAttribute('Id')==oldrid:rels.documentElement.removeChild(rel)
    tree.replaceChild(pic,old)
    # Reuse the deck's card-heading typography for screenshot labels.
    caption_template=next(n for n in ns(doc,P,'sp') if ns(n,P,'cNvPr')[0].getAttribute('id')=='13')
    cap=caption_template.cloneNode(True);maxid+=1
    ns(cap,P,'cNvPr')[0].setAttribute('id',str(maxid));ns(cap,P,'cNvPr')[0].setAttribute('name','Panel heading')
    cx=ns(cap,A,'xfrm')[0];co=ns(cx,A,'off')[0];ce=ns(cx,A,'ext')[0]
    co.setAttribute('x',str(x));co.setAttribute('y',str(y-15000));ce.setAttribute('cx',str(w));ce.setAttribute('cy',str(caption_height))
    body=ns(cap,P,'txBody')[0];paragraphs=direct(body,A,'p')
    for para in paragraphs[1:]:body.removeChild(para)
    para=paragraphs[0];ts=ns(para,A,'t');text(ts[0],caption)
    for extra in ts[1:]:text(extra,'')
    for rp in ns(para,A,'rPr'):rp.setAttribute('sz','1100')
    pp=direct(para,A,'pPr')[0];pp.setAttribute('algn','ctr')
    tree.appendChild(cap)

# Keep all research findings and other slides unchanged.
notes_part='ppt/notesSlides/notesSlide9.xml'
if notes_part in files:
    nd=parseString(files[notes_part])
    for t in ns(nd,A,'t'):
        if t.firstChild and 'Left chart:' in t.firstChild.data:
            text(t,'The two pictures are actual project screenshots: the Forecast interface and Canadian Results view. The Forecast interface serves earlier models; these screenshots do not demonstrate serving the final winner. Ontario evening scores refer to hours 15–19. The lower cards retain the current research findings and their original evidence sources.')
    body=next(ns(sp,P,'txBody')[0] for sp in ns(nd,P,'sp') if any(ph.getAttribute('type')=='body' for ph in ns(sp,P,'ph')))
    p=nd.createElementNS(A,'a:p');r=nd.createElementNS(A,'a:r');t=nd.createElementNS(A,'a:t')
    t.appendChild(nd.createTextNode('Screenshot source: https://pirates-continuous-poll-persian.trycloudflare.com/ and /results_page, captured 2026-12-07.'))
    r.appendChild(t);p.appendChild(r);body.appendChild(p);files[notes_part]=nd.toxml(encoding='UTF-8')

files[part]=doc.toxml(encoding='UTF-8');files[rels_part]=rels.toxml(encoding='UTF-8')
out=base/'candidate-pictures.pptx'
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
print(out)
