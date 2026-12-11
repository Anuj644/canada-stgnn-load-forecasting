"""Typeset the comprehensive report using the supplied Stage 4 structure."""
from pathlib import Path
import sys,json,re,html
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'pdfdeps'))
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY,TA_CENTER
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
import pymupdf
from PIL import Image as PILImage,ImageOps,ImageDraw

# Regenerate scientific figure titles in the order used by this edition.
code=(HERE/'build_report.py').read_text(encoding='utf-8').split('sections=[]')[0]
code=code.replace("FIG = OUT / 'figures'", "FIG = OUT / 'stage4_figures'")
code=re.sub(r'NUMBER = \{[^\n]+\}', 'NUMBER = {1:2,2:8,3:9,4:10,5:11,6:1,7:4,8:3,9:6,10:5,11:7}',code)
helper=HERE/'stage4_figure_build.py'
helper.write_text(code,encoding='utf-8')
import subprocess
subprocess.run([sys.executable,str(helper)],check=True)

src=json.loads((HERE/'report_sections.json').read_text(encoding='utf-8'))
out=HERE/'Stage_4_Comprehensive_Evaluation.pdf'
styles={
 'body':ParagraphStyle('body',fontName='Times-Roman',fontSize=10.5,leading=12.5,alignment=TA_JUSTIFY,spaceAfter=6),
 'h1':ParagraphStyle('h1',fontName='Times-Bold',fontSize=14,leading=17,spaceBefore=17,spaceAfter=9,keepWithNext=True),
 'h2':ParagraphStyle('h2',fontName='Times-Bold',fontSize=11.5,leading=14,spaceBefore=10,spaceAfter=6,keepWithNext=True),
 'h3':ParagraphStyle('h3',fontName='Times-Bold',fontSize=10.5,leading=13,spaceBefore=8,spaceAfter=5,keepWithNext=True),
 'caption':ParagraphStyle('caption',fontName='Times-Roman',fontSize=9.5,leading=11.5,alignment=TA_JUSTIFY,spaceAfter=10),
 'cell':ParagraphStyle('cell',fontName='Times-Roman',fontSize=8,leading=10,splitLongWords=True),
 'title':ParagraphStyle('title',fontName='Times-Roman',fontSize=17.2,leading=21,alignment=TA_CENTER,spaceAfter=3),
 'center':ParagraphStyle('center',fontName='Times-Roman',fontSize=11,leading=14,alignment=TA_CENTER,spaceAfter=6),
}
def clean(t):
    t=t.replace('Section 9','Section 3').replace('Section 9.','Section 3.')
    return t.replace('−','-').replace('–','-').replace('—','-').replace('’',"'").replace('“','"').replace('”','"').replace('²','<super>2</super>')
def fmt(t):
    t=html.escape(clean(t)).replace('&lt;super&gt;','<super>').replace('&lt;/super&gt;','</super>').replace('&lt;br/&gt;','<br/>').replace('&amp;nbsp;','&#160;')
    t=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',t)
    t=re.sub(r'`([^`]+)`',r'<font name="Times-Roman">\1</font>',t)
    return t
story=[];table_no=0;figure_no=0;figure_map={};counters={}
def para(t,style='body'):return Paragraph(fmt(t),styles[style])
def add(text,group=None):
    global table_no,figure_no
    lines=text.strip().splitlines();i=0;sub=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith('@@IMAGE:'):
            name=line.split(':')[1].split('@@')[0];figure_no+=1;figure_map[name]=figure_no
            image=Image(str(HERE/'stage4_figures'/f'{name}.png'));w=459;h=image.imageHeight*w/image.imageWidth
            if h>285:w*=285/h;h=285
            image.drawWidth=w;image.drawHeight=h;image.hAlign='CENTER'
            cap='';j=i+1
            while j<len(lines) and not lines[j].strip():j+=1
            if j<len(lines) and lines[j].startswith('**Figure '):
                cap=re.sub(r'\*\*Figure \d+\.',f'**Figure {figure_no}.',lines[j]);i=j
            story.append(KeepTogether([Spacer(1,8),image,Spacer(1,5),para(cap,'caption')]))
        elif line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+',c) for c in cells):rows.append(cells)
                i+=1
            i-=1;table_no+=1
            n=len(rows[0]);widths=[459/n]*n
            if n==3:widths=[42,115,302]
            table=Table([[para(c,'cell') for c in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='CENTER')
            table.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,0),(-1,0),.4,colors.black),('LINEBELOW',(0,-1),(-1,-1),.7,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
            caption=para(f'Table {table_no}: '+('Source and evidence register.' if group=='refs' else 'Comparison of '+', '.join(re.sub(r'\*','',r) for r in rows[0][1:])+'.'),'caption');caption.keepWithNext=True
            story.append(caption);story.append(table);story.append(Spacer(1,9))
        elif line.startswith('#'):
            if group and group!='refs':
                counters[group]=counters.get(group,0)+1;title=re.sub(r'^#+\s*(?:\d+(?:\.\d+)*\s*)?','',line)
                story.append(para(f'{group}.{counters[group]} {title}','h3'))
        else:
            story.append(para(line))
        i+=1
def heading(t,kind='h1'):story.append(para(t,kind))
story.extend([Spacer(1,38),para('ITEC 5205 F - Data-Intensive Applications','title'),para('Stage 4: Evaluation','center'),para('Day-Ahead Electricity Demand Forecasting for Canadian Regions<br/>with a Spatio-Temporal Graph Neural Network','center'),Spacer(1,6),para('Mohammed Imthiyas &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Anuj Abhyankar &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Raghav Gohil','center'),Spacer(1,12)])
heading('1 Introduction to the Evaluation')
intro='\n'.join(src[0].splitlines()[4:])
add(intro);add(src[1],group='1')
heading('2 Complexity Analysis')
heading('2.1 Procedure of analysis','h2')
add('The complexity analysis derives the implemented model\'s forward-pass time and storage costs, then relates those costs to current architecture dimensions. Measured training behaviour and storage are assessed separately in Section 4.')
heading('2.2 Results of the analysis','h2')
complexity,eff=src[8].split('## 8.2 Measurements from current fit files')
add(complexity)
heading('2.3 Scientific discussion','h2')
add('At the current regional scale, graph structure is computationally manageable, but the implementation uses dense aggregation. Sparse topology alone does not guarantee sparse execution. As node counts increase, temporal and graph terms should be profiled separately; parameter count is not a proxy for runtime.')
heading('3 Functional or Operational Analysis')
heading('3.1 Procedure of analysis','h2')
add(src[2],group='3.1');add(src[3],group='3.1');add(src[4],group='3.1')
heading('3.2 Results of the analysis','h2')
add(src[6],group='3.2');add(src[7],group='3.2')
heading('3.3 Scientific discussion','h2')
add(src[9],group='3.3');add(src[11],group='3.3')
heading('4 Efficiency Analysis')
heading('4.1 Procedure of analysis','h2')
add('Efficiency is assessed from the current saved fit records, checkpoint sizes, selected epochs and recorded hardware. These measurements describe the actual runs and are distinguished from a repeated latency or throughput benchmark. Graph ablations and matched accuracy comparisons assess whether the additional computation buys measurable forecast improvement.')
heading('4.2 Results of the analysis','h2')
effparts=eff.split('\n\n');add('\n\n'.join(effparts[:-1]))
heading('4.3 Scientific discussion','h2');add(effparts[-1])
heading('5 Comparison with Related Approaches')
heading('5.1 Comparison and results','h2');add(src[5],group='5.1');add(src[10],group='5.1')
heading('5.2 Scientific discussion and conclusions','h2');add(src[12])
heading('References and Evidence Sources');refs=src[13].split('# Appendix B')[0];add(refs,group='refs')
def page(canvas,doc):
    canvas.setFont('Times-Roman',10);canvas.drawCentredString(A4[0]/2,39,str(doc.page))
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=68,leftMargin=68,topMargin=67,bottomMargin=63,title='ITEC 5205 Stage 4 - Comprehensive Evaluation',author='Mohammed Imthiyas; Anuj Abhyankar; Raghav Gohil')
doc.build(story,onFirstPage=page,onLaterPages=page)
pdf=pymupdf.open(out);preview=HERE/'stage4_preview';preview.mkdir(exist_ok=True)
for n,p in enumerate(pdf):p.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(preview/f'page_{n+1:02}.png')
cols=4;tw,th=310,450;sheet=PILImage.new('RGB',(cols*tw,((len(pdf)+cols-1)//cols)*th),'#ddd');draw=ImageDraw.Draw(sheet)
for n in range(len(pdf)):
    im=ImageOps.contain(PILImage.open(preview/f'page_{n+1:02}.png'),(tw-12,th-25));sheet.paste(im,((n%cols)*tw+6,(n//cols)*th+20));draw.text(((n%cols)*tw+10,(n//cols)*th+4),str(n+1),fill='black')
sheet.save(HERE/'stage4_contact_sheet.png')
text='\n'.join(p.get_text() for p in pdf)
assert 'Complexity Analysis' in text and 'Comparison with Related Approaches' in text
assert figure_no==11
print(json.dumps({'file':str(out),'pages':len(pdf),'figures':figure_no,'tables':table_no,'words':len(text.split())}))
