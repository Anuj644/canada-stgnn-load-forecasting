from zipfile import ZipFile
from pathlib import Path
from defusedxml.minidom import parseString
import posixpath, collections
z=ZipFile(Path(__file__).parent/'candidate.pptx')
errors=[]
for n in z.namelist():
    if n.endswith(('.xml','.rels')):
        try: parseString(z.read(n))
        except Exception as e: errors.append((n,str(e)))
print('XML parse errors:',errors)
for n in z.namelist():
    if n.endswith('.rels'):
        base=posixpath.dirname(posixpath.dirname(n))
        if n=='_rels/.rels':base=''
        for r in parseString(z.read(n)).documentElement.childNodes:
            if r.nodeType==r.ELEMENT_NODE and r.getAttribute('TargetMode')!='External':
                target=r.getAttribute('Target')
                target=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(base,target))
                if target not in z.namelist():errors.append((n,target))
print('All package errors:',errors)
if errors:raise SystemExit(1)
