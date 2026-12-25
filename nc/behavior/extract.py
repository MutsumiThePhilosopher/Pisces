from pathlib import Path
from source import *
import sys,numpy as np
sys.path.insert(0,'../next')
from sources import tokens,feature
r,m=groups('numpy')
assert m['version']=='2.3.5'
seen={h for meta in json.load(open('../next/sources.json')).values() for row in meta['rows'] for h in row[2:]}
rows=[];data=[]
for f,node,examples in r:
    body=ast.Module(body=node.body[1:],type_ignores=[])
    names=[]
    for part in ast.walk(body):
        if isinstance(part,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):break
        if isinstance(part,ast.Name):names.append(part.id)
        if isinstance(part,ast.Attribute):names.append(part.attr)
    else:
        own=set(tokens(node.name))
        def clean(s,n):return [t for t in tokens(s) if t not in own][:n]
        p=clean(re.split(r'>>>|\.\. |:param|:class:|Examples|Parameters',ast.get_docstring(node))[0],96)
        a=clean(' '.join(names),256)
        c=clean(' '.join(x for x,y in examples),96)
        if len(a)<8 or len(p)<5 or len(c)<1:continue
        hs=[sha(' '.join(t).encode()) for t in [a,p,c]]
        if any(h in seen for h in hs):continue
        seen.update(hs)
        rows.append([f,node.lineno,*hs,[sha(y.encode()) for x,y in examples]])
        data.append((a,p,c))
m['rows']=rows
Path('numpy.json').write_text(json.dumps(m,sort_keys=True))
n=len(data)//5
print(len(data),n,sum(len(a[-1]) for a in rows),flush=True)
assert n>=20
g=np.random.default_rng(70164).permutation(len(data))[:5*n].reshape(n,5)
overlap={}
for group in g:
    vocab=set().union(*(set(data[j][0]) for j in group))
    for j in group:overlap[j]=vocab
x=np.stack([feature(a) for a,p,c in data])
meta=[]
for kind in ['prose','call','both','removed']:
    q=[]
    for i,(a,p,c) in enumerate(data):
        t={'prose':p,'call':c,'both':p+c,'removed':[w for w in p+c if w not in overlap.get(i,set())]}[kind]
        q.append(feature(t))
        meta.append([kind,i,len(t),len(set(t)&set(a)),len(set(t)&overlap.get(i,set()))])
    np.savez_compressed(kind+'.npz',x=x,q=np.stack(q))
Path('overlap.json').write_text(json.dumps(meta))
print(time.process_time(),resource.getrusage(0).ru_maxrss)
