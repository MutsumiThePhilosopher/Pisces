import ast,re,keyword,hashlib,sys,json,resource,time
from pathlib import Path
from importlib import metadata
import numpy as np
projects=['sympy','mpmath','click','attrs']
def sha(b):return hashlib.sha256(b).hexdigest()
stop=set(keyword.kwlist)|set('self cls this that with from the and for any return returns none true false'.split())
def tokens(text):
    return [x for x in re.findall('[a-z]+',re.sub('([a-z])([A-Z])',r'\1 \2',text).lower()) if len(x)>1 and x not in stop]
def feature(ts):
    a=np.zeros(1024,np.float32)
    for t in ts:
        n=int(sha(t.encode())[:8],16)
        a[n%1024]+=1 if n&1024 else -1
    a=np.sign(a)*np.log1p(np.abs(a))
    return a/max(np.linalg.norm(a),1e-8)
def extract():
    seen=set()
    manifest={}
    for name in projects:
        d=metadata.distribution(name)
        lic=next(f for f in d.files if 'dist-info/' in str(f) and f.name.lower().startswith('license'))
        meta=dict(version=d.version,license_file=str(lic),license_sha=sha(d.locate_file(lic).read_bytes()),files={},rows=[])
        manifest[name]=meta
        bodies=[];prompts=[]
        for f in sorted(d.files,key=str):
            if f.suffix!='.py' or f.name.startswith('test') or any(p in ('tests','benchmarks','parsing','_vendor') for p in f.parts):continue
            b=d.locate_file(f).read_bytes()
            meta['files'][str(f)]=sha(b)
            tree=ast.parse(b)
            for node in ast.walk(tree):
                if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
                doc=ast.get_docstring(node) or ''
                if not doc:continue
                body=ast.Module(body=node.body[1:],type_ignores=[])
                names=[]
                for part in ast.walk(body):
                    if isinstance(part,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):break
                    if isinstance(part,ast.Name):names.append(part.id)
                    if isinstance(part,ast.Attribute):names.append(part.attr)
                else:
                    own=set(tokens(node.name))
                    p=[x for x in tokens(re.split(r'>>>|\.\. |:param|:class:|Examples|Parameters',doc)[0]) if x not in own][:96]
                    a=[x for x in tokens(' '.join(names)) if x not in own][:256]
                    if len(a)<8 or len(p)<5:continue
                    ha,hp=[sha(' '.join(seq).encode()) for seq in (a,p)]
                    if ha in seen or hp in seen:continue
                    seen.update([ha,hp])
                    meta['rows'].append([str(f),node.lineno,ha,hp])
                    bodies.append(feature(a));prompts.append(feature(p))
        print(name,len(bodies),len(meta['files']),flush=True)
        np.savez_compressed(name+'.npz',x=np.array(bodies),q=np.array(prompts))
    Path('sources.json').write_text(json.dumps(manifest,sort_keys=True))
    print(time.process_time(),resource.getrusage(0).ru_maxrss)
if __name__=='__main__':extract()
