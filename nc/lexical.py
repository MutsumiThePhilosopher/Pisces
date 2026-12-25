import hashlib,re,ast,json,sys,time,resource,gzip,importlib
from pathlib import Path
import numpy as np
from sketch import load_core
sys.path.insert(0,'../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
old=json.load(open('oss.json'))
def vector(s,seed):
    r=np.zeros(512,'f')
    for w in re.findall('[a-zA-Z_][a-zA-Z_0-9]+',s.lower()):
        d=hashlib.sha256((str(seed)+w).encode()).digest()
        r[int.from_bytes(d[:2],'little')%512]+=1 if d[2]&1 else -1
    r=np.sign(r)*np.log1p(abs(r))
    return r/max(1e-6,np.linalg.norm(r))
class Strip(ast.NodeTransformer):
    def visit_Import(self,n):return ast.Pass()
    visit_ImportFrom=visit_Import
    def visit_Expr(self,n):
        return ast.Pass() if isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) else n
def event(idx,code,seed):
    p=Path(importlib.import_module('packaging.'+old['names'][idx]).__file__)
    assert hashlib.sha256(p.read_bytes()).hexdigest() in old['files'].values()
    return np.r_[code,vector(ast.unparse(Strip().visit(ast.parse(p.read_text()))),seed)]
def query(j,seed):
    q=re.sub(r'packaging(?:\.\w+)+','',old['cases'][j][2])
    return np.r_[np.zeros(6,'f'),vector(q,seed)]
out=Path('lexical')
out.mkdir(exist_ok=True)
y=np.array([c[0] for c in old['cases']])
for seed in [101,203,307]:
    r=np.random.default_rng(seed)
    order=r.permutation(6)
    codes=np.linalg.qr(r.normal(size=(6,6)))[0].astype('f')
    model=out/f'{seed}.npz'
    np.savez(model,codes=codes)
    m=load_core(model)
    s=m.initialize()
    swapped=s.copy()
    for j,i in enumerate(order):
        s=m.observe(s,event(i,codes[j],seed))
        swapped=m.observe(swapped,event(i,codes[(j+1)%6],seed))
    logits={}
    for tag,state in [('normal',s),('zero',m.initialize()),('swap',swapped)]:
        z=np.array([m.readout(state,query(j,seed)) for j in range(len(y))])
        logits[tag]=z
        hit=order[z.argmax(1)]==y
        print(seed,tag,hit.mean(),np.mean([hit[y==j].mean() for j in range(6)]),flush=True)
    np.savez_compressed(out/f'pred{seed}.npz',**logits,y=y,order=order)
    if seed==101:
        for a in range(6):
            ss=ResearchSession(core_path='sketch.py',model_path=model,mode='N-closed',scope='oss',max_state_bytes=12288,query_width=518,classes=6).initialize()
            ss.prepare_closed()
            for j,i in enumerate(order):ss.observe(event(i,codes[j],seed))
            ix=np.flatnonzero(y==a)[0]
            rep=ss.closed_readout(lambda:query(ix,seed))
            assert rep['query_after_seal']
            np.testing.assert_allclose(rep['result']['logits'],logits['normal'][ix],atol=1e-5)
            with gzip.open(out/f'read{a}.json.gz','wt') as f:json.dump(rep,f)
print(resource.getrusage(0),resource.getrusage(-1))
