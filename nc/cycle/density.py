from score import save
import sys,json,time,hashlib,resource
from pathlib import Path
sys.path.insert(0,'../frozen')
from common import *
assert torch.version.cuda is None
def usage():return {'cpu':time.process_time(),'rss':resource.getrusage(0).ru_maxrss}
def load(k):
    p=Path('../frozen/models')/(k+'101.npz')
    d=json.loads(p.with_suffix('.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d['model']
    m=Frozen(weights(200000 if k=='pre' else 0))
    h=hashlib.sha256()
    for n,t in sorted(m.w.items()):h.update(n.encode());h.update(t.numpy().tobytes())
    assert h.hexdigest()==d['frozen_before']==d['frozen_after']
    return m.eval()
@torch.no_grad()
def run(m,x,keys):
    s=m.init(len(x))
    for row in torch.tensor(x.reshape(len(x),-1,6)).unbind(1):s=m.tick(s,F.pad(row,(0,1)))
    s=m.tick(s,torch.ones(len(x),7))
    h=tuple(t.repeat_interleave(2,0) for t in s)
    for row in torch.tensor(keys.reshape(-1,3,6)).unbind(1):h=m.tick(h,F.pad(row,(0,1)))
    h=m.tick(h,torch.ones(len(x)*2,7))
    out=[]
    for _ in range(3):
        h=m.tick(h,torch.zeros(len(x)*2,7))
        out.append(m.linear('output_proj',h[-1]))
    return torch.stack(out,1).reshape(len(x),2,3,6).numpy()
r=np.random.default_rng(46200000)
w=np.stack([r.choice(2**18,70,replace=False) for _ in range(16)])
c=((w[:,:,None]>>np.arange(18))&1).astype('f').reshape(16,70,3,6).repeat(2,0)
a=c[:,:4].copy()
a[1::2,1::2]=c[1::2,3:0:-2]
assert (a[::2].sum(1)==a[1::2].sum(1)).all()
p=c[:,4:68]

def pad(t,extra=None):
    t=t.reshape(32,-1,2,3,6)
    fill=np.zeros_like(t[:,:,:1]) if extra is None else extra[:,:,None]
    return np.concatenate((t,fill),2).reshape(32,-1,3,6)
u=pad(a)
b=pad(p)
runs={}
for tag,t in [('repeat',np.tile(b[:,:3],(1,32,1,1))),('zero',np.zeros_like(b))]:
    runs[tag+'_before']=np.concatenate((t,u),1)
    runs[tag+'_after']=np.concatenate((u,t),1)
base=np.ones(16)
with np.load('pad.npz') as f:
    assert np.array_equal(f['words'],w) and ((f['pre_clean']>0)==a[:,1::2]).all()
raw=dict(words=w)
rows=[]
idx=np.random.default_rng(710).integers(16,size=(10000,16))
for k in ['pre']:
    m=load(k)
    for tag,x in runs.items():
        if k=='init' and tag not in ('clean','after32'):continue
        z=run(m,x,a[:,::2])
        assert np.isfinite(z).all()
        raw[k+'_'+tag]=z
        ok=((z>0)==a[:,1::2]).all((2,3))
        v=ok.reshape(16,4).mean(1)
        if tag=='clean':base=v
        drop=base-v
        lo,hi=np.percentile(drop[idx].mean(1),[2.5,97.5])
        rows.append(dict(model=k,condition=tag,exact=ok.mean(),first=ok[:,0].mean(),both=(ok[::2]&ok[1::2]).mean(),drop=drop.mean(),lo=lo,hi=hi))
        print(k,tag,usage(),flush=True)
save('density.csv',rows)
np.savez_compressed('density.npz',**raw)
print(usage())
