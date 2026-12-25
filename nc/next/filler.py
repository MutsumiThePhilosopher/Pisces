import sys
sys.path.insert(0,'../frozen')
from common import *
from scores import save
r=np.random.default_rng(911572)
keys=r.random((64,16)).argsort(1)[:,:2].repeat(2,0)
a=r.integers(4,size=(64,2))
v=np.stack([a,(a+r.integers(1,4,size=a.shape))%4],1).reshape(128,2)
@torch.no_grad()
def run(m,c,koff,voff):
    x=torch.zeros(128,19,7)
    for j in range(2):
        x[:,j*9+koff:j*9+koff+3,:6]=torch.tensor(c[keys[:,j]])
        x[:,j*9+voff:j*9+voff+3,:6]=torch.tensor(c[16+v[:,j]])
    for j in range(2):x[:,j*9+9-voff:j*9+12-voff,:6]=torch.tensor(filler[:,j])
    x[:,18]=1
    out=[]
    for j,b in enumerate(x.split(32)):
        s=m.init(32)
        for row in b.unbind(1):s=m.tick(s,row)
        h=tuple(t.repeat_interleave(2,0) for t in s)
        q=torch.tensor(c[keys[j*32:j*32+32]]).reshape(64,3,6)
        for row in q.unbind(1):h=m.tick(h,F.pad(row,(0,1)))
        h=m.tick(h,torch.ones(64,7))
        z=[]
        for _ in range(3):
            h=m.tick(h,torch.zeros(64,7))
            z.append(m.linear('output_proj',h[-1]))
        out.append(torch.stack(z,1).reshape(32,2,3,6))
    return torch.cat(out).numpy()
rng=np.random.default_rng(4729)
m=Frozen(weights(200000))
out={}
for seed in [581,582,583]:
    ids=np.random.default_rng(seed).choice(2**18,21,replace=False)
    c=((ids[:,None]>>np.arange(18))&1).astype('f').reshape(-1,3,6)
    f=rng.choice(np.setdiff1d(np.arange(1,2**18),ids),size=(128,2),replace=False)
    filler=((f[...,None]>>np.arange(18))&1).astype('f').reshape(128,2,3,6)
    out[str(seed)]=filler
    for pos in (3,6):
        z=run(m,c,0,pos)
        out[f'{seed}_{pos}']=z
        print(seed,pos,'value',((z>0)==c[v+16]).all((2,3)).mean(),'filler',((z>0)==filler).all((2,3)).mean(),cost(),flush=True)
np.savez_compressed('filler.npz',**out)
