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
def ci(d):
    idx=np.random.default_rng(710).integers(64,size=(10000,64))
    return np.percentile(d[idx].mean(1),[2.5,97.5])
data=dict(keys=keys,v=v)
rows=[]
for step in [200000,0]:
    m=Frozen(weights(step))
    metrics={}
    for name,koff,voff in [('early',0,3),('gap',0,6),('late',3,6)]:
        ok=[];wrong=[]
        for seed in [581,582,583]:
            word=np.random.default_rng(seed).choice(2**18,21,replace=False)
            c=((word[:,None]>>np.arange(18))&1).astype('f').reshape(-1,3,6)
            z=run(m,c,koff,voff)
            data[str(seed)]=c
            data[f'{step}_{name}_{seed}']=z
            ok.append(((z>0)==c[v+16]).all((2,3)))
            wrong.append(((z[:,::-1]>0)==c[v+16]).all((2,3)))
        ok=np.stack(ok);wrong=np.stack(wrong)
        mask=v[:,0]!=v[:,1]
        nums=((ok.astype(float)-wrong)*mask[None,:,None]).mean((0,2)).reshape(-1,2).sum(1)
        denom=mask.reshape(-1,2).sum(1)
        idx=np.random.default_rng(710).integers(64,size=(10000,64))
        lo,hi=np.percentile(nums[idx].sum(1)/denom[idx].sum(1),[2.5,97.5])
        metrics[name]=ok.mean((0,2)).reshape(-1,2).mean(1)
        rows.append(dict(step=step,test=name,exact=ok.mean(),both=(ok[:,::2]&ok[:,1::2]).mean(),gain=nums.sum()/denom.sum(),lo=lo,hi=hi))
        print(rows[-1],cost(),flush=True)
    for k in ['early','late']:
        diff=metrics[k]-metrics['gap']
        print(step,k,'minus gap',diff.mean(),ci(diff),flush=True)
save('timing.csv',rows)
np.savez_compressed('timing.npz',**data)
