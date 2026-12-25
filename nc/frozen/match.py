from evaluate import *
from scores import read
g=read('confirm/primary.npz')['gold']
p=read('confirm/prefix.npz')
def rows(i,v):return [w.tobytes() for w in np.stack([i,v],2)]
lookup=rows(p['i'][::2],p['v'][::2])
seen=set()
for seed in (*seeds,None):
    r=np.random.default_rng(seed+123000 if seed else 6311)
    for _ in range(384 if seed else 1):
        i,v=sample(r,8 if seed else 32)
        ask(r,i,v)
        seen.update(rows(i,v))
print('train/dev6311', [j for j,t in enumerate(lookup) if t in seen])
for name,(i,v,q) in datasets('dev'):
    seen.update(rows(i,v))
w=read("confirm/primary.npz")
seen.update(rows(w["i"],w["v"]))
valid=np.array([t not in seen for t in lookup])
print('exclude',np.where(~valid)[0])
mask=g[:,:,None]!=g[:,None,:]
ix=np.random.default_rng(710).integers(512,size=(10000,512))
for k in arms:
    def pred(name):return np.stack([read('confirm/'+k+str(s)+name+'.npz')['z'].argmax(-1) for s in seeds])
    y=pred('primary')
    aligned=(y==g)[...,None]
    shifted=y[:, :,None,:]==g[:,:,None]
    nums=(((aligned.astype(float)-shifted)*mask).sum((2,3))).mean(0).reshape(-1,2).sum(1)
    denom=mask.sum((1,2)).reshape(-1,2).sum(1)
    ci=np.quantile(nums[ix].sum(1)/denom[ix].sum(1),[.025,.975])
    prefix=pred('prefix')[:,1::2]
    z=pred('revision')[:,1::2]
    ok=(prefix[:,:,0]==p['gold'][1::2,0])&valid
    stale=z[:,:,0]==p['gold'][1::2,0]
    print(k,'matched gain',nums.sum()/denom.sum(),ci,'conditional stale',stale[ok].mean() if ok.any() else None,'eligible',ok.sum())
print(cost())
