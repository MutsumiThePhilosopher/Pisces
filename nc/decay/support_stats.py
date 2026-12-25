from stats import *
d=np.load('support.npz')
valid=d['valid'].astype(bool)
mask=d['mask']&valid[:,:,None]
rows=[];roles=[];scores={}
for mode in ['d8','sorted','local']:
    vec=[]
    for seed in [11,23,47]:
        z=d[mode+str(seed)]
        a=z[:,:3]>=0
        b=z[:,4:].reshape(-1,3,18)<0
        ok=((d['vals'+str(seed)]>0)==d['gold'][:,:3]).all(-1)&a
        known=(a&valid).sum(1)/valid.sum(1)
        near=(b&mask).sum((1,2))/mask.sum((1,2))
        vec.append(np.stack([known,near],1).reshape(2,128,2,2).mean((0,2)))
        for start,tag,n in [(0,'conflict',2),(256,'unique',3)]:
            for j in [-1,0,1,2]:
                ix=np.arange(start,start+256)
                if j>=0:ix=ix[((ix-start)//2)%3==j]
                t=ok[ix]
                rows.append(dict(model=mode,seed=seed,case=tag,layout=j,known=known[ix].mean(),near=near[ix].mean(),easy=(z[ix,3]<0).mean(),latest=t[:,0].mean(),both=(t[::2,0]&t[1::2,0]).mean(),stable=t[:,1].mean(),exact=t[:,:n].mean(),loss=ok[ix%256+256,1].mean()-ok[ix%256,1].mean()))
                if j<0:
                    for k in range(n):
                        roles.append(dict(model=mode,seed=seed,case=tag,role=k,known=a[ix,k].mean(),near=b[ix,k][mask[ix,k]].mean(),excluded=(~mask[ix,k]).sum()))
    scores[mode]=np.stack(vec)
save('support.csv',rows);save('roles.csv',roles)
r=np.random.default_rng(710)
def diff(draw):
    return scores['local'][:,draw].mean(-2).min(-1)-scores['sorted'][:,draw].mean(-2).min(-1)
boot=np.concatenate([diff(r.integers(128,size=(100,128))).mean(0) for _ in range(100)])
effect=diff(np.arange(128))
print('gain',effect,'mean',effect.mean(),'CI',np.percentile(boot,[2.5,97.5]))
