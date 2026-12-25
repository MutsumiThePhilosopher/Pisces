import numpy as np,csv
from pathlib import Path
def write(p,r):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def run():
    data=np.load('inputs.npz')
    x=data['events']
    n=len(x);assert n==256
    assert np.array_equal(x[:,2:],x[np.arange(n)^2,2:])
    assert np.array_equal(x[:,:2],x[np.arange(n)^1,:2])
    assert np.array_equal(x[:,:,:3],x[np.arange(n)^3,:,:3])
    rows=[];diff=[];items={}
    for d in [3,8]:
        y=data[f'y{d}']
        for arm in ['11','10','01','00']:
            with np.load(f'pred{arm}.npz') as f:
                for name in f.files:
                    if not name.endswith(str(d)):continue
                    model=name[:-1]
                    z=f[name]
                    assert np.isfinite(z).all()
                    for role,sl,flag in [('early',slice(0,2),2),('new',slice(2,4),1)]:
                        if role=='new' and model in ['bank','fast','whole','nativeB']:continue
                        ix=np.arange(n)^flag
                        target=y[:,sl]
                        mask=target!=target[ix]
                        assert mask.any(2).all()
                        pred=z[:,sl]>0
                        ok=pred==target
                        exact=ok.all(2)
                        both=exact&exact[ix]
                        donor=(pred==target[ix]).all(2)
                        avg=lambda a:a.reshape(64,-1).mean(1)
                        for k,a in [('bit',ok),('exact',exact),('both',both),('donor',donor)]:
                            items[d,arm,model,role,k]=avg(a)
                        if model=='B' and role=='new' and arm[1]=='0':assert not both.any()
                        rows.append(dict(d=d,arm=arm,model=model,role=role,bit=ok.mean(),exact=exact.mean(),both=both.mean(),first=exact[:,0].mean(),second=exact[:,1].mean(),donor=donor.mean(),informative=ok[mask].mean(),paired_info=(ok&ok[ix])[mask].mean(),informative_bits=mask.sum()))
    draws=np.random.default_rng(710).integers(64,size=(10000,64))
    for d in [3,8]:
        for role in ['early','new']:
            for m in ['all','F','B','native']:
                for k in ['bit','exact','both']:
                    base=lambda a:items[d,a,m,role,k]
                    for tag,delta in [('hold',base('10')-base('11')),('interaction',base('10')-base('11')-base('00')+base('01'))]:
                        lo,hi=np.percentile(delta[draws].mean(1),[1.25,98.75])
                        diff.append(dict(d=d,role=role,model=m,metric=k,contrast=tag,gain=delta.mean(),lo=lo,hi=hi))
    write('scores.csv',rows)
    write('effects.csv',diff)
if __name__=='__main__':run()
