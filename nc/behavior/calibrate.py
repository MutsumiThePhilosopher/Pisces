import numpy as np,csv,time,resource
from pathlib import Path
def margin(z):
    return z[...,:4].max(-1)-z[...,4],z[...,:4].argmax(-1)
def fit(tag,tick):
    blocks=[]
    for name in ['mpmath','click','attrs']:
        y=np.load('../next/out/'+name+'.npz')['y']
        z=np.load('../next/out/'+name+'_'+tag+'.npz')[tick]
        a,u=margin(z)
        blocks.append((a,u,y))
    ts=np.unique(np.concatenate([a.flatten() for a,u,y in blocks]+[[-np.inf,0,np.inf]]))
    sums=[];ok=np.ones(len(ts),bool)
    for a,u,y in blocks:
        correct=np.sort(a[u==y])
        absent=np.sort(a[y==4])
        reject=np.searchsorted(absent,ts)
        ok&=reject>=.9*len(absent)
        sums.append((reject+len(correct)-np.searchsorted(correct,ts))/a.size)
    avg=np.mean(sums,0)
    def best(mask):
        v=ts[mask&(avg==avg[mask].max())]
        return v[abs(v).argmin()]
    return dict(original=0.,free=best(np.ones_like(ok)),guard=best(ok))
rows=[];decisions={};cache={}
for seed in [11,23,47]:
    for model,phase in [('rec','query'),('rec','idle'),('ff','query'),('ff','idle'),('delta','query'),('gru','query')]:
        tag=f'{seed}_{model}_{phase}'
        tick='0' if model in ('delta','gru') else '4'
        ts=fit(tag,tick)
        for name in ('both','prose','call','removed'):
            y=np.load('out/'+name+'.npz')['y']
            known=y!=4
            f=np.load('out/'+name+'_'+tag+'.npz')
            for step in (['0','1','4','8','16'] if model=='rec' else [tick]):
                z=f[step];a,u=margin(z)
                for mode,t in ts.items():
                    d=np.where(a>=t,u,4)
                    if mode=='original':assert np.array_equal(d,z.argmax(-1))
                    decisions['_'.join([name,tag,step,mode])]=d.astype('i1')
                    hit=d==y
                    key=(name,model,phase,step,mode)
                    cache.setdefault(key,[]).append(hit.reshape(-1,25).mean(1))
                    rows.append(dict(condition=name,model=model,phase=phase,tick=step,mode=mode,seed=seed,threshold=t,exact=hit.mean(),known=hit[known].mean(),absent=hit[~known].mean(),rank=(u[known]==y[known]).mean(),refused=(d[known]==4).mean()))
def save(name,r):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=r[0])
        w.writeheader();w.writerows(r)
save('calibration.csv',rows)
np.savez_compressed('calibration.npz',**decisions)
def get(phase,t,mode):return np.array(cache['both','rec',phase,t,mode])
draw=np.random.default_rng(710).integers(47,size=(10000,47))
for phase in ['query','idle']:
    for mode in ['original','free','guard']:
        s=[x for x in rows if (x['condition'],x['model'],x['phase'],x['tick'],x['mode'])==('both','rec',phase,'4',mode)]
        print(phase,mode,np.mean([[x[k] for k in ['exact','known','absent','rank','refused']] for x in s],0))
        for comp in [get(phase,'4','original'),get(phase,'0',mode)]:
            diff=get(phase,'4',mode)-comp
            print('diff',diff.mean(1),np.quantile(diff.mean(0)[draw].mean(1),[.025,.975]))
print(time.process_time(),resource.getrusage(0).ru_maxrss)
