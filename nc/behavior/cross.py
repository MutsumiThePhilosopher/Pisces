from evaluate import *
import csv
from extract import data,g,x,feature
nxt=np.empty(len(data),dtype=int)
nxt[g]=np.roll(g,-1,axis=1)
qs=np.stack([feature(p+data[nxt[i]][2]) for i,(a,p,c) in enumerate(data)])
np.savez_compressed('cross.npz',x=x,q=qs)
name,groups,ids,donor,raw=matched('cross')
assert np.array_equal(g,groups)
b=np.load('out/both.npz')
rows=[];effects=[]
draw=np.random.default_rng(710).integers(len(g),size=(10000,len(g)))
for kind,phase in [('rec','query'),('rec','idle'),('ff','query'),('ff','idle'),('delta','query')]:
    pairs={}
    for seed in seeds:
        qi,y=score(name,groups,ids,donor,raw,seed,kind,phase)
        assert np.array_equal(qi,b['q']) and np.array_equal(y,b['y'])
        yd=(nxt[qi][:,:,None]==ids[:,None]).argmax(-1)
        assert (y!=yd).all()
        match=np.array([bool(set(a)&set(c)) for a,p,c in data])[qi]
        def read(cond):return np.load(f'out/{cond}_{seed}_{kind}_{phase}.npz')
        with read('both') as a,read('cross') as c:
            for k in (['4','0'] if kind=='rec' else ['raw','cos','0'] if kind=='delta' else ['4']):
                orig=a[k].argmax(-1);crossed=c[k].argmax(-1)
                tag=kind+'_'+phase+'_'+k
                for label,mask in [('all',np.ones_like(match)),('shared',match),('disjoint',~match)]:
                    rows.append(dict(model=tag,seed=seed,subset=label,n=mask.sum(),original=(orig==y)[mask].mean(),cross=(crossed==y)[mask].mean(),original_donor=(orig==yd)[mask].mean(),cross_donor=(crossed==yd)[mask].mean()))
                for target,v,z in [('own',orig==y,crossed==y),('donor',crossed==yd,orig==yd)]:
                    pairs.setdefault((tag,target),[]).append((v.astype(float)-z).reshape(-1,25).mean(1))
    for (tag,target),vs in pairs.items():
        vs=np.stack(vs)
        lo,hi=np.quantile(vs.mean(0)[draw].mean(1),[.0125,.9875])
        effects.append(dict(model=tag,target=target,mean=vs.mean(),minseed=vs.mean(1).min(),lo=lo,hi=hi))
np.savez_compressed('out/cross.npz',ids=ids,q=qi,y=y,yd=yd,nxt=nxt)
for filename,items in [('cross.csv',rows),('cross_effects.csv',effects)]:
    with open(filename,'w') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)
print(cost())
