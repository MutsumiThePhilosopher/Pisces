import csv,numpy as np
from pathlib import Path
seeds=(11,23,47)
def write(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def ci(d):
    idx=np.random.default_rng(710).integers(len(d),size=(10000,len(d)))
    return np.percentile(d[idx].mean(1),[2.5,97.5])
metrics=[];deltas=[]
for name in ('mpmath','click','attrs'):
    r=np.load('out/'+name+'.npz')
    y=r['y'];donor=r['donor']
    scores={}
    for p in sorted(Path('out').glob(name+'_11_*.npz')):
        tag=p.stem.split('_11_')[-1]
        data=[]
        for seed in seeds:
            with np.load(str(p).replace('_11_',f'_{seed}_')) as d:data.append(dict(d))
        for k in data[0]:
            label=tag+'_'+k
            z=np.stack([d[k] for d in data])
            assert np.isfinite(z).all()
            a=z.argmax(-1)
            ok=a==y
            per=ok.reshape(3,-1,5,5).mean((2,3))
            scores[label]=per
            for j,seed in enumerate((*seeds,'mean')):
                sl=slice(j,j+1) if j<3 else slice(None)
                b=ok[sl]
                metrics.append(dict(project=name,model=label,seed=seed,groups=len(y)//5,exact=b.mean(),known=b[:,y!=4].mean(),missing=b[:,y==4].mean(),false_missing=(a[sl][:,y!=4]==4).mean(),both=(b&b[:,donor]).mean(),donor=(a[sl]==y[donor]).mean()))
    for phase in ('idle','query'):
        tag='rec_'+phase+'_4'
        for other in ['rec_'+phase+'_0','ff_'+phase+'_4','gru_query_0','pool_query_0','none_query_0','delta_query_0','random_query_0','delta_query_raw','delta_query_cos']:
            d=scores[tag]-scores[other]
            lo,hi=ci(d.mean(0))
            deltas.append(dict(project=name,primary=tag,control=other,diff=d.mean(),lo=lo,hi=hi,positive_seeds=int((d.mean(1)>0).sum())))
write('metrics.csv',metrics);write('effects.csv',deltas)
