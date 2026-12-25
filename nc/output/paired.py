import numpy as np,csv
from pathlib import Path
def save(name,items):
    with open(name,'w') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)
rng=np.random.default_rng(711)
rows=[];effects=[];cache={};draw={}
for split in ['train','dev']:
    a=np.load(f'cross/{split}.npz')
    g=a['groups']
    w=(np.unique(g)[:,None]==g).astype(float)
    w/=w.sum(1,keepdims=True)
    draw[split]=rng.integers(len(w),size=(10000,len(w)))
    v=a['y'][a['pairs']].transpose(0,2,1)
    u=np.abs(v)
    gold=np.stack([v<0,u//100,u//10%10,u%10],-1)
    donor=a['donor']
    diff=v!=v[donor]
    def means(arr):return w@arr.mean((0,2))
    def joint(hit):
        n=means(diff)
        return np.divide(means(hit&hit[donor]&diff),n,out=np.full_like(n,np.nan),where=n>0)
    for p in sorted(Path('cross').glob(f'{split}_*.npz')):
        _,kind,seed=p.stem.split('_')
        with np.load(p) as f:z={k:f[k].reshape(gold.shape) for k in f.files}
        for name,left,right in [('own','AO','OA'),('other','OA','AO')]:
            z[name]=np.stack([z[left][:,:,0],z[right][:,:,1]],2)
        h={k:(x==gold).all(-1) for k,x in z.items()}
        rec={}
        for k in z:
            rec[k]=means(h[k])
            rec[k+'_joint']=joint(h[k])
            rec[k+'_changed']=means((z[k]!=z['OO']).any(-1))
            rec[k+'_lost']=means(h['OO']&~h[k])
            rec[k+'_gained']=means(~h['OO']&h[k])
        rec['interaction']=rec['AA']-rec['own']-rec['other']+rec['OO']
        cache.setdefault((kind,split),[]).append(rec)
        rows.append(dict(split=split,kind=kind,seed=seed,n_groups=len(w),valid_joint=(means(diff)>0).sum(),**{k:np.nanmean(x) for k,x in rec.items()}))
for kind in sorted({k for k,s in cache}):
    def cell(split,k):return np.stack([r[k] for r in cache[kind,split]])
    def boot(split,v):return v.mean(0)[draw[split]].mean(1)
    def add(tag,point,values):
        lo,hi=np.quantile(values,[.0125,.9875])
        effects.append(dict(kind=kind,contrast=tag,mean=point.mean(),minseed=point.mean(1).min(),lo=lo,hi=hi))
    for split in ['train','dev']:
        for k in ['own','other','AA','interaction']:
            diff=cell(split,'OO')-cell(split,k) if k!='interaction' else cell(split,k)
            add(split+'_'+k,diff,boot(split,diff))
    for k in ['OO','AA']:
        train=cell('train',k);dev=cell('dev',k)
        add('input_'+k,train.mean(1,keepdims=True)-dev.mean(1,keepdims=True),boot('train',train)-boot('dev',dev))
    print(kind,*[round(np.nanmean(cell(s,k))*100,2) for s in ['train','dev'] for k in ['OO','own','other','AA','OO_joint','AA_joint']])
save('paired.csv',rows);save('contrasts.csv',effects)
