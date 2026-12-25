import numpy as np,csv
from pathlib import Path
SEEDS=(11,23,47)
def save(p,r):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def scores(s):
    with np.load('out/'+s+'.npz') as d:
        g=d['labels'][:,:,-1]
        dst=d['labels'][:,:,2]
        status=d['status']
        last=d['last']
        major=d['major']
        nonlast=d['order']!=last[:,0,None]
    changed=g[::2]!=g[1::2]
    diff=dst[::2]!=dst[1::2]
    assert np.all(~changed|diff)
    def flag(a):return np.broadcast_to(a[:,None],changed.shape)
    no=flag(status[::2,0]==0)
    assert diff[no].all()
    changed_end=flag(status[:,1].reshape(-1,2).sum(1))
    broken=flag((status[:,2].reshape(-1,2)==0).any(1))
    groups={'all':np.ones_like(diff),'changed':changed,'same':~changed,'same_destination':~diff,'collision':diff&~changed,
        'unmodified_cycle':no,'unchanged_final_with_later_link':~no&(changed_end==0),'one_updated':changed_end==1,'both_updated':changed_end==2,
        'broken':broken,'changed_broken':changed&broken,'changed_no_link':changed&no,'changed_nonlast':changed&nonlast[::2]}
    metrics=[];raw={};files={}
    for p in sorted(Path('out').glob(s+'_*_11.npz')):
        tag=p.stem.split('_')[1]
        snapshots=[]
        for seed in SEEDS:
            with np.load(f'out/{s}_{tag}_{seed}.npz') as d:snapshots.append({k:d[k].argmax(-1) for k in d})
        for key in snapshots[0]:files[tag+'_'+key]=np.stack([a[key] for a in snapshots])
    for name,y in [('replay',g),('last',last[:,1,None]),('major',major[:,None])]:
        files[name]=np.broadcast_to(y,(3,*g.shape))
    for name,z in files.items():
        ok=z==g
        both=ok[:,::2]&ok[:,1::2]
        raw[name]=both
        for i,seed in enumerate([*SEEDS,'mean']):
            sl=slice(i,i+1) if i<3 else slice(None)
            a=ok[sl]
            flip=z[sl,::2]!=z[sl,1::2]
            donor=z[sl]==g[np.arange(len(g))^1]
            for label,keep in groups.items():
                ka=keep.repeat(2,0)
                non=ka&nonlast
                if keep.any():
                    metrics.append(dict(split=s,model=name,seed=seed,subset=label,n_world=keep.any(1).sum(),questions=keep.sum(),exact=a[:,ka].mean(),both=both[sl][:,keep].mean(),nonlast=a[:,non].mean() if non.any() else '',flip=flip[:,keep].mean(),donor=donor[:,ka].mean(),loss=(a[:,::2]&~a[:,1::2])[:,keep].mean()))
    assert not raw['major'][:,changed].any() and not raw['last'][:,changed].any()
    draw=np.random.default_rng(710).integers(512,size=(10000,512))
    den=changed.sum(1)[draw].sum(1)
    assert np.all(den)
    comparisons=[]
    for other in ['mem_4','plain_4','h_0','hff_4','stop_4','plainff_4','memff_4','h_swapH','h_swapM','h_zeroH','h_zeroM','h_clear','h_repeat']:
        d=raw['h_4'].astype(float)-raw[other]
        avg=(d.mean(0)*changed).sum(1)
        lo,hi=np.percentile(avg[draw].sum(1)/den,[.625,99.375])
        comparisons.append(dict(split=s,ctrl=other,gain=avg.sum()/changed.sum(),lo=lo,hi=hi,npositive=(d[:,changed].mean(1)>0).sum()))
    return metrics,comparisons
if __name__=='__main__':
    a,b=scores('a');c,d=scores('b')
    save('metrics.csv',a+c);save('effects.csv',b+d)
