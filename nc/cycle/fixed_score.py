from score import save,SEEDS
import numpy as np
rows=[];comparisons=[]
for s in ('a','b'):
    d=np.load('out2/'+s+'.npz')
    y=d['labels'][:,:,-1];dest=d['labels'][:,:,2]
    diff=y[::2]!=y[1::2]
    last=d['last'][:,0,None]
    nonlast=dest!=last
    status=d['status']
    def mask(b):return np.broadcast_to(b[:,None],diff.shape)
    no=mask(status[::2,0]==0)
    broken=mask((status[:,2].reshape(-1,2)==0).any(1))
    ends=dest[::2]!=dest[1::2]
    touched=mask(status[:,1].reshape(-1,2).sum(1))
    groups=dict(all=np.ones_like(diff),changed=diff,unchanged=~diff,absent_update=no,broken=broken,
                changed_broken=diff&broken,changed_clean=diff&no,same_node=~ends,collision=ends&~diff,
                one_changed=touched==1,two_changed=touched==2,unchanged_after_links=(~no)&(touched==0))
    both={}
    for k in ['T','U','V','H','old','Z']:
        data=[]
        for seed in SEEDS:
            with np.load(f'out2/{s}_{k}_{seed}.npz') as f:data.append({key:f[key].argmax(-1) for key in f})
        for a in data[0]:
            if k=='Z' and a=='4':continue
            z=np.stack([r[a] for r in data])
            ok=z==y
            key=k+'_'+a
            both[key]=ok[:,::2]&ok[:,1::2]
            for i,seed in enumerate((*SEEDS,'mean')):
                sl=slice(i,i+1) if i<3 else slice(None)
                for tag,b in groups.items():
                    if not b.any():continue
                    allrows=b.repeat(2,0)
                    nl=allrows&nonlast
                    rows.append(dict(split=s,model=key,seed=seed,subset=tag,n_world=b.any(1).sum(),questions=b.sum(),exact=ok[sl][:,allrows].mean(),both=both[key][sl][:,b].mean(),nonlast=ok[sl][:,nl].mean() if nl.any() else '',flip=(z[sl,::2]!=z[sl,1::2])[:,b].mean(),donor=(z[sl]==y[np.arange(len(y))^1])[:,allrows].mean()))
    draw=np.random.default_rng(710).integers(512,size=(10000,512))
    den=diff.sum(1)[draw].sum(1)
    for left,right in [('T_4','U_4'),('T_4','H_4'),('U_4','V_4'),('T_4','Z_0'),('T_4','old_4'),('U_4','old_4'),('T_4','T_0'),('H_4','V_4')]+[(k+'_4',k+'_'+name) for k in ('T','U') for name in ('static_address','swapH','swapM','zeroH','zeroM','repeat')]:
        v=both[left].astype(float)-both[right]
        num=(v.mean(0)*diff).sum(1)
        lo,hi=np.percentile(num[draw].sum(1)/den,[.3125,99.6875])
        comparisons.append(dict(split=s,arm=left,control=right,diff=num.sum()/diff.sum(),lo=lo,hi=hi,positive=(v[:,diff].mean(1)>0).sum()))
save('fixed_metrics.csv',rows);save('fixed_effects.csv',comparisons)
