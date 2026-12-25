from evaluate import *
@torch.no_grad()
def main():
    s=seednum()
    w,rev,h=make(s,128)
    test=np.load(here/'test.npz')
    q=torch.tensor(test['q'])
    alt=((w[:,11,None]>>np.arange(18))&1).astype('f')
    m=Frozen(weights(200000))
    with np.load(here/'visible.npz') as f:
        center=f['center'];proj=f['proj']
    readers={seed:load('visible',seed) for seed in (11,23,47)}
    rows=[];raw={}
    for j in (0,1):
        start=h['pre'][1].clone()
        physical=rev if j==0 else 1-rev
        start[torch.arange(len(w)),physical,3:6,:6]=torch.tensor(alt.reshape(-1,3,6))
        assert (start!=h['pre'][1]).flatten(1).any(-1).all()
        subset={'pre':(None,start),'r'+str(j):h['r'+str(j)],'w'+str(j):h['w'+str(j)]}
        gold=((w[:,2*j+1,None]>>np.arange(18))&1).astype('f')
        for k,st in states(m,subset):
            if k=='pre':continue
            ff=fast(st)
            def decoded(f):return (((f-center)@proj).reshape(-1,3,37)[:,:,18:36]>0)
            z=decoded(test[k+'_F']);b=decoded(ff.numpy())
            raw[k+'_F']=ff.numpy()
            ix=np.arange(len(w))
            pos=physical-int(k[0]=='w')
            good=pos>=0
            a=z[ix,pos]
            c=b[ix,pos]
            both=(a==gold).all(1)&(c==alt).all(1)
            raw[k+'_joint']=both&good
            raw[k+'_good']=good
            anyhit=(z==gold[:,None]).all(-1).any(1)&(b==alt[:,None]).all(-1).any(1)
            mask=(gold!=alt)&good[:,None]
            for seed,read in readers.items():
                o=test[f'real_{k}_visible{seed}']
                u=read(ff,q).numpy()
                raw[k+str(seed)]=u
                def answer(v):
                    value=(v[:,1-j,:18]>0)@(2**np.arange(18))
                    return np.where(v[:,1-j,18]>=0,value,-1)
                stale=((o[:,j,:18]>0)==gold).all(-1)&((u[:,j,:18]>0)==alt).all(-1)
                rows.append(dict(stage=k[0],target=j,seed=seed,n=good.sum(),joint=both[good].mean(),anywhere=anyhit.mean(),different_bits=((a==gold)&(c==alt))[mask].mean(),raw_stale_joint=stale.mean(),stable_decision_change=(answer(u)!=answer(o)).mean()))
        meter()
    draw=np.random.default_rng(710).integers(128,size=(10000,128))
    agg=[]
    for stage in ('r','w'):
        for position in (0,1):
            v=np.where(rev==position,raw[stage+'0_joint'],raw[stage+'1_joint'])
            visible=np.where(rev==position,raw[stage+'0_good'],raw[stage+'1_good'])
            if not visible.any():continue
            assert visible.all()
            lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5])
            agg.append(dict(stage=stage,position=position,paired=v.mean(),lo=lo,hi=hi))
    save(here/'residue.csv',rows);save(here/'residual_effects.csv',agg)
    np.savez_compressed(here/'residue.npz',**raw);meter()
if __name__=='__main__':main()
