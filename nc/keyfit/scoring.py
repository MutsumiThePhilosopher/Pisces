import numpy as np,csv
def save(p,rows):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[];gains=[];clean={}
for p in (0,1,3,8,31):
    d=np.load(f'p{p}.npz')
    y=d['gold']
    mask=d['mask']
    pairs={}
    for k in ('orig','control','ctrl_keys','keys','values','both'):
        allseeds=[]
        for seed in (11,23,47):
            z=d[k+str(seed)]>0
            accept=d[k+str(seed)+'s']>=0
            if k in ['values','both']:
                other='orig' if k=='values' else 'keys'
                assert np.array_equal(accept,d[other+str(seed)+'s']>=0)
            hit=(z==y[:,:3]).all(-1)
            ok=hit&accept[:,:3]
            both=ok[::2,0]&ok[1::2,0]
            allseeds.append(both)
            for tag in ['all','01','02','12']:
                ix=np.ones(len(y),bool) if tag=='all' else (d['layout']==list(map(int,tag))).all(1)
                latest=ok[ix,0].mean()
                if p==0 and k=='orig':clean[seed,tag]=latest
                rows.append(dict(prefix=p,model=k,seed=seed,layout=tag,count=ix.sum(),raw=hit[ix,0].mean(),latest=latest,both=both[ix[::2]].mean(),stable=ok[ix,1].mean(),obsolete=((z[ix,0]==y[ix,3]).all(-1)&accept[ix,0]).mean(),known=accept[ix,:2].mean(),early=ok[ix,2].mean() if p else '',easy=(~accept[ix,3]).mean(),near=(~accept[ix,4:])[mask[ix]].mean(),nnear=mask[ix].sum(),loss_vs_orig_clean=clean[seed,tag]-latest))
        pairs[k]=np.array(allseeds,dtype=float)
    draw=np.random.default_rng(710).integers(64,size=(10000,64))
    for k in ('orig','values','ctrl_keys','interaction'):
        delta=pairs['keys']-pairs[k] if k!='interaction' else pairs['both']-pairs['keys']-pairs['values']+pairs['orig']
        lo,hi=np.percentile(delta.mean(0)[draw].mean(1),[.625,99.375])
        gains.append(dict(prefix=p,contrast=k,gain=delta.mean(),lo=lo,hi=hi,seed11=delta[0].mean(),seed23=delta[1].mean(),seed47=delta[2].mean()))
save('metrics.csv',rows)
save('effects.csv',gains)
