import csv,numpy as np
def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def metrics(y,ok,z,paired):
    d={'exact':ok.mean(),'both':'','donor':'','constant':''}
    if paired:
        d.update(both=(ok[:,::2]&ok[:,1::2]).mean(),donor=(z==y[np.arange(len(y))^1]).mean())
    else:d.update(constant=(z==z[:,:,:1]).all(-1).mean())
    return d
rows=[];effects=[]
for name in ['original','value','edge']:
    a=np.load('out/'+name+'.npz')
    y=a['y']
    paired=name!='original'
    scores={}
    for k in ['delta','pool','gru']:
        for kind in (['rec','ff','direct'] if k=='gru' else ['rec','ff']):
            files=[]
            for seed in (11,23,47):
                with np.load(f'out/{name}_{k}_{kind}_{seed}.npz') as f:files.append(dict(f))
            for act in files[0]:
                z=np.stack([d[act].argmax(-1) for d in files])
                ok=(z==y)
                tag=f'{k}_{kind}_{act}'
                for j,seed in enumerate((11,23,47,'mean')):
                    sl=slice(j,j+1) if j!=3 else slice(None)
                    rows.append(dict(case=name,n=len(a['ids']),tag=tag,seed=seed,**metrics(y,ok[sl],z[sl],paired)))
                scores[tag]=(ok[:,::2]&ok[:,1::2])[:,:,0] if paired else ok[:,:,0]
    for j,tag in enumerate(['last','majority','replay']):
        z=np.broadcast_to(a['baseline'][:,j:j+1],y.shape) if j<2 else y
        rows.append(dict(case=name,n=len(a['ids']),tag=tag,seed='mean',**metrics(y,(z==y)[None],z[None],paired)))
    for k in ['delta','pool','gru']:
        current=scores[k+'_rec_4']
        for ctrl in [k+'_rec_0',k+'_ff_4','gru_direct_4','gru_rec_4']:
            d=current.astype(float)-scores[ctrl]
            draws=np.random.default_rng(710).integers(len(a['ids']),size=(10000,len(a['ids'])))
            lo,hi=np.percentile(d.mean(0)[draws].mean(1),[2.5,97.5])
            effects.append(dict(case=name,arm=k,control=ctrl,primary=current.mean(),diff=d.mean(),lo=lo,hi=hi,npositive=(d.mean(1)>0).sum()))
save('metrics.csv',rows);save('effects.csv',effects)
