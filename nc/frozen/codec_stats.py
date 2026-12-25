from scores import *
rows=[]
for k in ['pre','init','wide','native200k','native0','last','replay']:
    def get(name):
        data=[read(f"codec_dev/{k if k not in ('last','replay') else 'pre'}_{j}_{name}.npz") for j in range(3)]
        g=data[0]['g']
        y=np.stack([d['y'] for d in data])
        if k=='last':y=np.broadcast_to(data[0]['v'][:,-1:],y.shape)
        if k=='replay':y=np.broadcast_to(g,y.shape)
        return y,g,data
    prev,prior,_=get('AB')
    for name in ('AB','ABC','overwrite','retract','initial_reset'):
        y,g,data=get(name)
        ok=y==g
        dist=None
        if k.startswith('native'):
            dist=np.stack([((d['z'][...,None,:]>0)!=d['c'][16:]).sum(-1).min(-1) for d in data])
        known=g!=4
        mask=(g[:,:,None]!=g[:,None,:])&known[:,:,None]&known[:,None,:]
        aligned=(ok[...,None]*mask).sum()
        wrong=((y[:,:,None,:]==g[:,:,None])*mask).sum()
        eligible=prev[:,:,0]==prior[:,0]
        stale=y[:,:,0]==prior[:,0]
        both=ok[:,::2]&ok[:,1::2]
        rows.append(dict(model=k,test=name,known=ok[:,known].mean(),known_wrongQ_gain=(aligned-wrong)/(len(y)*mask.sum()) if mask.any() else '',distance=dist.mean() if dist is not None else '',A_both=both[:,:,0].mean(),B_both=both[:,:,1].mean(),D_missing=ok[:,:,3].mean(),eligible=eligible.sum(),conditional_stale=stale[eligible].mean() if eligible.any() and name in ('retract','overwrite') else ''))
save('codec_stats.csv',rows)
