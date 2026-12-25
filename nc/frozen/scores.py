import numpy as np,csv
from pathlib import Path
arms='pre init wide delta gru lstm pool none last majority recent gold'.split()
seeds=[101,203,307]
def read(p):
    with np.load(p) as f:return dict(f)
def stats(z,g):
    ok=z==g
    both=ok[:,::2]&ok[:,1::2]
    return dict(exact=ok.mean(),both=both.mean(),nonlast=ok[:,:,:-1].mean() if g.shape[1]>1 else '',last=ok[:,:,-1].mean(),allkeys=ok.all(-1).mean(),predict_unknown=(z==4).mean(),known=ok[:,g!=4].mean() if (g!=4).any() else '',unknown=ok[:,g==4].mean() if (g==4).any() else '')
def summary():
    results=[]; primary={}
    for k in arms:
        for name in 'k1 k2 k4 k8 gap4 gap8 gap16 gap32 old0 old1 long primary prefix revision'.split():
            d=Path('confirm' if name in ('primary','prefix','revision') else 'dev')
            rows=read(d/(name+'.npz'))
            g=rows['gold']
            z=np.stack([read(d/(k+str(s)+name+'.npz'))['z'].argmax(-1) for s in seeds]) if k in arms[:8] else np.stack([rows[k]]*3)
            if name=='prefix':prefix=z;old=g
            if name=='primary':primary[k]=((z==g)[:,::2]&(z==g)[:,1::2]).mean((0,2))
            for idx,seed in enumerate([*seeds,'mean']):
                sl=slice(idx,idx+1) if idx<3 else slice(None)
                a=z[sl]
                r=dict(arm=k,seed=seed,test=name,**stats(a,g))
                if name=='revision':
                    stale=a[:,1::2,0]==old[1::2,0]
                    valid=prefix[sl,1::2,0]==old[1::2,0]
                    r.update(overwrite=(a[:,::2,0]==g[::2,0]).mean(),reset=(a[:,1::2,0]==4).mean(),stale=stale.mean(),eligible=valid.sum(),conditional=stale[valid].mean() if valid.any() else '',drop=((prefix[sl,1::2,1:]==old[1::2,1:]).mean()-(a[:,1::2,1:]==g[1::2,1:]).mean()))
                results.append(r)
    save('scores.csv',results)
    draw=np.random.default_rng(710).integers(512,size=(10000,512))
    for k in ['init','wide','delta']:
        dif=primary['pre']-primary[k]
        print('pre minus',k,dif.mean(),np.quantile(dif[draw].mean(1),[.025,.975]))
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[-1]))
        w.writeheader();w.writerows(rows)
def probes():
    g=read('dev/k4.npz')['gold']
    rows=[]
    for k in arms[:2]:
        data=[read('dev/probe'+k+str(s)+'.npz') for s in seeds]
        for key in data[0]:
            z=np.stack([a[key] for a in data])
            base=np.stack([a['full'] for a in data])
            donor=g[np.arange(len(g))^1]
            rows.append(dict(arm=k,test=key,**stats(z.argmax(-1),g),donor=(z.argmax(-1)==donor).mean(),flip=(z.argmax(-1)!=base.argmax(-1)).mean(),max_delta=abs(z-base).max()))
    save('probes.csv',rows)
if __name__=='__main__':summary();probes()
