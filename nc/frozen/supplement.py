from scores import *
rows=[]
for name in 'k1 k2 k4 k8 gap4 gap8 gap16 gap32 old0 old1 long primary prefix revision'.split():
    d=Path('confirm' if name in ('primary','prefix','revision') else 'dev')
    w=read(d/(name+'.npz'))
    g=w['gold']
    last=w['q']==w['i'][:,-1:]
    for k in arms:
        if k in arms[:8]:
            z=np.stack([read(d/(k+str(s)+name+'.npz'))['z'] for s in seeds])
            y=z.argmax(-1)
            forced=(z[...,:4].argmax(-1)==g)[:,g!=4].mean() if (g!=4).any() else ''
        else:
            y=w[k][None]
            forced=''
        ok=y==g
        dif=g[::2]!=g[1::2]
        both=ok[:,::2]&ok[:,1::2]
        rows.append(dict(arm=k,test=name,last=ok[:,last].mean() if last.any() else '',nonlast=ok[:,~last].mean() if (~last).any() else '',changed_both=both[:,dif].mean() if dif.any() else '',forced_known=forced,constant=(y==y[:,:,:1]).all(-1).mean(),all_changed=both[:,dif].reshape(len(y),len(dif),-1).all(-1).mean() if dif.any() else ''))
save('strata.csv',rows)
