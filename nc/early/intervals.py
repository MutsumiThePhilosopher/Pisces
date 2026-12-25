import numpy as np,csv
d=np.load('pred.npz')
y=d['y']
assert np.array_equal(y[::2,:18],y[1::2,18:]) and np.array_equal(y[::2,18:],y[1::2,:18])
assert np.array_equal(y[::2].reshape(64,2,18)@(2**np.arange(18)),d['words'][:,[1,3]])
draw=np.random.default_rng(710).integers(64,size=(10000,64))
with open('effects.csv','w') as f:
    w=csv.writer(f);w.writerow(['suffix','primary','gain','lo','hi','informative_gain','info_low','info_high'])
    for n in (0,1,2,3,5,8):
        z,c=np.split(d['all'+str(n)],2,axis=1)
        delta=((z>0)==y).astype(float)-((c>0)==y)
        a=delta.reshape(64,2,36).mean(1)
        v=a.mean(1)
        info=y[::2]!=y[1::2]
        num=(a*info).sum(-1)
        den=info.sum(-1)
        w.writerow([n,n in (3,8),v.mean(),*np.percentile(v[draw].mean(1),[1.25,98.75]),num.sum()/den.sum(),*np.percentile(num[draw].sum(1)/den[draw].sum(1),[1.25,98.75])])
