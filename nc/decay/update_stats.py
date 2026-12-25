from stats import *
d=np.load('update.npz')
y=d['gold']
assert ((d['questions'][:,0]!=d['questions'][:,4]).sum(1)==1).all()
rows=[];eff={}
for mode in ('flat','pos'):
    b=[]
    for seed in [11,23,47]:
        k=mode+str(seed)
        guess=d[k]>0
        accept=d[k+'s']>=0
        ok=(guess==y).all(-1)&accept
        b.append(ok[:256:2,0]&ok[1:256:2,0])
        for name,start,end,n in [('conflict',0,256,2),('unique',256,512,3)]:
            for j in [-1,0,1,2]:
                ix=np.arange(start,end)
                if j!=-1:ix=ix[((ix-start)//2)%3==j]
                a=ok[ix]
                obsolete=(guess[ix,0]==y[ix,2]).all(-1)&accept[ix,0]
                rows.append(dict(mode=mode,seed=seed,case=name,layout=j,latest=a[:,0].mean(),both=(a[::2,0]&a[1::2,0]).mean(),stable=a[:,1].mean(),old=obsolete.mean(),known=accept[ix,:n].mean(),known_exact=a[:,:n].mean(),unknown=1-accept[ix,3].mean(),near=1-accept[ix,4].mean(),loss=ok[ix%256+256,1].mean()-ok[ix%256,1].mean()))
    eff[mode]=np.stack(b).astype(float)
save('update.csv',rows)
v=eff['pos']-eff['flat']
draw=np.random.default_rng(710).integers(128,size=(10000,128))
print('seed delta',v.mean(1),'mean',v.mean(),'CI',np.percentile(v.mean(0)[draw].mean(1),[2.5,97.5]))
