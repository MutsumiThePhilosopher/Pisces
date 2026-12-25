from metrics import *
d=dict(np.load('test.npz'))
w=d['words']
with np.load('visible.npz') as a:
    mu,proj=a['center'],a['proj']
rows=[]
for j in [0,1]:
    r,z=d[f'r{j}_F'],d[f'z{j}_F']
    a=((r-mu)@proj)[:,-1];b=((z-mu)@proj)[:,-1]
    for tag,ix in [('all',np.ones(len(w),bool)),('first',d['rev']==j),('last',d['rev']!=j)]:
        rows.append(dict(j=j,layout=tag,on=(a[ix]>0).mean(),off=(b[ix]<=0).mean(),both=((a[ix]>0)&(b[ix]<=0)).mean(),delta=(a-b)[ix].mean(),ranking=(a[ix]>b[ix]).mean(),norm=np.linalg.norm(r[ix]-z[ix],axis=1).mean(),different=(r[ix]!=z[ix]).mean()))
    for name in ['visible','masked']:
        for seed in [11,23,47]:
            a,b=[d[f'blind_{k}{j}_{name}{seed}'] for k in ('r','z')]
            np.testing.assert_array_equal(a,b)
save('flag.csv',rows)
