import numpy as np,csv
rows=[]
for p in (0,1,3,8,31):
    d=np.load(f'p{p}.npz')
    y=d['gold']
    for seed in (11,23,47):
        z=[d[tag+str(seed)]>0 for tag in ['orig','keys']]
        s=[d[tag+str(seed)+'s']>=0 for tag in ['orig','keys']]
        for group in ('all','01','02','12'):
            ix=np.ones(len(y),bool) if group=='all' else (d['layout']==list(map(int,group))).all(1)
            def perform(r,g):
                a=((z[r][:,0]==y[:,0]).all(-1)&s[g][:,0])[ix]
                return np.array([a.mean(),(a[::2]&a[1::2]).mean()])
            a,b,c,e=[perform(*t) for t in [(0,0),(1,0),(0,1),(1,1)]]
            route=((b-a)+(e-c))/2
            gate=((c-a)+(e-b))/2
            np.testing.assert_allclose(route+gate,e-a)
            old=(z[1][ix,2]==y[ix,2])
            rows.append(dict(prefix=p,seed=seed,layout=group,orig=a[1],route_only=b[1],gate_only=c[1],mixed=e[1],route_delta=route[1],gate_delta=gate[1],interaction=(e-b-c+a)[1],early_bit=old.mean() if p else '',early_raw=old.all(-1).mean() if p else '',early_accept=s[1][ix,2].mean() if p else '',good_rejected=(((z[1][ix,0]==y[ix,0]).all(-1))&~s[1][ix,0]).mean()))
with open('paths.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
