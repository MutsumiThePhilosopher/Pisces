from pathlib import Path
import numpy as np,csv,json,time,resource
d=np.load('cross.npz')
y=np.load('../decay/support.npz')['gold'][:128,0]
rows=[]
for h in ('before','after'):
    vals=[]
    for seed in (11,23,47):
        flags=[]
        for router,gate in [('actual','actual'),('key','actual'),('actual','key'),('key','key')]:
            z=d[h+router+str(seed)][:,0]
            s=d[h+gate+str(seed)+'s'][:,0]
            flags.append((((z>0)==y).all(-1)&(s>=0)).astype(float))
        a,b,c,e=flags
        r=((b-a)+(e-c))/2
        g=((c-a)+(e-b))/2
        assert np.array_equal(r+g,e-a)
        vals.append(np.stack([a,b,c,e,r,g,e-b-c+a,r-g]))
    draw=np.random.default_rng(710).integers(64,size=(10000,64))
    for seed,v in zip([11,23,47,'mean'],vals+[np.mean(vals,0)]):
        lo,hi=np.percentile(v[-1].reshape(64,2).mean(1)[draw].mean(1),[2.5,97.5])
        rows.append([h,seed,*v.mean(1),lo,hi])
with open('split.csv','w') as f:
    w=csv.writer(f);w.writerow('history seed actual router_only gate_only both route_avg gate_avg interaction difference lo hi'.split());w.writerows(rows)
print(json.dumps(dict(cpu=time.process_time(),rssKiB=resource.getrusage(0).ru_maxrss)))
