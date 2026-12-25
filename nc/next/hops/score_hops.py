import csv,numpy as np
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
t=np.load('cases.npz')
mask=t['mask'].repeat(2,0)
y1=t['y'][:,0]
y=t['y'][:,1]
diff=y1!=y
rows=[];compare=[]
idx=np.random.default_rng(710).integers(512,size=(10000,512))
for mixed in (0,1):
    a=[np.load(f'out/{seed}_{mixed}.npz') for seed in [11,23,47]]
    per={}
    for key in a[0]:
        p=np.stack([d[key].argmax(-1) for d in a])
        z=p[:,:,1]
        ok=z==y
        per[key]=ok.reshape(3,512,2,4).mean((2,3))
        for j,seed in enumerate([11,23,47,'mean']):
            s=slice(j,j+1) if j<3 else slice(None)
            b=ok[s]
            rows.append(dict(mixed=mixed,tag=key,seed=seed,one=(p[s,:,0]==y1).mean(),two=b.mean(),dose=(p[s,:,2]==y).mean(),
                both=(b[:,::2]&b[:,1::2]).mean(),different=b[:,diff].mean(),hard=b[:,mask].mean(),
                same_answer_hops=(p[s,:,0]==z[s])[:,diff].mean(),same_all_queries=(z[s]==z[s,:,:1]).all(-1).mean(),
                donor=(z[s]==y[np.arange(len(y))^1]).mean()))
    for task in ('query','idle'):
        for other in [task+'_0',task+'_ff','shallow','original']:
            d=per[task+'_4']-per[other]
            lo,hi=np.percentile(d.mean(0)[idx].mean(1),[2.5,97.5])
            compare.append(dict(mixed=mixed,task=task,control=other,diff=d.mean(),lo=lo,hi=hi,npos=(d.mean(1)>0).sum()))
save('scores.csv',rows);save('contrasts.csv',compare)
