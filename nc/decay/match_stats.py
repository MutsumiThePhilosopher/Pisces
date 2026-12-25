from stats import *
f=np.load('match.npz')
y=f['values']
key=np.repeat(f['words'][:,[0,2,4]],2,0)
target=np.concatenate((((key[:,:,None]>>np.arange(18))&1),y),2)
rows=[];gains=[];decode=[]
for n in [3,4]:
    both={}
    for k in ['pre','init','lock','gru','locked_pre']:
        p=np.stack([f[f'{k}{n}_{s}'] for s in (11,23,47)])>0
        ok=(p==y).all(-1)
        b=both[k]=(ok[:,::2]&ok[:,1::2]).mean(-1)
        for i,s in enumerate([11,23,47,'mean']):
            r=slice(i,i+1) if i<3 else slice(None)
            a=ok[r].mean((0,1))
            rows.append(dict(length=n,model=k,seed=s,exact=a.mean(),first=a[0],second=a[1],third=a[2],both=b[r].mean()))
        a=(f[f'{k}{n}_slots']>0)==target
        for j in range(3):
            for i,z in enumerate(['key','value']):
                c=a[:,j,18*i:18*i+18]
                decode.append(dict(length=n,model=k,position=j+1,kind=z,bit=c.mean(),exact=c.all(1).mean()))
    draw=np.random.default_rng(710).integers(64,size=(10000,64))
    for k in ['init','lock','gru','locked_pre']:
        d=both['pre']-both[k]
        lo,hi=np.percentile(d.mean(0)[draw].mean(1),[2.5/3,100-2.5/3])
        gains.append(dict(length=n,control=k,gain=d.mean(),lo=lo,hi=hi,min_seed=d.mean(1).min()))
save('match.csv',rows);save('match_gain.csv',gains);save('match_decode.csv',decode)
