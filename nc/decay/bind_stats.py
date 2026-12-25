from stats import *
f=np.load('bind_eval.npz')
y=f['values']
w=f['words']
keys=np.repeat(w[:,[0,2,4]],2,0)
slots=np.concatenate([((keys[:,:,None]>>np.arange(18))&1),y],2)
rows=[];gains=[];rec=[]
for name in ('base','before','after'):
    b={}
    for tag in ('native','mean','read','random','wrong1s','wrong2s','clear','center','swap'):
        a=np.stack([f[name+'_'+tag+('' if tag in ['native','mean'] else str(s))] for s in (11,23,47)])
        p=a>0
        ok=(p==y).all(-1)
        donor=(p==y[np.arange(len(y))^1]).all(-1)
        pair=ok[:,::2]&ok[:,1::2]
        b[tag]=pair.mean(-1)
        for i,s in enumerate([11,23,47,'mean']):
            r=slice(i,i+1) if i<3 else slice(None)
            acc=ok[r].mean((0,1))
            rows.append(dict(history=name,model=tag,seed=s,exact=acc.mean(),first=acc[0],second=acc[1],third=acc[2],both=pair[r].mean(),donor=donor[r].mean()))
    pred=f[name+'_slots']>0
    for i in range(3):
        for j,k in enumerate(('key','value')):
            same=(pred==slots)[:,i,18*j:18*j+18]
            rec.append(dict(history=name,position=i+1,kind=k,bit=same.mean(),exact=same.all(-1).mean()))
    draw=np.random.default_rng(710).integers(128,size=(10000,128))
    for tag,ctrl in [('native',b['native']),('random',b['random']),('wrong',(b['wrong1s']+b['wrong2s'])/2)]:
        diff=b['read']-ctrl
        l,u=np.percentile(diff.mean(0)[draw].mean(1),[2.5/3,100-2.5/3])
        gains.append(dict(history=name,control=tag,diff=diff.mean(),lo=l,hi=u,positive=(diff.mean(1)>0).sum()))
save('bind.csv',rows);save('gains.csv',gains);save('recover.csv',rec)
