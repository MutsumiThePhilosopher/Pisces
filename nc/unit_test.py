from unit import *
from paired import *
import time,resource
from pathlib import Path
Path('unit').mkdir(exist_ok=True)
@torch.no_grad()
def sample(model,seed,b,reset):
    i,v,h,p=make(seed,reset,b)
    d=h[:,0]
    row=np.arange(b)
    s=model.encode(features(i,v))
    q=queries(len(i))
    logits=model.answer(s,q)
    out=logits.argmax(-1).numpy()
    y=replay(i,v)
    pre=replay(i[:,:16],v[:,:16])
    diff=y!=y[np.arange(len(i))^1]
    changed=diff&(y==4 if reset else y!=4)
    keep=diff&~changed
    before=model.answer(model.encode(features(i[:,:16],v[:,:16])),q).argmax(-1).numpy()
    dest=np.where(changed)[1].reshape(len(i),2)
    r=np.arange(len(i))[:,None]
    rv=((pre if reset else y)[r,dest]+1)%4
    updated=model.answer(model.encode(features(dest,rv),s),q).argmax(-1).numpy()
    hidden=(model.key(features(d[:,None]))@s[::2].reshape(-1,16,8))[:,0]
    return dict(logits=logits.numpy(),hidden=hidden.numpy(),scores=logits[::2][row,d].numpy(),old=pre[::2][row,d],y=y,before=before,pre=pre,changed=changed,keep=keep,rewritten=updated[r,dest]==rv,ok=out==y,stale=out==pre,i=i,v=v)
pool=[]
for t in [101,203,307]:
    for tag,loader in [('base',load_core),('unit',load_unit)]:
        m=loader(f'weights/delta{t}.npz')
        tr=sample(m,96004,256,1)
        for seed in (93001,93002,987654):
            a=sample(m,seed,512,seed!=93001)
            for k in ('hidden','scores'):
                cen=np.stack([tr[k][tr['old']==j].mean(0) for j in range(4)])
                a[k+'_guess']=np.linalg.norm(a[k][None]-cen[:,None],axis=2).argmin(0)
            print(tag,t,seed,'errors',(~a['ok']).sum(),'rewrite',a['rewritten'].mean(),'probe',np.mean(a['scores_guess']==a['old']) if seed!=93001 else '-')
            if seed==987654:pool.append(a['scores_guess']==a['old'])
            np.savez_compressed(f'unit/{tag}{t}-{seed}.npz',**a)
        if tag=='unit':
            with torch.no_grad():
                for n in [4,8,16]:
                    for l in [100,1000,10000]:
                        w=np.load(f'long/{n}_{l}.npz')
                        i,v=w['i'].astype(int),w['v'].astype(int)
                        s=None
                        for j in range(0,l,128):s=m.encode(features(i[:,j:j+128],v[:,j:j+128]),s)
                        z=m.answer(s,queries(len(i))).numpy()
                        ok=(z.argmax(-1)==w['y'])[np.arange(len(i))[:,None],w['keys'][:,:n]]
                        print(t,n,l,ok.mean())
                        np.savez_compressed(f'unit/long{t}-{n}-{l}.npz',z=z,ok=ok)
d=np.array(pool).reshape(3,2,-1).mean(0)
delta=d[1]-d[0]
print('base/unit',d.mean(1),np.percentile(delta[np.random.default_rng(811).integers(512,size=(10000,512))].mean(1),[2.5,97.5]))
print(time.process_time(),resource.getrusage(0).ru_maxrss)
