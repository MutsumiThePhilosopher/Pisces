from neural import *
from paired import *
import time,resource,itertools
@torch.no_grad()
def path(m,seed,b,force):
    i,v,h,ops=make(seed,1,b)
    i,v=i[::2],v[::2]
    d=h[:,0]
    row=np.arange(b)
    start=(i[:,:16]==d[:,None]).argmax(1)
    end=ops[:,0]
    y=v[row,start]
    q=features(d[:,None])
    key=m.key(q)
    stages=[]
    for old in range(4):
        w=v.copy()
        w[row,start]=old
        x=features(i,w)
        K,V,G=m.key(x),m.value(x).tanh(),m.rate(x).sigmoid()
        if force:G[row,end]=1
        z=torch.zeros(b,16,8)
        track=torch.zeros(b,4,16,8)
        for t in range(32):
            k=K[:,t]
            delta=V[:,t]-(k[:,None]@z).squeeze(1)
            z=z+k[:,:,None]*(delta*G[:,t])[:,None]
            for j,ix in enumerate((start,end-1,end)):
                track[ix==t,j]=z[ix==t]
        track[:,3]=z
        if not force:torch.testing.assert_close(z.flatten(1),m.encode(x),atol=1e-6,rtol=0)
        stages.append(track)
    traces=torch.stack(stages)
    s=traces[y,row,3]
    logits=m.answer(s.flatten(1),queries(b))
    ok=logits.argmax(-1).numpy()==replay(i,v)
    rv=(y+1)%4
    after=m.encode(features(d[:,None],rv[:,None]),s.flatten(1))
    new=m.answer(after,q)[:,0].argmax(-1).numpy()
    metrics=[]
    other=m.key(queries(b))
    for left,right in itertools.combinations(range(4),2):
        u=traces[left]-traces[right]
        inner=key[:,None]@u
        orth=u-key.transpose(1,2)[:,None]@inner
        access=(other@orth[:,2]).norm(dim=2)
        access[row,d]=0
        theory=u[:,1]-key.transpose(1,2)@(inner[:,1]*G[row,end,None])
        metrics.append(torch.cat((inner.flatten(2).norm(dim=2),orth.flatten(2).norm(dim=2),access.max(1).values[:,None],(theory-u[:,2]).flatten(1).norm(dim=1,keepdim=True)),1))
    return dict(norm=torch.stack(metrics).mean(0).numpy(),unit_err=(key.norm(dim=2)-1).abs().numpy(),g=G[row,end].numpy(),hidden=(key@s)[:,0].numpy(),logits=logits[row,d].numpy(),y=y,ok=ok,target=d,rewrite=new==rv)
for seed in [101,203,307]:
    m=load_core(f'weights/delta{seed}.npz')
    for force in [0,1]:
        tr=path(m,96004,256,force)
        a=path(m,93002,512,force)
        for name in ['hidden','logits']:
            centers=np.stack([tr[name][tr['y']==j].mean(0) for j in range(4)])
            a[name+'_guess']=np.linalg.norm(a[name][None]-centers[:,None],axis=2).argmin(0)
        print(seed,force,'g',a['g'].mean(),'unit err',a['unit_err'].max(),'norm',a['norm'].mean(0),'probes',*[np.mean(a[k+'_guess']==a['y']) for k in ('hidden','logits')],'all16 errors',(~a['ok']).sum(),'rewrite',a['rewrite'].mean())
        np.savez_compressed(f'gate{seed}-{force}.npz',**a)
print(time.process_time(),resource.getrusage(0).ru_maxrss)
