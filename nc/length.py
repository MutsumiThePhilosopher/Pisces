from paired import *
from neural import *
from pathlib import Path
import csv,time,resource
Path('long').mkdir(exist_ok=True)
@torch.no_grad()
def check(n,l,b,long):
    r=np.random.default_rng(98412+n+(100*l if long else 0))
    keys=r.random((b,16)).argsort(1)
    rows=np.arange(b)
    def pick(low,high,t):
        return keys[rows[:,None],r.integers(low,high,(b,t))]
    initial=r.integers(4,size=(b,n))
    if long:
        rev=np.array([0,1,4])[rows%3]
        i=np.column_stack((keys[:,:n],pick(2,n,l-n)))
        for j in range(4):i[rev>j,n+j]=keys[rev>j,0]
    else:
        rev=np.ones(b,int)
        i=np.column_stack((keys[:,:n],keys[:,0],pick(n,16,l) if l else np.empty((b,0),int)))
    v=r.integers(4,size=i.shape)
    v[:,:n]=initial
    for j in range(rev.max()):
        v[rev>j,n+j]=(v[rev>j,0]+1+j%3)%4
    y=target(i,v).numpy()
    tag=f'long/{n}_{l}'
    np.savez_compressed(tag+'.npz',i=i.astype('u1'),v=v.astype('u1'),keys=keys,rev=rev,y=y)
    for k in KINDS:
        for seed in [101,203,307]:
            name=k+str(seed)
            model=load_core('weights/'+name+'.npz')
            s=None
            for j in range(0,i.shape[1],128):
                s=model.encode(features(i[:,j:j+128],v[:,j:j+128]),s)
            p=model.answer(s,queries(b)).softmax(-1).numpy()
            np.savez_compressed(tag+name+'.npz',p=p)
            ok=(p.argmax(-1)==y)[rows[:,None],keys[:,:n]]
            for t in np.unique(rev):
                z=ok[rev==t]
                writer.writerow([name,n,l,t,len(z),z.mean(),z[:,0].mean(),z[:,1:].mean() if n>1 else '',z[:,:2].all(1).mean(),((p[rev==t]-np.eye(5)[y[rev==t]])**2).sum(2).mean()])
    print(n,l,time.process_time(),resource.getrusage(0).ru_maxrss,flush=True)
with open('length.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('model n suffix_or_total rev worlds active first rest both12 brier16'.split())
    for n in (1,2,4,8,16):
        for l in ([0] if n==16 else [0,4,8,16,32]):check(n,l,512,False)
    for n in (4,8,16):
        for l in (100,1000,10000):check(n,l,64 if l==10000 else 512,True)
