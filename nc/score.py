from neural import *
from paired import *
from pathlib import Path
import json,csv,time,resource
torch.set_num_threads(1)
Path('out').mkdir(exist_ok=True)
seeds=[101,203,307]
@torch.no_grad()
def score(seed,reset):
    label='reset' if reset else 'missing'
    i,v,h,pos=make(seed,reset)
    y=replay(i,v)
    pre=replay(i[:,:16],v[:,:16])
    assert np.array_equal(y,target(i,v).numpy())
    rows=np.arange(len(i))
    flip=rows^1
    diff=y!=y[flip]
    assert (diff.sum(1)==4).all()
    assert (diff[rows[:,None],np.repeat(h,2,axis=0)]).all()
    changed=diff & (y==4 if reset else y!=4)
    dest=np.where(changed)[1].reshape(len(i),2)
    rv=(np.minimum(pre if reset else y,3)[rows[:,None],dest]+1)%4
    ry=y.copy()
    ry[rows[:,None],dest]=rv
    x=features(i,v)
    result={}
    def metric(name,pred,before=None,rew=None,prob=None):
        ok=pred==y
        take=lambda vec,mask:(vec*mask).sum(1)/mask.sum(1)
        pair=take(ok & ok[flip],diff).reshape(-1,2).mean(1)
        result[name]=pair
        known=diff&(y<4)
        unknown=diff&(y==4)
        d=dict(split=label,model=name,both=pair.mean(),known=ok[known].mean(),unknown=ok[unknown].mean(),support=((pred==4)==(y==4))[diff].mean(),background=ok[~diff].mean(),donor=(pred==y[flip])[diff].mean())
        if before is not None:
            b=before==pre
            keep=diff&~changed
            d.update(prefix=b[diff].mean(),drop=b[keep].mean()-ok[keep].mean(),rewrite=(rew==ry)[changed].mean(),brier=((prob-np.eye(5)[y])**2).sum(2).mean())
            if reset:
                eligible=b&changed
                stale=pred==pre
                d.update(stale=stale[changed].mean(),eligible=eligible.sum(),old=(stale&eligible).sum(),conditional=stale[eligible].mean() if eligible.any() else '')
        records.append(d)
    base={'oracle':y,'majority':np.full_like(y,4),'recent':replay(i[:,-4:],v[:,-4:]),'last':np.broadcast_to(v[:,-1:],y.shape)}
    for name,p in base.items():metric(name,p)
    np.savez_compressed('out/'+label+'.npz',i=i,v=v,h=h,pos=pos,pre=pre,dest=dest,rv=rv,ry=ry,**base)
    for k in KINDS:
        for t in seeds:
            name=k+str(t)
            m=load_core('weights/'+name+'.npz')
            s=m.encode(x)
            prefix=m.encode(x[:,:16])
            frozen=m.encode(x[:,16:],prefix,off=True)
            writeoff=m.encode(x,off=True)
            q=queries(len(x))
            clone=s.clone()
            read=lambda z:m.answer(z,q).softmax(-1).numpy()
            prob=read(s)
            assert torch.equal(clone,s)
            arms=dict(full=prob,prefix=read(prefix),rewrite=read(m.encode(features(dest,rv),s)),clear=read(torch.zeros_like(s)),swap=read(s[flip]),freeze=read(frozen),off=read(writeoff))
            pred={a:p.argmax(-1) for a,p in arms.items()}
            assert np.array_equal(pred['swap'],pred['full'][flip])
            metric(name,pred['full'],pred['prefix'],pred['rewrite'],prob)
            for a in ['clear','swap','freeze','off']:metric(name+'_'+a,pred[a])
            np.savez_compressed('out/'+label+name+'.npz',**arms)
    avg=lambda k:np.mean([result[k+str(t)] for t in seeds],0)
    rng=np.random.default_rng(811)
    draws=rng.integers(512,size=(10000,512))
    for k in KINDS[:-1]:
        d=avg('delta')-avg(k)
        print(label,k,d.mean(),np.percentile(d[draws].mean(1),[2.5,97.5]))
records=[]
for z in [0,1]:score(93001+z,z)
with open('ABLATIONS.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(records[-5]))
    w.writeheader()
    w.writerows(records)
print(time.process_time(),resource.getrusage(0).ru_maxrss)
