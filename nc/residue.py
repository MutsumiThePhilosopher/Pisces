from neural import *
from paired import *
import time,resource
def source(seed,b):
    i,v,h,_=make(seed,1,b)
    i,v=i[::2],v[::2]
    dest=h[:,0]
    row=np.arange(b)
    pos=(i[:,:16]==dest[:,None]).argmax(1)
    assert (i[row,pos]==dest).all()
    return i,v,dest,row,pos,v[row,pos]
@torch.no_grad()
def run(seed):
    model=load_core(f'weights/delta{seed}.npz')
    def measure(i,v,d):
        s=model.encode(features(i,v))
        q=features(d[:,None])
        a=(model.key(q)@s.reshape(-1,16,8))[:,0]
        return s.numpy(),a.numpy(),model.answer(s,q).argmax(-1).numpy()[:,0]
    ti,tv,td,_,_,ty=source(96004,256)
    _,train,_=measure(ti,tv,td)
    cen=np.stack([train[ty==v].mean(0) for v in range(4)])
    i,v,d,row,pos,y=source(93002,512)
    s,a,p=measure(i,v,d)
    variants=[]
    for value in range(4):
        w=v.copy()
        w[row,pos]=value
        variants.append(measure(i,w,d))
    ss,aa,pp=map(np.stack,zip(*variants))
    dist=np.linalg.norm(ss-s[None],axis=2)
    equal=(ss.view('u4')==ss[:1].view('u4')).all((0,2))
    probe=np.linalg.norm(a[None]-cen[:,None],axis=2).argmin(0)
    print(seed,'all_equal',equal.sum(),'nonunknown',(pp!=4).sum(),'maxL2',dist.max(),'oracle',np.mean(dist.argmin(0)==y),'probe',np.mean(probe==y),'majority',np.mean(y==np.bincount(ty).argmax()))
    np.savez_compressed(f'residue{seed}.npz',y=y,pp=pp,dist=dist,equal=equal,probe=probe,centroid=cen,training=train,ty=ty,reads=aa)
for seed in [101,203,307]:run(seed)
print(time.process_time(),resource.getrusage(0).ru_maxrss)
