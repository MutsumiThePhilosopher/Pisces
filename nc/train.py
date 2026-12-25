from neural import *
from data import *
import resource,time,hashlib,json,os
from pathlib import Path
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
Path('weights').mkdir(exist_ok=True)
for seed in [101,203,307]:
    for k in KINDS:
        torch.manual_seed(seed)
        m=Model(k)
        opt=torch.optim.Adam(m.parameters(),lr=.003)
        r=np.random.default_rng(seed+50000)
        a=time.monotonic()
        c=time.process_time()
        seen=set()
        counts=np.zeros(5,int)
        for step in range(1,2001):
            i,v=history(r,64)
            seen.update(hashlib.sha256(w).digest() for w in np.stack([i,v],2).astype('u1'))
            opt.zero_grad()
            x=features(i,v).requires_grad_(True)
            s=m.encode(x)
            y=target(i,v)
            counts+=np.bincount(y.numpy().ravel(),minlength=5)
            out=m.answer(s,queries(len(i)))
            loss=F.cross_entropy(out.flatten(0,1),y.flatten())
            loss.backward()
            grad=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%100==0:
                with torch.no_grad():
                    u,t=history(np.random.default_rng(88888),256)
                    pred=m.answer(m.encode(features(u,t)),queries(len(u))).argmax(-1)
                    print(json.dumps(dict(k=k,seed=seed,step=step,loss=loss.item(),length=i.shape[1],grad=float(grad),first=0 if x.grad is None else x.grad[:,0].norm().item(),dev=(pred==target(u,t)).float().mean().item(),unique=len(seen),counts=counts.tolist(),cpu=time.process_time()-c,wall=time.monotonic()-a,rssKiB=resource.getrusage(0).ru_maxrss)),flush=True)
        np.savez(f'weights/{k}{seed}.npz',kind=KINDS.index(k),**{n:p.numpy() for n,p in m.state_dict().items()})
