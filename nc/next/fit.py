from engine import *
from pathlib import Path
import json,sys,time,resource
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
def cost():return time.process_time(),resource.getrusage(0).ru_maxrss
def load(name):
    with np.load(name+'.npz') as f:return tuple(torch.tensor(f[k]) for k in ('x','q'))
def embed(seed,steps):
    torch.manual_seed(seed)
    x,q=load('sympy')
    w=nn.Linear(1024,D,bias=False)
    opt=torch.optim.Adam(w.parameters(),.002)
    losses=[]
    for _ in range(steps):
        j=torch.randperm(len(x))[:128]
        z=F.normalize(w(x[j]))@F.normalize(w(q[j])).T*12
        gold=torch.arange(len(j))
        loss=(F.cross_entropy(z,gold)+F.cross_entropy(z.T,gold))/2
        opt.zero_grad();loss.backward();opt.step()
        losses.append(loss.item())
    return w.weight.detach(),losses
def project(t,w):return F.normalize(t@w.T,dim=-1)*8
def batch(r,n,b):
    j=r.integers(n,size=(b,5))
    bad=np.any(np.diff(np.sort(j),axis=1)==0,1)
    while bad.any():
        j[bad]=r.integers(n,size=(bad.sum(),5))
        bad=np.any(np.diff(np.sort(j),axis=1)==0,1)
    return j
def fit(k,phase,seed,w,steps,b=32):
    torch.manual_seed(seed)
    r=np.random.default_rng(seed)
    clock=np.random.default_rng(seed+99)
    m=Local(k,phase)
    opt=torch.optim.Adam(m.parameters(),.003)
    x,q=[project(t,w) for t in load('sympy')]
    records=[]
    for t in range(steps):
        j=batch(r,len(x),b)
        xx=x[j[:,:4]].requires_grad_()
        state=m.encode(xx)
        order=r.random(j.shape).argsort(1)
        qs=q[np.take_along_axis(j,order,axis=1)]
        ticks=int(clock.choice([0,1,4,8,16])) if k=='rec' else 4 if k=='ff' else 0
        z=m(state,qs,ticks)
        loss=F.cross_entropy(z.flatten(0,1),torch.tensor(order).flatten(),reduction='none').view(b,5)
        opt.zero_grad();loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        records.append([ticks,grad.item(),0 if xx.grad is None else xx.grad[:,0].norm().item(),*loss.detach().mean(1).tolist()])
    return m,np.array(records)
if __name__=='__main__':
    if sys.argv[1]=='bench':
        w,_=embed(11,10)
        for kind in ('rec','ff','gru','delta'):
            a=time.process_time()
            m,curves=fit(kind,'query',11,w,30)
            print(kind,(time.process_time()-a)/30,sum(p.numel() for p in m.parameters()),curves[-1,2],cost())
    else:
        root=Path('weights')
        root.mkdir(exist_ok=True)
        for seed in map(int,sys.argv[1:]):
            r,_=embed(seed,0)
            w,loss=embed(seed,384)
            np.savez_compressed(root/f'encoder{seed}.npz',w=w.numpy(),random=r.numpy(),loss=loss)
            print('encoder',seed,cost(),flush=True)
            for kind in 'delta random none pool gru rec ff'.split():
                for phase in (['query','idle'] if kind in ('rec','ff') else ['query']):
                    m,c=fit('delta' if kind=='random' else kind,phase,seed,r if kind=='random' else w,768)
                    np.savez_compressed(root/f'{kind}_{phase}_{seed}.npz',curve=c,**{n:t.numpy() for n,t in m.state_dict().items()})
                    print(kind,phase,seed,c[-1,3:].mean(),cost(),flush=True)
