from model import *
import time,resource,itertools
from pathlib import Path
seeds=[11,23,47]
arms=['direct','none','gru','rec','recidle','ff','ffidle']
def meter():print(time.process_time(),resource.getrusage(0).ru_maxrss,flush=True)
def source(d,name,seed):
    w=np.load(f'../next/weights/encoder{seed}.npz')['w']
    return F.normalize(torch.tensor(d[name])@torch.tensor(w.T))*8
def events(src,j):return torch.cat([src[j],torch.eye(2).expand(len(j),2,2)],-1)
def label(y):
    a=abs(y)
    return torch.tensor(np.stack([(y<0).astype(int),a//100,a//10%10,a%10],-1))
def fit(kind,seed,src,q,y):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed);clock=np.random.default_rng(seed+99)
    m=Predict(kind)
    opt=torch.optim.Adam(m.parameters(),.003)
    combos=np.array(list(itertools.permutations(range(len(src)),2)))
    curve=[]
    for _ in range(640):
        j=combos[rng.integers(len(combos),size=32)]
        ix=np.repeat(rng.integers(len(q),size=(32,4)),2,axis=1)
        order=rng.random((32,8)).argsort(1)
        ix=np.take_along_axis(ix,order,1)
        slot=order%2
        questions=torch.cat([q[ix],torch.eye(2)[slot]],-1)
        target=label(y[np.take_along_axis(j,slot,1),ix])
        x=events(src,j).requires_grad_()
        t=int(clock.choice([0,1,4,8,16])) if kind.startswith('rec') else 4 if kind.startswith('ff') else 0
        l=loss(m(x,questions,t),target)
        opt.zero_grad();l.backward()
        grad=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        curve.append([t,l.item(),grad.item(),x.grad[:,0].norm().item() if x.grad is not None else 0])
    np.savez_compressed(f'weights/{kind}_{seed}.npz',curve=curve,**{k:v.numpy() for k,v in m.state_dict().items()})
    print(kind,seed,np.mean(curve[-32:],0),flush=True);meter()
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    d=np.load('inputs.npz')
    for seed in seeds:
        for kind in arms:fit(kind,seed,source(d,'base',seed),torch.tensor(d['q'][~d['dev']]),d['y'])
