import sys,os,hashlib,json,resource,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path[:0]=['../next/binding','../replay']
from model import Bind
import data
torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
assert torch.version.cuda is None
SEEDS=(11,23,47)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def usage():return {'cpu':time.process_time(),'rss':resource.getrusage(0).ru_maxrss}
def restore(p,kind='delta',read='rec'):
    m=Bind(kind,read)
    with np.load(p,allow_pickle=False) as f:m.load_state_dict({n:torch.tensor(f[n]) for n in m.state_dict()})
    return m.requires_grad_(False).eval()
def network(how,seed):
    torch.manual_seed(seed)
    return Bind('delta','ff' if how.endswith('ff') else 'rec')
def micro():
    for b,k in [(16,4),(32,4),(32,16)]:
        m=network('h',11)
        a=nn.Linear(48,8)
        opt=torch.optim.Adam([*m.parameters(),*a.parameters()])
        t=[]
        for _ in range(10):
            x=torch.randn(b,18,41).requires_grad_()
            q=torch.randn(b,4,41)
            start=time.perf_counter()
            state=m.encode(x)
            h=m.first(state,m.start(q))
            z=m.head(m.advance(state,h,k))
            loss=z.square().mean()+a(h).square().mean()+a(m.advance(state,h,1)).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            t.append(time.perf_counter()-start)
        print(b,k,np.median(t[2:]),x.grad[:,0].norm().item(),usage())
if __name__=='__main__':micro()
