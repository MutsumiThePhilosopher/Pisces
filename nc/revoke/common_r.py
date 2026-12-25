from pathlib import Path
import sys,os
here=Path.cwd()
os.chdir('../decay')
sys.path.insert(0,'.')
from support import *
def encode(m,x,s=None):
    if s is None:s=m.init(len(x))
    return run(m,s,x)
def project_fast(s):
    with np.load('bind_train.npz') as f:
        return ((fast(s)-torch.tensor(f['center']))@torch.tensor(f['proj'])).reshape(-1,3,36)
def heads(seed):
    m=previous(seed)
    g=Presence('local')
    with np.load(f'local{seed}.npz') as a:g.load_state_dict({k:torch.tensor(a[k]) for k in g.state_dict()})
    return m,g.requires_grad_(False).eval()
if __name__=='__main__':
    m=Frozen(weights(200000))
    _,x=sample(47600000,16)
    x=x[:,:3].clone()
    x[:,2,:3]=x[:,0,:3]
    x[:,2,3:6]=0
    x[:,2,6,6]=1
    t=time.process_time()
    s=encode(m,x)
    print(time.process_time()-t,flush=True)
    assert all(torch.isfinite(v).all() for v in s)
    meter()
