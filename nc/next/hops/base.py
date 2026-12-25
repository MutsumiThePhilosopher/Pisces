import sys,time,resource,json,hashlib
sys.path.insert(0,'../../replay')
from core import load_core,encode_history
import data
from pathlib import Path
from network import *
import numpy as np
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
def usage():return time.process_time(),resource.getrusage(0).ru_maxrss
seeds=(11,23,47)
def source(seed):
    return load_core(f'../../replay/results/gru-s{seed}.npz').requires_grad_(False)
def examples(start,n,split):
    return [data.history(start+j,split,'relation',18) for j in range(n)]
def encode(m,worlds):
    x=torch.tensor(np.array([h.events for h,t in worlds]))
    return torch.cat([encode_history(m,b)['h'] for b in x.split(128)])
def questions(worlds,start):
    from dataclasses import replace
    cases=[data.score_query(replace(h,family=f),t,start+4*j+p) for j,(h,t) in enumerate(worlds) for f in ('relation','twohop') for p in range(4)]
    q=torch.tensor(np.array([c.query for c in cases])).reshape(-1,2,4,41)
    y=torch.tensor([c.expected for c in cases]).reshape(-1,2,4)
    assert torch.equal(q[:,0,:,:33],q[:,1,:,:33])
    return q,y
if __name__=='__main__':
    torch.manual_seed(45)
    worlds=examples(12000000,128,'train')
    m=encode(source(11),worlds)
    q,y=questions(worlds,40451000)
    for phase in ('query','idle'):
        net=Think(phase,'rec')
        opt=torch.optim.Adam(net.parameters(),.003)
        start=time.process_time()
        for j in range(40):
            z=net(m[:64],q[:64,0],(0,1,4,8,16)[j%5])
            loss=F.cross_entropy(z.transpose(1,2),y[:64,0])
            opt.zero_grad();loss.backward();opt.step()
        print(phase,(time.process_time()-start)/40,usage())
