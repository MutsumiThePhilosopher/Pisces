import sys,resource,json,time
from pathlib import Path
from model import *
import numpy as np
sys.path.insert(0,'../../replay')
import data
from dataclasses import replace
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
def cost():return time.process_time(),resource.getrusage(0).ru_maxrss
def make(n,start,split):
    worlds=[data.history(start+i,split,'relation',18) for i in range(n)]
    return worlds,torch.tensor(np.array([h.events for h,t in worlds]))
def questions(worlds,start):
    rows=[data.score_query(replace(h,family=f),t,start+4*j+p) for j,(h,t) in enumerate(worlds) for f in ('relation','twohop') for p in range(4)]
    q=torch.tensor(np.array([c.query for c in rows])).reshape(-1,2,4,41)
    y=torch.tensor([c.expected for c in rows]).reshape(-1,2,4)
    return q,y
if __name__=='__main__':
    torch.manual_seed(71)
    w,x=make(32,12000000,'train')
    q,y=questions(w,40451000)
    for k in ['delta','pool','gru']:
        net=Bind(k,'rec')
        opt=torch.optim.Adam(net.parameters(),.003)
        t=time.process_time()
        for j in range(30):
            m=net.encode(x)
            loss=F.cross_entropy(net(m,q[:,0],[0,1,4,8,16][j%5]).transpose(1,2),y[:,0])
            opt.zero_grad();loss.backward();opt.step()
        print(k,(time.process_time()-t)/30,sum(p.numel() for p in net.parameters()),cost())
