from pathlib import Path
from evaluator import *
import csv
def net_for(kind,seed):
    if kind=='none':return load('delta','rec',seed)
    m=Bind('delta','rec')
    with np.load(f'aux/{kind}{seed}.npz') as a:m.load_state_dict({n:torch.tensor(a[n]) for n in m.state_dict()})
    return m.requires_grad_(False).eval()
d=np.load('aux/edge.npz')
x=d['x']
q=np.zeros((len(x),4,41),dtype='f')
q[:,:,5]=q[:,:,34]=1
for j,u in enumerate(x):
    addresses=np.where(u[:,9:17].sum(0)>0)[0]
    assert len(addresses)==4
    q[j,np.arange(4),9+addresses]=1
assert np.array_equal(q[::2],q[1::2])
y=np.array([[oracle(u,t) for t in qs] for u,qs in zip(x,q)])
changed=y[::2]!=y[1::2]
out=dict(q=q,y=y)
with open('side.csv','w') as f:
    w=csv.writer(f);w.writerow(['arm','seed','changed','n','both','flip','lost_given_correct'])
    for kind in ['none','value','edge']:
        for seed in seeds:
            net=net_for(kind,seed)
            z=net(net.encode(torch.tensor(x)),torch.tensor(q),4).numpy()
            out[kind+str(seed)]=z
            p=z.argmax(-1)
            ok=p==y
            for check in [True,False]:
                mask=changed==check
                w.writerow([kind,seed,check,mask.sum(),(ok[::2]&ok[1::2])[mask].mean(),(p[::2]!=p[1::2])[mask].mean(),(~ok[1::2])[mask&ok[::2]].mean()])
np.savez_compressed('side.npz',**out)
print(cost())
