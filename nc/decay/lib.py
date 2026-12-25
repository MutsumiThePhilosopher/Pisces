import sys,csv
sys.path.insert(0,'../frozen')
from common import *
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def sample(seed,n):
    r=np.random.default_rng(seed)
    words=np.stack([r.choice(2**18,70,replace=False)[:68] for _ in range(n)])
    x=np.zeros((2*n,34,9,7),'f')
    x[:,:,:6,:6]=((words[:,:,None]>>np.arange(18))&1).astype('f').reshape(n,34,6,6).repeat(2,0)
    x[1::2,:2,3:6]=x[::2,1::-1,3:6]
    return words,torch.from_numpy(x)
def run(m,s,x):
    for a in x.flatten(1,-2).unbind(1):s=m.tick(s,a)
    return s
def ask(m,s,q):
    h=m.tick(s,torch.ones(len(q),7))
    h=tuple(t.repeat_interleave(2,0) for t in h)
    h=run(m,h,q.reshape(-1,3,7))
    h=m.tick(h,torch.ones(len(q)*2,7))
    z=[]
    for _ in range(3):
        h=m.tick(h,torch.zeros(len(q)*2,7))
        z.append(m.linear('output_proj',h[-1]))
    return torch.stack(z,1).reshape(len(q),2,18).numpy()
def score(z,x):
    y=x[:,:2,3:6,:6].reshape(len(x),2,18).numpy()
    ok=(z>0)==y
    a=ok.all(-1)
    return dict(exact=a.mean(),both=(a[::2]&a[1::2]).mean(),bit=ok.mean(),first=a[:,0].mean(),donor=((z>0)==y[np.arange(len(y))^1]).all(-1).mean())
def meter():
    print(json.dumps(cost()),flush=True)
if __name__=='__main__':
    m=Frozen(weights(200000))
    _,x=sample(46200000,16)
    t=time.process_time()
    s=run(m,m.init(32),x[:,:2])
    z=ask(m,s,x[:,:2,:3])
    print(time.process_time()-t,score(z,x))
    np.testing.assert_allclose(z,np.load('../cycle/pad.npz')['pre_clean'].reshape(z.shape),atol=1e-5)
    meter()
