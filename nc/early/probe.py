from pathlib import Path
import sys,os
out=Path.cwd()
os.chdir('../decay')
sys.path.insert(0,'.')
from lib import *
os.chdir(out)
cuts=(0,1,2,3,5,8)
def signals(seed,n):
    w,x=sample(seed,n)
    m=Frozen(weights(200000))
    features={d:{k:[] for k in FIELDS} for d in cuts}
    for u in x[:,:10].split(32):
        s=m.init(len(u))
        for i in range(10):
            s=run(m,s,u[:,i:i+1])
            if i-1 in cuts:
                for k,v in zip(FIELDS,s):features[i-1][k].append(v.flatten(1).numpy().copy())
    return w,x[:,:2,3:6,:6].reshape(-1,36).numpy(),features
def design(d,f):
    v={k:np.concatenate(f[d][k]).astype('d') for k in FIELDS}
    v['all']=np.column_stack(list(v.values()))
    return v
def center(a,ref):
    if (ref==ref[:1]).all():return np.zeros_like(a)
    u=ref.mean(0)
    scale=np.sqrt(np.square(ref-u).sum()/len(ref))
    if scale<1e-12:return np.zeros_like(a)
    return (a-u)/scale
def h(a):
    return np.frombuffer(hashlib.sha256(a.tobytes()).digest(),dtype='u1')
def train():
    w,y,f=signals(47200000,128)
    rhs=np.column_stack([2*y-1,2*np.roll(y,2,axis=0)-1])
    res=dict(words=w)
    for d in cuts:
        for k,x in design(d,f).items():
            a=center(x,x)
            beta=np.linalg.solve(a@a.T+.1*np.eye(len(a)),rhs)
            tag=k+str(d)
            res[tag]=beta
            res[tag+'hash']=h(x)
    np.savez_compressed('fit.npz',**res)
    meter()
if __name__=='__main__':train()
