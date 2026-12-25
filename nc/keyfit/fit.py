from pathlib import Path
import sys,os
out=Path.cwd()
os.chdir('../decay')
sys.path.insert(0,'.')
from support import *
def prepare(seed,n,pairs):
    w,x=sample(seed,n)
    r=np.random.default_rng([seed,710])
    layout=np.array([(0,1),(0,2),(1,2)])[r.permutation(n)%3]
    for i,(a,b) in enumerate(layout):
        if pairs or i%2==0:x[2*i:2*i+2,a,:3]=x[2*i:2*i+2,b,:3]
        x[2*i+1,:3]=x[2*i,:3]
        x[2*i+1,[a,b],3:6]=x[2*i,[b,a],3:6]
    if not pairs:return w,x[::2],layout
    return w,x,layout.repeat(2,0)
def ridge(f,y):
    a=f.double()
    mu=a.mean(0)
    a-=mu
    r=a.square().sum()/len(a)
    proj=a.T@torch.linalg.solve(a@a.T+.1*r*torch.eye(len(a)),y.double())
    return mu.float().numpy(),proj.float().numpy()
def fit():
    w,x,l=prepare(46900000,1024,False)
    sample_keys=sample(46900000,1024)[1][::2,:3,:3]
    # Randomize independently within balanced groups
    assignment=np.tile([0,0,1,1,2,2,4,4],128)
    r=np.random.default_rng(47000000)
    for j in [0,1]:assignment[j::2]=r.permutation(assignment[j::2])
    for p in [0,1,2,4]:
        for j in [0,1]:
            inds=np.flatnonzero((assignment==p)&(np.arange(1024)%2==j))
            assert len(inds)==128
            l[inds]=np.array([(0,1),(0,2),(1,2)])[r.permutation(128)%3]
            x[inds,:3,:3]=sample_keys[inds]
            if j==0:
                for i in inds:
                    a,b=l[i]
                    x[i,a,:3]=x[i,b,:3]
    y=2*x[:,:3,:6,:6].reshape(-1,108)-1
    feat=extract('pre',x[:,:3])
    raw=dict(words=w,layout=l,prefix=assignment)
    raw['control_mu'],raw['control_proj']=ridge(feat,y)
    meter()
    for p in [1,2,4]:
        ix=assignment==p
        feat[ix]=extract('pre',torch.cat([x[ix,3:3+p],x[ix,:3]],1))
        meter()
    raw['mixed_mu'],raw['mixed_proj']=ridge(feat,y)
    np.savez_compressed(out/'fit.npz',**raw)
    meter()
if __name__=='__main__':fit()
