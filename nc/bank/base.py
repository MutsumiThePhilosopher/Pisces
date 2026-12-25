import sys,os,time
from pathlib import Path
root=Path.cwd()
os.chdir('../decay')
sys.path.insert(0,'.')
from lib import *
os.chdir(root)
def worlds(seed,n):
    w,x=sample(seed,n)
    x=x[:,:10].repeat_interleave(2,dim=0).clone()
    for j in [3,8]:
        x[1::2,j:j+2,3:6]=x[::2,j:j+2,3:6].flip(1)
    assert torch.equal(x[::2,:3],x[1::2,:3])
    assert torch.equal(x[0::4,2:],x[2::4,2:])
    return w,x
def advance(m,s,x,lock):
    for row in x.flatten(1,-2).unbind(1):s=m.tick(s,row,lock=lock)
    return s
if __name__=='__main__':
    m=Frozen(weights(200000))
    w,x=worlds(47300000,8)
    s=run(m,m.init(32),x[:,:2])
    for flag in [False,True]:
        t=time.process_time()
        h=advance(m,s,x[:,2:],flag)
        assert torch.equal(h[2],s[2])==flag
        print(flag,time.process_time()-t)
    meter()
