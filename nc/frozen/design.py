import sys
sys.path.append('..')
from data import features,target
from paired import replay
import numpy as np
import torch

def sample(r,b):
    n=int(r.choice([2,4,4,8]))
    length=int(r.choice([4,8])) if n<=4 else 8
    keys=r.random((b,16)).argsort(1)
    idx=np.column_stack([keys[:,:n],np.take_along_axis(keys,r.integers(n,size=(b,length-n)),axis=1)])
    val=r.integers(4,size=idx.shape)
    val[r.random(idx.shape)<.13]=4
    return idx,val

def ask(r,i,v):
    present=np.zeros((len(i),16),bool)
    present[np.arange(len(i))[:,None],i]=True
    # Ask about written positions and a missing position. No value-based selection.
    ranks=r.random(present.shape)+2*present
    q=np.column_stack([ranks.argsort(1)[:,-3:],ranks.argmin(1)])
    q=np.take_along_axis(q,r.random(q.shape).argsort(1),1)
    y=target(i,v).gather(1,torch.tensor(q))
    return features(q),y
