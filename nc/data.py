import torch
import numpy as np
def features(i,v=None):
    a=np.eye(4,dtype='f')
    return torch.from_numpy(np.concatenate((a[i//4],a[i%4],np.zeros((*i.shape,5),'f') if v is None else np.eye(5,dtype='f')[v]),-1))
def target(i,v):
    y=np.full((len(i),16),4)
    for j in range(i.shape[1]): y[np.arange(len(i)),i[:,j]]=v[:,j]
    return torch.tensor(y)
def history(r,b):
    l=int(r.choice([8,16,24,32]))
    i=r.integers(16,size=(b,l))
    v=r.integers(5,size=i.shape)
    return i,v
def queries(b):
    return features(np.tile(np.arange(16),(b,1)))
