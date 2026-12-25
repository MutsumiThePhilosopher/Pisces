"""Evaluator only. Model imports neither this module nor data."""
from data import *
def make(seed,reset,b=512):
    r=np.random.default_rng(seed)
    corners=[]; histories=[]; values=[]; changes=[]
    for _ in range(b):
        a,c=r.permutation(4)[:2]
        u,w=r.permutation(4)[:2]
        h=np.array([4*a+u,4*c+w,4*a+w,4*c+u])
        bg=np.setdiff1d(np.arange(16),h)
        i=r.choice(bg,32)
        if reset:i[:16]=r.permutation(16)
        v=r.integers(4,size=32)
        pos=np.sort(r.choice(np.arange(16,28),2,replace=False))
        v[pos]=4 if reset else v[pos[0]]
        corners.append(h)
        changes.append(pos)
        for side in range(2):
            j=i.copy()
            j[pos]=h[2*side:2*side+2]
            histories.append(j)
            values.append(v.copy())
    i,v=np.array(histories),np.array(values)
    for x in (i//4,i%4,v):
        assert np.array_equal(np.sort(x[0::2]),np.sort(x[1::2]))
    return i,v,np.array(corners),np.array(changes)
def replay(i,v):
    mask=i[:,:,None]==np.arange(16)
    j=mask.shape[1]-1-mask[:,::-1].argmax(1)
    return np.where(mask.any(1),v[np.arange(len(i))[:,None],j],4)
