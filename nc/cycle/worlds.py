"""Evaluator and training data only. No runtime imports this file."""
from base import *
import itertools
def replay(x):
    val={};edges={}
    for a in x:
        s=int(a[9:17].argmax())
        if a[1]:edges[s]=int(a[17:25].argmax())
        elif a[0] or a[8]:val[s]=int(a[25:29].argmax())
        else:raise ValueError('not relation')
    return val,edges
def targets(x,order):
    v,e=replay(x)
    return np.array([[v[s],e[s],e[e[s]],v[e[s]],v[e[e[s]]]] for s in order])
def queries(order):
    q=np.zeros((len(order),4,41),'f')
    q[:,:,5]=q[:,:,34]=1
    q[:,:,9:17]=np.eye(8)[order]
    return q
def cycle(rows):
    e=replay(rows[:8])[1]
    assert len(e)==4 and len(set(e.values()))==4
    s=min(e);a=s;seen=set()
    for _ in range(4):seen.add(a);a=e[a]
    assert a==s and len(seen)==4
    return e
def alternative(x,r):
    e=cycle(x)
    src=sorted(e)
    choices=[]
    for perm in itertools.permutations(src[1:]):
        order=(src[0],)+perm
        new=dict(zip(order,order[1:]+order[:1]))
        if all(new[new[i]]!=e[e[i]] for i in src):choices.append(new)
    assert len(choices)==4
    new=choices[r.integers(4)]
    y=x.copy()
    for a in y[4:8]:
        assert a[1]==1
        a[17:25]=np.eye(8)[new[a[9:17].argmax()]]
    assert cycle(y)==new
    assert np.array_equal(x.sum(0),y.sum(0))
    assert np.array_equal(x[8:],y[8:]) and np.array_equal(x[:,:17],y[:,:17]) and np.array_equal(x[:,25:],y[:,25:])
    return y
def paired(seed,n=512,length=18):
    r=np.random.default_rng([seed,8801])
    xs=[];orders=[];labels=[]
    for i in range(n):
        h,t=data.history(seed+i,'test','relation',length)
        x=np.stack(h.events);y=alternative(x,r)
        order=r.permutation(sorted(cycle(x)))
        names={data.bucket(a):a for a in t.names}
        baseline=targets(x,order)
        for j,s in enumerate(order):
            first=t.links[names[s]];second=t.links[first]
            assert baseline[j].tolist()==[t.states[names[s]],data.bucket(first),data.bucket(second),t.states[first],t.states[second]]
        xs.extend([x,y]);orders.extend([order,order]);labels.extend([baseline,targets(y,order)])
    return np.stack(xs),np.stack(orders),np.stack(labels)
def digest_rows(x):return {hashlib.sha256(a.tobytes()).digest() for a in x}
