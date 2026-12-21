"""Thin fixed-weight inference bridge for root's NumPy Matrix.
All writes and logits use exact training model methods; no evaluator, solver or ID cache.
"""
from __future__ import annotations
import numpy as np
from matrix import Matrix
from p01_schema import EVENT_DIM,QUERY_DIM,NCLASS

class Adapter:
    def __init__(self,weights):self.model=weights
    def initialize(self,seed=0):return {'M':self.model.initial(1)}
    def observe(self,state,x):
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=(EVENT_DIM,):raise ValueError('event shape')
        z,_=self.model.encode(x[None,None,:],initial=state['M'])
        return {'M':z}
    def feedback(self,state,x):return self.observe(state,x)
    def advance(self,state,elapsed_active_time,tick_budget):
        # Shallow reference has no learned idle dynamics: identity, no fabricated tick benefit.
        return {'M':state['M'].copy()}
    def begin_query(self,state,q):
        q=np.asarray(q,dtype=np.float32)
        if q.shape!=(QUERY_DIM,):raise ValueError('query shape')
        return {'persistent':state,'q':q.copy()}
    def think(self,work,tick_budget):
        # No deliberative computation in this baseline.
        return work
    def readout(self,work):return self.model.read(work['persistent']['M'],work['q'][None,None,:])[0,0]
    def checkpoint(self,state):return {'M':state['M'].copy()}
    def restore(self,arrays):
        if set(arrays)!={'M'} or arrays['M'].shape!=(1,self.model.K,self.model.V) or arrays['M'].dtype!=np.float32 or not np.isfinite(arrays['M']).all():raise ValueError('matrix schema')
        return {'M':arrays['M'].copy()}
    def export_query_state(self,work):return {'p_M':work['persistent']['M'].copy(),'q':work['q'].copy()}

def load_core(path):
    # Restore only slow weights. Do not instantiate optimizer moments in inference object.
    with np.load(path,allow_pickle=False) as archive:
        if set(archive.files)!={'ke','qe','ve','ge','gb','head','bias'}:raise ValueError('matrix weight keys')
        weights={k:archive[k].copy() for k in archive.files}
    if weights['ke'].ndim!=2 or weights['ve'].ndim!=2:raise ValueError('matrix shape')
    k=weights['ke'].shape[1];v=weights['ve'].shape[1]
    if not 4<=k<=256 or not 4<=v<=256:raise ValueError('matrix dimensions')
    expected={'ke':(EVENT_DIM,k),'qe':(QUERY_DIM,k),'ve':(EVENT_DIM,v),'ge':(EVENT_DIM,1),'gb':(1,), 'head':(v,NCLASS),'bias':(NCLASS,)}
    if any(weights[name].shape!=shape or weights[name].dtype!=np.float32 or not np.all(np.isfinite(weights[name])) for name,shape in expected.items()):raise ValueError('invalid weights')
    model=Matrix.__new__(Matrix);model.K=k;model.V=v;model.p=weights
    return Adapter(model)
