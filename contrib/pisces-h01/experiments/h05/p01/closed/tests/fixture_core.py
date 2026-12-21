"""Infrastructure-only deterministic fixture, not a learned model."""
import numpy as np
class Core:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:self.w=f['w'].copy()
    def initialize(self,seed=0):return {'h':np.zeros(4,np.float32)}
    def observe(self,state,x):return {'h':(state['h']+x).astype(np.float32)}
    def feedback(self,state,x):return self.observe(state,x)
    def advance(self,state,elapsed,ticks):
        h=state['h'].copy()
        for _ in range(ticks):h=h@self.w
        return {'h':h.astype(np.float32)}
    def begin_query(self,state,q):
        return {'persistent':state,'q':q.copy(),'r':(state['h']+q).astype(np.float32)}
    def think(self,work,ticks):
        r=work['r']
        for _ in range(ticks):r=r@self.w+work['q']
        return {'persistent':work['persistent'],'q':work['q'],'r':r.astype(np.float32)}
    def readout(self,work):return work['r'].copy()
    def checkpoint(self,state):return {'h':state['h'].copy()}
    def restore(self,arrays):
        if set(arrays)!={'h'} or arrays['h'].shape!=(4,) or arrays['h'].dtype!=np.float32:raise ValueError("bad schema")
        return {'h':arrays['h'].copy()}
    def export_query_state(self,work):return {'p_h':work['persistent']['h'].copy(),'q':work['q'].copy(),'r':work['r'].copy()}
def load_core(path):return Core(path)
