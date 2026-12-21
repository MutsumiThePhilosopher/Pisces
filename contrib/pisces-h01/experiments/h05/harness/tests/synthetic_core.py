"""Infrastructure-only numeric fixture, explicitly NOT a learned model."""
import numpy as np

class Core:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as f: self.w=f['w'].copy()
    def initialize(self,seed=1): return np.zeros(4,dtype=np.float32)
    def observe(self,state,x): return (state+x[:4]).astype(np.float32)
    def advance(self,state,elapsed,ticks):
        for _ in range(ticks): state=(state@self.w).astype(np.float32)
        return state
    def readout(self,state,q): return state+q[:4]
    def feedback(self,state,x): return self.observe(state,x)
    def checkpoint(self,state): return {'h':state.copy()}
    def restore(self,arrays):
        if set(arrays)!={'h'} or arrays['h'].shape!=(4,): raise ValueError('bad shape')
        return arrays['h'].copy()

def load_core(path): return Core(path)
