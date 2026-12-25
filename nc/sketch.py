import numpy as np
class Sketch:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:self.codes=z['codes']
    def initialize(self,seed=0):return np.zeros((6,512),'f')
    def observe(self,s,x):return s+x[:6,None]*x[None,6:]
    def advance(self,s,e,t):return s
    def readout(self,s,q):return self.codes@(s@q[6:])
    def checkpoint(self,s):return {'m':s.copy()}
    def restore(self,a):
        m=a['m']
        if set(a)!={'m'} or m.shape!=(6,512) or m.dtype!=np.float32 or not np.isfinite(m).all():raise ValueError
        return m.copy()
def load_core(path):return Sketch(path)
