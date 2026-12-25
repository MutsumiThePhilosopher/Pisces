"""Frozen alternate update. No access to problem IDs or future queries."""
import torch
from neural import Model, load_core
class Unit(Model):
    def encode(self,x,s=None,off=False):
        if s is None:s=x.new_zeros(x.size(0),128)
        if off:return s
        m=s.reshape(-1,16,8)
        for k,v in zip(self.key(x).unbind(1),self.value(x).tanh().unbind(1)):
            m=m+k[:,:,None]*(v-(k[:,None]@m).squeeze(1))[:,None]
        return m.flatten(1)
def load_unit(path):
    src=load_core(path)
    assert src.k=='delta'
    model=Unit('delta')
    model.load_state_dict(src.state_dict())
    return model.eval().requires_grad_(False)
