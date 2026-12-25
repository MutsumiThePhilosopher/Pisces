# Appended to model.py when staging the trusted worker.
import numpy as np
class EventCore:
    def __init__(self,net):self.net=net
    def initialize(self,seed=0):return torch.zeros(1,16,16)
    def checkpoint(self,state):return {'M':state.detach().numpy().copy()}
    def restore(self,d):
        if set(d)!={'M'} or d['M'].dtype!=np.float32 or d['M'].shape!=(1,16,16) or not np.isfinite(d['M']).all():raise ValueError('state')
        return torch.tensor(d['M'])
    def observe(self,s,x):
        k,v,g=self.net.writer(torch.tensor(x)[None]).split((16,16,1),-1)
        k=F.normalize(k)
        return s+k.unsqueeze(-1)*((v.tanh()-(k[:,None]@s).squeeze(1))*g.sigmoid()).unsqueeze(1)
    feedback=observe
    def advance(self,s,elapsed,ticks):return s
    def readout(self,s,q):
        return self.net(s,torch.tensor(q)[None,None],4).detach().numpy().flatten()
def load_core(path):
    net=Bind('delta','rec')
    with np.load(path) as d:net.load_state_dict({n:torch.tensor(d[n]) for n in net.state_dict()})
    return EventCore(net.requires_grad_(False).eval())
