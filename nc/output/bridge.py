class Bridge:
    def __init__(self,m):self.m=m
    def initialize(self,seed=0):return torch.zeros(1,128)
    def checkpoint(self,s):return {'h':s.numpy().copy()}
    def restore(self,a):
        s=a['h']
        assert set(a)=={'h'} and s.shape==(1,128) and s.dtype==np.float32 and np.isfinite(s).all()
        return torch.tensor(s)
    def observe(self,s,x):
        assert not np.any(x[66:])
        return self.m.observe(s,torch.tensor(x[:66])[None])
    feedback=observe
    def advance(self,s,elapsed,ticks):
        return self.m.advance(s,ticks) if self.m.kind=='recidle' else s
    def readout(self,s,q):
        h=self.m.combine(s,torch.tensor(q).reshape(1,1,322))
        if self.m.kind=='rec':h=self.m.advance(h,4)
        return self.m.read(h).flatten().numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as a:
        m=Predict('recidle' if int(a['idle']) else 'rec')
        m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
    return Bridge(m.eval().requires_grad_(False))
