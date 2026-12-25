# Standalone P0 entry point, staged after engine.py.
class Bridge:
    def __init__(self,m,w):
        self.m=m
        self.w=w
    def initialize(self,seed=0):
        return (torch.zeros(1,4,D),torch.zeros(1,4,D))
    def checkpoint(self,s):
        return {k:t.detach().numpy().copy() for k,t in zip(('M','h'),s,strict=True)}
    def restore(self,a):
        if set(a)!=set(('M','h')):raise ValueError('fields')
        for t in a.values():
            if t.shape!=(1,4,D) or t.dtype!=np.float32 or not np.isfinite(t).all():raise ValueError('invalid state')
        return tuple(torch.tensor(a[k]) for k in ('M','h'))
    def proj(self,x):
        return F.normalize(torch.tensor(x[:1024])[None]@self.w.T)*8
    @torch.no_grad()
    def observe(self,s,x):
        a,_=s
        t=self.proj(x)
        k=F.normalize(self.m.key(torch.tensor(x[1024:])[None]))
        v=self.m.val(t)
        g=self.m.gate(t).sigmoid()
        b=a+k[:,:,None]*((v-(k[:,None]@a).squeeze(1))*g)[:,None]
        return b,b.clone()
    feedback=observe
    @torch.no_grad()
    def advance(self,s,elapsed,ticks):
        return (s[0],self.m.advance(s[1],ticks,elapsed)) if self.m.phase=='idle' else s
    @torch.no_grad()
    def readout(self,s,q):
        h=self.m.combine(s[1],self.proj(q)[:,None])
        if self.m.phase=='query':h=self.m.advance(h,4,4)
        return self.m.read(h).flatten().numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Local('rec','query' if f['query'].item() else 'idle')
        m.load_state_dict({k:torch.tensor(f[k]) for k in m.state_dict()})
        return Bridge(m.eval().requires_grad_(False),torch.tensor(f['w']))
