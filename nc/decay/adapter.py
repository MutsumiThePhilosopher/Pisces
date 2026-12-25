# Staged after frozen/core.py
class Native(Frozen):
    @torch.no_grad()
    def observe(self,s,x):
        if x.shape!=(18,) or np.any(x[7:]):raise ValueError('event padding')
        return self.tick(s,torch.tensor(x[:7])[None])
    @torch.no_grad()
    def readout(self,s,q):
        one=torch.ones(1,7)
        h=self.tick(s,one)
        for a in torch.tensor(q).reshape(3,6):h=self.tick(h,F.pad(a[None],(0,1)))
        h=self.tick(h,one)
        out=[]
        for _ in range(3):
            h=self.tick(h,torch.zeros(1,7))
            out.append(self.linear('output_proj',h[-1]))
        return torch.cat(out,1).flatten().numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Native({k:torch.tensor(f[k]) for k in f})
    return m.requires_grad_(False).eval()
