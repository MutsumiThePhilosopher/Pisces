class Bound(Frozen):
    @torch.no_grad()
    def observe(self,s,x):
        if x.shape!=(18,) or np.any(x[7:]):raise ValueError('event padding')
        return self.tick(s,torch.tensor(x[:7])[None])
    @torch.no_grad()
    def readout(self,s,q):
        return self.reader(fast(s),torch.tensor(q).view(1,1,18),self.center,self.proj).flatten().numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Bound({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('w.')})
        m.center=torch.tensor(f['center'])
        m.proj=torch.tensor(f['proj'])
        m.reader=Reader()
        m.reader.load_state_dict({k:torch.tensor(f[k]) for k in m.reader.state_dict()})
    return m.requires_grad_(False).eval()
