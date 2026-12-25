class Candidate(Frozen):
    @torch.no_grad()
    def observe(self,s,x):
        if x.shape!=(18,) or np.any(x[7:]):raise ValueError('event padding')
        return self.tick(s,torch.tensor(x[:7])[None])
    @torch.no_grad()
    def readout(self,s,q):
        slots=((fast(s)-self.center)@self.proj).reshape(1,3,36)
        question=torch.tensor(q).view(1,1,18)
        z,_=self.base(slots,question)
        logit=self.check(self.base,slots,question)
        return torch.cat([z.flatten(),logit.flatten()]).numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Candidate({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('w.')})
        m.center=torch.tensor(f['center'])
        m.proj=torch.tensor(f['proj'])
        m.base=Update(True)
        m.check=Presence('local')
        for obj in (m.base,m.check):
            obj.load_state_dict({k:torch.tensor(f[k]) for k in obj.state_dict()})
    return m.requires_grad_(False).eval()
