class Mixed(Frozen):
    @torch.no_grad()
    def observe(self,s,x):
        if x.shape!=(18,) or np.any(x[7:]):raise ValueError('event padding')
        return self.tick(s,torch.tensor(x[:7])[None])
    @torch.no_grad()
    def readout(self,s,q):
        features=fast(s)
        keys=((features-self.mu_k)@self.keys).view(1,3,18)
        values=((features-self.mu_v)@self.values).view(1,3,18)
        h=torch.cat((keys,values),2)
        question=torch.tensor(q).view(1,1,18)
        z,_=self.base(h,question)
        present=self.check(self.base,h,question)
        return torch.cat([z.flatten(),present.flatten()]).numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Mixed({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('w.')})
        for name in ('mu_k','mu_v','keys','values'):setattr(m,name,torch.tensor(f[name]))
        m.base=Update(True)
        m.check=Presence('local')
        for obj in (m.base,m.check):
            obj.load_state_dict({k:torch.tensor(f[k]) for k in obj.state_dict()})
    return m.requires_grad_(False).eval()
