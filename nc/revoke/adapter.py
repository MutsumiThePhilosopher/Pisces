class Revocable(Frozen):
    @torch.no_grad()
    def observe(self,s,x):
        if x.shape!=(18,) or np.any(x[7:]):raise ValueError('event padding')
        return self.tick(s,torch.tensor(x[:7])[None])
    @torch.no_grad()
    def readout(self,s,q):
        f=torch.cat([s[0],s[1].flatten(1)],1)
        slots=((f-self.center)@self.proj).reshape(1,3,37)
        return self.head_r(slots,torch.tensor(q).view(1,1,18)).flatten().numpy()
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Revocable({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('w.')})
        m.center=torch.tensor(f['center'])
        m.proj=torch.tensor(f['proj'])
        m.head_r=Revoke()
        m.head_r.load_state_dict({k:torch.tensor(f[k]) for k in m.head_r.state_dict()})
    return m.requires_grad_(False).eval()
