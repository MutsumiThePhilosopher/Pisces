from update import *
class Presence(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.gate=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,1))
        self.local=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self,base,slots,q):
        keys=slots[:,:,:18]
        if self.mode=='local':
            a,b=torch.broadcast_tensors(keys[:,None],2*q[:,:,None]-1)
            val=self.local(torch.stack([a,b],-1)).squeeze(-1).sum(-1)
        else:
            val=(base.q(2*q-1)@base.k(keys).transpose(1,2))/(10*32**.5)
        return self.gate(val.sort(-1).values).squeeze(-1)
def previous(seed):
    m=Update(True)
    with np.load(f'pos{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
    return m.eval().requires_grad_(False)
def setup(seed,test):
    slots,q,y,p,v,o,l,w=data(seed,test)
    ix=torch.arange(len(q))[:,None]
    keys=q[ix,o.argsort(1)]
    valid=v[ix,o.argsort(1)][:,:3]
    near=(keys[:,:3,None,:]-torch.eye(18)).abs()
    mask=~(near[:,:,:,None,:]==keys[:,None,None,:3,:]).all(-1).any(-1)
    assert mask.any(-1).all()
    return slots,keys,valid,near,mask,y[ix,o.argsort(1)],l,w
def fit():
    slots,q,v,near,mask,y,l,w=setup(46800000,False)
    assert np.array_equal(w,np.load('update_train.npz')['words'])
    meter()
    for seed in (11,23,47):
        base=previous(seed)
        for mode in ('sorted','local'):
            torch.manual_seed(seed)
            m=Presence(mode)
            opt=torch.optim.Adam(m.parameters(),lr=.005)
            curve=[]
            for _ in range(512):
                ix=torch.randint(len(q),(64,))
                sel=torch.multinomial(mask[ix].float().reshape(-1,18),1).reshape(64,3)
                alt=near[ix[:,None],torch.arange(3),sel]
                tasks=torch.cat([q[ix,:3],alt,q[ix,3:4]],1)
                use=torch.cat([v[ix],v[ix],torch.ones(64,1)],1)
                truth=torch.zeros_like(use);truth[:,:3]=1
                z=m(base,slots[ix],tasks)
                loss=(F.binary_cross_entropy_with_logits(z,truth,reduction='none')*use).sum()/use.sum()
                opt.zero_grad();loss.backward()
                norm=nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                curve.append([loss.item(),norm.item()])
            np.savez(f'{mode}{seed}.npz',curve=np.array(curve),**{k:v.numpy() for k,v in m.state_dict().items()})
            meter()
