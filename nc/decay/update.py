from match import *
class Update(Reader):
    def __init__(self,offset):
        super().__init__()
        self.pos=nn.Parameter(torch.zeros(3),requires_grad=offset)
        self.support=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,slots,q):
        key,val=slots.split(18,dim=-1)
        sim=self.q(2*q-1)@self.k(key).transpose(1,2)/32**.5
        a=(sim+self.pos).softmax(-1)
        return a@val,self.support(sim.sort(-1).values/10).squeeze(-1)
def data(seed,test):
    r=np.random.default_rng([seed,67])
    n=128 if test else 512
    w,x=sample(seed,2*n)
    records=[];orders=[];layouts=[]
    for i in range(2*n):
        index=i%n if test else i
        t=x[2*index,:3]
        u=t.clone()
        first,last=[(0,1),(0,2),(1,2)][i%3]
        fixed=3-first-last
        if test:first,last=[(0,1),(0,2),(1,2)][index%3];fixed=3-first-last
        if i<n:u[first,:3]=u[last,:3]
        # relative to latest, bystander, and remaining earlier key
        keys=u[[last,fixed,first],:3,:6].reshape(3,18)
        easy=x[2*index,3,:3,:6].reshape(18)
        near=keys[0].clone()
        for bit in r.permutation(18):
            near=keys[0].clone();near[bit]=1-near[bit]
            if not (near==t[:,:3,:6].reshape(3,18)).all(-1).any():break
        q=torch.cat([keys,easy[None],near[None]])
        order=r.permutation(5)
        for j in range(2 if test else 1):
            v=u.clone()
            if j:v[[first,last],3:6]=u[[last,first],3:6]
            y=v[[last,fixed,first],3:6,:6].reshape(3,18)
            labels=torch.cat([y,torch.zeros(2,18)])
            # third question duplicates the latest key on conflict, mask it from loss
            records.append((v,q[order],labels[order],torch.tensor([1,1,1,0,0.])[order],torch.tensor([1,1,int(i>=n),1,1.])[order]))
            orders.append(order);layouts.append([first,last])
    a,q,y,p,valid=map(torch.stack,zip(*records))
    f=extract('pre',a)
    with np.load('bind_train.npz') as b:
        slots=((f-torch.tensor(b['center']))@torch.tensor(b['proj'])).reshape(len(a),3,36)
    return slots,q,y,p,valid,np.array(orders),np.array(layouts),w
def train():
    slots,q,y,p,valid,o,l,w=data(46800000,False)
    np.savez_compressed('update_train.npz',words=w,orders=o,layout=l)
    meter()
    for seed in (11,23,47):
        for mode in ('flat','pos'):
            torch.manual_seed(seed)
            m=Update(mode=='pos')
            with np.load(f'head{seed}.npz') as a:
                m.load_state_dict({k:torch.tensor(a[k]) for k in ('q.weight','k.weight')},strict=False)
            opt=torch.optim.Adam(m.parameters(),lr=.005)
            curve=[]
            for _ in range(512):
                ix=torch.randint(len(y),(64,))
                z,h=m(slots[ix],q[ix])
                mask=valid[ix]
                acc=mask*p[ix]
                vl=(F.binary_cross_entropy_with_logits(5*z,y[ix],reduction='none').mean(-1)*acc).sum()/acc.sum()
                pl=(F.binary_cross_entropy_with_logits(h,p[ix],reduction='none')*mask).sum()/mask.sum()
                opt.zero_grad();(vl+pl).backward()
                norm=nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                curve.append([vl.item(),pl.item(),norm.item(),*m.pos.detach().tolist()])
            np.savez(f'{mode}{seed}.npz',curve=np.array(curve),**{k:v.numpy() for k,v in m.state_dict().items()})
            meter()
