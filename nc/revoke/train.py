from cases import *
from reader import Revoke
def training():
    w,x=sample(47800000,1024)
    t=x[::2,:3].clone()
    r=np.random.default_rng(47801000)
    kinds=r.permutation(len(t))%8
    for i,kind in enumerate(kinds):
        addr=[0,1,0,1,0,1,2,2][kind]
        t[i,2,:3]=t[i,addr,:3]
        if kind in (0,1,2,3,6):t[i,2,3:6]=0
        if kind in (0,1,6):t[i,2,6,6]=1
        else:
            if kind in (4,5,7):t[i,2,3:6]=x[i*2,4,3:6]
    order=r.random((len(t),3)).argsort(1)
    t=t[torch.arange(len(t))[:,None],order]
    q,_=questions(w,47800000)
    y=torch.zeros(len(t),5,19)
    for j in range(3):
        matched=(q==t[:,None,j,:3,:6].reshape(-1,1,18)).all(-1)
        value=t[:,j,3:6,:6].reshape(-1,18)
        label=torch.cat([value,1-t[:,j,6,6:7]],1)
        y[matched]=label[matched.nonzero()[:,0]]
    target=torch.cat([t[:,:,:6,:6].reshape(-1,3,36),t[:,:,6,6:7]],-1)
    np.savez_compressed(here/'train_inputs.npz',words=w,events=t.numpy(),query=q.numpy(),y=y.numpy(),order=order,kind=kinds)
    return t,q,y,2*target.flatten(1)-1
def ridge(f,y):
    a=f.double()
    mu=a.mean(0)
    a-=mu
    lam=.1*a.square().sum()/len(a)
    return mu,a.T@torch.linalg.solve(a@a.T+lam*torch.eye(len(a)),y.double())
def train():
    t,q,y,target=training()
    for arm in ['visible','masked']:
        events=t.clone()
        if arm=='masked':events[:,:,6,6]=0
        f=extract('pre',events)
        oof=torch.zeros_like(target)
        for fold in range(4):
            held=torch.arange(len(f))%4==fold
            mu,matrix=ridge(f[~held],target[~held])
            oof[held]=((f[held].double()-mu)@matrix).float()
        mu,matrix=ridge(f,target)
        np.savez_compressed(here/f'{arm}.npz',center=mu.float().numpy(),proj=matrix.float().numpy(),oof=oof.numpy())
        h=oof.reshape(-1,3,37)
        print(arm,'oof',((h>0)==(target.reshape_as(h)>0)).float().mean((0,1))[-1].item(),flush=True);meter()
        for seed in (11,23,47):
            m,g=heads(seed)
            torch.manual_seed(seed)
            head=Revoke()
            head.local.load_state_dict(g.local.state_dict())
            head.q.load_state_dict(m.q.state_dict());head.k.load_state_dict(m.k.state_dict())
            head.pos.data.copy_(m.pos)
            opt=torch.optim.Adam(head.parameters(),lr=.005)
            curve=[]
            for step in range(768):
                i=torch.randint(len(t),(64,))
                order=torch.rand(len(i),5).argsort(1)
                label=y[i[:,None],order]
                z=head(h[i],q[i[:,None],order])
                known=label[:,:,18]
                pl=F.binary_cross_entropy_with_logits(z[:,:,18],known)
                vl=(F.binary_cross_entropy_with_logits(5*z[:,:,:18],label[:,:,:18],reduction='none').mean(-1)*known).sum()/known.sum().clamp_min(1)
                opt.zero_grad();(vl+pl).backward()
                norm=nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
                curve.append([vl.item(),pl.item(),norm.item(),*head.pos.detach().tolist()])
            np.savez(here/f'{arm}{seed}.npz',curve=np.array(curve),**{k:v.numpy() for k,v in head.state_dict().items()})
            meter()
if __name__=='__main__':train()
