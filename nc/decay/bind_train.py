from lib import *
from head import Reader,fast
def main():
    w,x=sample(46600000,512)
    x=x[::2,:3]
    m=Frozen(weights(200000))
    before=digest(m)
    with torch.no_grad():
        f=torch.cat([fast(run(m,m.init(len(u)),u)) for u in x.split(32)])
    a=f.double()
    mu=a.mean(0)
    a-=mu
    r=a.square().sum()/len(a)
    labels=2*x[:,:,:6,:6].reshape(len(a),108).double()-1
    proj=a.T@torch.linalg.solve(a@a.T+.1*r*torch.eye(len(a)),labels)
    oof=torch.empty_like(labels)
    for fold in range(4):
        held=torch.arange(len(a))%4==fold
        h=f[~held].double()
        center=h.mean(0)
        h-=center
        lam=.1*h.square().sum()/len(h)
        beta=h.T@torch.linalg.solve(h@h.T+lam*torch.eye(len(h)),labels[~held])
        oof[held]=(f[held].double()-center)@beta
    oof=oof.float()
    print('OOF',((oof>0)==(labels>0)).double().mean().item(),flush=True)
    mu=mu.float();proj=proj.float()
    q=x[:,:,:3,:6].reshape(-1,3,18)
    y=x[:,:,3:6,:6].reshape(-1,3,18)
    np.savez('bind_train.npz',words=w,center=mu.numpy(),proj=proj.numpy())
    for seed in [11,23,47]:
        torch.manual_seed(seed)
        model=Reader()
        opt=torch.optim.Adam(model.parameters(),lr=.005)
        curve=[]
        for step in range(512):
            i=torch.randint(512,(64,))
            j=torch.rand(64,3).argsort(1)
            v=y[i[:,None],j]
            z=model(oof[i],q[i[:,None],j],0,torch.eye(108))
            loss=F.binary_cross_entropy_with_logits(z*5,v)
            opt.zero_grad()
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            curve.append([loss.item(),norm.item(),((z>0)==v).all(2).float().mean().item()])
        np.savez(f'head{seed}.npz',curve=np.array(curve),**{k:v.numpy() for k,v in model.state_dict().items()})
        meter()
    assert digest(m)==before
if __name__=='__main__':main()
