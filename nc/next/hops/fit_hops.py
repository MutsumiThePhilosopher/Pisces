from base import *
def fit(m,q,y,phase,kind,seed,mixed):
    r=np.random.default_rng(seed+40)
    t=np.random.default_rng(seed+590)
    torch.manual_seed(seed)
    net=Think(phase,kind)
    opt=torch.optim.Adam(net.parameters(),.003)
    curve=[]
    for _ in range(768):
        ix=r.integers(len(m),size=64)
        hops=r.integers(2,size=(64,4))*mixed
        idx=ix[:,None],hops,np.arange(4)[None,:]
        ticks=int(t.choice([0,1,4,8,16])) if kind=='rec' else 4 if kind=='ff' else 0
        z=net(m[ix],q[idx],ticks)
        loss=F.cross_entropy(z.transpose(1,2),y[idx],reduction='none')
        opt.zero_grad();loss.mean().backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        curve.append([ticks,g.item(),*loss.detach().mean(1).tolist()])
    np.savez_compressed(f'weights/{seed}_{mixed}_{phase}_{kind}.npz',curves=np.array(curve,dtype='f'),**{n:p.numpy() for n,p in net.state_dict().items()})
    print(seed,mixed,phase,kind,np.mean(curve[-1][2:]),usage(),flush=True)
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    worlds=examples(12000000,4096,'train')
    for seed in seeds:
        m=encode(source(seed),worlds)
        q,y=questions(worlds,40451000)
        for mixed in (0,1):
            for phase in ('query','idle'):
                for kind in (['shallow','rec','ff'] if phase=='query' else ['rec','ff']):
                    fit(m,q,y,phase,kind,seed,mixed)
