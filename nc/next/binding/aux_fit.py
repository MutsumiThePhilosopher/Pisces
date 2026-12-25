from evaluator import *
def run(kind,read,seed,x,q,y,task,sub,truth):
    r=np.random.default_rng(seed+40)
    t=np.random.default_rng(seed+590)
    torch.manual_seed(seed)
    net=Bind(kind,read)
    aux=nn.Sequential(nn.Linear(264,128),nn.Tanh(),nn.Linear(128,12))
    params=list(net.parameters())+list(aux.parameters())
    opt=torch.optim.Adam(params,.003)
    def norm(loss):
        gs=torch.autograd.grad(loss,list(net.writer.parameters()),retain_graph=True)
        return sum(a.square().sum() for a in gs).sqrt().item()
    rows=[]
    for j in range(1536):
        ids=r.integers(len(x),size=32)
        hops=r.integers(2,size=(32,4))
        idx=ids[:,None],hops,np.arange(4)[None]
        a=x[ids].requires_grad_()
        m=net.encode(a)
        ticks=int(t.choice([0,1,4,8,16])) if read=='rec' else 4
        z=net(m,q[idx],ticks)
        loss=F.cross_entropy(z.transpose(1,2),y[idx],reduction='none')
        u=aux(torch.cat([m.flatten(1)[:,None].expand(-1,4,-1),sub[ids]],-1))
        pred=u[:,:,4:] if task=='edge' else u[:,:,:4]
        extra=F.cross_entropy(pred.transpose(1,2),truth[ids],reduction='none').mean(1)
        primary=loss.mean()
        add=extra.mean()*.5
        norms=[norm(primary),norm(add)] if j%32==0 else [-1.,-1.]
        opt.zero_grad()
        (primary if task=='none' else primary+add).backward()
        g=nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        opt.step()
        rows.append([ticks,g.item(),a.grad[:,0].norm().item(),*norms,*extra.detach().tolist(),*loss.detach().mean(1).tolist()])
        if j%512==511:print(task,read,seed,j+1,np.mean(rows[-1][3:]),cost(),flush=True)
    if task=='none':
        ref=load('delta','rec',seed)
        assert all(torch.equal(p,b) for p,b in zip(net.parameters(),ref.parameters()))
        print('no aux exact replay',seed,flush=True)
    else:
        np.savez_compressed(f'aux/{task}{seed}.npz',curve=np.array(rows,dtype='f'),**{n:p.numpy() for n,p in net.state_dict().items()},**{'aux.'+n:p.numpy() for n,p in aux.state_dict().items()})
if __name__=='__main__':
    worlds,x=make(4096,12000000,'train')
    q,y=questions(worlds,40451000)
    keys=[];values=[];edges=[]
    for (h,t),a in zip(worlds,x.numpy()):
        v,e,*_=replay(a)
        order=[data.bucket(n) for n in t.names]
        keys.append(order);values.append([v[i] for i in order]);edges.append([e[i] for i in order])
        assert values[-1]==[t.states[n] for n in t.names] and edges[-1]==[data.bucket(t.links[n]) for n in t.names]
    sub=F.one_hot(torch.tensor(keys),8).float()
    for task in sys.argv[1:]:
        for seed in ((11,) if task=='none' else seeds):
            run('delta','rec',seed,x,q,y,task,sub,torch.tensor(edges if task=='edge' else values))
    print(cost())
