from worlds import *
from copy import deepcopy
def duplicate(net,k):
    if k in ('U','V'):
        net.read='ff'
        net.nexts=nn.ModuleList([deepcopy(net.nexts[0]) for _ in range(4 if k=='U' else 16)])
        assert len({a.address.weight.data_ptr() for a in net.nexts})==len(net.nexts)
    return net
def trainset():
    xs=[];qs=[];ys=[];links=[]
    for j in range(4096):
        h,t=data.history(12000000+j,'train','relation',18)
        x=np.stack(h.events)
        xs.append(x)
        rows=[data.score_query(data.VisibleHistory(h.world,h.source,f,h.events,h.text),t,40451000+4*j+p) for f in ('relation','twohop') for p in range(4)]
        q=np.stack([a.query for a in rows]).reshape(2,4,41)
        y=np.array([a.expected for a in rows]).reshape(2,4)
        order=q[0,:,9:17].argmax(1)
        gold=targets(x,order)
        assert np.array_equal(y,gold[:,3:].T) and np.array_equal(order,q[1,:,9:17].argmax(1))
        qs.append(q);ys.append(y);links.append(gold[:,1:3])
    return [torch.tensor(np.stack(a)) for a in [xs,qs,ys,links]]

def fit(k,seed,x,q,y,links):
    r=np.random.default_rng(seed+40)
    clock=np.random.default_rng(seed+590)
    net=network('h',seed)
    head=nn.ModuleList([nn.Sequential(nn.Linear(297,96),nn.Tanh(),nn.Linear(96,8)) for _ in range(2)])
    ref=deepcopy(net)
    duplicate(net,k)
    with torch.no_grad():
        test=net.encode(x[:4])
        assert torch.equal(ref(test,q[:4,0],4),net(test,q[:4,0],4))
        print(k,seed,'initial',hashlib.sha256(b''.join(t.numpy().tobytes() for t in list(ref.state_dict().values())+list(head.state_dict().values()))).hexdigest(),flush=True)
    params=list(net.parameters())+list(head.parameters())
    opt=torch.optim.Adam(params,.003)
    def gradients(loss):
        gs=torch.autograd.grad(loss,list(net.parameters()),retain_graph=True,allow_unused=True)
        return [sum((g.square().sum().item() if g is not None else 0) for g in sub)**.5 for sub in [gs[:4],gs[4:]]]
    records=[]
    a=time.process_time()
    for step in range(1536):
        ids=r.integers(len(x),size=32)
        hops=r.integers(2,size=(32,4))
        idx=ids[:,None],hops,np.arange(4)[None]
        obs=x[ids].requires_grad_()
        m=net.encode(obs)
        query=q[idx]
        n=4 if k in ('T','U') else 0 if k=='Z' else int(clock.choice([0,1,4,8,16]))
        h=net.first(m,net.start(query))
        h1=net.advance(m,h,1) if n else None
        end=net.advance(m,h1,n-1,1) if n else h
        pred=net.head(end)
        main=F.cross_entropy(pred.transpose(1,2),y[idx],reduction='none')
        if k=='stop':
            h=net.first(m.detach(),net.start(query))
            h1=net.advance(m.detach(),h,1) if n else None
        extra=[]
        for d,s in enumerate([h,h1]):
            if s is None:continue
            u=m.flatten(1)[:,None].expand(-1,4,-1) if k.startswith('mem') else F.pad(s,(0,208))
            z=head[d](torch.cat([u,query],-1))
            extra.append(F.cross_entropy(z.transpose(1,2),links[ids,:,d],reduction='none'))
        aux=torch.stack(extra).mean(0)
        loss=main.mean()
        term=.5*aux.mean()
        grads=gradients(loss)+gradients(term) if step%32==0 else [-1]*4
        opt.zero_grad()
        (loss if k=='plain' else loss+term).backward()
        g=nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        opt.step()
        records.append([n,g.item(),obs.grad[:,0].norm().item(),*grads,*main.detach().mean(1).tolist(),*aux.detach().mean(1).tolist()])
        if step%512==511:print(k,seed,step+1,loss.item(),term.item(),usage(),flush=True)
    np.savez_compressed(f'fixed/{k}{seed}.npz',curve=np.array(records,'f'),seconds=time.process_time()-a,**{n:p.numpy() for n,p in net.state_dict().items()},**{'aux.'+n:p.numpy() for n,p in head.state_dict().items()})
if __name__=='__main__':
    Path('fixed').mkdir(exist_ok=True)
    d=trainset()
    for k in sys.argv[1:]:
        for s in SEEDS:fit(k,s,*d)
    print(usage())
