from score import save
from evaluate import *
def examples():
    x=[];qs=[];ys=[]
    for i in range(1024):
        h,t=data.history(35600000+i,'train','relation',18)
        a=np.stack(h.events)
        order=[data.bucket(n) for n in t.names]
        x.append(a);qs.append(order);ys.append(targets(a,order))
    with np.load('baseline.npz') as d:
        assert not digest_rows(x).intersection(digest_rows(d['x']))
        xt=np.concatenate([x,d['x']])
        qt=np.concatenate([qs,d['order']])
        yt=np.concatenate([ys,d['labels']])
    return torch.tensor(xt),torch.tensor(queries(qt)),torch.tensor(yt[:,:,[1,2,4]])
@torch.no_grad()
def states(k,seed,x,q):
    if k=='ctrl':return {'count':F.pad(x[:,:,9:25].sum(1),(0,240))[:,None].expand(-1,4,-1),'none':torch.zeros(len(q),4,256)}
    net=getmodel(k,seed)
    m=torch.cat([net.encode(t) for t in x.split(64)])
    h=net.first(m,net.start(q))
    inputs={'M':m.flatten(1)[:,None].expand(-1,4,-1)}
    for n in (0,1,4):inputs['h'+str(n)]=F.pad(net.advance(m,h,n),(0,208))
    return inputs
def fit(key,seed,stage,inputs,q,y):
    t=torch.cat([inputs,q],-1)
    torch.manual_seed(seed+704)
    p=nn.Sequential(nn.Linear(297,96),nn.Tanh(),nn.Linear(96,20))
    opt=torch.optim.Adam(p.parameters(),.003)
    gen=torch.Generator().manual_seed(seed+107)
    losses=[]
    for _ in range(384):
        j=torch.randint(1024,(64,),generator=gen)
        z=p(t[j])
        loss=sum(F.cross_entropy(u.transpose(1,2),y[j,:,i],reduction='none') for i,u in enumerate(z.split([8,8,4],-1)))/3
        opt.zero_grad();loss.mean().backward();opt.step()
        losses.append(loss.detach().mean(1).numpy())
    with torch.no_grad():z=p(t[1024:])
    g=y[1024:]
    pred=torch.stack([u.argmax(-1) for u in z.split([8,8,4],-1)],-1)
    ok=pred==g
    changed=g[::2]!=g[1::2]
    both=ok[::2]&ok[1::2]
    np.savez_compressed(f'probes/{key}_{seed}_{stage}.npz',z=z.numpy(),losses=losses,**{k:v.numpy() for k,v in p.state_dict().items()})
    rows=[]
    for i,label in enumerate(['edge','endpoint','answer']):
        m=changed[:,:,i]
        rows.append(dict(model=key,seed=seed,state=stage,task=label,exact=ok[:,:,i].float().mean().item(),n=m.sum().item(),both=both[:,:,i][m].float().mean().item(),flip=(pred[::2,:,i]!=pred[1::2,:,i])[m].float().mean().item(),path_correct_value_wrong=(ok[:,:,0]&ok[:,:,1]&~ok[:,:,2]).float().mean().item()))
    return rows
if __name__=='__main__':
    Path('probes').mkdir(exist_ok=True)
    x,q,y=examples()
    rows=[]
    for k in (sys.argv[1:] or ['ctrl','plain','mem','h','stop','hff']):
        for seed in SEEDS:
            for name,a in states(k,seed,x,q).items():rows.extend(fit(k,seed,name,a,q,y))
        print(k,usage(),flush=True)
        save('probe_'+k+'.csv',rows[-(18 if k=='ctrl' else 36):])
