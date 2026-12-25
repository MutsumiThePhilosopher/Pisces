from lib import *
from head import Reader,fast
from bind_eval import cases
@torch.no_grad()
def extract(k,x):
    if k=='gru':
        torch.manual_seed(710)
        m=nn.GRU(7,236,batch_first=True).requires_grad_(False).eval()
        return torch.cat([m(u.flatten(1,2))[0][:,-11:].flatten(1) for u in x.split(32)])
    m=Frozen(weights(0 if k=='init' else 200000))
    before=digest(m)
    vals=[]
    for u in x.split(32):
        s=m.init(len(u))
        for item in u.flatten(1,2).unbind(1):
            s=m.tick(s,item,lock=k=='lock')
        if k=='lock':assert torch.equal(s[2],m.init(len(u))[2])
        vals.append(fast(s))
    assert digest(m)==before
    return torch.cat(vals)
def train(k):
    folder=Path(k)
    folder.mkdir(exist_ok=True)
    w,x=sample(46600000,512)
    x=x[::2,:3]
    f=extract(k,x)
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
    np.savez(folder/'bind_train.npz',words=w,center=mu.numpy(),proj=proj.numpy())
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
        np.savez(folder/f'head{seed}.npz',curve=np.array(curve),**{k:v.numpy() for k,v in model.state_dict().items()})
        meter()
@torch.no_grad()
def test():
    assert sha('match_reveal.json')==Path('MATCH_COMMITMENT').read_text().strip()
    seed=json.loads(Path('match_reveal.json').read_text())['seed']
    w,x,o=cases(seed)
    w,x,o=w[:64],x[:128],o[:128]
    for p in ['bind_eval','bind_train','confirm']:
        with np.load(p+'.npz') as t:assert not set(map(tuple,t['words'][:,:6]))&set(map(tuple,w[:,:6]))
    out=dict(words=w,order=o,values=x[:,:3,3:6,:6].reshape(-1,3,18).numpy())
    ix=torch.arange(len(x))[:,None]
    for n in [3,4]:
        for k in ['pre','lock','init','gru']:
            f=extract(k,x[:,:n])
            q=x[:,:3,:3,:6].reshape(-1,3,18)[ix,o]
            for name in ([k,'locked_pre'] if k=='lock' else [k]):
                folder=Path('.' if name in ('pre','locked_pre') else name)
                with np.load(folder/'bind_train.npz') as a:
                    center=torch.tensor(a['center'])
                    proj=torch.tensor(a['proj'])
                out[f"{name}{n}_slots"]=((f-center)@proj).reshape(-1,3,36).numpy()
                for seed in [11,23,47]:
                    model=Reader()
                    with np.load(folder/f'head{seed}.npz') as a:model.load_state_dict({j:torch.tensor(a[j]) for j in model.state_dict()})
                    z=model(f,q,center,proj)[ix,o.argsort(1)]
                    assert torch.isfinite(z).all()
                    out[f'{name}{n}_{seed}']=z.numpy()
            meter()
    np.savez_compressed('match.npz',**out)
    meter()
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:
        for k in sys.argv[1:]:
            assert k in ('lock','init','gru')
            train(k)
        meter()
