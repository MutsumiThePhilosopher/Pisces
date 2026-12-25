from evaluator import *
from probes import make_set
import csv
def get(task,seed):
    if task=='none':return load('delta','rec',seed)
    net=Bind('delta','rec')
    with np.load(f'aux/{task}{seed}.npz') as d:net.load_state_dict({k:torch.tensor(d[k]) for k in net.state_dict()})
    return net.eval().requires_grad_(False)
def save(name,rows):
    with open('aux/'+name+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
tasks=['none','value','edge']
def stimulus(x,kind,net):
    if kind=='freq':
        return F.pad(x[:,:,9:25].sum(1),(0,240))
    return torch.cat([net.encode(chunk).flatten(1) for chunk in x.split(64)])
def probe(tr,te,local,kind,seed,net):
    m=stimulus(tr[0],kind,net)
    q,v,e=tr[1:]
    torch.manual_seed(seed+431)
    p=nn.Sequential(nn.Linear(264,128),nn.Tanh(),nn.Linear(128,12))
    opt=torch.optim.Adam(p.parameters(),.003)
    g=torch.Generator().manual_seed(seed)
    def read(a,b):
        return p(torch.cat([a[:,None].expand(-1,b.shape[1],-1),b],-1))
    losses=[]
    for _ in range(512):
        j=torch.randint(len(m),(64,),generator=g)
        z=read(m[j],q[j])
        loss=F.cross_entropy(z[:,:,:4].transpose(1,2),v[j])+F.cross_entropy(z[:,:,4:].transpose(1,2),e[j])
        opt.zero_grad();loss.backward();opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        a=stimulus(te[0],kind,net)
        x,subjects,gold=local
        z=read(a,te[1])
        neg=read(a,te[1].roll(1,1))
        u=read(stimulus(x,kind,net),subjects)
        ok=u[:,:,4:].argmax(-1)==gold
        np.savez_compressed(f'aux/probe{kind}{seed}.npz',losses=losses,pred=z.numpy(),swapped=neg.numpy(),local=u.numpy(),**{k:t.numpy() for k,t in p.state_dict().items()})
        return dict(kind=kind,seed=seed,value=(z[:,:,:4].argmax(-1)==te[2]).float().mean().item(),edge=(z[:,:,4:].argmax(-1)==te[3]).float().mean().item(),wrongsubject=(neg[:,:,4:].argmax(-1)==te[3]).float().mean().item(),local=ok.float().mean().item(),both=(ok[::2]&ok[1::2]).float().mean().item())
def run_all():
    rows=[];effects=[];probes=[]
    seen=fingerprints(make(4096,12000000,'train')[1].numpy())
    for tag in ['original','edge','value']:seen.update(fingerprints(np.load(f'out/{tag}.npz')['x']))
    for case,x,q,y,ids in histories(20200000,21200000):
        assert not seen.intersection(fingerprints(x))
        flag=np.ones(len(ids),bool)
        if case!='original':
            diff=(x[::2]!=x[1::2]).any(-1)
            assert (diff.sum(1)==2).all()
            if case=='edge':
                flag=diff[:,:8].any(1)
                a=[];b=[]
                for i,item in enumerate(x):
                    who=item[diff[i//2],9:17]
                    a.append(who)
                    b.append([replay(item)[1][w.argmax()] for w in who])
                local=torch.tensor(x),torch.tensor(np.stack(a)),torch.tensor(b)
                np.savez_compressed('aux/subjects.npz',subject=local[1].numpy(),gold=local[2].numpy())
            else:
                writes=(x[::2,:,0]+x[::2,:,8])>0
                flag=diff[np.arange(len(ids)),17-writes[:,::-1].argmax(1)]
        out=dict(x=x,q=q,y=y,ids=ids,flag=flag)
        scores={}
        for task in tasks:
            for seed in seeds:
                net=get(task,seed)
                m=net.encode(torch.tensor(x))
                for k in [0,1,4,8,16]:
                    z=net(m,torch.tensor(q),k).numpy()
                    out[f'{task}_{seed}_{k}']=z
                    ok=z.argmax(-1)==y
                    metric=ok[:,0] if case=='original' else (ok[::2]&ok[1::2])[:,0]
                    if k==4:scores.setdefault(task,[]).append(metric)
                    rows.append(dict(case=case,task=task,seed=seed,tick=k,n=len(ids),exact=ok.mean(),primary=metric.mean(),flag_n=flag.sum(),flag=metric[flag].mean(),other=metric[~flag].mean() if (~flag).any() else ''))
        np.savez_compressed(f'aux/{case}.npz',**out)
        for ctrl in ['none','value']:
            d=np.array(scores['edge'],float)-np.array(scores[ctrl])
            idx=np.random.default_rng(710).integers(len(ids),size=(10000,len(ids)))
            lo,hi=np.percentile(d.mean(0)[idx].mean(1),[2.5,97.5])
            effects.append(dict(case=case,vs=ctrl,diff=d.mean(),lo=lo,hi=hi,positive=(d.mean(1)>0).sum()))
        print(case,len(ids),cost(),flush=True)
    save('metrics',rows);save('effects',effects)
    tr=make_set(2048,18200000,'train');te=make_set(512,19200000,'test')
    assert not (fingerprints(tr[0].numpy())|fingerprints(te[0].numpy())).intersection(fingerprints(local[0].numpy()))
    for kind in tasks+['freq']:
        for seed in seeds:
            probes.append(probe(tr,te,local,kind,seed,get(kind,seed) if kind!='freq' else None))
        print(kind,cost(),flush=True)
    save('probe',probes)
run_all()
