from evaluator import *
import csv
def make_set(n,start,split):
    worlds,x=make(n,start,split)
    keys=[];vs=[];es=[]
    for (h,t),a in zip(worlds,x.numpy()):
        v,e,*_=replay(a)
        order=[data.bucket(k) for k in t.names]
        keys.append(order)
        vs.append([t.states[k] for k in t.names])
        es.append([data.bucket(t.links[k]) for k in t.names])
        assert vs[-1]==[v[k] for k in order] and es[-1]==[e[k] for k in order]
    return x,F.one_hot(torch.tensor(keys),8).float(),torch.tensor(vs),torch.tensor(es)
def encode(k,seed,x):
    if k=='subject':return torch.zeros(len(x),256)
    if k=='frequency':return F.pad(x[:,:,9:17].sum(1),(0,248))
    m=load(k,'rec',seed)
    return torch.cat([m.encode(a).flatten(1) for a in x.split(64)])
def fit_probe(kind,seed,mlp,train,test):
    torch.manual_seed(seed+431)
    p=nn.Linear(264,12) if not mlp else nn.Sequential(nn.Linear(264,128),nn.Tanh(),nn.Linear(128,12))
    opt=torch.optim.Adam(p.parameters(),.003)
    g=torch.Generator().manual_seed(seed)
    def read(m,q):
        return p(torch.cat([m[:,None].expand(-1,4,-1),q],-1))
    a,q,v,e=train
    losses=[]
    for _ in range(512):
        j=torch.randint(len(a),(64,),generator=g)
        z=read(a[j],q[j])
        loss=F.cross_entropy(z[:,:,:4].transpose(1,2),v[j])+F.cross_entropy(z[:,:,4:].transpose(1,2),e[j])
        opt.zero_grad();loss.backward();opt.step()
        losses.append(loss.item())
    m,q,v,e=test
    results={};rows=[]
    with torch.no_grad():
        for name,h in [('full',m),('roll',m.roll(1,0)),('zero',torch.zeros_like(m))]:
            z=read(h,q)
            results[name]=z.numpy()
            rows.append([kind,seed,mlp,name,(z[:,:,:4].argmax(-1)==v).float().mean().item(),(z[:,:,4:].argmax(-1)==e).float().mean().item()])
    np.savez_compressed(f'probe/{kind}{seed}_{mlp}.npz',losses=losses,**results,**{n:t.numpy() for n,t in p.state_dict().items()})
    return rows
def main():
    Path('probe').mkdir(exist_ok=True)
    train=make_set(2048,18200000,'train')
    test=make_set(512,19200000,'test')
    held=fingerprints(test[0].numpy())
    used=fingerprints(train[0].numpy())|fingerprints(make(4096,12000000,'train')[1].numpy())
    for case in ['original','value','edge']:used.update(fingerprints(np.load(f'out/{case}.npz')['x']))
    assert not held.intersection(used)
    np.savez_compressed('probe/gold.npz',q=test[1].numpy(),v=test[2].numpy(),e=test[3].numpy())
    with open('probe.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['kind','seed','mlp','mode','value','link'])
        for k in ['delta','gru','pool','subject','frequency']:
            for seed in seeds:
                a,b=[(encode(k,seed,x),q,v,e) for x,q,v,e in (train,test)]
                for l in [0,1]:w.writerows(fit_probe(k,seed,l,a,b))
            print(k,cost(),flush=True)
if __name__=="__main__":main()
