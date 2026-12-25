from lib import *
from head import Reader,fast
def cases(seed):
    w,x=sample(seed,128)
    r=np.random.default_rng([seed,100])
    for i in range(128):
        x[2*i+1,:3,3:6]=x[2*i,:3,3:6].roll(int(r.integers(1,3)),0)
    order=np.random.default_rng([seed,200]).random((128,3)).argsort(1).repeat(2,0)
    return w,x,order
def native(m,s,q):
    h=m.tick(s,torch.ones(len(q),7))
    h=tuple(v.repeat_interleave(3,0) for v in h)
    h=run(m,h,F.pad(q.reshape(-1,3,6),(0,1)))
    h=m.tick(h,torch.ones(len(q)*3,7))
    z=[]
    for _ in range(3):
        h=m.tick(h,torch.zeros(len(q)*3,7))
        z.append(m.linear('output_proj',h[-1]))
    return torch.stack(z,1).reshape(len(q),3,18)
@torch.no_grad()
def main():
    assert sha('bind_reveal.json')==Path('BIND_COMMITMENT').read_text().strip()
    w,x,o=cases(json.loads(Path('bind_reveal.json').read_text())['seed'])
    with np.load('bind_train.npz') as a:
        center=torch.tensor(a['center'])
        proj=torch.tensor(a['proj'])
        old=list(a['words'])
    with np.load('probe.npz') as a:old+=list(a['train'])+list(a['test'])
    old+=list(np.load('words.npy'))+list(np.load('confirm.npz')['words'])
    assert not set(map(tuple,np.array(old)[:,:6]))&set(map(tuple,w[:,:6]))
    y=x[:,:3,3:6,:6].reshape(-1,3,18)
    assert (y[::2]!=y[1::2]).any(-1).all()
    key=x[:,:3,:3,:6].reshape(-1,3,18)
    out=dict(words=w,order=o,values=y.numpy())
    m=Frozen(weights(200000))
    idx=torch.arange(len(x))[:,None]
    for name,t in [('base',x[:,:3]),('after',x[:,:4]),('before',x[:,[3,0,1,2]])]:
        states=[run(m,m.init(32),u) for u in t.split(32)]
        f=torch.cat([fast(s) for s in states])
        saved=f.clone()
        q=key[idx,o]
        inv=o.argsort(1)
        def store(tag,z):
            assert torch.isfinite(z).all()
            out[name+'_'+tag]=z[idx,inv].numpy()
        store('native',torch.cat([native(m,s,z) for s,z in zip(states,q.split(32))]))
        slots=((f-center)@proj).reshape(-1,3,36)
        out[name+'_slots']=slots.numpy()
        store('mean',slots[:,:,18:].mean(1,keepdim=True).expand(-1,3,-1))
        for seed in [11,23,47]:
            torch.manual_seed(seed)
            model=Reader().eval()
            tag=str(seed)
            store('random'+tag,model(f,q,center,proj))
            with np.load('head'+tag+'.npz') as a:model.load_state_dict({k:torch.tensor(a[k]) for k in model.state_dict()})
            z=model(f,q,center,proj)
            store('read'+tag,z)
            for j in (1,2):store('wrong'+str(j)+'s'+tag,model(f,q.roll(j,1),center,proj))
            store('clear'+tag,model(torch.zeros_like(f),q,center,proj))
            store('center'+tag,model(center.expand_as(f),q,center,proj))
            sw=model(f[torch.arange(len(f))^1],q,center,proj)
            torch.testing.assert_close(sw,z[torch.arange(len(f))^1])
            store('swap'+tag,sw)
            torch.testing.assert_close(z,model(f,q.flip(1),center,proj).flip(1))
            torch.testing.assert_close(z,torch.cat([model(f,v,center,proj) for v in q.split(1,1)],1))
            assert torch.equal(f,saved)
        meter()
    np.savez_compressed('bind_eval.npz',**out)
    meter()
if __name__=='__main__':main()
