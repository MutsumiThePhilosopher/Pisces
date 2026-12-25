from worlds import *
import csv
ARMS=('plain','plainff','h','hff','mem','memff','stop')
def getmodel(k,seed):
    read='ff' if k.endswith('ff') else 'rec'
    p=Path(f'weights/delta_{read}_{seed}.npz') if k.startswith('plain') else Path(f'weights/{k}{seed}.npz')
    return restore(p,read=read)
def iscycle(edges):
    s=min(edges);z=s;seen=set()
    for _ in range(4):seen.add(z);z=edges[z]
    return z==s and len(seen)==4
def strata(x,order,labels):
    # one flag set per pair plus side-specific suffix metadata
    status=[];last=[];major=[]
    for u in x:
        init=cycle(u)
        _,final=replay(u)
        suffix=None
        for row in u[8:]:
            if row[1]:
                if suffix is None:suffix=1
                if init[int(row[9:17].argmax())]!=int(row[17:25].argmax()):suffix=2
        status.append([suffix or 0,init!=final,iscycle(final)])
        writes=u[(u[:,0]+u[:,8])>0]
        last.append([int(writes[-1,9:17].argmax()),int(writes[-1,25:29].argmax())])
        major.append(writes[:,25:29].sum(0).argmax())
    return dict(status=np.array(status),last=np.array(last),major=np.array(major))
def run_model(net,x,order,probe):
    result={}
    for j in range(0,len(x),128):
        m=net.encode(torch.tensor(x[j:j+128]))
        initial=m.clone()
        q=torch.tensor(queries(order[j:j+128]))
        a=net.first(m,net.start(q))
        ix=torch.arange(len(m))^1
        assert torch.equal(q,q[ix])
        b=net.advance(m,a,2)
        def read(tag,h):result.setdefault(tag,[]).append(net.head(h).numpy())
        c=net.advance(m,b,2,2)
        read('4',c)
        read('0',a)
        if probe:
            for n in [1,8,16]:
                read(str(n),net.advance(m,a,n))
            read('freeze',a)
            read('swapH',net.advance(m,b[ix],2,2))
            read('swapM',net.advance(m[ix],b,2,2))
            read('zeroH',net.advance(m,torch.zeros_like(b),2,2))
            read('zeroM',net.advance(torch.zeros_like(m),b,2,2))
            read('cut',torch.zeros_like(c))
            read('swap',net.advance(m[ix],net.first(m[ix],net.start(q)),4))
            z=torch.zeros_like(m)
            read('clear',net.advance(z,net.first(z,net.start(q)),4))
            h=a
            for _ in range(4):h=net.advance(m,h+net.start(q),1)
            read('repeat',h)
            np.testing.assert_allclose(result['swap'][-1],result['4'][-1][ix],rtol=1e-5,atol=1e-5)
        test=net.head(c)
        torch.testing.assert_close(test.flip(1),net(m,q.flip(1),4),rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(test[:,:1],net(m,q[:,:1],4),rtol=1e-5,atol=1e-5)
        assert torch.equal(m,initial)
    return {k:np.concatenate(v) for k,v in result.items()}
def old():
    seen=set()
    for name in ['../next/binding/out/original.npz','../next/binding/out/edge.npz','../next/binding/out/value.npz','../next/binding/aux/original.npz','../next/binding/aux/edge.npz','../next/binding/aux/value.npz','../next/hops/cases.npz','baseline.npz']:
        with np.load(name) as d:seen.update(digest_rows(d['x']))
    for start,n,split in [(12000000,4096,'train'),(18200000,2048,'train'),(19200000,512,'test')]:
        seen.update(digest_rows(np.array([data.history(start+j,split,'relation',18)[0].events for j in range(n)])))
    return seen
def registry():
    assert sha('reveal.json')==Path('COMMITMENT').read_text().strip()
    return json.loads(Path('reveal.json').read_text())
@torch.no_grad()
def evaluate():
    secret=registry()
    seen=old()
    for mode,length in [('a',18),('b',32)]:
        x,order,labels=paired(secret['seed_'+mode],length=length)
        keys=digest_rows(x)
        print(mode,'unique',len(keys),'overlap',len(keys&seen),usage(),flush=True)
        seen.update(keys)
        np.savez_compressed(f'out/{mode}.npz',x=x,order=order,labels=labels,**strata(x,order,labels))
        for k in ARMS:
            for seed in SEEDS:
                model=getmodel(k,seed)
                res=run_model(model,x,order,k in ('plain','h','mem','stop'))
                assert all(np.isfinite(z).all() for z in res.values())
                np.savez_compressed(f'out/{mode}_{k}_{seed}.npz',**res)
            print(k,usage(),flush=True)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    evaluate()
