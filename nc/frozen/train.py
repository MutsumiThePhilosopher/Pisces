from common import *
from design import *
from controls import Model,mlp

def build(kind):
    if kind in ['pre','init']:return Frozen(weights(200000 if kind=='pre' else 0))
    m=Model('delta' if kind=='wide' else kind)
    if kind=='wide':
        m.addr=mlp(8,64,46)
        m.value=mlp(13,32,236)
        m.head=mlp(244,128,5)
    return m

def fit(kind,seed,steps=384):
    torch.manual_seed(seed)
    r=np.random.default_rng(seed+123000)
    m=build(kind)
    cmm=isinstance(m,Frozen)
    before=digest(m) if cmm else None
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    dest=Path('models')/(kind+str(seed))
    dest.parent.mkdir(exist_ok=True)
    hashes=set()
    a=time.monotonic();c=time.process_time()
    with open(str(dest)+'.jsonl','w') as f:
        for step in range(1,steps+1):
            i,v=sample(r,8)
            hashes.update(hashlib.sha256(w).digest() for w in np.stack([i,v],2).astype('u1'))
            opt.zero_grad()
            x=features(i,v).requires_grad_()
            s=m.encode(x)
            q,y=ask(r,i,v)
            z=m.answer(s,q)
            loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape(8,4)
            loss.mean().backward()
            g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(kind=kind,seed=seed,step=step,length=i.shape[1],per_world=loss.mean(1).detach().tolist(),acc=(z.argmax(2)==y).float().mean().item(),grad=g.item(),dx=[] if x.grad is None else x.grad.norm(dim=(0,2)).tolist(),distinct=len(hashes),wall=time.monotonic()-a,cpu=time.process_time()-c,rss=cost()['rssKiB'])
            if step==1 or step%64==0:
                with torch.no_grad():
                    dr=np.random.default_rng(6311)
                    di,dv=sample(dr,32)
                    ds=m.encode(features(di,dv))
                    dq,dy=ask(dr,di,dv)
                    rec['dev']=(m.answer(ds,dq).argmax(-1)==dy).float().mean().item()
                print(kind,seed,step,rec['dev'],round(rec['wall'],2),flush=True)
            print(json.dumps(rec),file=f,flush=True)
    if cmm:
        assert digest(m)==before and all(not w.requires_grad and w.grad is None for w in m.w.values())
    np.savez(str(dest)+'.npz',**{k:t.numpy() for k,t in m.state_dict().items()})
    dest.with_suffix('.json').write_text(json.dumps(dict(frozen_before=before,frozen_after=digest(m) if cmm else None,params=sum(t.numel() for t in m.parameters()),model=sha(str(dest)+'.npz'),**rec)))

if __name__=='__main__':
    for k in sys.argv[1:]:
        for seed in (101,203,307):fit(k,seed)
