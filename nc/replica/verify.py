"""Run from nc with single-thread CPU Python. Trusted IID replication only."""
import resource,time,sys,os,hashlib,json
from pathlib import Path
start=time.monotonic()
resource.setrlimit(resource.RLIMIT_CPU,(115,120))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    assert os.environ[key]=='1'
sys.path.insert(0,str(Path.cwd()))
out=Path('replica')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(out/'reveal.json')==Path('COMMITMENT').read_text().strip()
blind=json.loads((out/'reveal.json').read_text())
import numpy as np
import torch
from paired import make,replay
from neural import load_core,KINDS
from data import features,queries,history
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
seeds=[101,203,307]
stats={}
def budget():
    peak=resource.getrusage(0).ru_maxrss
    size=sum(x.stat().st_size for x in out.glob('*'))
    assert peak<1024**2 and size<100000000 and time.process_time()<115
    return dict(cpu_s=time.process_time(),wall_s=time.monotonic()-start,peak_KiB=peak,bytes_before_ledger=size)
def hashes(i,v):
    return [hashlib.sha256(a).digest() for a in np.stack([i,v],2).astype('u1')]
seen=set(hashes(*history(np.random.default_rng(88888),256)))
for seed in seeds:
    r=np.random.default_rng(seed+50000)
    for step in range(2000):
        seen.update(hashes(*history(r,64)))
for z in [0,1]:
    seen.update(hashes(*make(93001+z,z)[:2]))
for rec in map(json.loads,Path('curves.jsonl').read_text().splitlines()):
    if rec['step']==2000: assert np.argmax(rec['counts'])==4
def visible(i,v):
    return np.array([[dict(zip(a,b)).get(j,4) for j in range(16)] for a,b in zip(i,v)])
@torch.inference_mode()
def check(label):
    reset=label=='reset'
    i,v,h,pos=make(blind[label],reset)
    sig=hashes(i,v)
    assert len(set(sig))==1024 and not seen.intersection(sig)
    seen.update(sig)
    assert np.array_equal(v[::2],v[1::2])
    assert np.array_equal(i[::2]//4,i[1::2]//4)
    assert np.array_equal(i[::2]!=i[1::2],(np.arange(32)==pos[...,None]).any(1))
    y=visible(i,v)
    assert np.array_equal(y,replay(i,v))
    pre=visible(i[:,:16],v[:,:16])
    n=len(y)
    changed=np.zeros_like(y,dtype=bool)
    changed[np.arange(n)[:,None],h.reshape(n,2)]=True
    diff=y!=y[np.arange(n)^1]
    assert np.array_equal(diff,changed|changed[np.arange(n)^1])
    assert np.all((y==4)[diff]==(changed if reset else ~changed)[diff])
    dest=np.nonzero(changed)[1].reshape(n,2)
    rv=(((pre if reset else y)[changed]+1)%4).reshape(n,2)
    ry=visible(np.c_[i,dest],np.c_[v,rv])
    table={}
    def evaluate(name,p):
        ok=p==y
        both=(ok[::2]&ok[1::2])[diff[::2]].reshape(512,4).mean(1)
        table[name]=both
        return dict(both=both.mean(),known=ok[diff&(y!=4)].mean(),unknown=ok[diff&(y==4)].mean(),
                    support=((p==4)==(y==4))[diff].mean(),background=ok[~diff].mean(),
                    donor=(p==y[np.arange(n)^1])[diff].mean())
    baselines=dict(majority=np.full_like(y,4),last=np.repeat(v[:,31:],16,axis=1),recent=visible(i[:,-4:],v[:,-4:]),oracle=y)
    report={k:evaluate(k,p) for k,p in baselines.items()}
    np.savez_compressed(out/(label+'.npz'),i=i,v=v,h=h,pos=pos,pre=pre,dest=dest,rv=rv,ry=ry,**baselines)
    x=features(i,v)
    for kind in KINDS:
        for seed in seeds:
            name=kind+str(seed)
            m=load_core('weights/'+name+'.npz')
            prefix=m.encode(x[:,:16])
            s=m.encode(x)
            old=s.clone()
            q=queries(n)
            states=dict(full=s,prefix=prefix,swap=s.reshape(512,2,s.shape[-1]).flip(1).reshape(s.shape),
                        freeze=m.encode(x[:,16:],prefix,off=True),off=m.encode(x,off=True),
                        clear=torch.zeros_like(s),rewrite=m.encode(features(dest,rv),s))
            prob={a:m.answer(t,q).softmax(-1).numpy() for a,t in states.items()}
            assert torch.equal(s,old)
            assert all(np.isfinite(p).all() for p in prob.values())
            pred={a:p.argmax(-1) for a,p in prob.items()}
            assert np.array_equal(pred['swap'][::2],pred['full'][1::2]) and np.array_equal(pred['swap'][1::2],pred['full'][::2])
            for a in ['swap','freeze','off','clear']:
                report[name+'_'+a]=evaluate(name+'_'+a,pred[a])
            d=report[name]=evaluate(name,pred['full'])
            b=pred['prefix']==pre
            keep=diff&~changed
            d.update(prefix=b[diff].mean(),drop=b[keep].mean()-(pred['full']==y)[keep].mean(),
                     rewrite=(pred['rewrite']==ry)[changed].mean(),brier=((prob['full']-np.eye(5)[y])**2).sum(-1).mean())
            if reset:
                eligible=b&changed
                stale=pred['full']==pre
                d.update(stale=stale[changed].mean(),eligible=int(eligible.sum()),old=int(stale[eligible].sum()),
                         conditional=stale[eligible].mean() if eligible.any() else None)
            np.savez_compressed(out/(label+name+'.npz'),**prob)
            budget()
    avg={k:np.stack([table[k+str(t)] for t in seeds]).mean(0) for k in KINDS}
    draws=np.random.default_rng(811).integers(512,size=(10000,512))
    contrasts={}
    for k in KINDS[:-1]:
        delta=avg['delta']-avg[k]
        contrasts[k]=dict(difference=delta.mean(),CI95=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist())
    stats[label]=dict(per_model=report,delta_minus=contrasts,mean={k:p.mean() for k,p in avg.items()})
    print(label,stats[label]['mean'],contrasts)
    for t in seeds:print(t,report['delta'+str(t)])
for label in ['missing','reset']:check(label)
(out/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
ledger=budget()
print(ledger)
(out/'ledger.json').write_text(json.dumps(ledger,indent=2))
