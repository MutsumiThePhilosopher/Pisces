"""Post-G12 developer-only test, no confirm reuse/tuning. 512 paired fresh diagnostic worlds.
Identical relevant events and distractors in suffix versus random interleaving;
order of relevant events preserved. Questions sampled after actual model encodes.
"""
import json,hashlib,sys,time,resource
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p01_data import sample_history,sample_queries,oracle
from numpy_backup.matrix import Matrix
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(weights,seed,n=512):
    m=Matrix();data=np.load(weights,allow_pickle=False);m.p={k:data[k].copy() for k in m.p}
    rng=np.random.default_rng(seed);rows=[];worlds=[]
    for i in range(n):
      h,t=sample_history('diagnostic',int(rng.integers(2**31)),'F04',4,distractors=32)
      x=h.events; prefix=x[:-32];distr=x[-32:]; positions=set(rng.choice(len(x),size=len(prefix),replace=False))
      riter=iter(prefix);diter=iter(distr); inter=np.stack([next(riter) if j in positions else next(diter) for j in range(len(x))])
      worlds.append((h,t,x,inter,int(rng.integers(2**31))))
    a,_=m.encode(np.stack([w[2] for w in worlds]));b,_=m.encode(np.stack([w[3] for w in worlds]))
    qs=[sample_queries(h,t,qseed,4) for h,t,x,inter,qseed in worlds];q=np.stack([x.features for x in qs]);y=np.stack([x.labels for x in qs]);
    assert all(oracle(w[3],u,4)==v for w,s in zip(worlds,qs) for u,v in zip(s.features,s.labels))
    p=m.read(a,q);z=m.read(b,q);hits=(p.argmax(-1)==y).mean(-1);other=(z.argmax(-1)==y).mean(-1);delta=other-hits
    boot=np.random.default_rng(913).integers(n,size=(1000,n));ci=np.quantile(delta[boot].mean(-1),[.025,.975])
    for w,yy,pp,zz in zip(worlds,y,p,z):rows.append({'world':w[0].world,'gold':yy.tolist(),'suffix_logits':pp.tolist(),'interleaved_logits':zz.tolist(),'suffix_sha':hashlib.sha256(w[2].tobytes()).hexdigest(),'interleave_sha':hashlib.sha256(w[3].tobytes()).hexdigest()})
    return {'weight_sha':sha(weights),'n':n,'suffix_acc':float(hits.mean()),'interleaved_acc':float(other.mean()),'delta':float(delta.mean()),'paired_ci':ci.tolist(),'raw':rows}
def main():
    t=time.time();reports=[];manifest=json.loads((ROOT/'prereg/numpy_B5_freeze.json').read_text())
    for c in manifest['candidates']:
        p=ROOT/c['path'];assert sha(p)==c['sha256'];r=run(p,804159,n=512);r['training_seed']=c['seed'];reports.append(r);print({k:v for k,v in r.items() if k!='raw'},flush=True)
    result={'scope':'post-confirm fixed diagnostic seed, exploratory; no claim G2 interleaved confirm, does not change original P0.1 thresholds','reports':reports,'wall':time.time()-t,'cpu':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (ROOT/'results'/'interleaved_diagnostic.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
