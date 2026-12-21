"""Exploratory NumPy B5 baseline. No confirm data touched; independent evaluator scores frozen model."""
from __future__ import annotations
import argparse,hashlib,json,time,resource
from pathlib import Path
import numpy as np
from numpy_backup.matrix import Matrix
from p01_data import sample_history,sample_queries
ROOT=Path(__file__).resolve().parent.parent
def world_batch(rng,ns,batch,conditions,step,queries=4,randomize=True):
    worlds=[]
    for i in range(batch):
        fam,n,d=conditions[int(rng.integers(len(conditions)))] if randomize else conditions[i%len(conditions)]
        seed=int(rng.integers(2**31));h,t=sample_history(ns,seed,fam,entities=n,distractors=d)
        worlds.append((h,t,int(rng.integers(2**31))))
    tmax=max(len(h.events) for h,_,_ in worlds);x=np.zeros((len(worlds),tmax,62),np.float32)
    for i,(h,_,_) in enumerate(worlds):x[i,:len(h.events)]=h.events
    return x,worlds
def post_queries(worlds,n):
    out=[sample_queries(h,t,qseed,n) for h,t,qseed in worlds]
    return np.stack([o.features for o in out]),np.stack([o.labels for o in out]),out
def validation(m,conditions,n=128):
    out={}
    for fam,e,d in conditions:
        x,w=world_batch(np.random.default_rng(19983), 'dev',n,[(fam,e,d)],0,randomize=False)
        state,_=m.encode(x);q,y,detail=post_queries(w,max(e,4));p=m.read(state,q).argmax(-1)
        nonlast=np.array([[s['nonlast'] for s in o.strata] for o in detail]);out[f'{fam}/{e}/{d}']={'accuracy':float((p==y).mean()),'nonlast':float((p==y)[nonlast].mean()) if nonlast.any() else None}
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=11);a.add_argument('--steps',type=int,default=100);a.add_argument('--batch',type=int,default=32);a.add_argument('--label',required=True);a.add_argument('--K',type=int,default=16);a.add_argument('--V',type=int,default=16);a.add_argument('--overfit',action='store_true');a.add_argument('--single',action='store_true');a.add_argument('--lr',type=float,default=.003);args=a.parse_args()
    conditions=[('F01',1,0),('F02',2,0),('F02',4,0),('F03',4,0),('F04',4,0),('F04',4,4),('F04',4,8),('F04',4,16),('F04',4,32)]
    if args.single:conditions=[('F01',1,0)]
    m=Matrix(args.seed,args.K,args.V);rng=np.random.default_rng(args.seed+100000);out=ROOT/'results'/'numpy_backup'/args.label;out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter();data_hash=hashlib.sha256();history_count=0;traj=[];fixed=None
    if args.overfit:fixed=world_batch(rng,'train',args.batch,conditions,0)
    for i in range(1,args.steps+1):
        x,w=fixed if fixed is not None else world_batch(rng,'train',args.batch,conditions,i)
        M,cache=m.encode(x,True);q,y,_=post_queries(w,4) # first future query only after history
        loss,grads,acc=m.loss_grad(x,M,cache,q,y);m.update(grads,args.lr)
        data_hash.update(x.tobytes()+q.tobytes()+y.tobytes());history_count+=len(w)
        row={'step':i,'loss':loss,'accuracy':acc,'grad_norm':{k:float(np.linalg.norm(v)) for k,v in grads.items()}}
        if i==1 or i%100==0 or i==args.steps:
            row['validation']=validation(m,conditions)
            m.save(out/f'step-{i}.npz')
            print(i,round(acc,3),{k:round(v['accuracy'],3) for k,v in row['validation'].items()},flush=True)
        traj.append(row)
        with (out/'curve.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    result={'args':vars(args),'data_stream_sha256':data_hash.hexdigest(),'world_samples':history_count,'independent_stream':not args.overfit,'parameter_count':sum(p.size for p in m.p.values()),'state_bytes':args.K*args.V*4,'elapsed_s':time.perf_counter()-t0,'cpu_time_sample_s':time.process_time(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'last':traj[-1],'numpy_version':np.__version__}
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
