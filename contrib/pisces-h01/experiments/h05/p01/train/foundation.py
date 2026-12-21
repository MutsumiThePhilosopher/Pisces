"""P0.1 development-only multi-query foundation training.

The data truth is available exclusively to this trainer/evaluator. Encode history once,
then invoke independent query sampling. Each query gets an independent expanded snapshot;
labels touch cross entropy only. No confirm namespace/seed accepted by CLI.
"""
from __future__ import annotations
import argparse,hashlib,json,os,resource,sys,time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.core import Core, load_core, replicate_state, state_resources, EVENT_DIM
from p01_data import sample_history, sample_queries, paired_history, B1, NCLASS

@dataclass(frozen=True)
class Config:
    family:str
    entities:int
    distractors:int=0

DEV=(Config("F01",1),Config("F02",2),Config("F02",4),Config("F03",2),Config("F03",4),Config("F04",4,0),Config("F04",4,4),Config("F04",4,16),Config("F04",4,32),Config("F02",8))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def resource_rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def sample_batch(namespace,seeds,c):
    if namespace not in ("train","dev"): raise ValueError("development splits only")
    row=[sample_history(namespace,int(seed),c.family,c.entities,distractors=c.distractors) for seed in seeds]
    maxlen=max(len(h.events) for h,_ in row)
    x=np.zeros((len(row),maxlen,EVENT_DIM),dtype=np.float32)
    mask=np.zeros((len(row),maxlen),dtype=bool)
    for i,(h,_truth) in enumerate(row):
        x[i,:len(h.events)]=h.events
        mask[i,:len(h.events)]=True
    return row,torch.from_numpy(x),torch.from_numpy(mask)

def encode(core,x,mask,*,prefix=None,disable_write=False):
    """Pad-time never reaches persistent state: masked no-op for absent events."""
    s=core.initialize(batch=len(x))
    n=x.shape[1] if prefix is None else min(x.shape[1],prefix)
    for i in range(n):
        sn=core.observe(s,x[:,i],disable_write=disable_write)
        s={k:torch.where(mask[:,i].view((-1,)+(1,)*(v.ndim-1)),v,s[k]) for k,v in sn.items()}
    return s

def query_batch(row,qseeds,nqueries):
    # This function may only be called after encode in both trainer/evaluator.
    # The caller never passes labels to core or stores them in query state.
    qs=[sample_queries(h,truth,seed,nqueries) for (h,truth),seed in zip(row,qseeds)]
    q=torch.tensor(np.stack([q.features for q in qs]))
    labels=torch.tensor(np.stack([q.labels for q in qs]),dtype=torch.long)
    strata=[q.strata for q in qs]
    return q,labels,strata

def logits(core,s,q,*,disable_read=False):
    b,n,d=q.shape
    q=q.reshape(b*n,d)
    state=replicate_state(s,n)
    qs=core.begin_query(state,q,disable_read=disable_read)
    return core.readout_tensor(qs).reshape(b,n,-1)

def accuracy(p,y):
    return float((p==y).float().mean())

def metrics(y,lg,strata):
    p=F.softmax(lg,dim=-1)
    pred=lg.argmax(-1);correct=(pred==y)
    chosen=p.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    brier=(p-F.one_hot(y,num_classes=NCLASS).float()).square().sum(-1)
    nonlast=torch.tensor([[bool(s["nonlast"]) for s in ss] for ss in strata],dtype=torch.bool)
    unknown=(y==8)
    return {"worlds":len(y),"questions":int(y.numel()),"accuracy":float(correct.float().mean()),
            "all_questions_correct":float(correct.all(-1).float().mean()),
            "nonlast_accuracy":float(correct[nonlast].float().mean()) if nonlast.any() else None,
            "nonlast_count":int(nonlast.sum()),"unknown_accuracy":float(correct[unknown].float().mean()) if unknown.any() else None,
            "unknown_count":int(unknown.sum()),"brier":float(brier.mean()),
            "nll":float(-torch.log(chosen.clamp(min=1e-12)).mean()),
            "predictions":pred.tolist(),"truth":y.tolist(),"gold_probability":chosen.tolist(),
            "world_accuracy":correct.float().mean(-1).tolist()}

def digest_batch(row,q,y):
    d=hashlib.sha256()
    for h,_truth in row:
        d.update(h.world.encode());d.update(h.events.astype("<f4").tobytes())
    d.update(q.numpy().astype("<f4").tobytes());d.update(y.numpy().astype("<i8").tobytes())
    return d.hexdigest()

def evaluate(core,c,start,n_worlds,nqueries,batch):
    # Development only. Identical start seeds reused for paired model comparisons.
    # Collect outputs by world; never optimize thresholds on evaluator confirmation.
    lgs=[];zeros=[];frozen=[];noread=[];cf=[];ys=[];cys=[];ss=[];ids=[];last=[];hashes=[]
    with torch.no_grad():
        for i in range(0,n_worlds,batch):
            seeds=list(range(start+i,start+min(i+batch,n_worlds)))
            rows,x,m=sample_batch("dev",seeds,c)
            s=encode(core,x,m)
            q,y,strata=query_batch(rows,[s+10**6 for s in seeds],nqueries)
            lgs.append(logits(core,s,q).cpu());ys.append(y);ss.extend(strata);ids.extend([h.world for h,_ in rows]);hashes.append(digest_batch(rows,q,y))
            zeros.append(logits(core,core.initialize(batch=len(rows)),q))
            f=encode(core,x,m,prefix=1)
            frozen.append(logits(core,f,q))
            noread.append(logits(core,s,q,disable_read=True))
            # Evaluator builds separate valid history of same length and exact q.
            xa=[];ya=[]
            for j,(h,_truth) in enumerate(rows):
                z,first=paired_history(h,q[j,0].numpy())
                xa.append(torch.from_numpy(z))
                ya.append([paired_history(h,q[j,k].numpy())[1] for k in range(nqueries)])
                last.append([int(B1(h.events,q[j,k].numpy())) for k in range(nqueries)])
            x2=torch.zeros_like(x)
            for j,z in enumerate(xa): x2[j,:len(z)]=z
            sc=encode(core,x2,m)
            cf.append(logits(core,sc,q))
            cys.append(torch.tensor(ya,dtype=torch.long))
    y=torch.cat(ys);cy=torch.cat(cys);lg=torch.cat(lgs);cf=torch.cat(cf)
    pred=lg.argmax(-1);cp=cf.argmax(-1)
    diff=(y!=cy);both=((pred==y)&(cp==cy))&diff
    return {"config":vars(c),"world_ids":ids,"digest":hashlib.sha256("".join(hashes).encode()).hexdigest(),
            "primary":metrics(y,lg,ss),"zero":metrics(y,torch.cat(zeros),ss),
            "frozen_prefix1":metrics(y,torch.cat(frozen),ss),
            "read_disabled":metrics(y,torch.cat(noread),ss),
            "counterfactual":metrics(cy,cf,ss),
            "counterfactual_distinct_questions":int(diff.sum()),
            "counterfactual_both_correct":float(both.sum()/diff.sum().clamp(min=1)),
            "cf_outputs_changed":float(((pred!=cp)&diff).sum()/diff.sum().clamp(min=1)),
            "recency_last_accuracy":accuracy(torch.tensor(last),y),"strata":ss}

def training_config(args,step):
    if args.mix=="single": return Config(args.family,args.entities,args.distractors)
    # Deterministic curriculum choices by step, predeclared. No confirm feedback.
    cfgs=[Config("F01",1),Config("F02",2),Config("F02",4),Config("F03",2),Config("F03",4),Config("F04",4,4)]
    if args.mix=="basic": return cfgs[step%len(cfgs)]
    cfgs += [Config("F04",4,16),Config("F04",4,32),Config("F02",8)]
    return cfgs[step%len(cfgs)]

def seeds_for(args,step):
    # 128 fixed worlds per config for debug-overfit; otherwise fresh online worlds.
    # Same seed stream across architectures for fair paired train data; no confirm.
    if args.fixed128:
        start=(step*args.batch)%128
        return [900000+((start+i)%128) for i in range(args.batch)]
    return [1_000_000+step*args.batch+i for i in range(args.batch)]

def write_checkpoint(core,opt,step,out,args):
    core.save(out/"last.weights.npz")
    # Safe numeric Adam state, no pickle. Model/optimizer are training only artifacts.
    arrays={}
    for name,p in core.named_parameters():
        for key,val in opt.state[p].items():
            if torch.is_tensor(val): arrays[name+"::"+key]=val.detach().cpu().numpy()
    np.savez(out/"last.optim.npz",**arrays)
    meta={"step":step,"kind":core.kind,"model_sha256":sha(out/"last.weights.npz"),
          "optimizer_sha256":sha(out/"last.optim.npz"),"args":vars(args)}
    (out/"resume.json").write_text(json.dumps(meta,indent=2))

def restore_training(out,args):
    meta=json.loads((out/"resume.json").read_text())
    if sha(out/"last.weights.npz")!=meta["model_sha256"] or sha(out/"last.optim.npz")!=meta["optimizer_sha256"]:raise ValueError("checkpoint digest")
    old=meta["args"]
    for k in ("kind","hidden","key_dim","value_dim","seed","read_hidden","family","entities","distractors","batch","nqueries","mix","fixed128","lr"):
        if old[k]!=getattr(args,k):raise ValueError("resume config mismatch: "+k)
    core=load_core(out/"last.weights.npz")
    opt=torch.optim.AdamW(core.parameters(),lr=args.lr,weight_decay=1e-4)
    with np.load(out/"last.optim.npz",allow_pickle=False) as z:
        for n,p in core.named_parameters():
            for k in ("step","exp_avg","exp_avg_sq"):
                name=n+"::"+k
                if name in z:
                    a=z[name]
                    if not np.isfinite(a).all():raise ValueError("optimizer nonfinite")
                    opt.state[p][k]=torch.from_numpy(a.copy())
    return core,opt,int(meta["step"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=("gru","lstm","static","stateless","matrix"),default="matrix")
    p.add_argument("--hidden",type=int,default=64);p.add_argument("--key-dim",type=int,default=16);p.add_argument("--value-dim",type=int,default=16);p.add_argument("--read-hidden",type=int,default=64)
    p.add_argument("--seed",type=int,default=11);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--nqueries",type=int,default=4)
    p.add_argument("--family",choices=("F01","F02","F03","F04"),default="F02");p.add_argument("--entities",type=int,default=2);p.add_argument("--distractors",type=int,default=0)
    p.add_argument("--mix",choices=("single","basic","interference"),default="single")
    p.add_argument("--fixed128",action="store_true")
    p.add_argument("--lr",type=float,default=.004);p.add_argument("--report-every",type=int,default=100)
    p.add_argument("--dev-n",type=int,default=64);p.add_argument("--dev-full",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--seconds",type=float,default=120.0);p.add_argument("--out",required=True);p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 2<=a.nqueries<=8 or not 1<=a.batch<=128 or not 1<=a.steps or a.seconds<=0 or a.dev_n<1: raise ValueError("budget")
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.resume: core,opt,start=restore_training(out,a)
    else:
        if (out/"progress.jsonl").exists():raise ValueError("result exists, choose isolated out or resume")
        core=Core(a.kind,a.hidden,a.key_dim,a.value_dim,a.read_hidden)
        opt=torch.optim.AdamW(core.parameters(),lr=a.lr,weight_decay=1e-4);start=0
    lock={"source_sha256":{str(x.relative_to(ROOT)):sha(x) for x in (ROOT/"p01_schema.py",ROOT/"p01_data.py",ROOT/"models/core.py",Path(__file__).resolve())},
          "args":vars(a),"torch":torch.__version__,"numpy":np.__version__,"resources":state_resources(core),
          "namespace":"train/development only","fixed128":a.fixed128,"report":"world-weighted multi-query CE","gpu":False}
    (out/f"manifest-{start:06}.json").write_text(json.dumps(lock,indent=2))
    t0=time.perf_counter();cput0=time.process_time();seen=0;loss_sum=0;acc_sum=0;records=[]
    rstate={}
    for step in range(start,a.steps):
        if time.perf_counter()-t0>=a.seconds:break
        tstep=time.perf_counter()
        c=training_config(a,step);seeds=seeds_for(a,step)
        row,x,m=sample_batch("train",seeds,c)
        check=(step==start or (step+1)%a.report_every==0)
        x=x.requires_grad_(check)
        s=encode(core,x,m)
        # Future query selection ONLY here, after encoding; same persistent state
        # independently expanded for all queries and never overwritten by labels.
        q,y,strata=query_batch(row,[z+70_000_000 for z in seeds],a.nqueries)
        lg=logits(core,s,q)
        losses=F.cross_entropy(lg.reshape(-1,NCLASS),y.reshape(-1),reduction="none").reshape(len(row),a.nqueries)
        loss=losses.mean(-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        if check:
            rstate={"grad_norms":{k:None if z.grad is None else float(z.grad.norm()) for k,z in core.named_parameters()},
                    "history_gradient_by_position":None if x.grad is None else [float(v) for v in x.grad.norm(dim=(0,2))],
                    "data_hash":digest_batch(row,q,y)}
        torch.nn.utils.clip_grad_norm_(core.parameters(),1.0);opt.step()
        value=float(loss.detach());acc=accuracy(lg.detach().argmax(-1),y)
        if not np.isfinite(value):raise RuntimeError("nonfinite loss")
        seen+=len(row);loss_sum+=value*len(row);acc_sum+=acc*len(row)
        actual=step+1
        if check or actual==a.steps:
            core.eval();cfg=DEV if a.dev_full else [c]
            dev=[evaluate(core,z,20_000_000+100_000*i,a.dev_n,a.nqueries,a.batch) for i,z in enumerate(cfg)]
            core.train()
            if a.fixed128:
                # Evaluate actual fixed training worlds separately. No report is a
                # validation score; do not reuse this debug set as confirmation.
                rr,xx,mm=sample_batch("train",list(range(900000,900128)),c)
                with torch.no_grad():
                    ss=encode(core,xx,mm)
                    qq,yy,strata=query_batch(rr,[z+70_000_000 for z in range(900000,900128)],a.nqueries)
                    fit=accuracy(logits(core,ss,qq).argmax(-1),yy)
            else:fit=None
            record={"step":actual,"sampled_worlds_this_run":seen,"train_batch_accuracy":acc,
                    "running_train_accuracy":acc_sum/seen,"running_train_loss":loss_sum/seen,
                    "train_fit_fixed128":fit,"wall_s":time.perf_counter()-t0,"cpu_s":time.process_time()-cput0,
                    "rss_peak_kib":resource_rss(),"last_update_s":time.perf_counter()-tstep,**rstate,
                    "dev":dev}
            with (out/"progress.jsonl").open("a") as f:f.write(json.dumps(record,allow_nan=False)+"\n")
            write_checkpoint(core,opt,actual,out,a)
            print(json.dumps({"step":actual,"fit":fit,"train":round(acc,4),"dev":[(d["config"],round(d["primary"]["accuracy"],4),round(d["recency_last_accuracy"],4)) for d in dev],
                              "elapsed":round(record["wall_s"],2),"rss_peak_kib":record["rss_peak_kib"]}),flush=True)
    if seen:
        write_checkpoint(core,opt,actual,out,a)
        (out/"exit.json").write_text(json.dumps({"start":start,"reached_step":actual,"requested":a.steps,
                         "wall_s":time.perf_counter()-t0,"cpu_s":time.process_time()-cput0,
                         "sampled_worlds_this_run":seen,"rss_peak_kib":resource_rss()},indent=2))
if __name__=="__main__":main()
