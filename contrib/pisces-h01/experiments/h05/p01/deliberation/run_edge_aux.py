#!/usr/bin/env python3
"""Separate development-only correction: learned role keys and edge supervision.

No changes to fixed first cohort. Visible edge identity is a train-only label,
not a query token/memory address, intermediate path, or model input.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core
from models.deliberation import DeliberationModel,load_deliberation
from models.role_matrix import RoleMatrix
from models.deliberation_role import RoleDeliberation,load_core as load_role
from p01_schema import query,decode_event,QUERY_DIM
from p01_data import oracle
from train.foundation import sample_batch,encode,digest_batch,query_batch,Config
from deliberation.run import (TRAIN_CONFIGS,OOD_CONFIGS,BASE_RETENTION_CONFIGS,TICKS,
    training_config,training_queries,current_q,batch_read,evaluate_config,benchmark_query,
    quick_dev,snapshot,check_gate,sha)

def edge_questions(rows,seeds,n,label_kind):
    """TRAINER/EVALUATOR only, called after encoding. Labels come from visible
    directly observed links, never hidden path or future answer."""
    if label_kind not in ("identity","value_control"):raise ValueError("label mode")
    xs,ys=[],[]
    for (h,_truth),seed in zip(rows,seeds):
        # Visible LINK records only; current last edge per visible pair.
        visible={}
        for row in h.events:
            d=decode_event(row)
            if d["op"]=="LINK":visible[(d["entity"],d["relation"])]=d["object"]
            elif d["op"]=="UNLINK":visible.pop((d["entity"],d["relation"]),None)
        pairs=sorted(visible)
        if not pairs:return None,None
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),0xED63]))
        ee,yy=[],[]
        for _ in range(n):
            e,r=pairs[int(rng.integers(len(pairs)))]
            q=query("FOLLOW",e,r,hops=1)
            # Same exact question for identity and value-control variants.
            target=visible[(e,r)] if label_kind=="identity" else oracle(h.events,q,h.nvalues)
            ee.append(q);yy.append(int(target))
        xs.append(ee);ys.append(yy)
    return torch.from_numpy(np.asarray(xs,dtype=np.float32)),torch.tensor(ys,dtype=torch.long)

def aux_logits(head,qstate,q):
    v=torch.cat((qstate.workspace,qstate.query,qstate.clock),-1)
    return head(v).reshape(*q.shape[:2],17)

def save_aux(head,opt,out):
    arrays={k:p.detach().cpu().numpy().copy() for k,p in head.state_dict().items()}
    for name,p in head.named_parameters():
        for k,v in opt.state[p].items():
            if torch.is_tensor(v):arrays["optim::"+name+"::"+k]=v.detach().cpu().numpy().copy()
    tmp=out/"aux.tmp.npz";np.savez(tmp,**arrays);tmp.replace(out/"aux.latest.npz")

def run_aux_dev(model,head,kind,n=128):
    # Single in-family independent dev stream; no confirm.
    with torch.no_grad():
        rows,x,mask=sample_batch("dev",range(84_000_000,84_000_000+n),Config("F05",4))
        s=encode(model.foundation,x,mask)
        q,y=edge_questions(rows,range(85_000_000,85_000_000+n),2,kind)
        r=current_q(model,s,q)
        lg=aux_logits(head,r,q)
        return {"worlds":n,"labels":y.tolist(),"predictions":lg.argmax(-1).tolist(),
                "accuracy":float((lg.argmax(-1)==y).float().mean()),
                "loss":float(F.cross_entropy(lg.flatten(0,1),y.flatten()))}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--foundation",type=Path,required=True);p.add_argument("--gate-evidence",type=Path,required=True)
    p.add_argument("--address",choices=("original","role"),required=True)
    p.add_argument("--edge-label",choices=("identity","value_control"),required=True)
    p.add_argument("--seed",type=int,default=11);p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--batch",type=int,default=32);p.add_argument("--dev-worlds",type=int,default=64)
    p.add_argument("--seconds",type=float,default=300);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=10000 or not 1<=a.batch<=128 or not 1<=a.dev_worlds<=2048:raise ValueError("resource limits")
    if a.smoke and (a.steps>100 or a.dev_worlds>16):raise ValueError("smoke limit")
    check_gate(a.gate_evidence,a.foundation)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    old=load_core(a.foundation)
    # Derive variant from exactly accepted base. New role parameters are zero,
    # so the initial function is the same; final model still needs G12 retention.
    if a.address=="role":
        f=RoleMatrix.from_base(old)
        cls=RoleDeliberation
    else:f=old;cls=DeliberationModel
    # Keep exact query/aux initialization independent of role constructor
    # parameter allocation for paired development comparisons.
    torch.manual_seed(a.seed+51000)
    model=cls(f,hidden=64,kind="recurrent",max_ticks=16,idle_hidden=32)
    head=nn.Linear(64+QUERY_DIM+2,17)
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("fresh output")
    a.out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW([*model.parameters(),*head.parameters()],lr=.001,weight_decay=1e-4)
    rng=np.random.default_rng(0xD371+a.seed)
    data_hash=hashlib.sha256();aux_input_hash=hashlib.sha256();aux_target_hash=hashlib.sha256()
    grads={};seen=defaultdict(int);k_tick=defaultdict(int);progress=[];aux_counts=0
    start=time.perf_counter();cpu=time.process_time()
    for step in range(a.steps):
        if time.perf_counter()-start>=a.seconds:break
        cfg=training_config(step,a.steps,"staged")
        seeds=list(range(91_000_000+step*a.batch,91_000_000+(step+1)*a.batch))
        rows,x,mask=sample_batch("train",seeds,cfg)
        x.requires_grad_(step==0 or (cfg.family=="F05" and cfg.family not in seen))
        state=encode(model.foundation,x,mask)
        q,y,_=training_queries(rows,[s+44_000_000 for s in seeds],4,2)
        data_hash.update(digest_batch(rows,q,y).encode())
        r0=current_q(model,state,q);l0=batch_read(model,r0,q)
        k=int(rng.choice((0,4,8)));k_tick[str(k)]+=1
        lk=batch_read(model,model.think(r0,k),q)
        lmain=(.25*F.cross_entropy(l0.flatten(0,1),y.flatten())+.75*F.cross_entropy(lk.flatten(0,1),y.flatten())
               if k else F.cross_entropy(l0.flatten(0,1),y.flatten()))
        # Exactly two additional direct one-hop questions on LINK histories.
        # Both task labels use same 17-class projection & computation;
        # actual endpoint ID is used exclusively as trainer CE target.
        auxq,auxy=edge_questions(rows,[s+55_000_000 for s in seeds],2,a.edge_label)
        if auxq is not None:
            rr=current_q(model,state,auxq)
            pred=aux_logits(head,rr,auxq)
            laux=F.cross_entropy(pred.flatten(0,1),auxy.flatten())
            aux_input_hash.update(auxq.numpy().tobytes());aux_target_hash.update(auxy.numpy().tobytes())
            aux_counts+=auxy.numel()
            loss=lmain+.5*laux
            aux_acc=float((pred.argmax(-1)==auxy).float().mean())
        else:
            loss=lmain;aux_acc=None;laux=None
        opt.zero_grad(set_to_none=True);loss.backward()
        if step==0 or (cfg.family=="F05" and cfg.family not in seen) or step%100==0:
            v={n:float(p.grad.norm()) if p.grad is not None else None for n,p in model.named_parameters()}
            v.update({"aux."+n:float(p.grad.norm()) if p.grad is not None else None for n,p in head.named_parameters()})
            if x.grad is not None:v["per_event_grad_l2"]=x.grad.norm(dim=(0,2)).tolist()
            grads[str(step)]=v
        torch.nn.utils.clip_grad_norm_([*model.parameters(),*head.parameters()],1.)
        opt.step();seen[cfg.family]+=len(rows)
        if step==0 or (step+1)%100==0 or step+1==a.steps:
            row={"step":step+1,"K":k,"family":cfg.family,"main_loss":float(lmain.detach()),
                 "accuracy":float((lk.argmax(-1)==y).float().mean()),
                 "aux_loss":float(laux.detach()) if laux is not None else None,
                 "aux_accuracy":aux_acc,"wall_s":time.perf_counter()-start}
            if not a.smoke:
                row["valid_in_family"]=quick_dev(model,"query",8)
                snapshot(model,opt,a.out,step+1,{"address":a.address,"edge_label":a.edge_label,
                    "data_digest":data_hash.hexdigest(),"aux_input_digest":aux_input_hash.hexdigest(),
                    "aux_target_digest":aux_target_hash.hexdigest(),"rng_state":rng.bit_generator.state})
                save_aux(head,opt,a.out)
            with (a.out/"progress.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
            progress.append(row);print(row,flush=True)
    training_wall=time.perf_counter()-start;training_cpu=time.process_time()-cpu
    # Main model checkpoint has no train-only head. Save it separately for audit.
    path=a.out/"weights.npz";model.save(path)
    save_aux(head,opt,a.out)
    locked=load_role(path) if a.address=="role" else load_deliberation(path)
    configs=((Config("F02",4),Config("F05",4),Config("D03",4)) if a.smoke
             else tuple(dict.fromkeys(BASE_RETENTION_CONFIGS+TRAIN_CONFIGS))) # no OOD/TRANSFER peek for candidate choice
    dev={}
    for i,c in enumerate(configs):
        key=f"{c.family}_{c.entities}_{c.distractors}"
        dev[key]=evaluate_config(locked,c,"query",start=55_000_000+i*10_000,worlds=a.dev_worlds,
                                 batch=a.batch,nq=4,primary_k=8)
    auxdev=run_aux_dev(locked,head,a.edge_label,n=min(128,a.dev_worlds))
    with torch.no_grad():
        rr,xx,mm=sample_batch("dev",[77_000_001],Config("F05",4));ss=encode(locked.foundation,xx,mm);qq,_,_=query_batch(rr,[88_000_001],1)
        measured=benchmark_query(locked,ss,qq[:,0])
    manifest={"args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        "source_sha256":{str(x.relative_to(ROOT)):sha(x) for x in (
         ROOT/"p01_data.py",ROOT/"p01_schema.py",ROOT/"models/core.py",ROOT/"models/deliberation.py",
         ROOT/"models/role_matrix.py",ROOT/"models/deliberation_role.py",ROOT/"deliberation/run.py",Path(__file__).resolve())},
        "foundation_sha256":sha(a.foundation),"weights_sha256":sha(path),"aux_sha256":sha(a.out/"aux.latest.npz"),
        "total_steps":sum(k_tick.values()),"world_draws_per_family":dict(seen),"ticks":dict(k_tick),
        "main_data_digest":data_hash.hexdigest(),"aux_input_digest":aux_input_hash.hexdigest(),
        "aux_target_digest":aux_target_hash.hexdigest(),"aux_questions":aux_counts,
        "train_wall_s":training_wall,"train_cpu_s":training_cpu,"maxrss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "resources":model.resource_counts(),"train_only_aux_parameters":sum(p.numel() for p in head.parameters()),
        "query_measured_compute":measured,"actual_train_gradients":grads,
        "scope":"development variant only not G35 confirmation"}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    (a.out/"develop.json").write_text(json.dumps(dev,indent=2,allow_nan=False)+"\n")
    (a.out/"aux_dev.json").write_text(json.dumps(auxdev,indent=2,allow_nan=False)+"\n")
    print("saved",a.out,"auxiliary direct identity/value accuracy",auxdev["accuracy"],flush=True)

if __name__=="__main__":main()
