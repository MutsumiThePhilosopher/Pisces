#!/usr/bin/env python3
"""Role-aware composite D01 plus mixed retention; separate fixed development protocol."""
import argparse,hashlib,json,resource,time,sys,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core,replicate_state
from models.context_write_matrix import from_base
from models.deliberation_context import ContextDeliberation,load_core as load_context
from train.foundation import sample_batch,encode,digest_batch,query_batch,Config
from p01_data import oracle
from p01_schema import decode_event
from deliberation.retention_probe import run as mixed_retention_probe
from deliberation.run import BASE_RETENTION_CONFIGS,training_queries,current_q,batch_read,evaluate_config,snapshot,check_gate,sha
STATIC=(Config("F01",1),Config("F02",4),Config("F03",4),Config("F04",4,32),
        Config("F05",4),Config("F05",4),Config("F05",4))
MIXED=(Config("D01",4),Config("F05",4),Config("D01",4),Config("F02",4),Config("F05",4),
       Config("D01",4),Config("F04",4,32),Config("D01",4),Config("F07",4),Config("F05",4))
CONFIGS=STATIC+MIXED
def training_cfg(step,steps):
    cut=int(steps*.4)
    return STATIC[step%len(STATIC)] if step<cut else MIXED[(step-cut)%len(MIXED)]
def read(mod,s,q):
    return batch_read(mod,current_q(mod,s,q),q)
def encode_cf(mod,x,mask,over):
    s=mod.initialize(batch=x.shape[0])
    for t in range(x.shape[1]):
        ns=mod.observe(s,x[:,t],context_override=over)
        s={k:torch.where(mask[:,t].reshape((-1,)+(1,)*(v.ndim-1)),ns[k],v)
           for k,v in s.items()}
    return s
def causal_dev(mod,n,batch):
    preds=defaultdict(list);labels=[];world=[];changed=[];acted=[];initial_labels=[]
    with torch.no_grad():
        for i in range(0,n,batch):
            ss=list(range(99_100_000+i,99_100_000+min(n,i+batch)))
            rows,x,m=sample_batch("dev",ss,Config("D01",4))
            modes=("intact","zero","x_control","swap")
            states={mode:encode(mod.foundation,x,m) if mode=="intact" else encode_cf(mod.foundation,x,m,mode) for mode in modes}
            q,y,_=query_batch(rows,[v+1020000 for v in ss],4)
            labels.extend(y.tolist());world.extend(ss)
            # Evaluator only: detect actual transition effect and action exposure.
            for i,(h,_truth) in enumerate(rows):
                ev=[decode_event(e) for e in h.events]
                first=next(j for j,e in enumerate(ev) if e["op"]=="TRANSITION")
                old=[oracle(h.events[:first],v.numpy(),h.nvalues) for v in q[i]]
                initial_labels.append(old)
                changed.append([a!=int(b) for a,b in zip(old,y[i])])
                # Current query entity one-hot indexes public query fields.
                acted_entities={e["entity"] for e in ev if e["op"]=="TRANSITION"}
                acted.append([int(v[4:20].argmax()) in acted_entities for v in q[i]])
            for mode,s in states.items():
                preds[mode].extend(read(mod,s,q).argmax(-1).tolist())
    y=np.asarray(labels)
    change_mask=np.asarray(changed,bool);act_mask=np.asarray(acted,bool)
    def scored(v):
        z=np.asarray(v);ok=z==y
        return {"prediction":v,"accuracy":float(ok.mean()),"changed_accuracy":float(ok[change_mask].mean()) if change_mask.any() else None,
                "unacted_accuracy":float(ok[~act_mask].mean()) if (~act_mask).any() else None,
                "acted_accuracy":float(ok[act_mask].mean()) if act_mask.any() else None,
                "old_value_answer_rate_on_changed":float((z[change_mask]==np.asarray(initial_labels)[change_mask]).mean()) if change_mask.any() else None}
    return {"seed_list":world,"labels":labels,"initial_labels":initial_labels,"changed_mask":changed,"acted_mask":acted,
            "changed_n":int(change_mask.sum()),"acted_n":int(act_mask.sum()),"conditions":{k:scored(v) for k,v in preds.items()}}
def main():
    p=argparse.ArgumentParser();p.add_argument("--foundation",type=Path,required=True);p.add_argument("--gate-evidence",type=Path,required=True)
    p.add_argument("--mode",choices=("state","x_control"),required=True);p.add_argument("--address",choices=("role",),default="role")
    p.add_argument("--seed",type=int,default=47);p.add_argument("--steps",type=int,default=4000);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--dev-worlds",type=int,default=64);p.add_argument("--seconds",type=float,default=480);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.smoke and (a.steps>100 or a.dev_worlds>16):raise ValueError("smoke limit")
    if a.batch<2 or a.dev_worlds%a.batch and a.dev_worlds%a.batch<2:raise ValueError("donor needs 2")
    if not 1<=a.steps<=4000:raise ValueError("steps")
    check_gate(a.gate_evidence,a.foundation);torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed+6000)
    f=from_base(load_core(a.foundation),mode=a.mode,address=a.address)
    torch.manual_seed(a.seed+51200)
    mod=ContextDeliberation(f,kind="shallow",hidden=64)
    opt=torch.optim.AdamW(mod.parameters(),lr=.001,weight_decay=1e-4)
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("fresh output")
    a.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();cpu=time.process_time()
    dg=hashlib.sha256();seen=defaultdict(int);grads={};done=0;family_history=defaultdict(list)
    for step in range(a.steps):
        if time.perf_counter()-start>=a.seconds:break
        cfg=training_cfg(step,a.steps);ss=list(range(301_000_000+step*a.batch,301_000_000+(step+1)*a.batch))
        rows,x,m=sample_batch("train",ss,cfg)
        x.requires_grad_(step<=2 or step%100==1)
        s=encode(f,x,m);q,y,_=training_queries(rows,[v+100_000_000 for v in ss],4,2)
        dg.update(digest_batch(rows,q,y).encode())
        z=read(mod,s,q);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward()
        if x.requires_grad:
            grads[str(step)]={k:float(v.grad.norm()) if v.grad is not None else None for k,v in mod.named_parameters()}
            grads[str(step)]["per_event_gradient"]=x.grad.norm(dim=(0,2)).tolist()
        torch.nn.utils.clip_grad_norm_(mod.parameters(),1);opt.step();seen[cfg.family]+=len(rows);done+=1;family_history[cfg.family].append([float(loss.detach()),float((z.argmax(-1)==y).float().mean())])
        if step==0 or done%100==0 or done==a.steps:
            row={"step":done,"family":cfg.family,"family_interval_mean_loss_accuracy":{k:np.mean(v,axis=0).tolist() for k,v in family_history.items()}};family_history.clear()
            if not a.smoke:
                snapshot(mod,opt,a.out,done,{"mode":a.mode,"address":a.address,"data_digest":dg.hexdigest()})
                if done in (1000,2000,3000,4000):
                    # Preserve exact optimizer/model state at fixed milestones; no posthoc tuning.
                    cp=a.out/f"checkpoint-step{done}";cp.mkdir(exist_ok=False)
                    for fn in ("latest.weights.npz","latest.optim.npz","latest.json"):shutil.copy2(a.out/fn,cp/fn)
                    with torch.no_grad():
                        cd=causal_dev(mod,16,16)
                        mr=mixed_retention_probe(mod,"delib",16,0)
                    (cp/"dev_D01_causal.json").write_text(json.dumps(cd,indent=2,allow_nan=False)+chr(10))
                    (cp/"dev_mixed_retention.json").write_text(json.dumps(mr,indent=2,allow_nan=False)+chr(10))
                    row["fixed_D01_probe"]={k:{x:v for x,v in t.items() if x!="prediction"} for k,t in cd["conditions"].items()}
                    row["fixed_mixed_probe"]={k:{"before":v["before_accuracy"],"after":v["after_accuracy"]} for k,v in mr.items()}
            with (a.out/"progress.jsonl").open("a") as h:h.write(json.dumps(row)+chr(10))
            print(row,flush=True)
    train_wall=time.perf_counter()-start;train_cpu=time.process_time()-cpu
    mod.save(a.out/"weights.npz");mod=load_context(a.out/"weights.npz")
    cs=(Config("D01",4),Config("F02",4)) if a.smoke else tuple(dict.fromkeys(BASE_RETENTION_CONFIGS+CONFIGS))
    dev={f"{c.family}_{c.entities}_{c.distractors}":evaluate_config(mod,c,"query",start=55_000_000+i*10000,worlds=a.dev_worlds,batch=a.batch,nq=4,primary_k=0) for i,c in enumerate(cs)}
    causal=causal_dev(mod,a.dev_worlds,a.batch)
    manifest={"args":vars(a),"source_sha256":{str(x.relative_to(ROOT)):sha(x) for x in (Path(__file__).resolve(),ROOT/"p01_data.py",ROOT/"p01_schema.py",ROOT/"models/core.py",ROOT/"models/deliberation.py",ROOT/"models/role_matrix.py",ROOT/"models/context_write_matrix.py",ROOT/"models/deliberation_context.py",ROOT/"deliberation/run.py",ROOT/"prereg/context_role_composite_development.md")},
              "foundation_sha256":sha(a.foundation),"weights_sha256":sha(a.out/"weights.npz"),"data_digest":dg.hexdigest(),"actual_steps":done,"world_draws_per_family":dict(seen),"train_wall_s":train_wall,"train_cpu_s":train_cpu,"maxrss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"train_gradients":grads,"resource_counts":mod.resource_counts(),"context_resources":mod.foundation.context_resources(),"scope":"composite_development_only"}
    for name,obj in (("manifest",manifest),("develop",dev),("context_ablation",causal)):
        (a.out/(name+".json")).write_text(json.dumps(obj,default=str,indent=2,allow_nan=False)+chr(10))
    print("causal", {k:v["accuracy"] for k,v in causal["conditions"].items()})
if __name__=="__main__":main()
