"""Conditional G35 development from independently verified D01 context-write model."""
import argparse,hashlib,json,resource,time,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from deliberation.context_query_adapter import adapt
from models.deliberation_context import load_core
from train.foundation import sample_batch,encode,digest_batch,Config
from deliberation.run import (BASE_RETENTION_CONFIGS,training_queries,current_q,batch_read,
   evaluate_config,benchmark_query,quick_dev,snapshot,sha,check_gate)
CFG=(Config("F01",1),Config("F02",4),Config("F03",4),Config("F04",4,32),
     Config("F05",4),Config("F06",4),Config("D01",4),Config("D02",4),Config("D03",4),
     Config("F07",4),Config("D01",4),Config("D02",4),Config("D03",4))
def main():
    p=argparse.ArgumentParser();p.add_argument("--foundation",type=Path,required=True);p.add_argument("--gate-evidence",type=Path,required=True)
    p.add_argument("--kind",choices=("shallow","recurrent","ff"),required=True)
    p.add_argument("--seed",type=int,default=11);p.add_argument("--steps",type=int,default=2000);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--dev-worlds",type=int,default=64);p.add_argument("--seconds",type=float,default=390);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if not 1<=a.steps<=2000 or not 1<=a.batch<=128 or not 1<=a.dev_worlds<=2048:raise ValueError("resource limits")
    if a.smoke and (a.steps>100 or a.dev_worlds>16):raise ValueError("smoke")
    check_gate(a.gate_evidence,a.foundation)
    if json.loads(a.gate_evidence.read_text()).get("D01")!="PASS":raise ValueError("Independent D01 not PASS")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(a.seed+60000);np.random.seed(a.seed)
    mod=adapt(a.foundation,a.kind,seed=a.seed+60000)
    if mod.foundation.context_mode!="state":raise ValueError("accepted context state source expected")
    opt=torch.optim.AdamW(mod.parameters(),lr=.001,weight_decay=1e-4)
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("fresh output")
    a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(a.seed+0xD011);dg=hashlib.sha256();seen=defaultdict(int);ticks=defaultdict(int);grads={};done=0
    family_logs=defaultdict(list);start=time.perf_counter();cpu=time.process_time()
    for step in range(a.steps):
        if time.perf_counter()-start>=a.seconds:break
        cfg=CFG[step%len(CFG)];ss=list(range(201_000_000+step*a.batch,201_000_000+(step+1)*a.batch))
        rows,x,mask=sample_batch("train",ss,cfg);x.requires_grad_(step<13 or step%100==0)
        state=encode(mod.foundation,x,mask);q,y,_=training_queries(rows,[v+44_000_000 for v in ss],4,2)
        dg.update(digest_batch(rows,q,y).encode())
        r=current_q(mod,state,q);z0=batch_read(mod,r,q)
        k=int(rng.choice((0,4,8)));k=0 if a.kind=="shallow" else k;ticks[str(k)]+=1
        z=batch_read(mod,mod.think(r,k),q);main_loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        loss=.75*main_loss+.25*F.cross_entropy(z0.flatten(0,1),y.flatten()) if k else main_loss
        opt.zero_grad(set_to_none=True);loss.backward()
        if x.requires_grad:
            grads[str(step)]={n:float(v.grad.norm()) if v.grad is not None else None for n,v in mod.named_parameters()}
            grads[str(step)]["per_event_grad_l2"]=x.grad.norm(dim=(0,2)).tolist()
        torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step();seen[cfg.family]+=len(rows);done+=1
        family_logs[cfg.family].append([float(loss.detach()),float((z.argmax(-1)==y).float().mean()),float((z0.argmax(-1)==y).float().mean())])
        if step==0 or done%100==0 or done==a.steps:
            means={f:np.mean(v,axis=0).tolist() for f,v in family_logs.items()};family_logs.clear()
            row={"step":done,"K":k,"family_interval_mean_loss_accuracy_K0":means,"wall_s":time.perf_counter()-start}
            if not a.smoke:
                row["valid_in_family"]=quick_dev(mod,"query",0 if a.kind=="shallow" else 8)
                snapshot(mod,opt,a.out,done,{"kind":a.kind,"data_digest":dg.hexdigest(),"rng_state":rng.bit_generator.state})
            with (a.out/"progress.jsonl").open("a") as h:h.write(json.dumps(row,allow_nan=False)+chr(10))
            print(row,flush=True)
    wall=time.perf_counter()-start;ct=time.process_time()-cpu
    mod.save(a.out/"weights.npz");mod=load_core(a.out/"weights.npz")
    specs=(Config("F02",4),Config("D01",4),Config("D03",4)) if a.smoke else tuple(dict.fromkeys(BASE_RETENTION_CONFIGS+CFG))
    dev={f"{c.family}_{c.entities}_{c.distractors}":evaluate_config(mod,c,"query",start=55_000_000+i*10000,
         worlds=a.dev_worlds,batch=a.batch,nq=4,primary_k=0 if a.kind=="shallow" else 8) for i,c in enumerate(specs)}
    with torch.no_grad():
        rr,xx,mm=sample_batch("dev",[77000001],Config("D03",4));ss=encode(mod.foundation,xx,mm);qq,_,_=training_queries(rr,[88000001],1,0)
        measure=benchmark_query(mod,ss,qq[:,0])
    paths=(Path(__file__).resolve(),ROOT/"p01_data.py",ROOT/"p01_schema.py",ROOT/"models/core.py",ROOT/"models/deliberation.py",
        ROOT/"models/role_matrix.py",ROOT/"models/context_write_matrix.py",ROOT/"models/deliberation_context.py",ROOT/"deliberation/context_query_adapter.py",
        ROOT/"deliberation/run.py",ROOT/"prereg/context_to_deliberation_followup.md")
    manifest={"args":vars(a),"source_sha256":{str(x.relative_to(ROOT)):sha(x) for x in paths},"foundation_sha256":sha(a.foundation),
        "gate_sha256":sha(a.gate_evidence),"weights_sha256":sha(a.out/"weights.npz"),"data_digest":dg.hexdigest(),
        "actual_steps":done,"world_draws_per_family":dict(seen),"sampled_ticks":dict(ticks),"train_wall_s":wall,"train_cpu_s":ct,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"training_gradients":grads,"model_resources":mod.resource_counts(),
        "context_resources":mod.foundation.context_resources(),"actual_query_compute":measure,"scope":"in-family_development_only"}
    for name,obj in (("manifest",manifest),("develop",dev)):(a.out/(name+".json")).write_text(json.dumps(obj,default=str,indent=2,allow_nan=False)+chr(10))
    print("saved",a.out,"steps",done,flush=True)
if __name__=="__main__":main()
