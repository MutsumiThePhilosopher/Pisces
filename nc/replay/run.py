"""Train/evaluate independent seeded CPU baselines, with complete paired controls."""
from __future__ import annotations
import argparse, hashlib, json, os, resource, time, platform, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from data import *
from core import NeuralCore, encode_history, analytical_macs

KIND_SIZES={"gru":(64,64),"lstm":(32,64),"static":(64,64),"stateless":(64,64),
            # FF readout MAC approximately matches 4 extra GRU ticks, without persistent state updates
            "gru_ff4":(64,804)}
TICKS=(0,1,2,4,8)
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dataset_hash(x,q,y):
    return hashlib.sha256(x.tobytes()+q.tobytes()+y.tobytes()).hexdigest()
def state_bytes(s):
    return sum(x.numel()*x.element_size() for x in s.values())
def scores(logits,y):
    p=F.softmax(logits,dim=-1).detach().cpu().numpy()
    predicted=p.argmax(-1); y=np.asarray(y)
    return {"accuracy":float((predicted==y).mean()),
            "brier":float(np.square(p-np.eye(4)[y]).sum(-1).mean()),
            "nll":float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-9)).mean()),
            "n":len(y),"predicted":predicted.astype(int).tolist(),
            "gold_probability":p[np.arange(len(y)),y].astype(float).tolist()}
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def tensors(a):
    return [torch.from_numpy(x) for x in a]

def eval_control(core,x,q,y,cases,batch=128):
    # synthetic evaluator-owned interventions; readout only sees s + q.
    grouped={}; result={}; start=time.perf_counter()
    xcf=np.stack([np.stack(paired_counterfactual(c)[0]) for c in cases])
    ycf=(y+1)%4
    with torch.no_grad():
        s=encode_history(core,torch.as_tensor(x)); sc=encode_history(core,torch.as_tensor(xcf))
        q=torch.as_tensor(q)
        # exact fixed input, different valid pasts: correct both and changed prediction
        p=core.readout_tensor(s,q); pc=core.readout_tensor(sc,q)
        ypred=p.argmax(-1).numpy(); pc_pred=pc.argmax(-1).numpy()
        pair={"both_correct":float(((ypred==y)&(pc_pred==ycf)).mean()),
              "changed_prediction":float((ypred!=pc_pred).mean()),
              "cf_accuracy":float((pc_pred==ycf).mean()),
              "base_predictions":ypred.tolist(),"cf_predictions":pc_pred.tolist(),
              "cf_target":ycf.tolist()}
        controls={}
        for t in TICKS:
            st=core.advance(s,t,t); controls[f"ticks{t}"]=core.readout_tensor(st,q)
        controls["zero"]=core.readout_tensor(core.initialize(batch=len(y)),q)
        controls["swapped_cf"]=pc
        # Frozen after first 4 input events, not zero-only. Same actual queries.
        sub=encode_history(core,torch.as_tensor(x[:,:4])); controls["freeze_after_4"]=core.readout_tensor(sub,q)
        # Independent coordinate shuffle preserving numeric distribution.
        perm=torch.randperm(core.hidden,generator=torch.Generator().manual_seed(9201))
        sh={k:(a[:,perm] if a.shape[1]==core.hidden else a) for k,a in s.items()}
        controls["shuffle_coords"]=core.readout_tensor(sh,q)
        # Additional input perturbation: repeated latest event violates N-closed, diagnostic only
        rep=s
        for i in range(4): rep=core.observe(rep,torch.as_tensor(x[:,-1]))
        controls["repeat_latest_4_Hmixed_diagnostic"]=core.readout_tensor(rep,q)
        # Freeze vs no-event elapsed-only: no learned ticks, same final query and history.
        controls["silent_frozen"]=p
        controls["silent_4_ticks"]=controls["ticks4"]
        drift={str(t):float(torch.linalg.vector_norm(core.advance(s,t,t)["h"]-s["h"],dim=-1).mean()) for t in TICKS}
        sv=core.checkpoint({k:a[:1] for k,a in s.items()})
        restored=core.restore(sv)
        ck_equal=bool(np.array_equal(core.readout(restored,q[0].numpy()),core.readout({k:a[:1] for k,a in s.items()},q[0].numpy())))
        for f in FAMILIES+(TRANSFER,):
            ix=np.asarray([i for i,c in enumerate(cases) if c.history.family==f])
            grouped[f]={"controls":{k:scores(v[ix],y[ix]) for k,v in controls.items()},
                        "pair":{"both_correct":float(((ypred[ix]==y[ix])&(pc_pred[ix]==ycf[ix])).mean()),
                                "changed_prediction":float((ypred[ix]!=pc_pred[ix]).mean()),
                                "cf_accuracy":float((pc_pred[ix]==ycf[ix]).mean())}}
        # Inference latency measured on single sample, fresh state incl history encoding,
        # exact same model one event consumed once.
        sx=torch.as_tensor(x[:1]); sq=q[:1]
        latency={}
        for t in (0,4,8):
            ts=time.perf_counter()
            for _ in range(16):
                h=encode_history(core,sx); _=core.readout_tensor(core.advance(h,t,t),sq)
            latency[str(t)]=(time.perf_counter()-ts)/16
        for k,v in controls.items(): result[k]=scores(v,y)
    return {"state_bytes":state_bytes({k:v[:1] for k,v in s.items()}),"state_shapes":{k:list(v[:1].shape) for k,v in s.items()},
            "aggregate":result,"by_family":grouped,"paired_counterfactual":pair,"drift_l2":drift,
            "checkpoint_roundtrip_exact":ck_equal,"inference_s_per_single_episode":latency,
            "eval_wall_s":time.perf_counter()-start}

def run_one(kind,seed,args,train,val,test,cases,out):
    seed_all(seed);h,r=KIND_SIZES[kind]
    core=NeuralCore(kind,h,r); opt=torch.optim.AdamW(core.parameters(),lr=.004,weight_decay=1e-4)
    x,q,y=tensors(train); tx,tq,ty=tensors(val); losses=[]; grad={}
    gen=torch.Generator().manual_seed(seed+6000); rng=np.random.default_rng(seed+7100)
    t0=time.perf_counter(); max_rss_before=rss()
    gradient_history=[]
    for ep in range(args.epochs):
        core.train(); ids=torch.randperm(len(y),generator=gen); loss_sum=0
        for off in range(0,len(y),args.batch):
            ix=ids[off:off+args.batch]
            hstate=encode_history(core,x[ix])
            if ep==0 and off==0 and hstate["h"].requires_grad: hstate["h"].retain_grad()
            # tick count chosen before readout, independent of q/y.
            n=int(rng.choice(TICKS)); s=core.advance(hstate,n,n)
            logits=core.readout_tensor(s,q[ix]); loss=F.cross_entropy(logits,y[ix]); opt.zero_grad()
            loss.backward()
            if ep==0 and off==0:
                grad={k:float(v.grad.norm()) if v.grad is not None else None for k,v in core.named_parameters()}
                if hstate["h"].grad is not None: grad["pre_silent_state_h"]=float(hstate["h"].grad.norm())
                grad["first_training_ticks"]=n
            torch.nn.utils.clip_grad_norm_(core.parameters(),1.0);opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        core.eval()
        with torch.no_grad():
            hs=encode_history(core,tx); vl=core.readout_tensor(core.advance(hs,4,4),tq)
            v_loss=float(F.cross_entropy(vl,ty)); v_acc=float((vl.argmax(-1)==ty).float().mean())
        losses.append({"epoch":ep+1,"train_loss":loss_sum/len(y),"valid_loss_fixed4":v_loss,"valid_accuracy_fixed4":v_acc})
    train_time=time.perf_counter()-t0
    # Explicit causal gradients to oldest visible event and silent state; no solver.
    core.zero_grad(set_to_none=True)
    xe=x[:16].clone().requires_grad_()
    ss=encode_history(core,xe); s4=core.advance(ss,4,4)
    loss=F.cross_entropy(core.readout_tensor(s4,q[:16]),y[:16]);loss.backward()
    gradient_history=([float(z) for z in xe.grad.norm(dim=(0,2))] if xe.grad is not None else None)
    core.eval()
    ck=out/f"{kind}-s{seed}.npz";core.save(ck)
    result=eval_control(core,*test,cases)
    return {"kind":kind,"seed":seed,"parameters":sum(p.numel() for p in core.parameters()),
            "macs":{str(t):analytical_macs(core,args.length,t) for t in TICKS},"hidden":h,"read_hidden":r,
            "model_file":ck.name,"model_sha256":sha(ck),
            "train_wall_s":train_time,"maxrss_kib_process":rss(),"maxrss_kib_before":max_rss_before,
            "first_step_gradient_norms":grad,"per_event_gradient_l2_after_train_at_4_ticks":gradient_history,
            "epochs":losses,"results":result}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="result")
    ap.add_argument("--seeds",nargs="+",type=int,default=[11,23,47])
    ap.add_argument("--kinds",nargs="+",choices=KIND_SIZES,default=list(KIND_SIZES))
    ap.add_argument("--epochs",type=int,default=18);ap.add_argument("--batch",type=int,default=64)
    ap.add_argument("--train-n",type=int,default=384);ap.add_argument("--valid-n",type=int,default=64)
    ap.add_argument("--test-n",type=int,default=128);ap.add_argument("--length",type=int,default=18)
    ap.add_argument("--threads",type=int,choices=[1,2],default=1)
    args=ap.parse_args(); torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train=arrays(dataset("train",args.train_n,args.length));v=arrays(dataset("valid",args.valid_n,args.length))
    cases=dataset("test",args.test_n,args.length,True);test=arrays(cases)
    manifest={"format":1,"args":vars(args),"torch":torch.__version__,"numpy":np.__version__,
              "python":sys.version,"platform":platform.platform(),"cuda_available":torch.cuda.is_available(),
              "dataset_sha256":{"train":dataset_hash(*train),"valid":dataset_hash(*v),"test":dataset_hash(*test)},
              "split_world_and_source_namespace":["train","valid","test"],"test_transfer_family":TRANSFER,
              "rule_split_counts":{k:len(v) for k,v in RULE_SPLITS.items()},
              "training_family":FAMILIES,"readout_classes":4,"schema":SCHEMA,"train_optimizer":"AdamW lr .004; wd .0001; clip 1.0",
              "control":"matched world/query, all outputs; no oracle stopping; synthetic only",
              "test_case_ids":[c.history.world for c in cases],"test_labels":test[2].tolist()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for kind in args.kinds:
        for seed in args.seeds:
            result=run_one(kind,seed,args,train,v,test,cases,out)
            (out/f"{kind}-s{seed}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            f={k:round(m["controls"]["ticks4"]["accuracy"],3) for k,m in result["results"]["by_family"].items()}
            print(kind,seed,"train seconds",round(result["train_wall_s"],1),"test@",f,flush=True)

if __name__=="__main__": main()
