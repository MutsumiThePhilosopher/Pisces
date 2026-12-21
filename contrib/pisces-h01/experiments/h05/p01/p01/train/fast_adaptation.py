"""Controlled custom F07 fast-weight candidate training/evaluation.

NO CTM/CMM claims. Train only with explicit local budget/slot approved by root.
Blind evaluator receives seed via stdin after lock, never passes seeds/truth
to neural model. Shared event/query arrays only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from p01.models.custom_fast import FastWeightCore
from p01.models.upstream_interventions import model_digest
from p01.env.plastic_support import sample_support,sample_queries_after_encoding,world_hash
from models.core import Core

CONFIG_FAST={"key_dim":32,"value_dim":8,"key_hidden":64,"read_hidden":64}
CONFIG_GRU_BYTES={"kind":"gru","hidden":256,"read_hidden":64}
CONFIG_GRU_PARAM={"kind":"gru","hidden":32,"read_hidden":64}
TRAIN_SEEDS=(617,641,689)
KINDS=("fast","gru_bytes","gru_param")

def make_model(kind):
    if kind=="fast":return FastWeightCore(**CONFIG_FAST)
    if kind=="gru_bytes":return Core(**CONFIG_GRU_BYTES)
    if kind=="gru_param":return Core(**CONFIG_GRU_PARAM)
    raise ValueError(kind)

def state_bytes(s):
    return sum(t.numel()*t.element_size() for t in s.values())

def copied(s):return {k:t.clone() for k,t in s.items()}
def zero(s):return {k:torch.zeros_like(t) for k,t in s.items()}
def expand(s,n):return {k:t.repeat_interleave(n,dim=0) for k,t in s.items()}
def array(x):return torch.from_numpy(np.array(x,dtype=np.float32,copy=True))

def batch_data(split,seeds,mode,distractors):
    return [sample_support(split,int(seed),mode,distractors) for seed in seeds]

def encode(m,worlds,field,initial=None,disable_write=False):
    events=array(np.stack([getattr(w,field) for w in worlds],axis=1)) # T,B,E
    s=m.initialize(batch=len(worlds)) if initial is None else copied(initial)
    for x in events:s=m.observe(s,x,disable_write=disable_write)
    return s

def query_arrays(worlds,q_rng):
    # Only called after all selected historical snapshots have been encoded.
    seeds=q_rng.integers(0,2**31-1,size=len(worlds))
    qq=[sample_queries_after_encoding(w,int(k)) for w,k in zip(worlds,seeds)]
    return {
        "q":array(np.stack([q.features for q in qq])),
        "y_before":np.stack([q.truth_before for q in qq]),
        "y_after":np.stack([q.truth_after for q in qq]),
        "y_donor":np.stack([q.truth_donor for q in qq]),
        "strata":np.asarray([q.strata for q in qq]),
        "query_seeds":np.asarray(seeds,dtype=np.int64),
        "hashes":np.asarray([world_hash(w) for w in worlds]),
    }

def read_all(m,state,q,disable_fast=False):
    b,n,d=q.shape
    work=expand(state,n);q=q.reshape(b*n,d)
    if disable_fast:
        r=m.begin_query(work,q,disable_fast=True)
    else:r=m.begin_query(work,q)
    return m.readout_tensor(m.think(r,0)).reshape(b,n,-1)

def train_step(m,opt,worlds,q_rng,before_loss_weight=.25,debug=False):
    old=encode(m,worlds,"old")
    after=encode(m,worlds,"support",old)
    if debug:
        for x in after.values():
            if x.requires_grad:x.retain_grad()
    qs=query_arrays(worlds,q_rng)
    a=read_all(m,after,qs["q"])
    b=read_all(m,old,qs["q"])
    y=torch.from_numpy(qs["y_after"]).long();y0=torch.from_numpy(qs["y_before"]).long()
    # All queries have independent copies of same state; mean over worlds and queries.
    loss_a=F.cross_entropy(a.flatten(0,1),y.flatten())
    loss_b=F.cross_entropy(b.flatten(0,1),y0.flatten())
    loss=loss_a+before_loss_weight*loss_b
    opt.zero_grad();loss.backward()
    debug_record=None
    if debug:
        debug_record={"post_support_state_grad_l2":{k:None if x.grad is None else float(x.grad.norm()) for k,x in after.items()},
                      "parameter_grad_l2":{n:None if x.grad is None else float(x.grad.norm()) for n,x in m.named_parameters()}}
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    acc=(a.argmax(2)==y).float()
    qmask=np.asarray(qs["strata"])
    result={"loss":float(loss.detach()),"grad":float(grad.detach()),"after_acc":float(acc.mean()),
            "old":float(acc[torch.from_numpy(qmask=="old")].mean()),
            "new_seen":float(acc[torch.from_numpy(qmask=="new_seen")].mean())}
    if (qmask=="new_unseen").any():
        result["new_unseen"]=float(acc[torch.from_numpy(qmask=="new_unseen")].mean())
    if debug_record is not None:result["gradients"]=debug_record
    return result


@torch.inference_mode()
def dev_validation(m,kind):
    # Fixed log-only development worlds; never use independent confirmation.
    old_mode=m.training;m.eval();out={}
    try:
        for mode in ("association","affine"):
            wrng=np.random.default_rng(np.random.SeedSequence([0x7704,0 if mode=="association" else 1]))
            qrng=np.random.default_rng(np.random.SeedSequence([0x7705,0 if mode=="association" else 1]))
            worlds=batch_data("dev",wrng.integers(0,2**31-1,size=64),mode,8)
            old=encode(m,worlds,"old");after=encode(m,worlds,"support",old)
            qs=query_arrays(worlds,qrng);pred=read_all(m,after,qs["q"]).argmax(-1).numpy()
            before=read_all(m,old,qs["q"]).argmax(-1).numpy()
            acc={}
            for st in ("old","new_seen","new_unseen"):
                mask=qs["strata"]==st
                if mask.any():
                    acc[st]=float((pred[mask]==qs["y_after"][mask]).mean())
                    acc[st+"_before_vs_after_gold"]=float((before[mask]==qs["y_after"][mask]).mean())
            out[mode]=acc
    finally:m.train(old_mode)
    return out

def save_weights(m,path):
    w={k:v.detach().cpu().numpy() for k,v in m.state_dict().items()}
    np.savez_compressed(path,**w)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_weights(m,path):
    template=m.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(template):raise ValueError("weight keys")
        d={}
        for k,t in template.items():
            a=z[k]
            if a.dtype!=t.detach().cpu().numpy().dtype or a.shape!=tuple(t.shape) or not np.isfinite(a).all():
                raise ValueError("weight schema:"+k)
            d[k]=torch.from_numpy(a.copy())
    m.load_state_dict(d,strict=True)

def train(a):
    if a.seed not in TRAIN_SEEDS and not a.diagnostic:
        raise ValueError("not a predeclared normal training seed")
    if a.steps<=0 or a.max_wall<=0 or a.max_cpu<=0:raise ValueError("positive explicit budget required")
    torch.manual_seed(a.seed)
    # set before actual model init for deterministic learned weights
    m=make_model(a.kind);opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    wrng=np.random.default_rng(np.random.SeedSequence([0x7701,a.seed]))
    qrng=np.random.default_rng(np.random.SeedSequence([0x7702,a.seed]))
    drng=np.random.default_rng(np.random.SeedSequence([0x7703,a.seed]))
    history=[];validation=[];unique_world_draws=set();start_wall=time.monotonic();start_cpu=time.process_time()
    stop="requested_steps_complete";n=0;examples=0;draw_hash=hashlib.sha256()
    m.train()
    for i in range(a.steps):
        if time.monotonic()-start_wall>=a.max_wall or time.process_time()-start_cpu>=a.max_cpu:
            stop="budget_stop";break
        # Shared fixed mixed learning protocol; no adaptive confirmation selection.
        mode=("association","affine")[int(drng.integers(2))]
        distractors=(0,4,8)[int(drng.integers(3))]
        seeds=wrng.integers(0,2**31-1,size=a.batch)
        worlds=batch_data("train",seeds,mode,distractors)
        for w in worlds:
            wh=world_hash(w);draw_hash.update(wh.encode());unique_world_draws.add(wh)
        rec=train_step(m,opt,worlds,qrng,before_loss_weight=.25,debug=i in (0,a.steps-1) or i%500==0)
        rec.update(step=i,mode=mode,distractors=distractors)
        if i%20==0 or i==a.steps-1:history.append(rec)
        n=i+1;examples+=a.batch
        if n in (100,a.steps) or n%500==0:
            validation.append({"step":n,"development":dev_validation(m,a.kind)})
    a.out.mkdir(parents=True,exist_ok=True)
    weights_digest=save_weights(m,a.out/"weights.npz")
    manifest={"status":"TRAINED_CUSTOM_ONLY","kind":a.kind,"seed":a.seed,
              "protocol":"G7-custom-delta-v1","config":CONFIG_FAST if a.kind=="fast" else CONFIG_GRU_BYTES if a.kind=="gru_bytes" else CONFIG_GRU_PARAM,
              "steps":n,"requested_steps":a.steps,"stop_reason":stop,"batch":a.batch,"world_samples":examples,"unique_world_hashes":len(unique_world_draws),
              "lr":a.lr,"before_loss_weight":.25,"torch":torch.__version__,"numpy":np.__version__,"cpu_threads":a.threads,
              "wall_seconds":time.monotonic()-start_wall,"process_cpu_seconds":time.process_time()-start_cpu,
              "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "parameters":sum(x.numel() for x in m.parameters()),"state_bytes_per_world":state_bytes(m.initialize(batch=1)),
              "weights_sha256":weights_digest,"world_draw_hash":draw_hash.hexdigest(),"training_namespace":"train","source":"custom research not Sakana",
              "loss_history":history,"development_curve":validation}
    (a.out/"training.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("loss_history","development_curve")},ensure_ascii=False),flush=True)

@torch.inference_mode()
def evaluate_batch(m,kind,worlds,q_rng):
    t_start=time.perf_counter()
    initial=m.initialize(batch=len(worlds))
    old=encode(m,worlds,"old",initial)
    after=encode(m,worlds,"support",old)
    t_native=time.perf_counter()-t_start
    donor=encode(m,worlds,"donor_support",old)
    freeze=encode(m,worlds,"support",old,disable_write=True)
    # All snapshots (incl. whole-disabled) completed before q generation.
    ignored_old=encode(m,worlds,"old",initial,disable_write=True)
    no_history=encode(m,worlds,"support",ignored_old,disable_write=True)
    qs=query_arrays(worlds,q_rng)
    q=qs.pop("q")
    logits={}
    for name,s in (("before",old),("native",after),("donor_native",donor),
                   ("support_frozen",freeze),("history_all_disabled",no_history),
                   ("clear_state",zero(after)),("swap_state",donor)):
        t0=time.perf_counter();logits[name]=read_all(m,s,q)
        if name=='native':native_query_s=time.perf_counter()-t0
    if kind=="fast":
        # P is sole activated state, so P clear == zero state; swap == donor state.
        # Query disable bypasses actual consumed W+P layer, equal to W-only.
        logits["query_P_off"]=read_all(m,after,q,disable_fast=True)
        logits["query_P_clear"]=read_all(m,zero(after),q)
        logits["query_P_swap"]=read_all(m,{"P":donor["P"].clone()},q)
        assert torch.equal(logits["query_P_off"],logits["query_P_clear"])
        assert torch.equal(logits["query_P_swap"],logits["swap_state"])
        assert torch.equal(logits["support_frozen"],logits["before"])
    qs["queries"]=q.numpy()
    qs["timing/native_history_seconds_per_world"]=np.full(len(worlds),t_native/len(worlds))
    qs["timing/native_8query_seconds_per_world"]=np.full(len(worlds),native_query_s/len(worlds))
    for name,z in logits.items():
        if not torch.isfinite(z).all():raise RuntimeError("nonfinite")
        qs["pred/"+name]=z.argmax(dim=-1).cpu().numpy()
        qs["prob/"+name]=z.softmax(-1).cpu().numpy().astype(np.float32)
    return qs

def summarize(arr):
    result={}
    y=arr["y_after"];before=arr["y_before"];donor=arr["y_donor"];strata=arr["strata"]
    for k,p in arr.items():
        if not k.startswith("pred/"):continue
        label=k.split("/",1)[1]
        cells={}
        target=donor if label=="donor_native" else y
        if label=="before":target=before
        for st in ("old","new_seen","new_unseen"):
            mask=strata==st
            if not mask.any():continue
            pred=p[mask];g=target[mask]
            cells[st]={"n":int(mask.sum()),"accuracy":float((pred==g).mean())}
            if label=="before" and st!="old":
                cells[st]["accuracy_vs_eventual_new_gold"]=float((pred==y[mask]).mean())
            if label in ("query_P_swap","swap_state") and st!="old":
                pair=mask&(y!=donor)
                cells[st]["different_answer_pairs"]=int(pair.sum())
                cells[st]["donor_accuracy"]=float((p[pair]==donor[pair]).mean())
            prob=arr["prob/"+label][mask]
            cells[st]["nll"]=float(-np.log(np.clip(prob[np.arange(len(g)),g],1e-9,1)).mean())
        result[label]=cells
    result["old_retention_native_delta"]=result["native"]["old"]["accuracy"]-result["before"]["old"]["accuracy"]
    return result

def evaluate(a):
    m=make_model(a.kind)
    manifest=json.loads((a.checkpoint/"training.json").read_text())
    if manifest["kind"]!=a.kind or manifest["protocol"]!="G7-custom-delta-v1":raise ValueError("checkpoint mismatch")
    path=a.checkpoint/"weights.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest["weights_sha256"]:raise ValueError("weight hash")
    load_weights(m,path);m.eval()
    original=model_digest(m)
    if a.blind:
        if a.dev_seed is not None:raise ValueError("blind evaluator seed only via stdin")
        master=int(sys.stdin.readline().strip())
        cases=(("confirm_iid","association",8),("confirm_iid","association",0),("confirm_iid","association",32),
               ("confirm_iid","affine",8),("confirm_combo","affine",8))
    else:
        if a.dev_seed is None:raise ValueError("dev seed required")
        master=a.dev_seed
        cases=(("dev","association",0),("dev","association",8),("dev","association",32),("dev","affine",8))
    a.out.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic();cpu_begin=time.process_time();out=[]
    for i,(split,mode,d) in enumerate(cases):
        # Paired seed namespace identical across model kinds and all train seeds.
        group=0 if mode=='association' else 2 if split=='confirm_combo' else 1
        # Preserve the same ground-truth mapping and q across 0/8/32 noise controls.
        wrng=np.random.default_rng(np.random.SeedSequence([0x7721,master,group]))
        qrng=np.random.default_rng(np.random.SeedSequence([0x7722,master,group]))
        cols={};n=0
        # no adaptive candidate selection; early resource stop yields PARTIAL
        for j in range(0,a.worlds,a.batch):
            if time.monotonic()-begin>=a.max_wall or time.process_time()-cpu_begin>=a.max_cpu:break
            size=min(a.batch,a.worlds-j)
            seeds=wrng.integers(0,2**31-1,size=size)
            worlds=batch_data(split,seeds,mode,d)
            vals=evaluate_batch(m,a.kind,worlds,qrng)
            for k,v in vals.items():cols.setdefault(k,[]).append(v)
            n+=size
        if n==0:
            out.append({"split":split,"mode":mode,"distractors":d,"n":0,"status":"NOT_RUN"});continue
        arr={k:np.concatenate(v,axis=0) for k,v in cols.items()}
        f=a.out/f"case{i}_{split}_{mode}_d{d}.npz"
        np.savez_compressed(f,**arr)
        out.append({"split":split,"mode":mode,"distractors":d,"n":n,"status":"COMPLETE" if n==a.worlds else "PARTIAL",
                    "raw_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"raw_file":f.name,"metrics":summarize(arr),
                    "native_history_seconds_per_world":float(arr["timing/native_history_seconds_per_world"].mean()),
                    "native_8query_seconds_per_world":float(arr["timing/native_8query_seconds_per_world"].mean())})
    if model_digest(m)!=original:raise RuntimeError("slow weights changed during evaluation")
    summary={"protocol":"G7-custom-delta-v1","kind":a.kind,"train_seed":manifest["seed"],
             "frozen_checkpoint_hash":manifest["weights_sha256"],"seed_commitment":hashlib.sha256(str(master).encode()).hexdigest(),
             "scope":"blind independent evaluator" if a.blind else "development only","equal_bytes":manifest["state_bytes_per_world"],
             "weight_digest_before_after":original,"worlds_per_case_requested":a.worlds,
             "case_results":out,"wall_seconds":time.monotonic()-begin,"process_cpu_seconds":time.process_time()-cpu_begin,
             "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (a.out/"evaluation.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!="case_results"},ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("train","evaluate"):
        a=sub.add_parser(name)
        a.add_argument("--kind",choices=KINDS,required=True)
        a.add_argument("--out",type=Path,required=True)
        a.add_argument("--batch",type=int,default=32)
        a.add_argument("--threads",type=int,default=1,choices=(1,2))
        a.add_argument("--max-wall",type=float,required=True)
        a.add_argument("--max-cpu",type=float,required=True)
    t=sub.choices["train"]
    t.add_argument("--seed",type=int,required=True);t.add_argument("--steps",type=int,required=True)
    t.add_argument("--lr",type=float,default=.002);t.add_argument("--diagnostic",action="store_true")
    e=sub.choices["evaluate"]
    e.add_argument("--checkpoint",type=Path,required=True);e.add_argument("--worlds",type=int,required=True)
    e.add_argument("--blind",action="store_true");e.add_argument("--dev-seed",type=int)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(getattr(a,"seed",0));torch.use_deterministic_algorithms(True)
    if a.batch<=0:raise ValueError("batch")
    if a.command=="train":train(a)
    else:evaluate(a)
if __name__=="__main__":main()
