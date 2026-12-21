#!/usr/bin/env python3
"""Isolated upstream-cell CPU mechanism probe (not paper benchmark replication).
The actual pinned upstream cells run unmodified. A custom episode generator,
classification head and ablation wrapper test held-out associative recall.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import types
import numpy as np

# Must set before import torch; no GPU execution.
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
PINS = {
    "cmm": ("continuous-memory-machines", "2bdb6a4d9720aa5014cdb13fc9edcea701952fc7"),
    "plastic": ("plastic-rnns", "bbd20a0cefab40398e27b8118ecd2ed92d5729c0"),
}
K = 4
V = 4
D_INPUT = K+V+3          # observable key, observed value, (record, distract, query)
H = 16
M = 3
L = 3
SEEDS = [17,43,89]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_cell(family, kind):
    name, pin = PINS[family]
    path = ROOT / "source" / name
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if commit != pin:
        raise RuntimeError(f"unexpected upstream: {commit}")
    if subprocess.check_output(["git","-C",str(path),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise RuntimeError("upstream tracked source changed")
    # Skip package initializers that import unrelated full-environment Hydra/vision
    # components; execute the exact upstream cells, base and utils via normal imports.
    for pkg, loc in [("models",path/"models"),("models.cells",path/"models"/"cells")]:
        mod=types.ModuleType(pkg); mod.__path__=[str(loc)]; sys.modules[pkg]=mod
    ctm = importlib.import_module("models.cells.ctm")
    if family == "cmm":
        if kind == "full":
            cm = importlib.import_module("models.cells.cmm")
            return cm.ContinuousMemoryMachine(D_INPUT,H,M,0.,
                num_long_term_memory_tokens=L,memory_transformer_layers=1,num_heads=2)
        return ctm.ContinuousThoughtMachine(D_INPUT,H,M+L,0.)
    kwargs = dict(d_input=D_INPUT, d_model=H, dropout=0.,
                  nlm_init_identity=True,
                  memory_length=M if kind in ("full","base") else M+3*(H-1),
                  plastic=kind=="full")
    return ctm.ContinuousThoughtMachineCell(**kwargs)

def onehot(x,size):
    return np.eye(size,dtype=np.float32)[x]

def make_history(rng, batch, delay, revision=False):
    """Generator is evaluator only. Model gets event vectors, not the table or RNG.
    Per-world associations are iid uniform; order is randomized. Every key recorded.
    Distractor payloads are random observed noise with distinct event kind.
    Future query key is NOT sampled here.
    """
    vals = rng.integers(0,V,size=(batch,K))
    order = rng.random((batch,K)).argsort(axis=1)
    rows = np.arange(batch)
    events=[]
    for j in range(K):
        key=order[:,j]; val=vals[rows,key]
        events.append(np.concatenate([onehot(key,K),onehot(val,V),np.tile([1.,0.,0.],(batch,1))],1).astype(np.float32))
    if revision:
        key=rng.integers(0,K,size=batch)
        val=(vals[rows,key]+rng.integers(1,V,size=batch))%V
        vals[rows,key]=val
        events.append(np.concatenate([onehot(key,K),onehot(val,V),np.tile([1.,0.,0.],(batch,1))],1).astype(np.float32))
    for j in range(delay):
        key=rng.integers(0,K,size=batch); val=rng.integers(0,V,size=batch)
        events.append(np.concatenate([onehot(key,K),onehot(val,V),np.tile([0.,1.,0.],(batch,1))],1).astype(np.float32))
    return torch.from_numpy(np.stack(events,axis=0)), vals

def make_query(rng, vals, keys=None, noise=False):
    b=len(vals); keys=rng.integers(0,K,size=b) if keys is None else keys
    x=onehot(keys,K)
    if noise:
        x = x+rng.normal(0,.1,size=x.shape).astype(np.float32)
    q=np.concatenate([x,np.zeros((b,V),np.float32),np.tile([0.,0.,1.],(b,1))],1).astype(np.float32)
    gold=torch.from_numpy(vals[np.arange(b),keys].copy())
    return torch.from_numpy(q), gold, keys

def initial(cell, b):
    return tuple(x.expand(b,*x.shape[1:]).contiguous() for x in cell.initialize_state())

def store_bytes(state): return sum(x.numel()*x.element_size() for x in state)//state[0].shape[0]
def clone(state): return tuple(x.clone() for x in state)
def swap_rows(x): return torch.roll(x,1,0)

class Probe(nn.Module):
    def __init__(self, family, kind):
        super().__init__()
        self.cell=load_cell(family, kind)
        self.head=nn.Linear(H,V)
        self.family=family
        self.kind=kind
        self.initialize(1)
        # materialize lazy projection before constructing optimizer
        with torch.no_grad(): self.observe(self.initialize(1),torch.zeros(1,D_INPUT))

    def initialize(self,b):
        return initial(self.cell,b)

    def observe(self,state,x):
        _,state=self.cell(x,state)
        return state

    def advance(self,state,ticks):
        for _ in range(ticks):
            state=self.observe(state,torch.zeros(state[0].shape[0],D_INPUT))
        return state

    def readout(self,state,q):
        y,state=self.cell(q,state)
        return self.head(y),state

    def feedback(self,state,verified_observed_event_features):
        return self.observe(state,verified_observed_event_features)

    def checkpoint(self,state):
        return [x.detach().cpu().numpy().copy() for x in state]

    def encode(self,history,ablation="full"):
        state=self.initialize(history.shape[1])
        # no_write holds pre-existing LTM at initial value; STM and sync still update.
        for x in history:
            old=state
            state=self.observe(state,x)
            if self.family=="cmm" and self.kind=="full" and ablation=="no_write":
                state=(*state[:2],old[2],*state[3:])
        return state

    def intervention(self, state, name):
        """At query boundary. Preserve other memory paths.
        Plastic P affects the next transformation only, separate from its raw
        sync accumulators; intervene through a transient synapses hook.
        """
        if name in ("full","multi_full"): return state,None
        if name=="clear_state": return tuple(torch.zeros_like(a) for a in state),None
        if name=="swap_state": return tuple(swap_rows(a) for a in state),None
        if name=="frozen_initial": return self.initialize(state[0].shape[0]),None
        if self.family=="cmm" and self.kind=="full":
            if name=="clear_ltm": return (*state[:2],torch.zeros_like(state[2]),*state[3:]),None
            if name=="swap_ltm": return (*state[:2],swap_rows(state[2]),*state[3:]),None
            if name=="no_read": return state,"exclude_ltm"
            if name=="no_write": return state,None
        if self.family=="plastic" and self.kind=="full":
            p=state[-1].view(-1,H,H)
            if name=="clear_p": return state, torch.zeros_like(p)
            if name=="swap_p": return state,swap_rows(p)
            if name=="freeze_p_multi": return state,p.clone()
            if name=="off_query_p": return state,"off_plastic"
            if name=="no_write": return state,None
            if name=="off_every_step": return state,None
        raise ValueError(name)

def hook_p(cell, value):
    # kwargs is only weight argument; input and other states unaffected
    def hook(module,args,kwargs):
        return args, {**kwargs, "weights_plastic": value}
    return cell.synapses.register_forward_pre_hook(hook, with_kwargs=True)

def train(model, seed, steps, batch, prefix=0xAA50):
    # separate independent training stream; future query drawn after encoding
    rng=np.random.default_rng(np.random.SeedSequence([prefix,seed]))
    opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    gradient_record={}
    logs=[]
    begin=time.perf_counter()
    model.train()
    for i in range(steps):
        history, values=make_history(rng,batch,int(rng.integers(0,5)),revision=bool(i%4==0))
        s=model.encode(history)
        # training gradient to actual history and memory update
        if i in (0,steps-1):
            for x in s:
                if x.requires_grad and not x.is_leaf: x.retain_grad()
        q,g,_=make_query(rng,values)
        logits,_=model.readout(s,q)
        loss=nn.functional.cross_entropy(logits,g)
        opt.zero_grad()
        loss.backward()
        if i in (0,steps-1):
            record={"state_grad_l2":[float(x.grad.norm()) if x.grad is not None else None for x in s],
                "parameter_grad_l2":{n:float(p.grad.norm()) if p.grad is not None else None for n,p in model.named_parameters()}}
            gradient_record[str(i)]=record
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if i%20==0 or i==steps-1:
            logs.append({"step":i,"loss":float(loss.detach()),"correct":int((logits.argmax(1)==g).sum()),
                         "total":batch,"grad_norm":float(grad)})
    return {"wall_seconds":time.perf_counter()-begin,"loss_samples":logs,"gradient_proof":gradient_record}

def condition_names(family,kind):
    names=["full","clear_state","swap_state","frozen_initial"]
    if family=="cmm" and kind=="full":
        names+=["clear_ltm","swap_ltm","no_read","no_write"]
    if family=="plastic" and kind=="full":
        names+=["clear_p","swap_p","multi_full","freeze_p_multi","off_query_p","off_every_step"]
    return names

@torch.inference_mode()
def eval_model(model, seed, batches, prefix=0xE005):
    model.eval()
    metrics=[]
    pairs={}
    names=condition_names(model.family,model.kind)
    for test_idx,(split,delay,revision,noise) in enumerate([
        ("heldout_iid",3,False,False), ("delay_ood",8,False,False),
        ("revision_heldout",3,True,False),("revision_delay_noisy_ood",8,True,True)]):
        counts={n:{"hits":0,"n":0,"nll":0.,"brier":0.,"prediction_changes":0,"swap_target_hits":0,"seconds":0.,"failures":[],"revised_hits":0,"revised_total":0,"retained_hits":0,"retained_total":0} for n in names}
        for b in range(batches):
            rng=np.random.default_rng(np.random.SeedSequence([prefix, seed,test_idx,b]))
            history,vals=make_history(rng,32,delay,revision)
            base_state=model.encode(history)
            # query generated only after encoding
            q,g,keys=make_query(rng,vals,noise=noise)
            # paired histories, same current query by swapping latent entries
            donor_gold=torch.from_numpy(vals[np.roll(np.arange(len(vals)),1),keys].copy())
            original_state=clone(base_state)
            base_pred=None
            for name in names:
                t=time.perf_counter()
                handle=None
                try:
                    state=clone(original_state)
                    if name=="no_write": state=model.encode(history,"no_write")
                    if name=="off_every_step":
                        handle=hook_p(model.cell,None)
                        state=model.encode(history)
                    state, option=model.intervention(state,name)
                    if isinstance(option,str) and option=="exclude_ltm":
                        model.cell.memory_updater.exclude_ltm_tokens=True
                    elif isinstance(option,str) and option=="off_plastic":
                        handle=hook_p(model.cell,None)
                    elif torch.is_tensor(option):
                        handle=hook_p(model.cell,option)
                    logits,state=model.readout(state,q)
                    if name in ("multi_full","freeze_p_multi"):
                        # Additional internal ticks, query only presented once.
                        state=model.advance(state,3)
                        logits=model.head(state[-1][:,:H])
                    pr=logits.argmax(1)
                    if base_pred is None: base_pred=pr.clone()
                    prob=logits.softmax(1)
                    k=counts[name]; k["hits"]+=int((pr==g).sum()); k["n"]+=len(g)
                    k["nll"]+=float(nn.functional.cross_entropy(logits,g,reduction="sum"))
                    k["brier"]+=float(((prob-nn.functional.one_hot(g,V))**2).sum())
                    k["prediction_changes"]+=int((pr!=base_pred).sum())
                    k["swap_target_hits"]+=int((pr==donor_gold).sum())
                    k["seconds"]+=time.perf_counter()-t
                    # evaluator-only subgroup derived from observable revision event
                    # (key is never supplied as hidden metadata).
                    if revision:
                        changed=torch.from_numpy(keys)==history[K,:,:K].argmax(-1)
                        k["revised_hits"]+=int(((pr==g)&changed).sum())
                        k["revised_total"]+=int(changed.sum())
                        k["retained_hits"]+=int(((pr==g)&~changed).sum())
                        k["retained_total"]+=int((~changed).sum())
                    pairkey=f"{split}/{name}"
                    pairs.setdefault(pairkey,[]).append(np.stack([pr.numpy(),g.numpy(),donor_gold.numpy(),keys,np.full(len(keys),b)],axis=1).astype(np.int16))
                    if len(k["failures"])<3:
                        bad=(pr!=g).nonzero().flatten().tolist()
                        for j in bad[:3-len(k["failures"])]:
                            k["failures"].append({"world_seed":[prefix,seed,test_idx,b],"row":j,
                                "query_key":int(keys[j]),"gold":int(g[j]),"pred":int(pr[j])})
                finally:
                    if handle is not None: handle.remove()
                    if model.family=="cmm" and model.kind=="full": model.cell.memory_updater.exclude_ltm_tokens=False
        for n,k in counts.items():
            k.update(split=split,condition=n,accuracy=k["hits"]/k["n"],
                mean_nll=k["nll"]/k["n"],mean_brier=k["brier"]/k["n"])
            metrics.append(k)
    return metrics,{k:np.concatenate(v,axis=0) for k,v in pairs.items()}

def run(args):
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    model=Probe(args.family,args.kind)
    # Independent source pin checked, capture exact source file manifest.
    name,pin=PINS[args.family]
    start=time.perf_counter()
    state=model.initialize(1)
    nstate=store_bytes(state)
    np_params=sum(x.numel() for x in model.parameters())
    train_result=train(model,args.seed,args.steps,args.batch,args.train_prefix)
    tests,pairs=eval_model(model,args.seed,args.test_batches,args.test_prefix)
    # Save only safe numeric weights, not torch pickle executable. npz allows no objects
    weights={k:t.detach().cpu().numpy() for k,t in model.state_dict().items()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    weight_path=args.out.with_suffix(".weights.npz")
    np.savez_compressed(weight_path,**weights)
    pair_path=args.out.with_suffix(".pairs.npz")
    np.savez_compressed(pair_path,**pairs)
    out={"family":args.family,"kind":args.kind,"seed":args.seed,"commit":pin,
        "runtime":{"torch":torch.__version__,"python":sys.version,"numpy":np.__version__,
        "device":"cpu","threads":torch.get_num_threads()},
        "model":{"H":H,"M":M if args.kind=="full" or args.kind=="base" else M+L if args.family=="cmm" else M+3*(H-1),
        "L":L if args.family=="cmm" and args.kind=="full" else 0,
        "parameters":np_params,"state_bytes_per_world":nstate,"state_shapes":[list(x.shape[1:]) for x in state]},
        "data":{"ownership":"synthetic independent worlds","train_steps":args.steps,"train_batch":args.batch,
        "test_batches_per_split":args.test_batches,"test_batch":32,"uniform_chance":1/V,
        "training_world_seed_prefix":hex(args.train_prefix),"test_world_seed_prefix":hex(args.test_prefix),"query_sampled_after_history_encoding":True},
        "train":train_result,"eval":tests,"wall_seconds":time.perf_counter()-start,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "weights_sha256":digest(weight_path),"pairs_sha256":digest(pair_path),"pairs_columns":["prediction","gold","donor_gold","query_key","world_batch"],
        "source_sha256":{str(f.relative_to(ROOT)):digest(f) for f in (ROOT/"source"/name/"models"/"cells").glob("*.py")},
        "evidence_boundary":"custom synthetic task/head with unmodified upstream cell; no original task replication; not strict process/network isolation or general Pisces result"}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({"family":args.family,"kind":args.kind,"seed":args.seed,
        "params":np_params,"state_bytes":nstate,"seconds":out["wall_seconds"],"peak_rss_kib":out["peak_rss_kib"],
        "results":[(r["split"],r["condition"],round(r["accuracy"],3)) for r in tests]}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=["cmm","plastic"],required=True)
    p.add_argument("--kind",choices=["full","base","ext"],required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--test-batches",type=int,default=8)
    p.add_argument("--train-prefix",type=lambda x:int(x,0),default=0xAA50)
    p.add_argument("--test-prefix",type=lambda x:int(x,0),default=0xE005)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
