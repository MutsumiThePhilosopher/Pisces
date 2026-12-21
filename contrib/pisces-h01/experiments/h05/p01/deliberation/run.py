#!/usr/bin/env python3
"""P0.1 development-only G3-G5 runner. Confirmation is independently owned.

Trusted trainer/evaluator can see labels; model code and checkpoints cannot.
Actual N-closed sealed worker requires separate validation; do not label these
trusted-process development scores as OS-level isolation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.core import Core, load_core, replicate_state
from models.deliberation import DeliberationModel, load_deliberation, persistent_bytes
from train.foundation import Config, sample_batch, encode, query_batch, digest_batch
from p01_data import paired_history, B1, oracle
from p01_schema import NCLASS, query as public_query

TICKS = (0, 1, 2, 4, 8, 16)
ELAPSED = (0, 1, 4, 16, 32)
# Fixed mix ensures all public basic query operations seen during training.
# Rule query F07 is used here as ordinary visible RULE_OBS/RULE supervision;
# no plastic mechanism or online slow-weight updates in evaluation.
TRAIN_CONFIGS = (
    Config("F01", 1), Config("F02", 2), Config("F02", 4), Config("F03", 4),
    Config("F04", 4, 0), Config("F04", 4, 32), Config("F05", 4),
    Config("F06", 4), Config("D01", 4), Config("D02", 4), Config("D03", 4),
    Config("F07", 4),
)
BASE_RETENTION_CONFIGS = (
    Config("F01",1),Config("F02",2),Config("F02",4),Config("F02",8),
    Config("F03",2),Config("F03",4),
    Config("F04",4,0),Config("F04",4,4),Config("F04",4,16),Config("F04",4,32),
)
OOD_CONFIGS = (
    Config("F05_COMB", 4), Config("F05_DEPTH", 6), Config("D02_RULE", 4),
    Config("D03_COMB", 4), Config("F04_LENGTH", 4), Config("TRANSFER", 4),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_config(step, total_steps, curriculum):
    if curriculum == "balanced":
        return TRAIN_CONFIGS[step % len(TRAIN_CONFIGS)]
    # Fixed staged curriculum: 40% base+relation then mixed base+relation+rules.
    # No heldout/confirm result decides transitions.
    cutoff=int(total_steps*.4)
    relation=TRAIN_CONFIGS[:7]
    return relation[step % len(relation)] if step<cutoff else TRAIN_CONFIGS[(step-cutoff) % len(TRAIN_CONFIGS)]


def training_queries(rows, seeds, n, auxiliary):
    """Same locked evaluation codec/labels. Optional visible mixed-storage
    supervision only in training; after encoding, sample direct VALUE and
    RULE questions on histories which already contain relation/rule records.
    This does not supply path, true value, or labels to the model."""
    q,y,strata=query_batch(rows,seeds,n)
    if not auxiliary:
        return q,y,strata
    f=rows[0][0].family
    if f not in ("F05","F06","D01","D02","D03","F07"):
        return q,y,strata
    extra_q,extra_y=[],[]
    for i,((h,t),seed) in enumerate(zip(rows,seeds)):
        # Independently generated future query, no effect upon history encoding.
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),0xA055]))
        eq,ey=[],[]
        for j in range(auxiliary):
            with_rules=f in ("F06","D01","D02","D03","F07")
            if with_rules and j % 2 == 1:
                op="RULE"
                z=public_query(op,actions=(int(rng.integers(4)),))
            else:
                op="VALUE"
                z=public_query(op,entity=int(rng.choice(h.entities)))
            label=int(oracle(h.events,z,h.nvalues))
            eq.append(z);ey.append(label)
            strata[i].append({"family":f,"world":h.world,"query_op":op,
                              "auxiliary_visible_record_supervision":True})
        extra_q.append(eq);extra_y.append(ey)
    return (torch.cat((q,torch.tensor(np.asarray(extra_q,dtype=np.float32))),1),
            torch.cat((y,torch.tensor(np.asarray(extra_y,dtype=np.int64))),1),
            strata)


def current_q(model, state, q, elapsed=0):
    b, n, d = q.shape
    return model.begin_query(replicate_state(state, n), q.reshape(b*n, d),
                             elapsed_active_time=elapsed)


def batch_read(model, query_state, q):
    return model.readout(query_state).reshape(*q.shape[:2], -1)


def query_outputs(model, state, q, keys=TICKS, elapsed=0):
    if model.kind=="shallow":
        keys=(0,)
    # Each independent condition starts from the same immutable snapshot.
    r0 = current_q(model, state, q, elapsed)
    return {f"K{k}": batch_read(model, model.think(r0, k), q) for k in keys}


def metrics(logits, y, strata):
    probs = logits.softmax(-1)
    pred = probs.argmax(-1)
    correct = pred.eq(y)
    nonlast = torch.as_tensor([[bool(s.get("nonlast")) for s in row] for row in strata])
    diff = torch.as_tensor([[bool(s.get("distinguishing")) for s in row] for row in strata])
    unknown = y == 8
    selected = probs.gather(-1, y[..., None]).squeeze(-1)
    def ratio(mask):
        return float(correct[mask].float().mean()) if mask.any() else None
    return {"accuracy": float(correct.float().mean()),
            "all_questions_correct": float(correct.all(-1).float().mean()),
            "nonlast_accuracy": ratio(nonlast), "nonlast_n": int(nonlast.sum()),
            "distinguishing_accuracy": ratio(diff), "distinguishing_n": int(diff.sum()),
            "unknown_accuracy": ratio(unknown), "unknown_n": int(unknown.sum()),
            "nll": float(-selected.clamp_min(1e-12).log().mean()),
            "brier": float((probs-F.one_hot(y,NCLASS).float()).square().sum(-1).mean()),
            "world_accuracy": correct.float().mean(-1).tolist(),
            "predictions": pred.tolist(), "labels": y.tolist(),
            "gold_probability": selected.tolist(),
            "logits": logits.tolist()}


def bootstrap_difference(worldscores_a, worldscores_b, seed=8171, n=1000):
    """Paired independent-world bootstrap, not independent query/tick sampling."""
    d = np.asarray(worldscores_a) - np.asarray(worldscores_b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0,len(d),(n,len(d)))].mean(1)
    return {"mean":float(d.mean()),"bootstrap95":[float(x) for x in np.quantile(means,(.025,.975))],
            "n_worlds":len(d),"bootstrap_replicates":n}


def cf_memory(model, rows, x, mask, q):
    # Same exact q, independent valid counterfactual history. No labels passed
    # into history encoding or the neural query path.
    cxs=torch.zeros_like(x)
    labels=[]
    for i,(h,_) in enumerate(rows):
        hist, _=paired_history(h,q[i,0].numpy())
        cxs[i,:len(hist)]=torch.tensor(hist)
        labels.append([paired_history(h,s.numpy())[1] for s in q[i]])
    return encode(model.foundation,cxs,mask),torch.tensor(labels,dtype=torch.long)


def evaluate_config(model, config, phase, *, start, worlds, batch, nq, primary_k=8):
    """Development-only scores. Any final confirmation must instead be called
    from independent evaluator using its newly committed world namespace."""
    if phase not in ("query","idle"):
        raise ValueError("phase")
    results = defaultdict(list)
    truths, ctruths, strata, ids, hashes, last = [],[],[],[],[],[]
    cf_predictions=[]
    counts=[]
    times=[]
    t0=time.perf_counter()
    model.eval()
    with torch.no_grad():
        for offset in range(0,worlds,batch):
            seeds=range(start+offset,start+min(worlds,offset+batch))
            rows,x,mask=sample_batch("dev",seeds,config)
            pristine=encode(model.foundation,x,mask)
            if phase=="idle":
                # ALL no-query histories advance before any current query generated.
                # Fixed elapsed sweep vs fixed K sweep, fully matched clock condition.
                idle_cases={}
                for k in TICKS:
                    idle_cases[f"elapsed16_K{k}"]=(model.advance(pristine,16,k),16)
                for e in ELAPSED:
                    idle_cases[f"K4_elapsed{e}"]=(model.advance(pristine,e,4),e)
                idle_cases["elapsed16_frozen_K4"]=(model.advance(pristine,16,4,freeze=True),16)
                idle_cases["elapsed16_clock_only"]=(pristine,16)
            q,y,ss=query_batch(rows,[s+44_000_000 for s in seeds],nq)
            ids.extend(h.world for h,_ in rows)
            hashes.append(digest_batch(rows,q,y))
            truths.append(y);strata.extend(ss)
            last.extend([[int(B1(h.events,q[i,j].numpy(),h.nvalues))
                         for j in range(nq)] for i,(h,_) in enumerate(rows)])
            if phase=="idle":
                for key,(s,e) in idle_cases.items():
                    results[key].append(batch_read(model,current_q(model,s,q,e),q))
                # Measured state drift is secondary, not capability evidence.
                d=sum(float((idle_cases["elapsed16_K4"][0][k]-v).square().sum())
                      for k,v in pristine.items())
                counts.append({"batch":len(rows),"state_drift_squared":d})
                assert torch.equal(results["elapsed16_frozen_K4"][-1],results["elapsed16_clock_only"][-1])
            else:
                t1=time.perf_counter()
                out=query_outputs(model,pristine,q)
                times.append(time.perf_counter()-t1)
                for k,v in out.items():
                    results[k].append(v)
                r0=current_q(model,pristine,q)
                k=primary_k
                rf=model.think(r0,k)
                rz=model.think(r0,k,intervention="freeze",intervene_at=0)
                results[f"K{k}_frozen_workspace"].append(batch_read(model,rz,q))
                assert torch.equal(batch_read(model,rz,q),results["K0"][-1])
                # Clear/shuffle actual local recurrent state after final tick so
                # the readout cannot quietly regenerate it before scoring.
                for ctrl in ("clear","shuffle"):
                    rr=model.think(r0,k,intervention=ctrl,intervene_at=k)
                    results[f"K{k}_{ctrl}_workspace_readout"].append(batch_read(model,rr,q))
                # Same query/different actual history; shift only observed values.
                sc,yc=cf_memory(model,rows,x,mask,q)
                ctruths.append(yc)
                donor=current_q(model,sc,q)
                donor_final=model.think(donor,k)
                cf_predictions.append(batch_read(model,donor_final,q))
                results[f"K{k}_swap_persistent"].append(cf_predictions[-1])
                # Direct donor workspace at readout (same q, changed history);
                # and midpoint intervention with subsequent recovery allowed.
                sr=model.think(r0,k,intervention="swap",intervene_at=k,
                               donor=donor_final.workspace)
                results[f"K{k}_swap_workspace_readout"].append(batch_read(model,sr,q))
                mid=k//2
                dmid=model.think(donor,mid)
                mr=model.think(r0,k,intervention="swap",intervene_at=mid,
                               donor=dmid.workspace)
                results[f"K{k}_swap_workspace_mid_recover"].append(batch_read(model,mr,q))
                zero=current_q(model,model.initialize(batch=len(rows)),q)
                results[f"K{k}_zero_persistent"].append(batch_read(model,model.think(zero,k),q))
                # Ensure begin_query/think neither writes persistent memory nor
                # leaks across queries. Query retains own copy, reader stays pure.
                assert all(torch.equal(rf.persistent[n],replicate_state(pristine,nq)[n])
                           for n in pristine)
                counts.append({**r0.memory_account(),"batch":len(rows),"nqueries":nq,
                               "query_linear_macs":model.analytical_query_linear_macs(k)})
    y=torch.cat(truths)
    scored={name:metrics(torch.cat(lgs),y,strata) for name,lgs in results.items()}
    # persistent swap is additionally checked against the true counterfactual
    # target, rather than interpreting every changed prediction as correctness.
    extra={}
    if phase=="query":
        cy=torch.cat(ctruths)
        pc=torch.cat(cf_predictions).argmax(-1)
        normal=torch.cat(results[f"K{primary_k}"]).argmax(-1)
        diff=(cy!=y)
        extra={"paired_targets_different_n":int(diff.sum()),
               "paired_both_correct":float(((normal==y)&(pc==cy)&diff).sum()/diff.sum().clamp_min(1)),
               "counterfactual_accuracy":float((pc==cy).float().mean()),
               "directional_change":float(((normal!=pc)&diff).sum()/diff.sum().clamp_min(1)),
               "counterfactual_labels":cy.tolist(),"counterfactual_predictions":pc.tolist()}
        a,b=scored[f"K{primary_k}"],scored["K0"]
    else:
        a,b=scored["elapsed16_K4"],scored["elapsed16_clock_only"]
    return {"config":vars(config),"world_ids":ids,"dataset_hash":hashlib.sha256("".join(hashes).encode()).hexdigest(),
            "scores":scored,"strata":strata,"B1_last_accuracy":float((torch.tensor(last)==y).float().mean()),
            "primary_paired_effect":bootstrap_difference(a["world_accuracy"],b["world_accuracy"]),
            "extra":extra,"resources":counts,"eval_wall_s":time.perf_counter()-t0,
            "query_sweep_latency_s_per_batch":times,
            "is_confirmatory":False,"OS_sealed":False}


def benchmark_query(model, state, q):
    """One CPU episode/query. Report measured latency and profiler-supported
    ops, not pretend that profiler FLOPs measure every kernel."""
    results={}
    with torch.no_grad():
        for k in ((0,) if model.kind=="shallow" else (0,4,8,16)):
            def one():
                r0=model.begin_query(state,q)
                r=model.think(r0,k)
                return model.readout(r),r.memory_account()
            for _ in range(2):
                one()
            start=time.perf_counter(); cpu=time.process_time()
            for _ in range(10):
                x,account=one()
            wall=(time.perf_counter()-start)/10
            cpu_s=(time.process_time()-cpu)/10
            # Profiler costs excluded from wall timer.
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                    one()
                counted=sum(int(e.flops or 0) for e in prof.key_averages())
                error=None
            except (RuntimeError,AttributeError) as exc:
                counted=None
                error=f"{type(exc).__name__}: {exc}"
            results[str(k)]={"wall_s":wall,"cpu_s":cpu_s,"profile_supported_flops":counted,
                             "profiler_error":error,"linear_macs_excluding_reads":model.analytical_query_linear_macs(k),
                             "memory_reads":1+k,"memory_account":account}
    return results


def quick_dev(model, phase, primary_k, batch=16):
    """Fixed in-family validation, no OOD/confirm peek during candidate training."""
    ret={}
    model.eval()
    with torch.no_grad():
        for i,c in enumerate((Config("F02",4),Config("F04",4,32),Config("F05",4),Config("D03",4))):
            rows,x,mask=sample_batch("dev",range(60_000_000+i*1000,60_000_000+i*1000+batch),c)
            state=encode(model.foundation,x,mask)
            if phase=="idle":
                state=model.advance(state,16,4)
            q,y,_=query_batch(rows,range(61_000_000+i*1000,61_000_000+i*1000+batch),4)
            r0=current_q(model,state,q,16 if phase=="idle" else 0)
            l0=batch_read(model,r0,q)
            lk=batch_read(model,model.think(r0,primary_k),q) if phase=="query" else l0
            ret[f"{c.family}_{c.entities}_{c.distractors}"]={"K0":float((l0.argmax(-1)==y).float().mean()),
                "actual":float((lk.argmax(-1)==y).float().mean()),
                "loss":float(F.cross_entropy(lk.flatten(0,1),y.flatten()))}
    model.train()
    return ret


def snapshot(model,opt,out,step,meta):
    """Intermediate numeric artifacts survive resource stop. No Python pickle."""
    wt=out/"latest.weights.npz"
    ot=out/"latest.optim.npz"
    wm=out/"latest.json"
    # Temporary names end with .npz to avoid np.savez suffix surprises.
    tw=out/"latest.weights.tmp.npz";to=out/"latest.optim.tmp.npz"
    model.save(tw)
    optarrays={}
    for name,p in model.named_parameters():
        for k,v in opt.state[p].items():
            if torch.is_tensor(v):
                optarrays[name+"::"+k]=v.detach().cpu().numpy().copy()
    np.savez(to,**optarrays)
    tw.replace(wt);to.replace(ot)
    tm=out/"latest.tmp.json"
    tm.write_text(json.dumps({"completed_step":step,"weights_sha256":sha(wt),
      "optimizer_sha256":sha(ot),**meta},indent=2,allow_nan=False)+"\n")
    tm.replace(wm)


def fixed_training_diagnostic(model,args):
    """Only when deliberately using 128 repeated training worlds.
    Separate from dev/confirm; no independent-world success inference."""
    results={}
    model.eval()
    with torch.no_grad():
        for c in TRAIN_CONFIGS:
            rows,x,mask=sample_batch("train",range(91_100_000,91_100_128),c)
            s=encode(model.foundation,x,mask)
            if args.phase=="idle": s=model.advance(s,16,4)
            q,y,_=training_queries(rows,list(range(135_100_000,135_100_128)),args.queries,args.aux_queries)
            r=current_q(model,s,q,16 if args.phase=="idle" else 0)
            l0=batch_read(model,r,q)
            ll=batch_read(model,model.think(r,args.primary_k),q) if args.phase=="query" else l0
            results[f"{c.family}_{c.entities}_{c.distractors}"]={"direct_acc":float((l0.argmax(-1)==y).float().mean()),
                "actual_acc":float((ll.argmax(-1)==y).float().mean()),"n_worlds":len(rows),
                "loss":float(F.cross_entropy(ll.flatten(0,1),y.flatten()))}
    return results


def check_gate(path, foundation_path):
    """No automatic advanced launch on failed/partial foundation gates."""
    gate=json.loads(Path(path).read_text())
    for k in ("G1","G2"):
        if gate.get(k)!="PASS":
            raise ValueError(f"foundation gate {k} not passed")
    if gate.get("foundation_sha256") != sha(foundation_path):
        raise ValueError("foundation checkpoint mismatch")
    return gate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--phase",choices=("query","idle"),default="query")
    p.add_argument("--kind",choices=("recurrent","ff","shallow"),default="recurrent")
    p.add_argument("--foundation",type=Path)
    p.add_argument("--gate-evidence",type=Path)
    p.add_argument("--freeze-foundation",action="store_true")
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--max-ticks",type=int,choices=(16,),default=16)
    p.add_argument("--idle-hidden",type=int,default=32)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--queries",type=int,default=4)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--primary-k",type=int,choices=(0,4,8,16),default=8)
    p.add_argument("--train-ticks",type=int,nargs="+",choices=TICKS,default=[0,4,8])
    p.add_argument("--curriculum",choices=("staged","balanced"),default="staged")
    p.add_argument("--aux-queries",type=int,default=2)
    p.add_argument("--fixed128",action="store_true")
    p.add_argument("--report-every",type=int,default=100)
    p.add_argument("--dev-worlds",type=int,default=64)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--seconds",type=float,default=120.)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if (not 0<args.steps or not 2<=args.queries<=8 or not 1<=args.batch<=128
        or not 1<=args.dev_worlds<=2048 or not 0<=args.aux_queries<=4
        or args.queries+args.aux_queries>8 or args.report_every<1):
        raise ValueError("run limits")
    if 0 not in args.train_ticks or (args.phase=="query" and args.primary_k not in args.train_ticks) or (args.phase=="idle" and 4 not in args.train_ticks):
        raise ValueError("train/primary tick support")
    if args.kind=="shallow" and (set(args.train_ticks)!={0} or args.primary_k!=0 or args.phase!="query"):
        raise ValueError("shallow uses query phase, K=0 exclusively")
    if args.smoke:
        if args.steps>100 or args.dev_worlds>16:
            raise ValueError("smoke budget")
        if args.foundation is None:
            base=Core("gru",hidden=16,read_hidden=16)
        else:
            base=load_core(args.foundation)
    else:
        if args.foundation is None or args.gate_evidence is None:
            raise ValueError("advanced training requires passed G1/G2 evidence")
        check_gate(args.gate_evidence,args.foundation)
        base=load_core(args.foundation)
    # Initialize models deterministically, including fresh smoke foundation above:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.smoke and args.foundation is None:
        base=Core("gru",hidden=16,read_hidden=16)
    model=DeliberationModel(base,hidden=args.hidden,kind=args.kind,max_ticks=args.max_ticks,
                           idle_hidden=args.idle_hidden,freeze_foundation=args.freeze_foundation)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("result directory must be fresh")
    args.out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                          lr=args.lr,weight_decay=1e-4)
    rng=np.random.default_rng(0xD371+args.seed)
    data_digest=hashlib.sha256()
    progress=[];families=defaultdict(int);grad={};ticks_seen=defaultdict(int);ops_seen=defaultdict(int);config_draws=defaultdict(int);fixed_ids=defaultdict(set)
    t0=time.perf_counter();ct0=time.process_time()
    model.train()
    for step in range(args.steps):
        if time.perf_counter()-t0>=args.seconds:
            break
        cfg=training_config(step,args.steps,args.curriculum)
        cfgkey=f"{cfg.family}:{cfg.entities}:{cfg.distractors}"
        if args.fixed128:
            # Per-configuration offset avoids coupling a periodic curriculum to
            # a periodic sample chunk (e.g. 12 configs ×32 otherwise sees only
            # the same 32 of 128 debugging worlds in every repeat).
            start=config_draws[cfgkey]
            seeds=[91_100_000+((start+i)%128) for i in range(args.batch)]
            fixed_ids[cfgkey].update(seeds)
        else:
            seeds=list(range(91_000_000+step*args.batch,91_000_000+(step+1)*args.batch))
        config_draws[cfgkey]+=len(seeds)
        rows,x,mask=sample_batch("train",seeds,cfg)
        x.requires_grad_(step==0)
        state=encode(model.foundation,x,mask)
        elapsed=int(rng.choice(ELAPSED)) if args.phase=="idle" else 0
        k=int(rng.choice(args.train_ticks))
        if args.phase=="idle":
            state=model.advance(state,elapsed,k)
        # Query RNG and targets sampled only after history and silent state update.
        q,y,ss=training_queries(rows,[s+44_000_000 for s in seeds],args.queries,args.aux_queries)
        for row in ss:
            for tag in row: ops_seen[str(tag["query_op"])]+=1
        data_digest.update(digest_batch(rows,q,y).encode())
        r0=current_q(model,state,q,elapsed)
        logits0=batch_read(model,r0,q)
        if args.phase=="query" and k>0:
            logitsk=batch_read(model,model.think(r0,k),q)
            loss=.25*F.cross_entropy(logits0.flatten(0,1),y.flatten())+.75*F.cross_entropy(logitsk.flatten(0,1),y.flatten())
        else:
            logitsk=logits0
            loss=F.cross_entropy(logits0.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step==0 or step==1 or step%100==0:
            grad[str(step)]={n:float(v.grad.norm()) if v.grad is not None else None
                             for n,v in model.named_parameters()}
            if x.grad is not None:
                grad[str(step)]["per_event_grad_l2"]=x.grad.norm(dim=(0,2)).tolist()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        ticks_seen[str(k)]+=1
        families[cfg.family]+=len(rows)
        if step==0 or (step+1)%args.report_every==0 or step+1==args.steps:
            progress.append({"step":step+1,"K":k,"elapsed":elapsed,"loss":float(loss.detach()),
                             "last_accuracy":float((logitsk.argmax(-1)==y).float().mean()),
                             "zero_accuracy":float((logits0.argmax(-1)==y).float().mean()),
                             "train_wall_s":time.perf_counter()-t0})
            if not args.smoke:
                progress[-1]["valid_in_family"]=quick_dev(model,args.phase,args.primary_k)
                snapshot(model,opt,args.out,step+1,{"data_digest":data_digest.hexdigest(),
                    "rng_state":rng.bit_generator.state,"train_cpu_s":time.process_time()-ct0,
                    "phase":args.phase,"kind":args.kind,"foundation_sha256":sha(args.foundation)})
            with (args.out/"progress.jsonl").open("a") as f:
                f.write(json.dumps(progress[-1],allow_nan=False)+"\n")
            print(progress[-1],flush=True)
    training_wall=time.perf_counter()-t0
    training_cpu=time.process_time()-ct0
    path=args.out/"weights.npz"
    model.save(path)
    locked=load_deliberation(path)
    # Reloaded model is used for all scores. No hidden optimizer state or history
    # transferred to evaluator. Smoke uses a subset, not G3-G5 acceptance.
    if args.smoke:
        configs=(Config("F02",2),Config("F05",4),Config("D03",4))
    else:
        configs=tuple(dict.fromkeys(BASE_RETENTION_CONFIGS+TRAIN_CONFIGS+OOD_CONFIGS))
    dev={}
    for i,config in enumerate(configs):
        key=f"{config.family}_{config.entities}_{config.distractors}"
        dev[key]=evaluate_config(locked,config,args.phase,start=55_000_000+i*10_000,
                                 worlds=args.dev_worlds,batch=args.batch,nq=args.queries,
                                 primary_k=args.primary_k)
    # Fixed single development world; query generated only after encoding.
    with torch.no_grad():
        rr,xx,mm=sample_batch("dev",[77_000_001],Config("F05",4))
        ss=encode(locked.foundation,xx,mm)
        qq,_,_=query_batch(rr,[88_000_001],1)
        timing=benchmark_query(locked,ss,qq[:,0])
    fixed_diagnostic=fixed_training_diagnostic(locked,args) if args.fixed128 else None
    manifest={"args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "source_sha256":{str(x.relative_to(ROOT)):sha(x) for x in
                (ROOT/"p01_data.py",ROOT/"p01_schema.py",ROOT/"models/core.py",
                 ROOT/"models/deliberation.py",Path(__file__).resolve())},
              "data_digest":data_digest.hexdigest(),"query_operation_counts":dict(ops_seen),
              "world_draws_per_family":dict(families),"world_draws_per_config":dict(config_draws),
              "fixed_unique_worlds_per_config":{k:len(v) for k,v in fixed_ids.items()},
              "sampled_ticks":dict(ticks_seen),
              "training_steps":sum(ticks_seen.values()),"train_wall_s":training_wall,
              "train_cpu_s":training_cpu,"maxrss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "torch":torch.__version__,"numpy":np.__version__,"python":sys.version,
              "weights_sha256":sha(path),"model_resources":model.resource_counts(),
              "query_linear_macs_K":{str(k):model.analytical_query_linear_macs(k) for k in ((0,) if args.kind=="shallow" else TICKS)},
              "single_query_measured_compute":timing,
              "result_scope":"SMOKE" if args.smoke else "DEVELOPMENT_ONLY",
              "untrained_tick_readouts_diagnostic_only":[k for k in TICKS if k not in args.train_ticks],
              "foundation_retention_development_configs":[vars(c) for c in BASE_RETENTION_CONFIGS],
              "fixed128_training_accuracy_diagnostic":fixed_diagnostic,
              "G3":"NOT_RUN","G4":"NOT_RUN","G5":"NOT_RUN","OS_sealed":False,
              "training_gradients":grad,"progress":progress}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    (args.out/"develop.json").write_text(json.dumps(dev,indent=2,allow_nan=False)+"\n")
    print(f"saved {args.out}, training steps={manifest['training_steps']}, early gate not self-attested",flush=True)


if __name__=="__main__":
    main()
