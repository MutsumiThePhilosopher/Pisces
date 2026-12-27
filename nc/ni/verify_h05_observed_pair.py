"""Independently settle the sparse correction and retained native workflows."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_observed_pair as study
from h05_observed_pair import app,cli,prior
import h05_observed_pair_core as kernel
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from verify_h05_relative_feedback import accuracy,count_io,native_result,reference_update,verify_scores

METRICS=("first","within_three","failed_calls")
LEARNING=(*study.FACTOR,"switch-reset")


def expected_label(item,output,mode):
    if item["case"]!="anchor":
        raise ValueError("anchor scorer received wrong task")
    t=item["text"]
    if mode==0:
        while t and t[0]==" ":
            t=t[1:]
    else:
        while t and t[-1]==" ":
            t=t[:-1]
    return output=={"type":"str","value":t}


def actual(db,item,choices,index,mode):
    receipt=native_result(db,item,choices[index],index,mode)
    if item["case"]=="anchor":
        receipt["success"]=expected_label(item,receipt["result"],mode)
    return receipt


def revision_update(model,reference,state,slate,proof):
    t=slate.reshape(-1,kernel.FEATURES+2)
    p=t[:,-1]==2
    n=t[:,-1]==1
    observed_top=None
    positive=np.flatnonzero(p)
    negative=np.flatnonzero(n)
    if model.selection=="top" and len(positive) and len(negative):
        # Independent order-based selection within each observed class.
        def best(indices):
            estimates=forward(t[indices,:kernel.FEATURES],model)@state["fast"]
            ranked=sorted(zip(indices,estimates,strict=True),key=lambda x:(-float(x[1]),int(x[0])))
            return int(ranked[0][0])
        approved,rejected=best(positive),best(negative)
        observed_top=(approved,rejected)
        reduced=np.zeros_like(t)
        reduced[0],reduced[1]=t[approved],t[rejected]
        reference_slate=reduced.ravel()
        t=reduced
        p=t[:,-1]==2
        n=t[:,-1]==1
    else:
        reference_slate=slate
    adjusted=state
    trigger=clip=False
    if model.mode!="carry" and np.any(p) and np.any(n):
        contrast=forward(t[p,:kernel.FEATURES],model).mean(axis=0)-forward(t[n,:kernel.FEATURES],model).mean(axis=0)
        projection=np.dot(contrast,state["fast"])
        squared=np.dot(contrast,contrast)
        if projection<0 and squared>1.e-12:
            trigger=True
            u=contrast/np.linalg.norm(contrast)
            raw=state["fast"]-(u@state["fast"])*u
            clip=bool(np.any(np.abs(raw)>2))
            adjusted=dict(fast=raw.clip(-2.,2.).astype(np.float32),trace=state["trace"])
            if not clip:
                np.testing.assert_allclose(raw@u,0.,atol=8.e-7,rtol=0.)
    after=model.feedback(state,slate)
    comparison=reference.feedback(adjusted,reference_slate)
    for key,value in comparison.items():
        np.testing.assert_allclose(after[key],value,atol=1.2e-6,rtol=1.e-6)
    if checkpoint(after)!=proof:
        raise ValueError("sealed sparse update identity changed")
    return after,trigger,clip,observed_top


def summary(cfg,measures):
    n=cfg["sources"]
    draw=np.random.default_rng(492387).integers(n,size=(5000,n))
    panels,factorial={},{}
    for tag,arms in measures.items():
        scores={a:np.asarray([np.mean(source[w],axis=0) for w in range(n)]) for a,source in arms.items()}
        primary=scores["top-project"]
        result={}
        for arm,v in scores.items():
            delta=(primary-v)*[1,1,-1]
            lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975],axis=0)
            result[arm]={m:dict(mean=float(v[:,i].mean()),gain=float(delta[:,i].mean()),ci95=[float(lo[i]),float(hi[i])])
                         for i,m in enumerate(METRICS)}
        panels[tag]=result
        contrasts={
            "top_with_projection":scores["top-project"]-scores["mean-project"],
            "top_without_projection":scores["top-carry"]-scores["mean-carry"],
        }
        contrasts["interaction"]=contrasts["top_with_projection"]-contrasts["top_without_projection"]
        factorial[tag]={}
        for label,delta in contrasts.items():
            delta=delta*[1,1,-1]
            lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975],axis=0)
            factorial[tag][label]={m:dict(gain=float(delta[:,i].mean()),ci95=[float(lo[i]),float(hi[i])])
                                    for i,m in enumerate(METRICS)}
    finish=max(cfg["test_steps"])
    gates={}
    for surface in cfg["surfaces"]:
        retained=panels[f"{surface}/new/anchor/{finish}"]["freeze"]["first"]
        changed=panels[f"{surface}/new/change/{finish}"]
        best=max(study.SIMPLE,key=lambda a:changed[a]["first"]["mean"])
        improvement=changed["mean-project"]["first"]
        gates[surface]=dict(revision="PASS" if improvement["gain"]>=.1 and improvement["ci95"][0]>0 else "FAIL",
             retention="PASS" if retained["ci95"][0]>=-.05 else "FAIL",
             strongest_simple=best,simple="PASS" if changed[best]["first"]["ci95"][0]>=-.05 else "FAIL")
    return panels,gates,factorial


def verify(out,secret):
    cfg=study.config()
    initial_lock=study.locked(out,secret)
    lock=json.loads((out/"forecast-lock.json").read_text())
    if (not initial_lock["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns() or any(
        digest(out/n)!=h for n,h in lock["files"].items())):
        raise ValueError("native outcome settlement altered a frozen forecast")
    start,cpu=time.monotonic(),time.process_time()
    seed=int(secret.read_text())
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    traces=iter(rows(out/"source.jsonl.gz"))
    acquisition=iter(rows(out/"experience.jsonl.gz"))
    predictions=iter(rows(out/"forecasts.jsonl.gz"))
    models={}
    for rule in study.FACTOR:
        kernel.select(rule)
        models[rule]=kernel.load_core(prior.MODEL)
    reference=models["mean-carry"]
    initial=reference.initialize()
    counts={a:Counter() for a in models}
    io=defaultdict(Counter)
    outcomes,measure=[],defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    diagnostics=defaultdict(Counter)
    discovery=defaultdict(list)
    with app.runtime() as (db,catalog):
        for source,raw in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            c=next(traces)
            if c["source"]!=source or raw["world"]!=source:
                raise ValueError("source attribution changed")
            old=initial
            base=prior.Simpler()
            counts["mean-carry"]["restore"]+=1
            for i,h in enumerate(c["states"]):
                events=raw["history"][i*4:i*4+4]
                q=events[0]["item"]
                opts,packet=cli.positions(q,old_catalog)
                old=reference_update(reference,old,prior.observed_slate(packet,events),h)
                base.feedback(q,opts,packet,events)
                counts["mean-carry"]["feedback"]+=1

            def score(world,surface,phase,step,category,mode,state,ctrl):
                q=study.item(seed,world,surface,category,step,True,phase)
                r=next(predictions)
                if (r["world"],r["source"],r["surface"],r["phase"],r["step"],r["case"],r["item"],r["convention"])!=(
                        world,source,surface,phase,step,category,q,mode) or set(r["plans"])!=set(cfg["arms"]):
                    raise ValueError("new fixture order or treatment identity changed")
                opts,packet=cli.positions(q,catalog)
                actuals=[actual(db,q,opts,i,mode) for i in range(len(opts))]
                key=f"{surface}/{phase}/{category}/{step}"
                for arm,proof in r["plans"].items():
                    if arm in study.RULE:
                        rule=study.RULE[arm]
                        verify_scores(models[rule],state[arm],opts,packet,proof)
                        counts[rule]["restore"]+=1
                        counts[rule]["read"]+=1
                    else:
                        v=ctrl.score(arm,q,opts,packet)
                        np.testing.assert_allclose(proof["scores"],v,atol=8.e-7,rtol=1.e-6)
                        if proof["order"]!=prior.order(v):
                            raise ValueError("simple score has wrong native order")
                    m=accuracy(proof["order"],actuals)
                    measure[key][arm][source].append(m)
                    for i in proof["order"][:m[1]+m[2]]:
                        count_io(io[f"logical/{key}/{arm}"],q,actuals[i])
                for e in actuals:
                    count_io(io[f"settlement/{key}"],q,e)
                outcomes.append(dict(world=world,phase=phase,step=step,surface=surface,item=q,receipts=actuals))

            def experience(world,surface,phase,child,n,mode,state,ctrl):
                q=study.item(seed,world,surface,child,n,False,phase)
                r=next(acquisition)
                if (r["world"],r["phase"],r["turn"],r["stage"],r["item"],r["convention"])!=(world,phase,n,child,q,mode):
                    raise ValueError("independent sparse observation identity changed")
                opts,packet=cli.positions(q,catalog)
                verify_scores(reference,state["mean-carry"],opts,packet,r["proposal"])
                counts["mean-carry"]["restore"]+=1
                counts["mean-carry"]["read"]+=1
                slate=study.probes(cfg,seed,world,q,phase,n,r["proposal"]["order"][0],len(opts))
                actuals=[actual(db,q,opts,i,mode) for i in slate]
                if actuals!=r["records"] or len(set(slate))!=cfg["actions_per_round"]:
                    raise ValueError("native observation or sparse budget did not replay")
                codes=prior.observed_slate(packet,actuals)
                if phase=="old":
                    expected=mode if child=="anchor" else 1-mode
                    other=[actual(db,q,opts,i,expected) for i in slate]
                    for e in other:
                        count_io(io[f"independent-opposite/{surface}"],q,e)
                    updates={"mean-carry":codes,"exchange":prior.observed_slate(packet,other)}
                else:
                    updates={arm:codes for arm in LEARNING}
                if set(updates)!=set(r["states"]):
                    raise ValueError("update comparison roster changed")
                for arm,v in updates.items():
                    rule=study.RULE[arm]
                    state[arm],trigger,clip,chosen=revision_update(models[rule],reference,state[arm],v,r["states"][arm])
                    counts[rule]["feedback"]+=1
                    counts[rule]["restore"]+=1
                    if phase=="new":
                        diagnostic=diagnostics[f"{surface}/{arm}"]
                        diagnostic["rounds"]+=1
                        diagnostic["triggered"]+=trigger
                        diagnostic["clipped_projection"]+=clip
                        diagnostic["observed_pair_updates"]+=chosen is not None
                for e in actuals:
                    count_io(io[f"practice/{surface}/{phase}/{child}"],q,e)
                ctrl.feedback(q,opts,packet,actuals)
                return [bool(e["success"]) for e in actuals]

            for world in range(source,cfg["worlds"],cfg["sources"]):
                for ordinal,surface in enumerate(cfg["surfaces"]):
                    keep=(world//cfg["sources"]+source//2+ordinal)%2
                    before=(source+ordinal)%2
                    state={"mean-carry":old,"exchange":old}
                    ctrl=deepcopy(base)
                    for turn in range(cfg["old_rounds"]):
                        experience(world,surface,"old","anchor",turn,keep,state,ctrl)
                        experience(world,surface,"old","change",turn,before,state,ctrl)
                    state.update({name:state["mean-carry"] for name in (*study.FACTOR,"freeze")})
                    state.update({"switch-reset":initial,"zero":initial})
                    score(world,surface,"old",0,"anchor",keep,state,ctrl)
                    score(world,surface,"old",0,"change",before,state,ctrl)
                    first_event=None
                    informative=0
                    for step in range(max(cfg["test_steps"])+1):
                        if step:
                            found=experience(world,surface,"new","change",step,1-before,state,ctrl)
                            if first_event is None and any(found):
                                first_event=(step-1)*cfg["actions_per_round"]+found.index(True)+1
                            informative+=any(found) and not all(found)
                        if step in cfg["test_steps"]:
                            score(world,surface,"new",step,"anchor",keep,state,ctrl)
                            score(world,surface,"new",step,"change",1-before,state,ctrl)
                    discovery[surface].append(dict(world=world,first_reward=first_event,informative_rounds=informative))
    if any(next(seq,None) is not None for seq in (traces,acquisition,predictions)):
        raise ValueError("unaccounted numerical or native records")
    evidence=json.loads((out/"closed.json").read_text())
    for arm,receipt in evidence.items():
        policy=receipt["policy"]
        if (receipt["counts"]!=counts[arm] or receipt["violations"] or policy["state_bytes"]!=1024
                or policy["model_sha256"]!=digest(prior.MODEL) or policy["policy"]["fds"]!=[0,1,2]
                or policy["policy"]["network_after_seal"] or policy["policy"]["open_files_after_seal"]
                or not policy["policy"]["tsync"] or any(policy["probes"][k]["errno"]!=1
                for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("N-closed resource accounting differs")
    panels,gates,factorial=summary(cfg,measure)
    gz_write(out/"native-settlement.jsonl.gz",outcomes)
    save(out/"verified.json",dict(panels=panels,gates=gates,factorial=factorial,diagnostics=diagnostics,discovery=discovery,wire_counts=counts,
            io=io,native_calls=sum(v["calls"] for k,v in io.items() if not k.startswith("logical/")),
            forecasts=len(outcomes),worlds=cfg["worlds"],cross_surface_transfer="NOT_RUN",
            production="NOT_RUN",PS_06_08_09="NOT_RUN",seven_day="NOT_RUN"))
    save(out/"settlement-lock.json",dict(input=digest(out/"forecast-lock.json"),native=digest(out/"native-settlement.jsonl.gz"),
                                        output=digest(out/"verified.json"),closed_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("secret",type=Path)
    args=parser.parse_args()
    verify(args.out,args.secret)
