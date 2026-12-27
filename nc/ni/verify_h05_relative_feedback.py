"""Independently settle frozen native text actions and sealed learning receipts."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

import h05_relative_feedback as study
from h05_relative_feedback import app,cli
from h05_open_learning_core import FEATURES,WIDTH
from h05_open_learning_stream import canonical,encode_arrays
from codec import digest as numeric_digest
from h05_relative_feedback_core import load_core,select_algorithm
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint

METRICS=("first","within_three","failed_calls")
SIMPLE=("recent","literal","linear","lexical")


def oracle(item,mode):
    t=item["text"]
    key=item["task"]
    if key=="sqlite-case":
        return "".join(chr(ord(c)+32) if "A"<=c<="Z" else c for c in t)
    if key=="sqlite-strip":
        return t.strip(" ")
    if key=="sqlite-length":
        return len(t) if mode==0 else sum(1 for _ in t.encode())
    if key=="sqlite-hex":
        return "".join(format(byte,"02X") for byte in t.encode())
    if key=="python-case":
        return t.lower()
    if key=="python-fold":
        return "".join(c.lower().replace("ß","ss") for c in t) if mode else t.lower()
    if key=="python-strip":
        return t.strip(" ")
    return [w for w in t.split(" ") if w]


def native_result(conn,item,choice,index,mode):
    name=choice[0]
    t=item["text"]
    try:
        value=getattr(t,name)() if item["app"]=="python" else conn.execute(
            f'SELECT "{name}"(?1)',[t]).fetchone()[0]
        receipt=app.normalize(value)
    except (UnicodeError,TypeError,sqlite3.DatabaseError) as error:
        receipt=dict(error=error.__class__.__name__)
    return dict(index=int(index),name=name,result=receipt,success=receipt==app.normalize(oracle(item,mode)))


def count_io(counter,item,row):
    counter["calls"]+=1
    counter["argument_bytes"]+=len(item["text"].encode())
    counter["function_bytes"]+=len(row["name"].encode())
    counter["result_bytes"]+=len(canonical(row["result"]))


def reference_update(model,state,slate,trace):
    t=slate.reshape(-1,FEATURES+2)
    p=t[:,-1]==2
    n=t[:,-1]==1
    after=model.feedback(state,slate)
    if model.algorithm=="relative":
        old=state["fast"]
        aux=state["trace"]*.97
        weight=old*.996
        if p.any() and n.any():
            gt=forward(t[p,:FEATURES],model).mean(axis=0)
            lt=forward(t[n,:FEATURES],model).mean(axis=0)
            vec=gt-lt
            vec=vec/max(.04,float(np.sqrt(np.sum(vec*vec))))
            aux=aux+np.square(vec)
            r=1/(1+np.exp(np.clip(vec@old,-12,12)))
            weight=np.clip(weight+.43*r*vec/np.sqrt(.08+aux),-2,2)
        np.testing.assert_allclose(after["fast"],weight,atol=8.e-7,rtol=1.e-6)
        np.testing.assert_allclose(after["trace"],aux,atol=8.e-7,rtol=1.e-6)
    if checkpoint(after)!=trace:
        raise ValueError("sealed feedback-state hash differs")
    return after


def verify_scores(model,state,choice,packet,proof,prior=False):
    q=packet.copy()
    if not prior:
        q[:,-2]=0
    n=len(choice)
    values=forward(q[:n,:FEATURES],model)@state["fast"]+q[:n,-2]
    np.testing.assert_allclose(proof["scores"],values,atol=8.e-7,rtol=1.e-6)
    if (proof["state"]!=checkpoint(state) or proof["query"]!=numeric_digest(encode_arrays(dict(query=q.ravel()),WIDTH*4))
            or proof["order"]!=sorted(range(n),key=lambda i:(-float(values[i]),i))):
        raise ValueError("sealed query or ordered action identity differs")


def rebuild_source(model,initial,group,reference,catalog,counts):
    state=initial
    ctrl=study.Simpler()
    counts["restore"]+=1
    for stage,identity in enumerate(reference):
        events=group[stage*4:stage*4+4]
        item=events[0]["item"]
        opts,packet=cli.positions(item,catalog)
        state=reference_update(model,state,study.observed_slate(packet,events),identity)
        counts["feedback"]+=1
        ctrl.feedback(item,opts,packet,events)
        if stage==2:
            early=state
    if len(group)!=len(reference)*4:
        raise ValueError("incomplete cli feedback evidence")
    return state,early,ctrl


def accuracy(order,receipts):
    for j,key in enumerate(order[:3]):
        if receipts[key]["success"]:
            return [int(j==0),1,j]
    return [0,0,3]


def report(cfg,values):
    rng=np.random.default_rng(218701)
    n=cfg["sources"]
    draws=rng.integers(n,size=(5000,n))
    panels={}
    gates={}
    for tag,arms in values.items():
        averages={arm:np.asarray([np.mean(m[w],axis=0) for w in range(n)]) for arm,m in arms.items()}
        ref=averages["relative"]
        results={}
        for arm,x in averages.items():
            d=(ref-x)*[1.,1.,-1.]
            a,b=np.quantile(d[draws].mean(axis=1),[.025,.975],axis=0)
            results[arm]={key:dict(mean=float(x[:,i].mean()),contrast=float(d[:,i].mean()),
                                    ci95=[float(a[i]),float(b[i])]) for i,key in enumerate(METRICS)}
        panels[tag]=results
        if tag.startswith("cold/") or tag.endswith("/6"):
            reference="zero" if tag.startswith("cold/") else "frozen"
            effect=results[reference]["first"]
            against=max(SIMPLE,key=lambda arm:results[arm]["first"]["mean"])
            best=results[against]["first"]
            gates[tag]=dict(reference=reference,reference_gain=effect,
                            strongest_simple=against,simple_gain=best,
                            gain_status="PASS" if effect["contrast"]>=.1 and effect["ci95"][0]>0 else "FAIL",
                            simple_status="PASS" if best["ci95"][0]>=-.05 else "FAIL")
    return panels,gates


def verify(out,seed_file):
    cfg=study.cfg()
    receipt=study.locked(out,seed_file)
    lock=json.loads((out/"forecast-lock.json").read_text())
    if (not receipt["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns()
            or any(digest(out/n)!=h for n,h in lock["files"].items())):
        raise ValueError("native settlement did not follow frozen forecasts")
    start,cpu=time.monotonic(),time.process_time()
    seed=int(seed_file.read_text())
    oldcat=json.loads((study.CLI/"catalogue.json").read_text())
    observed=iter(rows(out/"experience.jsonl.gz"))
    forecasts=iter(rows(out/"forecasts.jsonl.gz"))
    historical=iter(rows(out/"cli-receipts.jsonl.gz"))
    models={}
    for arm in ("relative","pointwise"):
        select_algorithm(arm)
        models[arm]=load_core(study.MODEL)
    counts={a:Counter() for a in models}
    readings,audited=[], defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    io=defaultdict(Counter)
    with app.runtime() as (db,catalog):
        for source,prior in enumerate(rows(study.CLI/"practice.jsonl.gz")):
            rec=next(historical)
            if prior["world"]!=rec["source"] or source!=rec["source"]:
                raise ValueError("CLI source identity mismatch")
            initial=models["relative"].initialize()
            state={"zero":initial}
            state["relative"],state["frozen"],control=rebuild_source(models["relative"],initial,prior["history"],rec["relative"],oldcat,counts["relative"])
            state["exchange"],_,_=rebuild_source(models["relative"],initial,prior["exchange"],rec["exchange"],oldcat,counts["relative"])
            state["pointwise"],_,_=rebuild_source(models["pointwise"],initial,prior["history"],rec["pointwise"],oldcat,counts["pointwise"])

            def assess(world,stage,step,item,convention,live,ctrl,arms):
                f=next(forecasts)
                if (f["source"],f["world"],f["stage"],f["step"],f["item"],f["convention"])!=(source,world,stage,step,item,convention):
                    raise ValueError("native test identity drift")
                if set(f["plans"])!=set(arms):
                    raise ValueError("comparison arms differ")
                choices,packet=cli.positions(item,catalog)
                outputs=[native_result(db,item,c,i,convention) for i,c in enumerate(choices)]
                for a,e in f["plans"].items():
                    origin="relative" if a=="relative-prior" else a
                    if origin in live:
                        m="pointwise" if a=="pointwise" else "relative"
                        verify_scores(models[m],live[origin],choices,packet,e,a=="relative-prior")
                        counts[m]["restore"]+=1
                        counts[m]["read"]+=1
                    else:
                        v=ctrl.score(a,item,choices,packet)
                        np.testing.assert_allclose(v,e["scores"],atol=8.e-7,rtol=1.e-6)
                        if study.order(v)!=e["order"]:
                            raise ValueError("simple action ranking differs")
                    m=accuracy(e["order"],outputs)
                    if stage=="transfer":
                        tag=f'cold/{item["app"]}'
                        if item["task"].endswith(("split","hex")):
                            audited[f'cold/new-family/{item["app"]}'][a][source].append(m)
                    else:
                        tag=f'{stage}/{item["task"]}/{step}'
                    audited[tag][a][source].append(m)
                    for i in e["order"][:m[1]+m[2]]:
                        count_io(io[f"logical/{tag}/{a}"],item,outputs[i])
                for e in outputs:
                    count_io(io[f'eval/{stage}/{item["app"]}'],item,e)
                readings.append(dict(source=source,world=world,stage=stage,step=step,item=item,
                                     convention=convention,receipts=outputs))

            def acquire(world,step,phase,item,mode,arms,live,ctrl=None):
                r=next(observed)
                if (r["world"],r["step"],r["phase"],r["item"],r["convention"])!=(world,step,phase,item,mode):
                    raise ValueError("native feedback stream differs")
                opts,packet=cli.positions(item,catalog)
                verify_scores(models["relative"],live[arms[0]],opts,packet,r["probe"])
                counts["relative"]["restore"]+=1
                counts["relative"]["read"]+=1
                events=[native_result(db,item,opts[i],i,mode) for i in r["probe"]["order"]]
                if events!=r["records"]:
                    raise ValueError("actual native outputs disagree")
                stream=study.observed_slate(packet,events)
                for a in arms:
                    policy="pointwise" if a=="pointwise" else "relative"
                    live[a]=reference_update(models[policy],live[a],stream,r["states"][a])
                    counts[policy]["feedback"]+=1
                    counts[policy]["restore"]+=1
                for e in events:
                    count_io(io[f"practice/{item['app']}/{phase}"],item,e)
                if ctrl is not None:
                    ctrl.feedback(item,opts,packet,events)

            for w in range(source,cfg["worlds"],cfg["sources"]):
                for tasks in cfg["transfer"].values():
                    for goal in tasks:
                        assess(w,"transfer",0,app.fixture(seed,w,goal,901,True),0,state,control,cfg["arms_transfer"])
                for off,goal in enumerate(cfg["revision"]):
                    live=dict(state,exchange=state["relative"])
                    simple=deepcopy(control)
                    old=(w+source//2+off)%2
                    for step in range(cfg["old_rounds"]):
                        item=app.fixture(seed,w,goal,step,False)
                        acquire(w,step,"old",item,old,("relative","pointwise"),live,simple)
                        acquire(w,step,"opposite",item,1-old,("exchange",),live)
                    live.update(frozen=live["relative"],reset=initial)
                    assess(w,"old",0,app.fixture(seed,w,goal,900,True),old,live,simple,cfg["arms_revision"])
                    for step in range(max(cfg["checkpoints"])+1):
                        if step:
                            task=app.fixture(seed,w,goal,100+step,False)
                            acquire(w,step,"new",task,1-old,("relative","pointwise","reset"),live,simple)
                        if step in cfg["checkpoints"]:
                            assess(w,"revision",step,app.fixture(seed,w,goal,1000+step,True),1-old,live,simple,cfg["arms_revision"])
    if any(next(seq,None) is not None for seq in (observed,forecasts,historical)):
        raise ValueError("extra archived evidence")
    closed=json.loads((out/"closed.json").read_text())
    for arm,record in closed.items():
        p=record["policy"]
        if (record["counts"]!=counts[arm] or record["violations"] or p["policy"]["fds"]!=[0,1,2]
                or p["policy"]["network_after_seal"] or p["policy"]["open_files_after_seal"] or not p["policy"]["tsync"]
                or p["state_bytes"]!=1024 or p["model_sha256"]!=digest(study.MODEL)
                or any(p["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("N-closed operation counters or policy differ")
    panels,gates=report(cfg,audited)
    gz_write(out/"settled-native.jsonl.gz",readings)
    save(out/"verified.json",dict(panels=panels,gates=gates,operations=counts,native_calls=sum(
        v["calls"] for k,v in io.items() if not k.startswith("logical/")),io=io,worlds=cfg["worlds"],
        forecasts=len(readings),production="NOT_RUN",seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"settlement-lock.json",dict(forecast=digest(out/"forecast-lock.json"),
                    native=digest(out/"settled-native.jsonl.gz"),verified=digest(out/"verified.json"),closed_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=Path)
    a=p.parse_args()
    verify(a.out,a.seed)
