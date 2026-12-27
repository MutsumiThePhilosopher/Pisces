"""Verify model receipts and execute held-out Perl/jq candidates after forecast lock."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_unseen_runtime as study
from h05_unseen_runtime import app,cli,prior,native
import h05_observed_pair_core as old
from h05_prompt_routing_core import BANK,load_core,split
from h05_open_learning_core import FEATURES,WIDTH
from h05_open_learning_stream import canonical,encode_arrays
from codec import digest as numeric_digest
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_python import checkpoint
from verify_h05_relative_feedback import reference_update,verify_scores
from verify_h05_observed_pair import revision_update
from verify_h05_prompt_routing import bank_feedback,choose_slot
from verify_h05_one_probe_routing import verify_slot
from verify_h05_sparse_revision import actual

FIELDS=("first","within_three","calls")


def verify_plain(model,state,item,choices,packet,record):
    q=packet.copy()
    q[:,-2]=0
    study.last.parent.header(q[-1],item,"prototype")
    lane=choose_slot("prototype",state,q[-1],False)
    h=forward(q[:len(choices),:FEATURES],model)[:,lane*BANK:(lane+1)*BANK]
    v=h@state["fast"][lane]
    np.testing.assert_allclose(v,record["scores"],atol=8.e-7,rtol=1.e-6)
    if (record["state"]!=checkpoint(state) or record["query"]!=numeric_digest(encode_arrays(dict(query=q.ravel()),WIDTH*4))
            or record["order"]!=sorted(range(len(v)),key=lambda i:(-float(v[i]),i))):
        raise ValueError("unseen runtime plain routing differs")


def independent_goal(item,variant):
    chars=list(item["text"])
    if item["family"]=="retained-edge":
        left,right=0,len(chars)
        if variant:
            while right and chars[right-1]==" ":
                right-=1
        else:
            while left<right and chars[left]==" ":
                left+=1
        return "".join(chars[left:right])
    if item["family"]=="unseen-boundary":
        take=(0,1,2) if not variant else (-3,-2,-1)
        return "".join(chars[i] for i in take)
    if item["app"]=="jq":
        return sum(len(ch.encode("utf-8")) for ch in chars) if variant else sum(1 for _ in chars)
    if variant:
        return "".join(ch.lower().replace("ß","ss") for ch in chars)
    return "".join(ch.lower() for ch in chars)


def independent_order(proofs,target):
    def order(bank,arm):
        two=[bank[f"bank{i}"]["order"] for i in (0,1)]
        plain=bank["plain"]["order"]
        slot=0 if two[0]==plain else 1
        if two[slot]!=plain:
            raise ValueError("eligible prompt route must match a sealed bank")
        r=[]
        for i in range(len(plain)):
            for candidate in (two[slot][i],two[1-slot][i]):
                if candidate not in r:
                    r.append(candidate)
        return r[:3],two,slot

    final={}
    for arm,bank in (("source-interleave","source"),("opposite-history","opposite"),
                    ("crossed-software","crossed"),("zero-interleave","zero")):
        final[arm],two,slot=order(proofs["banks"][bank],arm)
    _,two,slot=order(proofs["banks"]["source"],"source-interleave")
    lead=two[slot][0]
    place0=two[0].index(lead)
    place1=two[1].index(lead)
    failure_slot=(1 if place1>place0 else 0) if place0!=place1 else slot
    final["source-retry"]=[lead,*[i for i in two[failure_slot] if i!=lead]][:3]
    final["source-plain"]=two[slot][:3]
    final["oracle-slot"]=two[int(target["family"]=="changed-contract")][:3]
    for arm,r in proofs["simple"].items():
        final[arm]=r["order"][:3]
    return final


def paired(cfg,stats):
    draws=np.random.default_rng(502171).integers(cfg["sources"],size=(5000,cfg["sources"]))
    results,gates={},{}
    for key,arms in stats.items():
        matrices={a:np.asarray([np.mean(clusters[i],axis=0) for i in range(cfg["sources"])]) for a,clusters in arms.items()}
        primary=matrices[cfg["primary"]]
        converted={}
        for a,value in matrices.items():
            delta=(primary-value)*[1,1,-1]
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975],axis=0)
            converted[a]={m:dict(mean=float(value[:,i].mean()),gain=float(delta[:,i].mean()),ci95=[float(lo[i]),float(hi[i])])
                          for i,m in enumerate(FIELDS)}
        results[key]=converted
        def win(name):
            e=converted[name]["within_three"]
            return "PASS" if e["gain"]>=.10 and e["ci95"][0]>0 else "FAIL"
        strongest=max(("recent","lexical"),key=lambda a:converted[a]["within_three"]["mean"])
        gates[key]=dict(plain=win("source-plain"),opposite=win("opposite-history"),zero=win("zero-interleave"),
                        simple="PASS" if converted[strongest]["within_three"]["ci95"][0]>=-.05 else "FAIL",
                        strongest_simple=strongest)
    return results,gates


def verify(out,secret):
    cfg=study.config()
    out_lock=study.locked(out,secret)
    locked=json.loads((out/"forecast-lock.json").read_text())
    if (not out_lock["closed_ns"]<locked["started_ns"]<locked["closed_ns"]<time.time_ns()
            or any(digest(out/n)!=x for n,x in locked["files"].items())):
        raise ValueError("real target operations preceded the frozen predictions")
    since,cpu=time.monotonic(),time.process_time()
    seed=int(secret.read_text())
    old.select("mean-carry")
    ref=old.load_core(prior.MODEL)
    old.select("top-project")
    dense_model=old.load_core(prior.MODEL)
    prototype=load_core(prior.MODEL)
    initial=ref.initialize()
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    new_catalog=native.identity()
    archived=defaultdict(list)
    histories=iter(rows(out/"source.jsonl.gz"))
    predictions=iter(rows(out/"forecasts.jsonl.gz"))
    for t in rows(study.ARCHIVE/"experience.jsonl.gz"):
        archived[t["world"],t["item"]["app"]].append(t)
    states={}
    operations={a:Counter(restore=0,read=0,feedback=0) for a in ("source","prototype","dense","bank")}
    io=defaultdict(Counter)
    with app.runtime() as (db,catalog):
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            r=next(histories)
            if r["source"]!=source or record["world"]!=source:
                raise ValueError("inherited source identity drift")
            start=initial
            control=prior.Simpler()
            operations["source"]["restore"]+=1
            for k,h in enumerate(r["states"]):
                group=record["history"][k*4:k*4+4]
                item=group[0]["item"]
                choices,packet=cli.positions(item,old_catalog)
                start=reference_update(ref,start,prior.observed_slate(packet,group),h)
                control.feedback(item,choices,packet,group)
                operations["source"]["feedback"]+=1
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for surface in ("python","sqlite"):
                    bank,dense,ctl=split(start),start,deepcopy(control)
                    for t in archived[w,surface]:
                        old_item=t["item"]
                        options,p=cli.positions(old_item,catalog)
                        check=[actual(db,old_item,options,e["index"],t["convention"]) for e in t["records"]]
                        if check!=t["records"]:
                            raise ValueError("archived physical result differs")
                        q=prior.observed_slate(p,check)
                        bank,_=bank_feedback(prototype,bank,"prototype",q.reshape(p.shape),old_item,t["states"]["prototype"])
                        dense,_,_,_=revision_update(dense_model,ref,dense,q,t["states"]["dense"])
                        ctl.feedback(old_item,options,p,check)
                        for e in check:
                            row=io[f"archived/{surface}"]
                            row["operations"]+=1
                            row["result_bytes"]+=len(canonical(e["result"]))
                        for a in ("prototype","dense"):
                            operations[a]["restore"]+=1
                            operations[a]["feedback"]+=1
                    states[w,surface]=(bank,dense,ctl)
    verified=[]
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for w in range(cfg["worlds"]):
        for backend,surface in cfg["ports"].items():
            bank,dense,ctl=states[w,surface]
            for family in cfg["families"]:
                f=next(predictions)
                mode=study.convention(cfg,w,surface,family)
                item=native.fixture(seed,w,backend,family,mode)
                donor=study.donor_world(cfg,w,family)
                if ((f["world"],f["source"],f["surface"],f["convention"],f["donor"],f["item"])!=(
                        w,w%cfg["sources"],surface,mode,donor,item) or set(f["actions"])!=set(cfg["arms"])):
                    raise ValueError("unseen executable case identity differs")
                other="sqlite" if surface=="python" else "python"
                memory={"source":bank,"opposite":states[donor,surface][0],"crossed":states[w,other][0],"zero":split(initial)}
                choices,packet=cli.positions(item,new_catalog)
                for condition,state in memory.items():
                    proof=f["banks"][condition]
                    verify_plain(prototype,state,item,choices,packet,proof["plain"])
                    operations["prototype"]["restore"]+=1
                    operations["prototype"]["read"]+=1
                    for p in (0,1):
                        verify_slot(prototype,state,item,choices,packet,p,proof[f"bank{p}"])
                        operations["bank"]["restore"]+=1
                        operations["bank"]["read"]+=1
                verify_scores(dense_model,dense,choices,packet,f["simple"]["dense"])
                operations["dense"]["restore"]+=1
                operations["dense"]["read"]+=1
                for a in ("recent","lexical"):
                    score=ctl.score(a,item,choices,packet)
                    np.testing.assert_array_equal(f["simple"][a]["scores"],score)
                    if f["simple"][a]["order"]!=prior.order(score):
                        raise ValueError("simple method forecast changed")
                if f["actions"]!=independent_order(f,item):
                    raise ValueError("locked action sequence exceeded available ranking evidence")
                outcomes=native.run_catalog(item,choices,mode)
                target=independent_goal(item,mode)
                if not any(e["success"] for e in outcomes) or any(
                        e["success"]!=(type(e["result"]) is type(target) and e["result"]==target) for e in outcomes):
                    raise ValueError("native action semantics did not match independent objective")
                key=f"{backend}/{family}"
                io[f"actual/{key}"]["processes"]+=1
                io[f"actual/{key}"]["operations"]+=len(outcomes)
                io[f"actual/{key}"]["input_bytes"]+=len(item["text"].encode())
                summary={}
                for arm,indices in f["actions"].items():
                    if len(indices)!=cfg["budget"] or len(set(indices))!=len(indices):
                        raise ValueError("target budget or no-repeat contract changed")
                    hits=[outcomes[i]["success"] for i in indices]
                    calls=1+hits.index(True) if any(hits) else len(hits)
                    data=[int(hits[0]),int(any(hits)),calls]
                    logical=io[f"logical/{key}/{arm}"]
                    logical["operations"]+=calls
                    logical["input_bytes"]+=calls*len(item["text"].encode())
                    logical["result_bytes"]+=sum(len(canonical(outcomes[i]["result"])) for i in indices[:calls])
                    stats[key][arm][f["source"]].append(data)
                    summary[arm]=dict(values=data,operations=indices[:calls])
                verified.append(dict(world=w,item=item,convention=mode,operations=outcomes,executed=summary))
    if next(histories,None) is not None or next(predictions,None) is not None:
        raise ValueError("extra trials after frozen roster")
    closed=json.loads((out/"closed.json").read_text())
    for arm,value in closed.items():
        boundary=value["policy"]
        if (value["counts"]!=operations[arm] or value["violations"] or boundary["state_bytes"]!=1024
                or boundary["model_sha256"]!=digest(prior.MODEL) or boundary["policy"]["fds"]!=[0,1,2]
                or boundary["policy"]["network_after_seal"] or boundary["policy"]["open_files_after_seal"]
                or not boundary["policy"]["tsync"] or any(boundary["probes"][k]["errno"]!=1
                    for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("inconsistent closed native transfer boundary")
    panels,gates=paired(cfg,stats)
    gz_write(out/"native-settlement.jsonl.gz",verified)
    save(out/"verified.json",dict(worlds=cfg["worlds"],forecasts=len(verified),panels=panels,gates=gates,
        io=io,counts=operations,target_processes=sum(d["processes"] for k,d in io.items() if k.startswith("actual/")),
        target_native_calls=sum(d["operations"] for k,d in io.items() if k.startswith("actual/")),
        replay_native_calls=sum(d["operations"] for k,d in io.items() if k.startswith("archived/")),
        production="NOT_RUN",real_seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"settlement-lock.json",dict(forecast=digest(out/"forecast-lock.json"),native=digest(out/"native-settlement.jsonl.gz"),
                                       verified=digest(out/"verified.json"),finished_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-since,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    verify(a.out,a.secret)
