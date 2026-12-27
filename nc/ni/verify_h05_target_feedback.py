"""Independently verify budgeted target feedback and prospectively locked evaluations."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_target_feedback as study
from h05_target_feedback import native,app,cli,prior,parent,launch,ARCHIVE
import h05_observed_pair_core as old
from h05_prompt_routing_core import split,load_core
from h05_open_learning_stream import canonical
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_relative_feedback import reference_update,verify_scores
from verify_h05_observed_pair import revision_update
from verify_h05_prompt_routing import bank_feedback
from verify_h05_sparse_revision import actual
from verify_h05_unseen_runtime import independent_goal

METRICS=("first","within_three","calls")
SIMPLE=("recent-warm","recent-cold","literal","lexical")


def native_outputs(item,options,mode):
    family="changed-contract" if item["work"]=="reverse-contract" else "unseen-boundary"
    projected=dict(item,family=family)
    result=native.old.run_catalog(projected,options,mode)
    goal=independent_goal(projected,mode)
    if any(e["success"]!=(type(e["result"]) is type(goal) and e["result"]==goal) for e in result):
        raise ValueError("novel native fixture acceptance differs from independent check")
    return result


def account(stat,item,out):
    stat["ops"]+=len(out)
    stat["input_bytes"]+=len(item["text"].encode())*len(out)
    stat["out_bytes"]+=sum(len(canonical(e["result"])) for e in out)


def metrics(roster,out):
    hits=[out[i]["success"] for i in roster[:3]]
    return [int(hits[0]),int(any(hits)),1+hits.index(True) if any(hits) else len(hits)]


def report(cfg,data):
    draw=np.random.default_rng(776512).integers(cfg["sources"],size=(5000,cfg["sources"]))
    panels={}
    for key,arm_map in data.items():
        values={arm:np.asarray([np.mean(groups[o],axis=0) for o in range(cfg["sources"])])
                for arm,groups in arm_map.items()}
        ref=values[cfg["primary"]]
        scores={}
        for arm,a in values.items():
            delta=(ref-a)*[1.,1.,-1.]
            lo,hi=np.quantile(delta[draw].mean(axis=1),[.025,.975],axis=0)
            scores[arm]={m:dict(mean=float(a[:,i].mean()),gain=float(delta[:,i].mean()),
                       ci95=[float(lo[i]),float(hi[i])]) for i,m in enumerate(METRICS)}
        panels[key]=scores
    gates={}
    for backend in cfg["ports"]:
        for work in cfg["workflows"]:
            a=panels[f"{backend}/{work}/target/4"]
            retained=panels[f"{backend}/{work}/source/4"]["frozen"]["first"]
            cold=a["cold"]["first"]
            greatest=max(SIMPLE,key=lambda s:a[s]["first"]["mean"])
            simple=a[greatest]["first"]
            gates[f"{backend}/{work}"]=dict(benefit="PASS" if cold["gain"]>=.10 and cold["ci95"][0]>0 else "FAIL",
                 simple="PASS" if simple["ci95"][0]>=-.05 else "FAIL",strongest_simple=greatest,
                 retention="PASS" if retained["ci95"][0]>=-.05 else "FAIL")
    return panels,gates


def verify(out,secret):
    cfg=study.config()
    receipt=study.locked(out,secret)
    lock=json.loads((out/"forecast-lock.json").read_text())
    if (not receipt["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns()
            or any(digest(out/n)!=h for n,h in lock["files"].items())):
        raise ValueError("native results did not follow locked evaluation predictions")
    timer,cpu=time.monotonic(),time.process_time()
    seed=int(secret.read_text())
    old.select("mean-carry")
    ref=old.load_core(prior.MODEL)
    old.select("top-project")
    model=old.load_core(prior.MODEL)
    proto=load_core(prior.MODEL)
    initial=ref.initialize()
    source_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    targets=native.old.identity()
    archived=defaultdict(list)
    for t in rows(ARCHIVE/"experience.jsonl.gz"):
        archived[t["world"],t["item"]["app"]].append(t)
    origins,practice,forecasts=(iter(rows(out/n)) for n in ("source.jsonl.gz","practice.jsonl.gz","forecasts.jsonl.gz"))
    counts={a:Counter(restore=0,read=0,feedback=0) for a in ("source","bank","dense")}
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    io=defaultdict(Counter)
    exposures=defaultdict(list)
    outcomes,states=[],{}
    with app.runtime() as (db,catalog):
        for i,x in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            root=next(origins)
            if root["source"]!=i or x["world"]!=i:
                raise ValueError("wrong archived source root")
            s=initial
            ctl=prior.Simpler()
            counts["source"]["restore"]+=1
            for j,h in enumerate(root["states"]):
                group=x["history"][j*4:j*4+4]
                item=group[0]["item"]
                choices,packet=cli.positions(item,source_catalog)
                s=reference_update(ref,s,prior.observed_slate(packet,group),h)
                counts["source"]["feedback"]+=1
                ctl.feedback(item,choices,packet,group)
            for w in range(i,cfg["worlds"],cfg["sources"]):
                for surface in ("python","sqlite"):
                    bank,dense=split(s),s
                    simple=deepcopy(ctl)
                    for q in archived[w,surface]:
                        opts,packet=cli.positions(q["item"],catalog)
                        executed=[actual(db,q["item"],opts,e["index"],q["convention"]) for e in q["records"]]
                        if executed!=q["records"]:
                            raise ValueError("archived environment receipt drift")
                        slate=prior.observed_slate(packet,executed)
                        bank,_=bank_feedback(proto,bank,"prototype",slate.reshape(packet.shape),q["item"],q["states"]["prototype"])
                        dense,_,_,_=revision_update(model,ref,dense,slate,q["states"]["dense"])
                        simple.feedback(q["item"],opts,packet,executed)
                        account(io[f"archive/{surface}"],q["item"],executed)
                        for sname in ("bank","dense"):
                            counts[sname]["feedback"]+=1
                            counts[sname]["restore"]+=1
                    states[w,surface]=(dense,simple)
        for w in range(cfg["worlds"]):
            source=w%cfg["sources"]
            for backend,surface in cfg["ports"].items():
                start,ctl=states[w,surface]
                donor=study.donor_world(w)
                for work in cfg["workflows"]:
                    mode=study.convention(cfg,w,surface,work)
                    live=dict(warm=start,cold=initial,opposite=states[donor,surface][0],frozen=start)
                    controls=dict(warm=deepcopy(ctl),cold=prior.Simpler())
                    cumulative=0
                    discovery=None
                    for turn in range(cfg["practice_rounds"]+1):
                        if turn:
                            trace=next(practice)
                            q=native.fixture(seed,w,backend,work,turn,False)
                            if (trace["world"],trace["backend"],trace["surface"],trace["work"],trace["round"],
                                trace["item"],trace["mode"])!=(w,backend,surface,work,turn,q,mode):
                                raise ValueError("chronological target feedback identity changed")
                            opts,packet=cli.positions(q,targets)
                            indices=study.exploration(cfg,seed,w,backend,work,turn,len(opts))
                            if [e["index"] for e in trace["native"]]!=indices or set(trace["states"])!=set(cfg["live_updates"]):
                                raise ValueError("practice used undeclared target operations")
                            # Repeat exactly the selected native calls, then evaluate their outcomes independently.
                            executed=native.selected(q,opts,indices,mode)
                            family="changed-contract" if work=="reverse-contract" else "unseen-boundary"
                            expected=independent_goal(dict(q,family=family),mode)
                            if executed!=trace["native"] or any(
                                    e["success"]!=(type(e["result"]) is type(expected) and e["result"]==expected) for e in executed):
                                raise ValueError("practice reward or actual operation changed")
                            account(io[f"target-practice/{backend}/{work}"],q,executed)
                            for pos,e in enumerate(executed):
                                if e["success"] and discovery is None:
                                    discovery=(turn-1)*cfg["attempts_per_round"]+pos+1
                                cumulative+=int(e["success"])
                            slate=prior.observed_slate(packet,executed)
                            for a in cfg["live_updates"]:
                                live[a],_,_,_=revision_update(model,ref,live[a],slate,trace["states"][a])
                                counts["dense"]["restore"]+=1
                                counts["dense"]["feedback"]+=1
                            for control in controls.values():
                                control.feedback(q,opts,packet,executed)
                        if turn not in cfg["checkpoints"]:
                            continue
                        exposures[f"{backend}/{work}/{turn}"].append(dict(world=w,positive=cumulative,first=discovery))
                        q=native.fixture(seed,w,backend,work,turn,True)
                        old_item=parent.item(seed,w,surface,"anchor",560+turn,True)
                        for kind,item,catalogue,flag in (("target",q,targets,mode),
                            ("source",old_item,catalog,launch.convention(cfg,w,surface,"retained-edge"))):
                            forecast=next(forecasts)
                            token=(forecast["world"],forecast["source"],forecast["backend"],forecast["surface"],
                                   forecast["work"],forecast["donor"],forecast["round"],forecast["kind"],forecast["item"],forecast["mode"])
                            if token!=(w,source,backend,surface,work,donor,turn,kind,item,flag):
                                raise ValueError("checkpoint evaluation identity differs")
                            if set(forecast["predictions"])!=set(cfg["controls"]):
                                raise ValueError("matched comparison arms missing")
                            choices,packet=cli.positions(item,catalogue)
                            actuals=native_outputs(item,choices,flag) if kind=="target" else [
                                actual(db,item,choices,i,flag) for i in range(len(choices))]
                            if not any(e["success"] for e in actuals):
                                raise ValueError("native test has no correct action")
                            key=f"{backend}/{work}/{kind}/{turn}"
                            account(io[f"eval/{key}"],item,actuals)
                            box={}
                            for a,scores in forecast["predictions"].items():
                                if a in study.NEURAL:
                                    verify_scores(model,live[a],choices,packet,scores)
                                    counts["dense"]["read"]+=1
                                    counts["dense"]["restore"]+=1
                                else:
                                    arm="recent" if a.startswith("recent-") else a
                                    selected=controls["cold"] if a.endswith("-cold") else controls["warm"]
                                    value=selected.score(arm,item,choices,packet)
                                    np.testing.assert_allclose(scores["scores"],value,rtol=1.e-6,atol=7.e-7)
                                    if scores["order"]!=prior.order(value):
                                        raise ValueError("simpler comparison action order differs")
                                result=metrics(scores["order"],actuals)
                                stats[key][a][source].append(result)
                                subset=[actuals[i] for i in scores["order"][:result[2]]]
                                account(io[f"logical/{key}/{a}"],item,subset)
                                box[a]=result
                            outcomes.append(dict(world=w,backend=backend,workflow=work,kind=kind,round=turn,
                                                 item=item,receipts=actuals,scores=box))
    if any(next(seq,None) is not None for seq in (origins,practice,forecasts)):
        raise ValueError("extra live or shadow receipts")
    ledger=json.loads((out/"closed.json").read_text())
    for arm,entry in ledger.items():
        p=entry["policy"]
        if (entry["counts"]!=counts[arm] or entry["violations"] or p["state_bytes"]!=1024
                or p["model_sha256"]!=digest(prior.MODEL) or p["policy"]["fds"]!=[0,1,2]
                or p["policy"]["network_after_seal"] or p["policy"]["open_files_after_seal"]
                or not p["policy"]["tsync"] or any(p["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("sealed target learning ledger failed")
    d,gates=report(cfg,stats)
    gz_write(out/"native-settlement.jsonl.gz",outcomes)
    save(out/"verified.json",dict(panels=d,gates=gates,worlds=cfg["worlds"],forecasts=len(outcomes),counts=counts,io=io,
        exposure=exposures,target_practice=sum(s["ops"] for k,s in io.items() if k.startswith("target-practice/")),
        replay_native=sum(s["ops"] for k,s in io.items() if k.startswith("archive/")),
        test_native=sum(s["ops"] for k,s in io.items() if k.startswith("eval/")),production="NOT_RUN",
        real_seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"settlement-lock.json",dict(forecast=digest(out/"forecast-lock.json"),native=digest(out/"native-settlement.jsonl.gz"),
                                         verified=digest(out/"verified.json"),closed_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-timer,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    verify(a.out,a.secret)
