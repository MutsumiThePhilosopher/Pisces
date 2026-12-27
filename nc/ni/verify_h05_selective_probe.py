"""Independent support-cue settlement after both contingent target branches freeze."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_selective_probe as study
from h05_selective_probe import app,cli,prior,parent
from verify_h05_one_probe_routing import verify_slot
import h05_observed_pair_core as old
from h05_prompt_routing_core import load_core,split
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_relative_feedback import count_io,reference_update,verify_scores
from verify_h05_sparse_revision import actual
from verify_h05_observed_pair import revision_update
from verify_h05_prompt_routing import bank_feedback,verify_bank_read

METRICS=("first_target","within_budget","native_calls","failed_target","probe_rate")


def structure(cfg,plans):
    head=plans["plain"]["pre"][0]
    if plans["after-failure"]["pre"]!=[head] or plans["always-probe"]["pre"]:
        raise ValueError("upfront and deferred arms do not share the specified first decision")
    if plans["retry-switch"]["probe"] is not None or plans["retry-switch"]["pre"][0]!=head:
        raise ValueError("free retry acquired an extra cue or changed the first target")
    for arm,tree in plans.items():
        start=tree["pre"]
        cost=int(tree["probe"] is not None)
        if set(tree["post"])!={"0","1"} or (not cost and any(tree["post"].values())):
            raise ValueError("unsupported contingent branch")
        for later in tree["post"].values():
            actions=start+later
            if len(actions)+cost>cfg["budget"] or len(set(actions))!=len(actions):
                raise ValueError(f"{arm} exceeds total budget or repeats a target operation")


def settle(db,cfg,f,opts,io):
    cue,target=f["cue"],f["target"]
    plans=f["actions"]
    structure(cfg,plans)
    probe_indices=sorted({x["probe"] for x in plans.values() if x["probe"] is not None})
    support={i:actual(db,cue,opts,i,f["convention"]) for i in probe_indices}
    test={i:actual(db,target,opts,i,f["convention"]) for i in range(len(opts))}
    if not any(e["success"] for e in test.values()):
        raise ValueError("holdout has no valid action")
    surface,kind,group=(f[k] for k in ("surface","case","support"))
    key=f"{surface}/{kind}/{group}"
    for e in support.values():
        count_io(io[f"actual/{key}/support"],cue,e)
    for e in test.values():
        count_io(io[f"actual/{key}/target"],target,e)
    results,paths={},{}
    for a,plan in plans.items():
        logical=io[f"logical/{key}/{a}"]
        attempts=[]
        ran_probe=False
        goal=False
        first_target=False
        def enact(calls):
            nonlocal goal,first_target
            for i in calls:
                if goal:
                    return
                e=test[i]
                count_io(logical,target,e)
                attempts.append(dict(kind="target",index=i,success=e["success"]))
                if len([r for r in attempts if r["kind"]=="target"])==1:
                    first_target=e["success"]
                goal=e["success"]
        enact(plan["pre"])
        if not goal and plan["probe"] is not None:
            probe=plan["probe"]
            s=support[probe]
            ran_probe=True
            count_io(logical,cue,s)
            attempts.append(dict(kind="support",index=probe,success=s["success"]))
            enact(plan["post"][str(int(s["success"]))])
        if len(attempts)>cfg["budget"]:
            raise ValueError("executed policy exceeded budget")
        failures=sum(r["kind"]=="target" and not r["success"] for r in attempts)
        results[a]=[int(first_target),int(goal),len(attempts),failures,int(ran_probe)]
        paths[a]=attempts
    return dict(source=f["source"],world=f["world"],key=key,wording=f["wording"],
                results=results,cue=support,target=test,paths=paths)


def report(cfg,blocks):
    draws=np.random.default_rng(402153).integers(cfg["sources"],size=(5000,cfg["sources"]))
    result={}
    for key,metrics in blocks.items():
        data={a:np.asarray([np.mean(entities[w],axis=0) for w in range(cfg["sources"])]) for a,entities in metrics.items()}
        ref=data[cfg["primary"]]
        out={}
        for a,values in data.items():
            d=(ref-values)*[1,1,-1,-1,-1]
            low,high=np.quantile(d[draws].mean(axis=1),[.025,.975],axis=0)
            out[a]={name:dict(mean=float(values[:,i].mean()),gain=float(d[:,i].mean()),
                        ci95=[float(low[i]),float(high[i])]) for i,name in enumerate(METRICS)}
        result[key]=out
    gates={}
    for surface in cfg["surfaces"]:
        keep=result[f"{surface}/anchor/separating"]
        revise=result[f"{surface}/change/separating"]
        p=keep["plain"]["within_budget"]
        reuse=keep["retry-switch"]["within_budget"]
        c=revise["plain"]["within_budget"]
        gates[surface]=dict(retention="PASS" if p["gain"]>=.10 and p["ci95"][0]>0 else "FAIL",
            beyond_target_failure="PASS" if reuse["ci95"][0]>0 else "FAIL",
            revision_noninferiority="PASS" if c["ci95"][0]>=-.05 else "FAIL")
    return result,gates


def verify(out,secret):
    cfg=study.config()
    receipt=study.locked(out,secret)
    lock=json.loads((out/"forecast-lock.json").read_text())
    if (not receipt["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns()
            or any(digest(out/n)!=x for n,x in lock["files"].items())):
        raise ValueError("outcomes preceded both contingent forecast branches")
    start,cpu=time.monotonic(),time.process_time()
    seed=int(secret.read_text())
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    archived=defaultdict(list)
    forecasts=iter(rows(out/"contingent-plans.jsonl.gz"))
    sources=iter(rows(out/"source.jsonl.gz"))
    for episode in rows(study.ARCHIVE/"experience.jsonl.gz"):
        archived[episode["world"],episode["item"]["app"]].append(episode)
    old.select("mean-carry")
    ref=old.load_core(prior.MODEL)
    old.select("top-project")
    dense=old.load_core(prior.MODEL)
    prototype=load_core(prior.MODEL)
    counters={a:Counter(restore=0,read=0,feedback=0) for a in ("source","prototype","dense","bank")}
    stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    io=defaultdict(Counter)
    settled=[]
    with app.runtime() as (db,catalog):
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            anchor=next(sources)
            if anchor["source"]!=source or record["world"]!=source:
                raise ValueError("source situation identity changed")
            state=ref.initialize()
            baseline=prior.Simpler()
            counters["source"]["restore"]+=1
            for t,identity in enumerate(anchor["states"]):
                group=record["history"][t*4:t*4+4]
                x=group[0]["item"]
                choices,packet=cli.positions(x,old_catalog)
                state=reference_update(ref,state,prior.observed_slate(packet,group),identity)
                baseline.feedback(x,choices,packet,group)
                counters["source"]["feedback"]+=1
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for j,surface in enumerate(cfg["surfaces"]):
                    keep=(w//cfg["sources"]+source//2+j)%2
                    before=(source+j)%2
                    current=deepcopy(baseline)
                    bank,full=split(state),state
                    for trial in archived[w,surface]:
                        q=trial["item"]
                        choices,packet=cli.positions(q,catalog)
                        record=[actual(db,q,choices,e["index"],trial["convention"]) for e in trial["records"]]
                        if record!=trial["records"]:
                            raise ValueError("archived physical result could not be independently replayed")
                        numerical=prior.observed_slate(packet,record)
                        bank,_=bank_feedback(prototype,bank,"prototype",numerical.reshape(packet.shape),q,
                                             trial["states"]["prototype"])
                        full,_,_,_=revision_update(dense,ref,full,numerical,trial["states"]["dense"])
                        current.feedback(q,choices,packet,record)
                        for e in record:
                            count_io(io["replay/"+surface],q,e)
                        for arm in ("prototype","dense"):
                            counters[arm]["restore"]+=1
                            counters[arm]["feedback"]+=1
                    for kind,slot,convention in (("anchor",0,keep),("change",1,1-before)):
                        for support in cfg["supports"]:
                            f=next(forecasts)
                            cue,target,wording=study.examples(cfg,seed,w,surface,kind,support)
                            if (f["source"],f["world"],f["surface"],f["case"],f["support"],f["cue"],f["target"],
                                f["convention"],f["wording"])!=(source,w,surface,kind,support,cue,target,convention,wording):
                                raise ValueError("native cue or target provenance differs")
                            choices,packet=cli.positions(target,catalog)
                            proof=f["proof"]
                            verify_scores(dense,full,choices,packet,proof["dense"])
                            verify_bank_read(prototype,bank,"prototype",target,choices,packet,proof["plain"])
                            for k in (0,1):
                                verify_slot(prototype,bank,target,choices,packet,k,proof[f"bank{k}"])
                            for name,n in (("prototype",1),("dense",1),("bank",2)):
                                counters[name]["restore"]+=n
                                counters[name]["read"]+=n
                            for a in ("recent","lexical"):
                                v=current.score(a,target,choices,packet)
                                np.testing.assert_array_equal(v,proof[a]["scores"])
                                if prior.order(v)!=proof[a]["order"]:
                                    raise ValueError("simple action ranking differs")
                            similarity=(bank["keys"]@parent.key(target["prompt"])).tolist()
                            np.testing.assert_array_equal(similarity,f["similarity"])
                            want=study.controller(cfg,proof,similarity,slot)
                            if f["actions"]!=want or set(want)!=set(cfg["arms"]):
                                raise ValueError("selective contingent actions differed")
                            result=settle(db,cfg,f,choices,io)
                            for a,v in result["results"].items():
                                stats[result["key"]][a][source].append(v)
                            settled.append(result)
    if next(sources,None) is not None or next(forecasts,None) is not None:
        raise ValueError("unexpected extra locked evidence")
    ledger=json.loads((out/"closed.json").read_text())
    for arm,r in ledger.items():
        proof=r["policy"]
        if (r["counts"]!=counters[arm] or r["violations"] or proof["state_bytes"]!=1024
                or proof["model_sha256"]!=digest(prior.MODEL) or proof["policy"]["fds"]!=[0,1,2]
                or proof["policy"]["network_after_seal"] or proof["policy"]["open_files_after_seal"]
                or not proof["policy"]["tsync"] or any(proof["probes"][k]["errno"]!=1
                   for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("numerical stream policy or chronological readback differs")
    scores,gates=report(cfg,stats)
    gz_write(out/"native-settlement.jsonl.gz",settled)
    save(out/"verified.json",dict(panels=scores,gates=gates,worlds=cfg["worlds"],cases=len(settled),
         operations=counters,io=io,native_calls=sum(r["calls"] for k,r in io.items() if not k.startswith("logical/")),
         transfer_new_software="NOT_RUN",production="NOT_RUN",seven_day="NOT_RUN",PS_06_08_09="NOT_RUN"))
    save(out/"settlement-lock.json",dict(forecast=digest(out/"forecast-lock.json"),native=digest(out/"native-settlement.jsonl.gz"),
                                        verified=digest(out/"verified.json"),closed_ns=time.time_ns()))
    save(out/"verification-resources.json",dict(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    verify(a.out,a.secret)
