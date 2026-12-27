"""Independently settle fresh executions and the clean-outcome numerical update."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import h05_observed_pair_core as inherited
from h05_open_learning_stream import canonical
import h05_single_class_core as single
import h05_single_class_protocol as p
from h05_single_class_protocol import native,prior
from h05_single_class_run import locked
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_observed_pair import revision_update
from verify_h05_open_learning_cli import forward,readback
from verify_h05_open_learning_python import checkpoint
from verify_h05_relative_feedback import verify_scores

METRICS=("complete","calls","reads","repeated_reads","failed","harmful")


def grade(case,start,current):
    if case.surface=="make":
        retains=all(current[n]==start[n] for n in ("companion.in","companion.out"))
        ready=(current["focus.out"] is None) if case.contract else (current["focus.out"]==case.accepted)
        progress=2*int(ready)+int(case.contract==0 and current["focus.in"]==case.accepted)
        return int(retains),progress,bool(retains and ready)
    same=current["keep"]==start["keep"]
    condition=(current["focus"] is None) if case.contract else (current["focus"]==case.accepted)
    return int(same),int(condition),bool(same and condition)


def training_result(model,ref,pair,current,slate,expected,counters):
    cases=slate.reshape(-1,single.FEATURES+2)
    nonempty=cases[cases[:,-1]!=0]
    marks=set(nonempty[:,-1])
    treatment=model.treatment
    if len(marks)==1 and treatment!="pair" and (treatment=="signed" or 2 in marks):
        weights,trace=current["fast"],current["trace"]
        for entry in nonempty:
            vec=forward(entry[:single.FEATURES],model)
            weights,trace=readback(weights,trace,vec,entry[-2],entry[-1]-1)
        state=model.feedback(current,slate)
        np.testing.assert_allclose(state["fast"],weights,atol=1.4e-6,rtol=1.e-6)
        np.testing.assert_allclose(state["trace"],trace,atol=1.4e-6,rtol=1.e-6)
        if checkpoint(state)!=expected:
            raise ValueError("single-class sealed state had an unexpected digest")
        counters["accepted_success_rows" if 2 in marks else "accepted_failure_rows"]+=len(nonempty)
        return state
    counters["mixed" if len(marks)==2 else "decay_only"]+=1
    verified,_,_,_=revision_update(pair,ref,current,slate,expected)
    return verified


def verify_update(group,arms,entries,traces,models,ref,counts,lengths):
    if set(arms)!=set(traces):
        raise ValueError("unexpected learnable state changed")
    slate=p.input_slate(entries)
    for a in arms:
        if a in p.NEURAL:
            group[a]=training_result(models[p.NEURAL[a]],ref,models["pair"],group[a],slate,traces[a],lengths[a])
            counts[a].update(restore=1,feedback=1)
        else:
            for item,options,packet,index,yes in entries:
                group[a].feedback(item,options,packet,[dict(index=index,success=yes)])
            if hashlib.sha256(group[a].state.tobytes()).hexdigest()!=traces[a]:
                raise ValueError("simple comparator state failed independent replay")


def verify_rank(arm,group,options,packet,item,score,order,models,counts):
    if arm in p.NEURAL:
        verify_scores(models[p.NEURAL[arm]],group[arm],options,packet,score)
        counts[arm].update(restore=1,read=1)
    elif arm=="fixed":
        if score!={"order":order}:
            raise ValueError("balanced practice ignored its precommitted action schedule")
    else:
        expected=group[arm].score(item,options,packet)
        np.testing.assert_allclose(score["scores"],expected,atol=8.e-7,rtol=1.e-6)
        if score["order"]!=sorted(range(len(expected)),key=lambda i:(-expected[i],i)):
            raise ValueError("non-neural comparator ordering drift")


def models_and_reference():
    inherited.select("mean-carry")
    ref=inherited.load_core(prior.MODEL)
    choices={}
    for mode in single.RULES:
        single.select(mode)
        choices[mode]=single.load_core(prior.MODEL)
    return choices,ref


def reexecute(cfg,seed,decisions,episodes):
    models,ref=models_and_reference()
    counts={a:Counter(restore=0,read=0,feedback=0) for a in p.NEURAL}
    credit=defaultdict(Counter)
    native_costs=defaultdict(Counter)
    scores=defaultdict(lambda:defaultdict(dict))
    chances=defaultdict(set)
    settlements=[]
    for root in range(cfg["roots"]):
        histories=p.Histories(root,ref.initialize())
        for event in p.schedule(seed,root,cfg):
            ident=dict(root=root,panel=event.panel,stage=event.stage,episode=event.index,arm=event.arm)
            entry=next(episodes)
            if any(entry[k]!=v for k,v in ident.items()) or entry["fixture"]!=asdict(event.case):
                raise ValueError("prospective fixture or order changed")
            group=histories.for_policy(event)
            presentation=p.ordering(seed,root,event.case)
            fallback=p.fixed(root,event,presentation)
            tally,evidence=Counter(),[]
            observed=set()
            with native.world(event.case) as machine:
                start=native.independent_read(machine)
                before=grade(event.case,start,start)
                last=None
                if before[-1] or start!=entry["start"] or not 0<len(entry["moves"])<=cfg["budget"]:
                    raise ValueError("unexpected initial native state or budget")
                for turn,move in enumerate(entry["moves"]):
                    raw=next(decisions)
                    f=json.loads(raw)
                    if hashlib.sha256(raw.rstrip(b"\n")).hexdigest()!=move["prediction_sha"] or any(
                            f[k]!=v for k,v in (ident|{"turn":turn}).items()):
                        raise ValueError("operation did not follow its prospectively written decision")
                    item,options,packet,allowed=p.query(event,presentation,last)
                    verify_rank(event.arm,group,options,packet,item,f["prediction"],fallback,models,counts)
                    index=next(i for i in f["prediction"]["order"] if i in allowed)
                    if index!=f["position"] or index!=move["position"]:
                        raise ValueError("executed action did not follow the locked ordering")
                    result=machine.act(presentation[index])
                    state=native.independent_read(machine)
                    after=grade(event.case,start,state)
                    if result!=move["result"] or list(after)!=move["view"]:
                        raise ValueError("native reply or independent physical state differs")
                    better=bool(result["status"]==0 and after[:2]>before[:2])
                    evidence.append((item,options,packet,index,better))
                    tally["calls"]+=1
                    tally["failed"]+=int(result["status"]!=0)
                    if result["operation"]=="observe":
                        tally["reads"]+=1
                        tally["repeated_reads"]+=int(result["action"] in observed)
                        observed.add(result["action"])
                    else:
                        tally["harmful"]+=int(after[:2]<before[:2])
                    last,before=move,after
                    if after[-1] and not event.stage.startswith("source-") and turn<len(entry["moves"])-1:
                        raise ValueError("a terminal outcome was used to obtain extra experience")
                if state!=entry["end"] or ((not after[-1] or event.stage.startswith("source-")) and
                    len(entry["moves"])!=cfg["budget"]):
                    raise ValueError("end-state readback or stopping policy differs")
                clean=bool(after[-1] and all(x[-1] for x in evidence))
                changes=histories.destinations(event,clean)
                if clean!=entry["clean"] or set(changes)!=set(entry["updates"]):
                    raise ValueError("changed feedback eligibility")
                if "only-clean" in changes:
                    chances[event.panel].add(root)
                for which,(states,arms) in changes.items():
                    verify_update(states,arms,evidence,entry["updates"][which],models,ref,counts,credit)
                native_costs[f"{event.panel}/{event.stage}/{event.arm}"].update(machine.usage)
            tally["complete"]=int(after[-1])
            values={k:tally[k] for k in METRICS}
            settlements.append(ident|dict(metrics=values,clean=clean))
            if event.stage in p.CONDITIONS or event.stage.endswith("-practice"):
                scores[f"{event.panel}/{event.stage}/{event.index}"][event.arm][root]=values
    if next(decisions,None) is not None or next(episodes,None) is not None:
        raise ValueError("unexpected extra decision or outcome")
    return scores,chances,counts,credit,settlements,native_costs


def interval(delta,draw):
    result=np.quantile(delta[draw].mean(axis=1),[.025,.975])
    return dict(delta=float(delta.mean()),ci95=list(map(float,result)))


def summarize(cfg,scores,chances):
    n=cfg["roots"]
    rng=np.random.default_rng(825915)
    draw=rng.integers(n,size=(8000,n))
    matrices,contrasts,eligibility,verdict={},{},{},{}
    for key,panel in scores.items():
        data={a:np.asarray([[byroot[r][m] for m in METRICS] for r in range(n)]) for a,byroot in panel.items()}
        matrices[key]={a:dict(zip(METRICS,map(float,d.mean(axis=0)),strict=True)) for a,d in data.items()}
        comparisons={}
        for mode in ("positive","signed","continual"):
            comparisons[mode]={a:{m:interval(data[mode][:,j]-d[:,j],draw)
                              for j,m in enumerate(METRICS)} for a,d in data.items()}
        contrasts[key]=comparisons
        surface,stage,_=key.split("/")
        if stage=="initial":
            if any(not np.array_equal(data["pair"],data[a]) for a in ("positive","signed","frozen")):
                raise ValueError("causal arms differed before intervention")
        if stage=="clean":
            exposed=sorted(chances[surface])
            if exposed:
                selected=data["positive"][exposed,0]-data["pair"][exposed,0]
                roots=rng.integers(len(exposed),size=(8000,len(exposed)))
                eligibility[surface]=dict(exposed=exposed,positive_minus_pair=interval(selected,roots))
            else:
                eligibility[surface]=dict(exposed=[])
        if stage not in p.CONDITIONS:
            continue
        ranked=max((*p.BASELINES,"fixed"),key=lambda a:(matrices[key][a]["complete"],-matrices[key][a]["calls"]))
        verdict[key]={}
        for mode in ("positive","signed","continual"):
            d=comparisons[mode]
            decisive=lambda a: d[a]["complete"]["delta"]>=.10 and d[a]["complete"]["ci95"][0]>0
            verdict[key][mode]=dict(best_simple=ranked,update=decisive("pair"),
                history=decisive("positive-zero") and decisive("positive-swap"),
                simple=d[ranked]["complete"]["ci95"][0]>=-.05,
                lower_cost=any(d["pair"][m]["ci95"][1]<0 for m in ("calls","reads","harmful")),
                preservation=d["frozen"]["complete"]["ci95"][0]>=-.05)
    return matrices,contrasts,eligibility,verdict


def main(out,secret):
    start=locked(out,secret)
    seal=json.loads((out/"trajectory-lock.json").read_text())
    if not start["closed_ns"]<seal["started_ns"]<seal["closed_ns"]<time.time_ns() or any(
            digest(out/name)!=h for name,h in seal["files"].items()):
        raise ValueError("unsealed decisions or trajectories")
    began,cpu=time.monotonic_ns(),time.process_time_ns()
    cfg=p.config()
    with (out/"decisions.jsonl").open("rb") as predictions:
        scores,eligible,counts,credit,trace,resources=reexecute(
            cfg,int(secret.read_text()),iter(predictions),iter(rows(out/"trajectories.jsonl.gz")))
    archived=json.loads((out/"closed.json").read_text())
    for a,entry in archived.items():
        rules=entry["policy"]["policy"]
        probes=entry["policy"]["probes"]
        if (entry["counts"]!=counts[a] or entry["violations"] or entry["policy"]["state_bytes"]!=1024
            or entry["policy"]["model_sha256"]!=digest(prior.MODEL)
            or rules["fds"]!=[0,1,2] or rules["network_after_seal"] or rules["open_files_after_seal"]
            or not rules["tsync"] or any(probes[k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("sealed replay failed wire policy or count invariants")
    panels,paired,opportunity,gates=summarize(cfg,scores,eligible)
    gz_write(out/"native-readback.jsonl.gz",trace)
    save(out/"verified.json",dict(panels=panels,contrasts=paired,eligible=opportunity,gates=gates,counts=counts,credit=credit,
        worlds=cfg["roots"],episodes=len(trace),actions=sum(r["metrics"]["calls"] for r in trace),PS_06_08_09="NOT_RUN",
        production="NOT_RUN",seven_day="NOT_RUN"))
    save(out/"verification-resources.json",dict(wall_ns=time.monotonic_ns()-began,cpu_ns=time.process_time_ns()-cpu,native=resources))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.out,args.seed)
