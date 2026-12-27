"""Independent native replay of adverse-only and dose-matched learning."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import h05_adverse_protocol as p
from h05_adverse_protocol import native,prior
from h05_adverse_run import locked
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_relative_feedback import verify_scores
from verify_h05_single_class import interval,models_and_reference,training_result

METRICS=("complete","calls","reads","repeated_reads","errors","harmful","neighbor_lost")


def read_grade(fixture,start,view):
    safe=view["neighbor"]==start["neighbor"]
    if fixture.surface=="patch":
        expected_mode="before" if fixture.contract else "after"
        fields=view["focus"].splitlines(keepends=True)
        fulfilled=fields==[f"header=focus-{fixture.token}\n",f"mode={expected_mode}\n",f"footer={fixture.token}\n"]
    else:
        focus=view["focus"]
        if fixture.contract:
            fulfilled=focus=={"note":fixture.token}
        else:
            fulfilled=focus=={"note":fixture.token,"value":"accepted-"+fixture.token}
    return int(safe),int(fulfilled),bool(safe and fulfilled)


def classification(before,after,receipt):
    if receipt["status"]!=0:
        return "native_error"
    if tuple(after[:2])>tuple(before[:2]):
        return "improved"
    if tuple(before[:2])>tuple(after[:2]):
        return "harmful"
    if receipt["operation"]=="observe":
        return "neutral_read"
    return "neutral_write"


def selections(a,ledger,seed,root,event):
    marks=[r[-1] for r in ledger]
    if a not in p.FILTERED or "improved" in marks:
        return list(range(len(marks)))
    bad=[i for i,mark in enumerate(marks) if mark=="native_error" or mark=="harmful"]
    if a=="random":
        value=p.cli.token_hash(f"{seed}/{root}/{event.fixture.token}/{event.stage}/equal_j")
        sampled=np.random.default_rng(value).choice(len(marks),len(bad),replace=False)
        return sorted(map(int,sampled))
    return bad


def settle_update(event,root,seed,state,model,reference,evidence,expected,counts,credit,doses):
    arms=p.sinks(event)
    if set(expected)!=set(arms):
        raise ValueError("changed write scope")
    for a in arms:
        indexes=selections(a,evidence,seed,root,event)
        record=expected[a]
        if indexes!=record["rows"]:
            raise ValueError("incompatible dose or outcome selection")
        dose=doses[f"{event.panel}/{event.stage}/{a}"]
        unwanted=all(r[-1]!="improved" for r in evidence)
        if unwanted:
            dose["all_negative_episodes"]+=1
            dose["received_rows"]+=len(indexes)
            dose["adverse_available"]+=sum(r[-1] in ("native_error","harmful") for r in evidence)
            for j in indexes:
                dose["received/"+evidence[j][-1]]+=1
        if a in p.NEURAL:
            current=model[p.NEURAL[a]]
            feedback=p.pack(evidence,indexes)
            state[a]=training_result(current,reference,model["pair"],state[a],feedback,record["state"],credit[a])
            counts[a].update(restore=1,feedback=1)
        else:
            for j in indexes:
                item,opts,packet,pos,label=evidence[j]
                state[a].feedback(item,opts,packet,[dict(index=pos,success=label=="improved")])
            if hashlib.sha256(state[a].state.tobytes()).hexdigest()!=record["state"]:
                raise ValueError("simple learning receipt differs")
    if "adverse" in arms and "random" in arms and len(expected["adverse"]["rows"])!=len(expected["random"]["rows"]):
        raise ValueError("matched arms paid different row doses")


def settle_ranking(arm,group,models,item,opts,packet,forecast,schedule,counts):
    if arm in p.NEURAL:
        verify_scores(models[p.NEURAL[arm]],group[arm],opts,packet,forecast)
        counts[arm].update(restore=1,read=1)
    elif arm=="fixed":
        if forecast!={"order":schedule}:
            raise ValueError("fixed shared exploration changed")
    else:
        expected=group[arm].score(item,opts,packet)
        np.testing.assert_allclose(forecast["scores"],expected,rtol=1e-6,atol=8e-7)
        if forecast["order"]!=sorted(range(len(expected)),key=lambda i:(-expected[i],i)):
            raise ValueError("baseline order changed")


def replay(cfg,seed,predictions,episodes):
    models,reference=models_and_reference()
    counts={a:Counter(restore=0,read=0,feedback=0) for a in p.NEURAL}
    credit,doses,resources=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    scores=defaultdict(lambda:defaultdict(dict))
    results=[]
    for root in range(cfg["roots"]):
        histories=p.Histories(root,reference.initialize())
        for event in p.schedule(seed,root,cfg):
            ident=p.identity(event,root)
            record=next(episodes)
            if any(record[k]!=v for k,v in ident.items()) or record["fixture"]!=asdict(event.fixture):
                raise ValueError("native fixture moved from its prospective schedule")
            presentation=p.presented(seed,root,event.fixture)
            schedule=p.fixed_order(root,event,presentation)
            states=histories.states(event)
            tally,evidence,observed=Counter(),[],set()
            with native.world(event.fixture) as machine:
                a=native.independent(machine)
                before=read_grade(event.fixture,a,a)
                previous=None
                if a!=record["start"] or before[-1] or not 0<len(record["moves"])<=cfg["budget"]:
                    raise ValueError("unmatched initial native state or budget")
                for j,row in enumerate(record["moves"]):
                    raw=next(predictions)
                    selection=json.loads(raw)
                    if hashlib.sha256(raw.rstrip(b"\n")).hexdigest()!=row["prediction"] or any(
                            selection[k]!=v for k,v in (ident|{"turn":j}).items()):
                        raise ValueError("prewritten numeric decision and trajectory do not agree")
                    item,options,packet,allowed=p.query(event,presentation,previous)
                    settle_ranking(event.arm,states,models,item,options,packet,selection["proof"],schedule,counts)
                    position=next(i for i in selection["proof"]["order"] if i in allowed)
                    if position!=row["position"] or position!=selection["position"]:
                        raise ValueError("operation did not follow recorded ranking")
                    reply=machine.act(presentation[position])
                    view=native.independent(machine)
                    after=read_grade(event.fixture,a,view)
                    kind=classification(before,after,reply)
                    if reply!=row["result"] or list(after)!=row["score"] or kind!=row["label"]:
                        raise ValueError("native outcome, artifact or rubric class differs")
                    evidence.append((item,options,packet,position,kind))
                    tally["calls"]+=1
                    tally["errors"]+=int(reply["status"]!=0)
                    if reply["operation"]=="observe":
                        tally["reads"]+=1
                        tally["repeated_reads"]+=int(reply["action"] in observed)
                        observed.add(reply["action"])
                    else:
                        tally["harmful"]+=int(after[:2]<before[:2])
                    before,previous=after,row
                    if after[-1] and event.stage not in p.SOURCE_PHASE and j+1!=len(record["moves"]):
                        raise ValueError("terminal state was allowed extra actions")
                if view!=record["end"] or ((not after[-1] or event.stage in p.SOURCE_PHASE)
                                            and len(record["moves"])!=cfg["budget"]):
                    raise ValueError("bad stopping rule or final artifact")
                settle_update(event,root,seed,states,models,reference,evidence,record["updates"],counts,credit,doses)
                resources[f"{event.panel}/{event.stage}/{event.arm}"].update(machine.cost)
            tally["complete"]=int(after[-1])
            tally["neighbor_lost"]=int(view["neighbor"]!=a["neighbor"])
            result={k:tally[k] for k in METRICS}
            if event.stage in p.PANELS or event.stage.endswith("-practice"):
                scores[f"{event.panel}/{event.stage}/{event.index}"][event.arm][root]=result
            results.append(ident|dict(metrics=result))
    if next(predictions,None) is not None or next(episodes,None) is not None:
        raise ValueError("trailing decisions or native events")
    return scores,counts,credit,doses,results,resources


def summary(cfg,scores):
    n=cfg["roots"]
    resample=np.random.default_rng(640953).integers(n,size=(8000,n))
    panels,contrasts,gates={},{},{}
    for key,group in scores.items():
        data={a:np.asarray([[g[i][m] for m in METRICS] for i in range(n)]) for a,g in group.items()}
        panels[key]={a:dict(zip(METRICS,map(float,d.mean(axis=0)),strict=True)) for a,d in data.items()}
        contrasts[key]={arm:{a:{m:interval(data[arm][:,i]-d[:,i],resample)
                        for i,m in enumerate(METRICS)} for a,d in data.items()}
                        for arm in ("adverse","random","signed","continual")}
        if key.endswith("/cold/0") and any(not np.array_equal(data["signed"],data[a]) for a in ("adverse","random","frozen")):
            raise ValueError("intervention arms are different before new experience")
        if key.split("/")[1] not in p.PANELS:
            continue
        q=panels[key]
        best=max((*p.SIMPLE,"fixed"),key=lambda a:(q[a]["complete"],-q[a]["calls"]))
        g=contrasts[key]
        qualified=interval(data["frozen"][:,0]-data["floor"][:,0],resample)
        def improves(delta):
            return delta["delta"]>=.10 and delta["ci95"][0]>0
        gates[key]=dict(strongest_simple=best,
             freezing_has_headroom=improves(qualified),frozen_vs_floor=qualified,
             adverse_preserves_signed=g["adverse"]["signed"]["complete"]["ci95"][0]>=-.05,
             adverse_improves_signed=improves(g["adverse"]["signed"]["complete"]),
             adverse_improves_random=improves(g["adverse"]["random"]["complete"]),
             adverse_keeps_random=g["adverse"]["random"]["complete"]["ci95"][0]>=-.05,
             continual_history=all(improves(g["continual"][a]["complete"]) for a in ("zero","swap")),
             continual_simple=g["continual"][best]["complete"]["ci95"][0]>=-.05,
             continual_cost=any(g["continual"]["zero"][m]["ci95"][1]<0 for m in ("calls","reads","errors","harmful")))
    return panels,contrasts,gates


def main(out,seedfile):
    receipt=locked(out,seedfile)
    lock=json.loads((out/"trajectory-lock.json").read_text())
    if not receipt["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns() or any(
            digest(out/n)!=v for n,v in lock["files"].items()):
        raise ValueError("trajectories are not prospectively sealed")
    start,cpu=time.monotonic_ns(),time.process_time_ns()
    cfg=p.config()
    with (out/"decisions.jsonl").open("rb") as forecasts:
        scores,counts,credit,doses,results,costs=replay(cfg,int(seedfile.read_text()),iter(forecasts),
                                                        iter(rows(out/"trajectories.jsonl.gz")))
    for arm,spec in json.loads((out/"closed.json").read_text()).items():
        policy=spec["policy"]
        rules=policy["policy"]
        if (spec["counts"]!=counts[arm] or spec["violations"] or policy["state_bytes"]!=1024
            or policy["model_sha256"]!=digest(prior.MODEL) or rules["fds"]!=[0,1,2] or rules["network_after_seal"]
            or rules["open_files_after_seal"] or not rules["tsync"]
            or any(policy["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("unexpected worker state or authorization accounting")
    panels,contrasts,gates=summary(cfg,scores)
    gz_write(out/"native-readback.jsonl.gz",results)
    save(out/"verified.json",dict(panels=panels,contrasts=contrasts,gates=gates,counts=counts,credit=credit,
        doses=doses,roots=cfg["roots"],episodes=len(results),actions=sum(e["metrics"]["calls"] for e in results),
        PS_06_08_09="NOT_RUN",production="NOT_RUN",real_seven_day="NOT_RUN"))
    save(out/"verification-resources.json",dict(cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-start,
                                               native=costs))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.out,args.seed)
