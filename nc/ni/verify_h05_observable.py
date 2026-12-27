"""Verify the alternate evidence display, sealed ranks and actual native task outcomes."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import h05_observed_pair_core as pair
from h05_open_learning_core import FEATURES,WIDTH,load_core
from h05_open_learning_stream import encode_arrays
import h05_observable_protocol as p
from h05_observable_protocol import native,prior
from h05_observable_run import Histories,choose,locked
import h05_prompt_routing_core as banks
from codec import digest as numeric_digest
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_observed_pair import revision_update
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from verify_h05_prompt_routing import bank_feedback,choose_slot
from verify_h05_relative_feedback import verify_scores
from verify_h05_single_class import interval

METRICS=("complete","calls","probes","first_write","missed_writes","collateral")


def observed_phase(fixture,readback):
    if fixture.surface=="diff":
        return readback["base"]==fixture.material(True)
    if fixture.surface=="settings":
        return readback["focus"]=="true"
    return readback["focus"]["phase"]=="true"


def checked_probe(compiled,fixture,wire,label):
    with native.world(compiled,fixture) as machine:
        a=native.independent(machine)
        read=machine.act(native.INSPECT)
        b=native.independent(machine)
        if a!=b:
            raise ValueError("supposed read-only diagnostic modified a native object")
        if read["cue"]!=observed_phase(fixture,a):
            raise ValueError("visible probe disagrees with independent object readback")
        wire[label].update(machine.cost)
        return read


def models():
    pair.select("mean-carry")
    ref=pair.load_core(prior.MODEL)
    pair.select("top-project")
    dense=pair.load_core(prior.MODEL)
    result={"dense":dense}
    for a in ("prototype","hash"):
        banks.select(a)
        result[a]=banks.load_core(prior.MODEL)
    return result,ref


def checked_update(kernels,ref,states,event,cards,entries,mode,cue,wanted,counts):
    if mode=="recent":
        states[mode].append(cue,cards,entries)
        if hashlib.sha256(states[mode].table.tobytes()).hexdigest()!=wanted:
            raise ValueError("cue recent table did not replay")
        return
    kind=p.MODEL_KIND[mode]
    slate=p.feedback_packet(event.fixture,cards,cue,kind,entries)
    if kind=="dense":
        after,_,_,_=revision_update(kernels[kind],ref,states[mode],slate,wanted)
    else:
        after,_=bank_feedback(kernels[kind],states[mode],kind,slate.reshape(-1,FEATURES+2),dict(prompt=cue),wanted)
    counts[kind].update(restore=1,feedback=1)
    states[mode]=after


def verify_rank(kernels,states,event,cards,cue,record,counts):
    mode=p.policy_state(event.arm)
    if mode in p.MODEL_KIND:
        kind=p.MODEL_KIND[mode]
        state=p.swapped_keys(states["model"]) if event.arm=="exchanged-keys" else states[mode]
        buf=p.encode(event.fixture,cards,cue,kind)
        if kind=="dense":
            verify_scores(kernels[kind],state,cards,buf,record)
        else:
            buf[:,-2]=0
            route=choose_slot(kind,state,buf[-1],False)
            span=slice(route*banks.BANK,(route+1)*banks.BANK)
            expected=forward(buf[:len(cards),:FEATURES],kernels[kind])[:,span]@state["fast"][route]
            np.testing.assert_allclose(record["scores"],expected,atol=8e-7,rtol=1e-6)
            if (record["state"]!=checkpoint(state) or record["order"]!=prior.order(expected)
                    or record["query"]!=numeric_digest(encode_arrays(dict(query=buf.ravel()),WIDTH*4))):
                raise ValueError("numeric cue or ranking changed")
        counts[kind].update(restore=1,read=1)
    else:
        want=states[mode].scores(cue,cards) if mode=="recent" else p.semantic(cue,cards)
        np.testing.assert_allclose(record["scores"],want,atol=8e-7,rtol=1e-6)
        if record["order"]!=prior.order(want):
            raise ValueError("cue-conditioned comparator diverged")


def shared(compiled,event,data,positions,wire):
    tag=f"{event.panel}/{event.phase}/shared"
    probe=checked_probe(compiled,event.fixture,wire,tag+"/probe")
    donor=checked_probe(compiled,replace(event.fixture,enabled=not event.fixture.enabled),wire,tag+"/donor")
    if probe!=data["probe"] or donor!=data["donor"]:
        raise ValueError("archived training observations differ")
    examples=[]
    if len(data["examples"])!=len(p.TRAIN_ACTIONS):
        raise ValueError("training action set changed")
    for row,a in zip(data["examples"],p.TRAIN_ACTIONS,strict=True):
        with native.world(compiled,event.fixture) as machine:
            before=native.independent(machine)
            actual=machine.act(a)
            after=native.independent(machine)
            outcome=native.independent_result(machine,before,after)
            verify_value=dict(position=positions.index(a),before=before,after=after,result=actual,scored=outcome)
            if row!=verify_value:
                raise ValueError("native training action or grading changed")
            examples.append(dict(position=row["position"],success=outcome["success"]))
            wire[tag+"/acted"].update(machine.cost)
    return probe,donor,examples


def execute(compiled,event,config,data,ident,cards,positions,proofs,kernels,states,counts,wire):
    tag=f"{event.panel}/{event.phase}/{event.kind}/{event.arm}"
    donor=None
    if event.kind=="causal" and event.arm=="shuffled":
        donor=checked_probe(compiled,replace(event.fixture,enabled=not event.fixture.enabled),wire,tag+"/donor")
    if data["donor"]!=donor:
        raise ValueError("intervened cue came from an unregistered donor")
    with native.world(compiled,event.fixture) as machine:
        initial=native.independent(machine)
        if initial!=data["initial"]:
            raise ValueError("new object did not match locked fixture")
        forced=machine.act(native.INSPECT) if event.kind=="causal" else None
        if data["forced"]!=forced or (forced is not None and forced["cue"]!=observed_phase(event.fixture,initial)):
            raise ValueError("common physical diagnostic did not replay")
        cue=p.causal_cue(event.arm,forced,donor) if forced is not None else ""
        visited=set()
        reads,misses,first=0,0,None
        final=initial
        remaining=(config["causal_budget"]-1) if forced is not None else config["autonomy_budget"]
        if not 0<len(data["moves"])<=remaining:
            raise ValueError("logged moves escape native call budget")
        training=[]
        for turn,move in enumerate(data["moves"]):
            line=next(proofs)
            journal=json.loads(line)
            ident_expected=ident|dict(turn=turn,cue=cue)
            if hashlib.sha256(line.rstrip(b"\n")).hexdigest()!=move["locked"] or any(
                    journal[k]!=v for k,v in ident_expected.items()):
                raise ValueError("prospective decision ledger is inconsistent")
            replay=iter(journal["rankings"])
            def score(token):
                recorded=next(replay)
                if recorded["cue"]!=token:
                    raise ValueError("cue was different at ranking time")
                verify_rank(kernels,states,event,cards,token,recorded["proof"],counts)
                return recorded["proof"]
            selected=choose(event,positions,visited,cue,score)
            if next(replay,None) is not None or selected!=journal["position"] or selected!=move["position"]:
                raise ValueError("selected action did not follow the recorded policy")
            visited.add(selected)
            observed=machine.act(positions[selected])
            final=native.independent(machine)
            result=native.independent_result(machine,initial,final)
            pre_cue=cue
            if forced is None and observed["action"]==native.INSPECT:
                if observed["cue"]!=observed_phase(event.fixture,final):
                    raise ValueError("live diagnostic differed from object readback")
                reads+=1
                cue=p.canonical_cue(observed)
            if move["result"]!=observed or move["scored"]!=result or move["before_cue"]!=pre_cue or move["visible_cue"]!=cue:
                raise ValueError("real native operation did not reach logged result")
            if observed["action"] in p.TRAIN_ACTIONS:
                if first is None:
                    first=result["success"]
                misses+=int(not result["success"])
                training.append(dict(position=selected,success=result["success"]))
            if result["success"] and turn!=len(data["moves"])-1:
                raise ValueError("continued acquiring outcomes after success")
        if data["final"]!=final or (not result["success"] and len(data["moves"])!=remaining):
            raise ValueError("end-state or stopping criterion differs")
        wire[tag].update(machine.cost)
    given=set(data["updates"])
    if event.kind=="self-train" and event.arm in p.LEARNABLE and training:
        requested=p.LEARNABLE[event.arm]
        if given!={requested}:
            raise ValueError("closed-loop state write recipients changed")
    elif given:
        raise ValueError("held-out score modified the learner")
    return (dict(complete=int(result["success"]),calls=len(data["moves"])+int(forced is not None),
                 probes=reads+int(forced is not None),first_write=int(bool(first)),missed_writes=misses,
                 collateral=int(result["collateral"])),training,cue)


def collect(config,seed,proofs,trajectories):
    kernels,ref=models()
    blank=load_core(prior.MODEL).initialize()
    wire=defaultdict(Counter)
    counts={a:Counter(read=0,restore=0,feedback=0) for a in kernels}
    results,stats=[],defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with native.runtime(wire["schema-setup"]) as compiled:
        for root in range(config["roots"]):
            memory=Histories(blank)
            for event in p.schedule(seed,root,config):
                meta=p.event_id(event,root)
                entry=next(trajectories)
                positions=p.presentation(seed,root,event.fixture)
                cards=p.options(event.fixture,positions)
                if any(entry[k]!=v for k,v in meta.items()) or entry["fixture"]!=asdict(event.fixture) or entry["positions"]!=positions:
                    raise ValueError("fixture, ordering, or initial condition changed")
                states=memory.branch(event)
                data=entry["data"]
                if event.kind=="shared-train":
                    first,other,examples=shared(compiled,event,data,positions,wire)
                    if set(data["updates"])!={"model","crossed","dense","hash","recent"}:
                        raise ValueError("unexpected matched learner updates")
                    for mode,value in data["updates"].items():
                        cue=p.canonical_cue(other if mode=="crossed" else first)
                        checked_update(kernels,ref,states,event,cards,examples,mode,cue,value,counts)
                else:
                    measure,examples,cue=execute(compiled,event,config,data,meta,cards,positions,proofs,kernels,states,counts,wire)
                    for mode,value in data["updates"].items():
                        checked_update(kernels,ref,states,event,cards,examples,mode,cue,value,counts)
                    results.append(meta|dict(metrics=measure))
                    if event.kind!="self-train":
                        tag=f"{event.panel}/{event.phase}/{event.kind}"
                        stats[tag][event.arm][root].append([measure[k] for k in METRICS])
    if next(proofs,None) is not None or next(trajectories,None) is not None:
        raise ValueError("trailing exposure or decision")
    return stats,results,counts,wire


def summarize(cfg,stats):
    n=cfg["roots"]
    draw=np.random.default_rng(429973).integers(n,size=(8000,n))
    panels,delta,gates={},{},{}
    for name,raw in stats.items():
        values={a:np.asarray([np.mean(d[i],axis=0) for i in range(n)]) for a,d in raw.items()}
        panels[name]={a:dict(zip(METRICS,map(float,d.mean(axis=0)),strict=True)) for a,d in values.items()}
        causal=name.endswith("/causal")
        variants=("cue",) if causal else ("auto","disagreement")
        delta[name]={arm:{other:{m:interval(values[arm][:,j]-d[:,j],draw) for j,m in enumerate(METRICS)}
                         for other,d in values.items()} for arm in variants}
        strongest=max(("hash","dense","recent","semantic") if causal else
                      ("always-semantic","always-recent","fixed-retry","always-dense"),
                      key=lambda a:(panels[name][a]["complete"],-panels[name][a]["calls"]))
        if causal:
            d=delta[name]["cue"]
            gates[name]=dict(strongest=strongest,
                observed_effect=all(d[a]["complete"]["delta"]>=.10 and d[a]["complete"]["ci95"][0]>0
                                    for a in ("masked","shuffled","wrong-history","zero")),
                recoding=interval(values["recoded"][:,0]-values["cue"][:,0],draw)["ci95"][0]>=-.05,
                simple=d[strongest]["complete"]["ci95"][0]>=-.05)
        else:
            d=delta[name]["disagreement"]
            gates[name]=dict(strongest=strongest,benefit=d["no-probe"]["complete"]["delta"]>=.10 and
                  d["no-probe"]["complete"]["ci95"][0]>0,
                  simple=d[strongest]["complete"]["ci95"][0]>=-.05,
                  efficiency=d[strongest]["calls"]["ci95"][1]<=.10 and
                  any(d[strongest][m]["ci95"][1]<0 for m in ("calls","missed_writes","collateral")))
    return panels,delta,gates


def retention_pairs(cfg,stats):
    n=cfg["roots"]
    choose_roots=np.random.default_rng(363271).integers(n,size=(8000,n))
    outcome={}
    for surface in native.SURFACES:
        for stage,kind in (("matched-retention","causal"),("online-retention","autonomy")):
            group=stats[f"{surface}/{stage}/{kind}"]
            before=stats[f"element/source-only/{kind}"]
            for arm,roots in group.items():
                current=np.asarray([np.mean(roots[i],axis=0) for i in range(n)])
                original=np.asarray([np.mean(before[arm][i],axis=0) for i in range(n)])
                deltas={m:interval(current[:,j]-original[:,j],choose_roots) for j,m in enumerate(METRICS)}
                outcome.setdefault(f"{surface}/{stage}",{})[arm]=dict(
                    prior=float(original[:,0].mean()),retained=float(current[:,0].mean()),
                    complete=deltas["complete"],calls=deltas["calls"],noninferior=deltas["complete"]["ci95"][0]>=-.05)
    return outcome


def main(out,secret):
    start=locked(out,secret)
    seal=json.loads((out/"trajectory-lock.json").read_text())
    if not start["closed_ns"]<seal["started_ns"]<seal["closed_ns"]<time.time_ns() or any(
            digest(out/n)!=value for n,value in seal["files"].items()):
        raise ValueError("trajectory receipt did not precede independent native scoring")
    clock,cpu=time.monotonic_ns(),time.process_time_ns()
    cfg=p.config()
    with (out/"decisions.jsonl").open("rb") as predictions:
        stats,results,counts,wire=collect(cfg,int(secret.read_text()),iter(predictions),iter(rows(out/"trajectories.jsonl.gz")))
    for name,r in json.loads((out/"closed.json").read_text()).items():
        policy=r["policy"]
        limits=policy["policy"]
        if (r["counts"]!=counts[name] or r["violations"] or policy["state_bytes"]!=1024
                or policy["model_sha256"]!=digest(prior.MODEL) or limits["fds"]!=[0,1,2]
                or limits["network_after_seal"] or limits["open_files_after_seal"] or not limits["tsync"]
                or any(policy["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
            raise ValueError("failed sealed wire accounting")
    panels,deltas,gates=summarize(cfg,stats)
    gz_write(out/"native-readback.jsonl.gz",results)
    save(out/"verified.json",dict(panels=panels,paired=deltas,gates=gates,counts=counts,retention=retention_pairs(cfg,stats),
        roots=cfg["roots"],episodes=len(results),policy_calls=sum(x["metrics"]["calls"] for x in results),
        PS_06_08_09="NOT_RUN",real_seven_day="NOT_RUN",formal_identity="NOT_RUN"))
    save(out/"verification-resources.json",dict(parent_cpu_ns=time.process_time_ns()-cpu,
                                               wall_ns=time.monotonic_ns()-clock,native=wire))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.out,args.seed)
