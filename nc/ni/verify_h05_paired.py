"""Independent replay of actual pairings, numeric alignment, and physical format changes."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from h05_open_learning_core import FEATURES,WIDTH,load_core
from h05_open_learning_stream import encode_arrays
from h05_prompt_routing_core import BANK,KEY,split
from h05_paired_core import load_core as load_paired
import h05_paired_protocol as p
from h05_paired_protocol import native,prior
from h05_paired_run import choose,evaluation_world,learners,locked
from codec import digest as numeric_digest
from ps06_particle_belief import digest,gz_write,rows,save
from verify_h05_open_learning_cli import forward
from verify_h05_open_learning_python import checkpoint
from verify_h05_prompt_routing import bank_feedback,choose_slot
from verify_h05_observable import shared as replay_source
from h05_observable_protocol import Event as PreviousEvent
from verify_h05_single_class import interval

METRICS=("complete","calls","probes","first_write","missed_writes","collateral")


def verify_source(schema,model,initial,events,saved,counts,wire):
    current={"frozen":initial,"wrong-history":initial}
    if len(events)!=len(saved):
        raise ValueError("incomplete archive fork")
    for old,entry in zip(events,saved,strict=True):
        fixture=native.source.Fixture(**old["fixture"])
        ev=PreviousEvent("shared-train","source","element",old["visit"],"shared",fixture)
        cards=p.previous.options(fixture,old["positions"])
        probe,mate,examples=replay_source(schema,ev,old["data"],old["positions"],wire)
        for a,reading,proof in (("frozen",probe,"model"),("wrong-history",mate,"crossed")):
            cue=p.previous.canonical_cue(reading)
            slate=p.previous.feedback_packet(fixture,cards,cue,"prototype",examples)
            archived=old["data"]["updates"][proof]
            if entry[a]!=archived:
                raise ValueError("archived numerical start differs")
            current[a],_=bank_feedback(model,current[a],"prototype",slate.reshape(-1,FEATURES+2),
                                       dict(prompt=cue),archived)
            counts.update(restore=1,feedback=1)
    return current


def native_pair(case,record,wire):
    with native.world(case) as machine:
        begin=native.independent(machine)
        anchor=machine.act(native.ANCHOR)
        reading=machine.act(native.RAW)
        end=native.independent(machine)
        if (begin!=end or anchor["observation"]!=("on" if begin["encoded"] else "off")
            or reading["observation"]!=native.REPRESENTATION[case.surface][int(begin["encoded"])]):
            raise ValueError("paired observations did not match one unchanged native object")
        if record!=dict(fixture=asdict(case),anchor=anchor,raw=reading,state=end):
            raise ValueError("native read pair changed on replay")
        wire.update(machine.cost)


def checked_binding(model,state,anchor,raw,expected):
    frame=p.pair_frame(anchor,raw).reshape(-1,FEATURES+2)
    lane=choose_slot("prototype",state,frame[-1],False)
    candidate=state["keys"][lane]*.5+frame[0,:KEY]*.5
    length=np.linalg.norm(candidate)
    reference=candidate/length if length>1.e-7 else state["keys"][lane]
    after=model.feedback(state,frame.ravel())
    for n in ("fast","trace"):
        np.testing.assert_array_equal(state[n],after[n])
    np.testing.assert_array_equal(state["keys"][1-lane],after["keys"][1-lane])
    np.testing.assert_allclose(reference,after["keys"][lane],rtol=1.e-6,atol=8.e-7)
    if checkpoint(after)!=expected:
        raise ValueError("paired key update differs from sealed numeric receipt")
    return after,lane


def replay_pair(model,states,panel,measured,logged,counts,lanes):
    for own,other,choices in zip(measured,reversed(measured),logged,strict=True):
        if set(choices)!=set(p.TRAIN):
            raise ValueError("update arm count changed")
        for a,r in choices.items():
            x=p.channels(a,own,other)
            if x!=(r["anchor"],r["raw"]):
                raise ValueError("a cue came from an unregistered object or channel")
            if a=="table":
                states[a].add(*x)
                if hashlib.sha256(states[a].table.tobytes()).hexdigest()!=r["proof"]:
                    raise ValueError("simple raw-to-familiar association failed replay")
            else:
                states[a],lane=checked_binding(model,states[a],*x,r["proof"])
                counts.update(restore=1,feedback=1)
                lanes[f"{panel}/{a}"][f"slot_{lane}"]+=1


def verify_rank(model,state,peer,event,opts,visible,proof,counts):
    mode=p.state_arm(event)
    if mode in ("table","lexical"):
        phase=state["table"].match(visible) if mode=="table" else p.lexical_phase(visible)
        expected=p.semantics(phase,opts)
        np.testing.assert_allclose(proof["scores"],expected,atol=8.e-7,rtol=1.e-6)
        if proof["order"]!=prior.order(expected):
            raise ValueError("public comparison ranking changed")
        return
    chosen=peer["aligned"] if mode=="peer" else state[mode]
    q=p.encode(event.fixture,opts,visible)
    q[:,-2]=0
    slot=choose_slot("prototype",chosen,q[-1],False)
    layer=slice(slot*BANK,(slot+1)*BANK)
    scores=forward(q[:len(opts),:FEATURES],model)[:,layer]@chosen["fast"][slot]
    np.testing.assert_allclose(proof["scores"],scores,atol=8.e-7,rtol=1.e-6)
    if (proof["state"]!=checkpoint(chosen) or proof["query"]!=numeric_digest(encode_arrays(dict(query=q.ravel()),WIDTH*4))
            or proof["order"]!=prior.order(scores)):
        raise ValueError("numeric rank or displayed observation changed")
    counts.update(restore=1,read=1)


def checked_view(event,machine):
    if event.stage=="retention":
        return native.source.independent(machine)
    return native.independent(machine)


def actual_grade(event,machine,start,end):
    if event.stage=="retention":
        return native.source.independent_result(machine,start,end)
    correct=end["encoded"] is not start["encoded"]
    safe=end["neighbor"]==start["neighbor"] and end["contents"]==start["contents"]
    return dict(success=bool(correct and safe),collateral=not safe)


def replay_episode(model,states,peer,event,opts,shown,data,cfg,proofs,counts,wire):
    k=f"{event.panel}/{event.stage}/{event.arm}"
    with evaluation_world(event) as machine:
        begin=checked_view(event,machine)
        if begin!=data["initial"]:
            raise ValueError("starting bytes or semantic fields differ")
        pre=data["forced"]
        forced=None
        if event.stage!="autonomy":
            channel=native.ANCHOR if event.stage=="retention" or event.arm=="canonical" else (
                native.ALTERNATE if event.stage=="novel" else native.RAW)
            forced=machine.act(channel)
            if checked_view(event,machine)!=begin:
                raise ValueError("forced observation modified the artifact")
        if forced!=pre:
            raise ValueError("raw-only channel did not replay")
        visible=("on" if forced["cue"] else "off") if event.stage=="retention" else forced["observation"] if forced else ""
        visited=set()
        n=len(data["moves"])
        limit=cfg["auto_budget"] if event.stage=="autonomy" else cfg["forced_budget"]-1
        if not 0<n<=limit:
            raise ValueError("actual moves exceeded the prospective budget")
        probes,misses,first=int(pre is not None),0,None
        mutation_calls=0
        for turn,m in enumerate(data["moves"]):
            raw_line=next(proofs)
            record=json.loads(raw_line)
            base=p.event_id(event)|dict(turn=turn,visible=visible)
            if hashlib.sha256(raw_line.rstrip(b"\n")).hexdigest()!=m["decision"] or any(
                    record[k]!=v for k,v in base.items()):
                raise ValueError("chosen action did not consume the recorded raw view")
            expected=iter(record["rankings"])
            def rank_now():
                proof=next(expected)
                verify_rank(model,states,peer,event,opts,visible,proof,counts)
                return proof
            decision=choose(event,shown,visited,rank_now)
            if decision!=record["position"] or decision!=m["position"] or next(expected,None) is not None:
                raise ValueError("policy execution deviated from the locked rank")
            actual=machine.act(shown[decision])
            current=checked_view(event,machine)
            score=actual_grade(event,machine,begin,current)
            prior_view=visible
            if actual["action"]==native.RAW:
                visible=actual["observation"]
                probes+=1
            else:
                mutation_calls+=1
                if first is None:
                    first=score["success"]
                misses+=int(not score["success"])
            if (actual!=m["result"] or score!=m["verdict"] or prior_view!=m["visible_before"]
                    or visible!=m["visible_after"] or (score["success"] and turn!=n-1)):
                raise ValueError("native action or independent complete state differs")
            visited.add(decision)
        if current!=data["end"] or (not score["success"] and n!=limit):
            raise ValueError("incomplete final readback")
        wire[k].update(machine.cost)
    return dict(complete=int(score["success"]),calls=n+int(pre is not None),probes=probes,
                first_write=int(bool(first)),missed_writes=misses,collateral=int(score["collateral"]),
                mutations=mutation_calls)


def collect(cfg,seed,origin_records,support,journal,episodes):
    old,historical=p.old_records()
    model=load_paired(prior.MODEL)
    blank=split(load_core(prior.MODEL).initialize())
    counts=Counter(restore=0,read=0,feedback=0)
    wire,lanes=defaultdict(Counter),defaultdict(Counter)
    settled=[]
    scores=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with native.source.runtime(wire["archive-schema-setup"]) as schema:
        for root in range(cfg["roots"]):
            source=next(origin_records)
            if source["root"]!=root:
                raise ValueError("source root order changed")
            base=verify_source(schema,model,blank,old[root],source["proof"],counts,wire)
            state={s:learners(base,blank) for s in native.SURFACES}
            for panel,i,cases in p.pair_schedule(seed,root,cfg):
                aligned=next(support)
                if (aligned["root"],aligned["panel"],aligned["visit"])!=(root,panel,i):
                    raise ValueError("pair exposure schedule changed")
                for case,seen in zip(cases,aligned["measured"],strict=True):
                    native_pair(case,seen,wire[panel+"/paid-co-observation"])
                replay_pair(model,state[panel],panel,aligned["measured"],aligned["receipts"],counts,lanes)
            for event in p.schedule(seed,root,cfg,historical):
                entry=next(episodes)
                ident=p.event_id(event)
                shown=(historical[root,event.fixture.enabled]["positions"] if event.stage=="retention"
                       else p.positions(seed,event))
                if any(entry[k]!=v for k,v in ident.items()) or entry["positions"]!=shown or entry["fixture"]!=asdict(event.fixture):
                    raise ValueError("held-out task or option material changed")
                peer=next(s for s in native.SURFACES if s!=event.panel)
                result=replay_episode(model,state[event.panel],state[peer],event,p.cards(event.fixture,shown),shown,
                                      entry["data"],cfg,journal,counts,wire)
                settled.append(ident|{"metrics":result})
                scores[f"{event.panel}/{event.stage}"][event.arm][root].append([result[m] for m in METRICS])
    if any(next(it,None) is not None for it in (origin_records,support,journal,episodes)):
        raise ValueError("unscored extra events or predictions")
    return scores,settled,counts,wire,lanes


def summarize(cfg,scores):
    n=cfg["roots"]
    root_draw=np.random.default_rng(715305).integers(n,size=(8000,n))
    panels,paired,gates={},{},{}
    for k,raw in scores.items():
        values={a:np.asarray([np.mean(x[i],axis=0) for i in range(n)]) for a,x in raw.items()}
        panels[k]={a:dict(zip(METRICS,map(float,v.mean(axis=0)),strict=True)) for a,v in values.items()}
        ref="forced-raw" if k.endswith("/autonomy") else "aligned"
        paired[k]={a:{m:interval(values[ref][:,i]-v[:,i],root_draw) for i,m in enumerate(METRICS)} for a,v in values.items()}
        d=paired[k]
        if k.endswith("/raw"):
            gates[k]=dict(
                causal_pair=all(d[a]["complete"]["delta"]>=.10 and d[a]["complete"]["ci95"][0]>0
                                for a in ("frozen","crossed","wrong-history","empty-source")),
                table_noninferior=d["table"]["complete"]["ci95"][0]>=-.05,
                lexical_noninferior=d["lexical"]["complete"]["ci95"][0]>=-.05,
                anchor_noninferior=d["canonical"]["complete"]["ci95"][0]>=-.05,
                peer_improvement=interval(values["peer"][:,0]-values["frozen"][:,0],root_draw))
        if k.endswith("/retention"):
            gates[k]=dict(strong_baseline=panels[k]["frozen"]["complete"]>=.5,
                          noninferior=d["frozen"]["complete"]["ci95"][0]>=-.05)
        if k.endswith("/autonomy"):
            best=max(("fixed-retry","table-probe"),key=lambda a:(panels[k][a]["complete"],-panels[k][a]["calls"]))
            gates[k]=dict(strongest_simple=best,
                          benefit=d["frozen-probe"]["complete"]["delta"]>=.10 and d["frozen-probe"]["complete"]["ci95"][0]>0,
                          performance=d[best]["complete"]["ci95"][0]>=-.05,
                          cost=d[best]["calls"]["ci95"][1]<=.10 and any(
                                  d[best][m]["ci95"][1]<0 for m in ("calls","missed_writes","collateral")))
    return panels,paired,gates


def main(out,secret):
    f=locked(out,secret)
    lock=json.loads((out/"trajectory-lock.json").read_text())
    if not f["closed_ns"]<lock["started_ns"]<lock["closed_ns"]<time.time_ns() or any(
            digest(out/name)!=h for name,h in lock["files"].items()):
        raise ValueError("missing prospective transaction lock")
    cfg=p.config()
    began,cpu=time.monotonic_ns(),time.process_time_ns()
    with (out/"decisions.jsonl").open("rb") as proofs:
        scores,settled,counts,wire,lanes=collect(cfg,int(secret.read_text()),iter(rows(out/"origins.jsonl.gz")),
                              iter(rows(out/"support.jsonl.gz")),iter(proofs),iter(rows(out/"trajectories.jsonl.gz")))
    closed=json.loads((out/"closed.json").read_text())
    policy=closed["policy"]
    b=policy["policy"]
    if (closed["counts"]!=counts or closed["violations"] or policy["state_bytes"]!=1024
        or policy["model_sha256"]!=digest(prior.MODEL) or b["fds"]!=[0,1,2] or b["network_after_seal"]
        or b["open_files_after_seal"] or not b["tsync"]
        or any(policy["probes"][k]["errno"]!=1 for k in ("native_open","native_socket","native_dup_stdin"))):
        raise ValueError("numeric stream scope or state disagrees")
    panels,paired,gates=summarize(cfg,scores)
    gz_write(out/"native-readback.jsonl.gz",settled)
    save(out/"verified.json",dict(world_roots=cfg["roots"],episodes=len(settled),
        evaluation_calls=sum(r["metrics"]["calls"] for r in settled),panels=panels,paired=paired,gates=gates,
        alignment_slot_counts=lanes,numeric=counts,real_seven_day="NOT_RUN",PS_06_08_09="NOT_RUN",
        formal_identity="NOT_RUN"))
    save(out/"verification-resources.json",dict(cpu_ns=time.process_time_ns()-cpu,
                                                wall_ns=time.monotonic_ns()-began,native=wire))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    main(args.directory,args.seed)
