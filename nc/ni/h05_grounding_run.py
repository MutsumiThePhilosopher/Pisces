"""Learn the effects of native actions with already bound observation keys."""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from h05_open_learning_core import load_core
from h05_open_learning_stream import canonical
from h05_paired_protocol import pair_frame,old_records
from h05_paired_run import source_many
from h05_paired_stream import PairedStream
from h05_prompt_routing_core import split
import h05_grounding_protocol as p
from h05_grounding_protocol import native,prior
import h05_observable_native as old_native
from h05_stateful_protocol import count_storage
from h05_state_interference_protocol import Baseline
from ps06_particle_belief import digest,gz_write,save


def freeze(out,commitment):
    if p.config()["stage"]!="frozen" or len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("freeze the design and holdout commitment first")
    out.mkdir(parents=True)
    save(out/"freeze.json",p.signature()|{"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,seed):
    seal=json.loads((out/"freeze-receipt.json").read_text())
    f=out/"freeze.json"
    if seal["sha"]!=digest(f) or json.loads(f.read_text())!=p.signature()|{"commitment":digest(seed)}:
        raise ValueError("frozen design was altered")
    return seal


def modes(base):
    return dict(frozen=base["frozen"],grounded=base["frozen"],permuted=base["frozen"],wrong=base["wrong-history"],
                **{"empty-action":base["frozen"],"self-learned":base["frozen"]},
                token=p.TokenMemory(),literal=Baseline("literal"),linear=Baseline("linear"))


def live_state(group,peer,arm):
    if arm=="wrong-history":
        return group["wrong"]
    if arm=="peer":
        return dict(fast=peer["grounded"]["fast"],trace=peer["grounded"]["trace"],keys=group["frozen"]["keys"])
    if arm=="empty-action":
        return group[arm]
    return group[arm]


def link_read(case,wire):
    with native.world(case) as m:
        a=m.state()
        anchor=m.act(native.ANCHOR)
        raw=m.act(native.RAW)
        b=m.state()
        if a!=b:
            raise ValueError("cue pairing mutated an object")
        wire.update(m.cost)
    return dict(fixture=asdict(case),anchor=anchor,raw=raw,state=b)


def pair_cues(worker,initial,target,case,wire,cost):
    receipt=link_read(case,wire)
    anchor,raw=(receipt[k]["observation"] for k in ("anchor","raw"))
    start=time.process_time_ns()
    worker.restore(initial)
    result,proof=worker.feedback_slate(pair_frame(anchor,raw))
    if any(not np.array_equal(initial[n],result[n]) for n in ("fast","trace")):
        raise ValueError("cue binding changed action weights")
    target["token"].link(anchor,raw)
    cost["cue-alignment"].update(calls=1,cpu_ns=time.process_time_ns()-start)
    return result,dict(pair=receipt,state=proof)


def init_group(group,warm,wrong):
    group.update(frozen=warm,grounded=warm,permuted=warm,wrong=wrong,**{"self-learned":warm})
    group["empty-action"]=dict(fast=np.zeros_like(warm["fast"]),trace=np.zeros_like(warm["trace"]),keys=warm["keys"])


def numeric_feedback(worker,s,fixture,cards,cue,items):
    worker.restore(s)
    new,receipt=worker.feedback_slate(p.write_packet(fixture,cards,cue,items))
    if not np.array_equal(s["keys"],new["keys"]):
        raise ValueError("grounding phase altered the original cue keys")
    return new,receipt


def train(worker,states,seed,event,position,options,wire,cost):
    panel=event.panel
    with native.world(event.fixture) as m:
        begin=m.state()
        anchor=m.act(native.ANCHOR)
        raw=m.act(native.RAW)
        if m.state()!=begin:
            raise ValueError("native probe modified the fixture")
        wire[f"{panel}/matched-probe"].update(m.cost)
    outcomes,items=[],[]
    showing=raw["observation"]
    for a in native.MUTATIONS:
        with native.world(event.fixture) as machine:
            initial=machine.state()
            actual=machine.act(a)
            final=machine.state()
            result=native.grade(event.fixture,initial,final)
            pos=position.index(a)
            outcomes.append(dict(position=pos,initial=initial,result=actual,final=final,score=result))
            items.append(dict(position=pos,success=result["success"]))
            wire[f"{panel}/matched-write"].update(machine.cost)
    if sum(x["success"] for x in items)!=1:
        raise ValueError("practice bank did not contain one actual valid write")
    proof={}
    for arm in p.LEARNERS:
        key="wrong" if arm=="wrong-history" else arm
        chosen=p.crossed(seed,event,items) if arm=="permuted" else items
        cpu=time.process_time_ns()
        states[key],proof[arm]=numeric_feedback(worker,states[key],event.fixture,options,showing,chosen)
        cost[f"{arm}/learning"].update(updates=1,cpu_ns=time.process_time_ns()-cpu)
    item,packet=p.contextual(event.fixture,options,showing)
    states["token"].feed(showing,options,items)
    for arm in ("linear","literal"):
        states[arm].feedback(item,options,packet,[dict(index=x["position"],success=x["success"]) for x in items])
    return dict(anchor=anchor,raw=raw,attempts=outcomes,updates=proof)


def model_arm(event):
    s=p.state_for(event)
    return "wrong" if s=="wrong-history" else s


def ranks(worker,states,peer,event,options,visible,cost):
    arm=model_arm(event)
    started,cpu=time.monotonic_ns(),time.process_time_ns()
    if arm in ("literal","linear","lexical"):
        item,packet=p.contextual(event.fixture,options,visible)
        score=states[arm].score(item,options,packet) if arm!="lexical" else packet[:len(options),-2].astype(float).tolist()
        proof=dict(scores=score,order=prior.order(score))
    elif arm=="token":
        score=states[arm].score(visible,options)
        proof=dict(scores=score,order=prior.order(score))
    else:
        target=live_state(states,peer,arm)
        proof=prior.read_policy(worker,target,p.base_packet(event.fixture,options,visible),len(options))
    cost[f"{event.arm}/rank"].update(calls=1,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-started)
    return proof


def pick(event,positions,used,look):
    if event.arm=="fixed-retry":
        return next(i for i in [positions.index(a) for a in (native.ENABLE,native.DISABLE)] if i not in used)
    if event.stage=="autonomy" and not used and event.arm in ("grounded-probe","frozen-probe","self-probe","token-probe"):
        return positions.index(native.RAW)
    allowed=native.MUTATIONS
    if (event.stage=="self-practice" or event.arm in ("self-learned","free-grounded")) and positions.index(native.RAW) not in used:
        allowed=(*allowed,native.RAW)
    return next(i for i in look()["order"] if i not in used and positions[i] in allowed)


@contextmanager
def world(event):
    if event.stage=="retention":
        with old_native.world(None,event.fixture) as machine:
            yield machine
    else:
        with native.world(event.fixture) as machine:
            yield machine


def read_state(event,machine):
    return machine.snapshot() if event.stage=="retention" else machine.state()


def verdict(event,a,b):
    return old_native.assess(event.fixture,a,b) if event.stage=="retention" else native.grade(event.fixture,a,b)


def exposed(event,probe):
    if event.stage=="retention":
        return "on" if probe["cue"] else "off"
    return "" if event.arm=="masked-cue" else probe["observation"]


def episode(worker,states,peer,event,positions,options,book,wire,cost,storage,cfg):
    ident=p.event_id(event)
    k=f"{event.panel}/{event.stage}/{event.arm}"
    with world(event) as m:
        begin=read_state(event,m)
        forced=None
        if event.stage not in ("autonomy","self-practice"):
            a=native.ANCHOR if event.stage=="retention" or event.arm=="familiar-cue" else native.RAW
            forced=m.act(a)
        visible=exposed(event,forced) if forced is not None else ""
        seen,moves,evidence=set(),[],[]
        peak=count_storage(m.root)
        allowance=(cfg["self_budget"] if event.stage=="self-practice" else cfg["auto_budget"]
                  if forced is None else cfg["forced_budget"]-1)
        for j in range(allowance):
            forecasts=[]
            def current_rank():
                result=ranks(worker,states,peer,event,options,visible,cost)
                forecasts.append(result)
                return result
            position=pick(event,positions,seen,current_rank)
            payload=canonical(ident|dict(turn=j,position=position,cue=visible,ranks=forecasts))
            book.write(payload+b"\n")
            book.flush()
            a=m.act(positions[position])
            view=read_state(event,m)
            score=verdict(event,begin,view)
            seen.add(position)
            prior_view=visible
            if a["action"]==native.RAW:
                visible=a["observation"]
            elif event.stage=="self-practice" and visible:
                evidence.append(dict(position=position,success=score["success"]))
            moves.append(dict(decision=hashlib.sha256(payload).hexdigest(),position=position,result=a,
                              visible_before=prior_view,visible_after=visible,score=score))
            peak=max(peak,count_storage(m.root))
            if score["success"]:
                break
        update=None
        if event.stage=="self-practice" and evidence:
            states["self-learned"],update=numeric_feedback(worker,states["self-learned"],event.fixture,options,visible,evidence)
        wire[k].update(m.cost)
        storage[k]["max_files_bytes"]=max(storage[k]["max_files_bytes"],peak)
    return dict(initial=begin,forced=forced,moves=moves,final=view,update=update)


def run(out,seedfile):
    receipt=locked(out,seedfile)
    started=time.time_ns()
    if not receipt["closed_ns"]<started:
        raise ValueError("operation began before freeze")
    cfg=p.config()
    seed=int(seedfile.read_text())
    cpu,wall=time.process_time_ns(),time.monotonic_ns()
    origin,historical=p.previous.old_records()
    blank=split(load_core(prior.MODEL).initialize())
    origins,support,practice,traces=[],[],[],[]
    wire,cost,storage=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    with PairedStream(prior.MODEL,"paired") as worker,(out/"decisions.jsonl").open("xb") as book:
        for root in range(cfg["roots"]):
            original,proof=source_many(worker,origin[root],blank)
            origins.append(dict(root=root,proof=proof))
            state={s:modes(original) for s in native.SURFACES}
            for surface,visit,fixtures in p.cues(seed,root,cfg):
                group=state[surface]
                records=[]
                for case in fixtures:
                    group["frozen"],record=pair_cues(worker,group["frozen"],group,case,wire[f"{surface}/asset-read"],cost)
                    anchor=record["pair"]["anchor"]["observation"]
                    raw=record["pair"]["raw"]["observation"]
                    worker.restore(group["wrong"])
                    group["wrong"],digest_wrong=worker.feedback_slate(pair_frame(anchor,raw))
                    records.append(record|{"wrong":digest_wrong})
                support.append(dict(root=root,surface=surface,visit=visit,records=records))
            for group in state.values():
                init_group(group,group["frozen"],group["wrong"])
            for event in p.practice(seed,root,cfg):
                positions=p.positions(seed,event)
                options=p.cards(event,positions)
                row=train(worker,state[event.panel],seed,event,positions,options,wire,cost)
                practice.append(p.event_id(event)|dict(fixture=asdict(event.fixture),positions=positions,data=row))
            for event in p.schedule(seed,root,cfg,historical):
                positions=(historical[root,event.fixture.enabled]["positions"] if event.stage=="retention" else p.positions(seed,event))
                options=p.cards(event,positions)
                peer=next(s for s in native.SURFACES if s!=event.panel)
                record=episode(worker,state[event.panel],state[peer],event,positions,options,book,wire,cost,storage,cfg)
                traces.append(p.event_id(event)|dict(fixture=asdict(event.fixture),positions=positions,data=record))
    for k,v in (("origins",origins),("support",support),("practice",practice),("trajectories",traces)):
        gz_write(out/f"{k}.jsonl.gz",v)
    save(out/"closed.json",dict(policy=worker.opening,counts=worker.closing["counts"],violations=worker.closing["violations"]))
    sealed=("origins.jsonl.gz","support.jsonl.gz","practice.jsonl.gz","trajectories.jsonl.gz","decisions.jsonl","closed.json")
    save(out/"trajectory-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in sealed}))
    save(out/"resources.json",dict(cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-wall,
         native=wire,control=cost,storage=storage,numeric=dict(sent=worker.sent,received=worker.received,
         compute_ns=worker.closing["compute_ns"],rss_kib=worker.closing["peak_rss_kib"]),
         durable_bytes=dict(token=1024,neural=1024,literal=1024,linear=512,lexical=0),external_models=0,gpu=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("seed_or_commitment",type=Path)
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.out,args.seed_or_commitment.read_text().strip())
    else:
        run(args.out,args.seed_or_commitment)
