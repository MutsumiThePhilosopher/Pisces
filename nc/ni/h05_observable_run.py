"""Prewrite bounded native decisions and train the unchanged two-slot worker."""
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import time

from h05_observed_pair_stream import PairStream
from h05_open_learning_core import load_core
from h05_open_learning_stream import canonical
from h05_prompt_routing_core import split
from h05_prompt_routing_stream import RoutingStream
from h05_stateful_protocol import count_storage
import h05_observable_protocol as p
from h05_observable_protocol import native,prior
from ps06_particle_belief import digest,gz_write,save


def freeze(out,commitment):
    if p.config()["stage"]!="frozen" or len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("frozen protocol and seed commitment required")
    out.mkdir(parents=True)
    save(out/"freeze.json",p.signature()|{"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,seed):
    seal=json.loads((out/"freeze-receipt.json").read_text())
    doc=out/"freeze.json"
    if seal["sha"]!=digest(doc) or json.loads(doc.read_text())!=p.signature()|{"commitment":digest(seed)}:
        raise ValueError("model or native materials changed")
    return seal


class Histories:
    def __init__(self,empty):
        zero=split(empty)
        self.base=dict(model=zero,hash=zero,crossed=zero,dense=empty,empty=zero,recent=p.CueRecent())
        self.matched={}
        self.online={}

    def branch(self,event):
        if event.phase in ("source","source-only"):
            return self.base
        if event.phase in ("matched-target","matched-retention"):
            if event.panel not in self.matched:
                self.matched[event.panel]=deepcopy(self.base)
            return self.matched[event.panel]
        k=event.panel,event.arm
        if k not in self.online:
            mode=p.policy_state(event.arm)
            self.online[k]={mode:deepcopy(self.base[mode])} if mode in self.base else {}
        return self.online[k]


def choose(event,position_map,visited,cue,score):
    """Common action accounting. Only the callback sees the numerical state."""
    writes=p.pure_choices(position_map,visited)
    if event.kind=="causal":
        return p.ranked(score(cue),writes)
    if event.arm=="fixed-retry":
        choices=[position_map.index(x) for x in (native.ENABLE,native.DISABLE)]
        return next(x for x in choices if x not in visited)
    if not visited and event.arm.startswith("always-"):
        return position_map.index(native.INSPECT)
    if event.arm=="disagreement" and not visited:
        on=p.ranked(score("on"),writes)
        off=p.ranked(score("off"),writes)
        return on if on==off else position_map.index(native.INSPECT)
    if event.arm=="auto":
        return p.ranked(score(cue),[i for i in range(len(position_map)) if i not in visited])
    return p.ranked(score(cue),writes)


def get_probe(compiled,fixture,wire,label):
    with native.world(compiled,fixture) as machine:
        observed=machine.act(native.INSPECT)
        wire[label].update(machine.cost)
        return observed


def predict(workers,states,event,cards,cue,cost):
    arm=event.arm
    mode=p.policy_state(arm)
    start,cpu=time.monotonic_ns(),time.process_time_ns()
    if mode in p.MODEL_KIND:
        kind=p.MODEL_KIND[mode]
        state=p.swapped_keys(states["model"]) if arm=="exchanged-keys" else states[mode]
        packet=p.encode(event.fixture,cards,cue,kind)
        result=prior.read_policy(workers[kind],state,packet,len(cards))
    elif mode in ("semantic","always-semantic"):
        scores=p.semantic(cue,cards)
        result=dict(scores=scores,order=prior.order(scores))
    elif mode=="recent":
        scores=states[mode].scores(cue,cards)
        result=dict(scores=scores,order=prior.order(scores))
    else:
        raise ValueError("unregistered rank policy")
    cost[arm+"/read"].update(calls=1,host_cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-start)
    return result


def update(workers,states,event,cards,examples,mode,cue,cost):
    wall,cpu=time.monotonic_ns(),time.process_time_ns()
    if not examples:
        return None
    if mode=="recent":
        states[mode].append(cue,cards,examples)
        proof=hashlib.sha256(states[mode].table.tobytes()).hexdigest()
    else:
        kind=p.MODEL_KIND[mode]
        slate=p.feedback_packet(event.fixture,cards,cue,kind,examples)
        workers[kind].restore(states[mode])
        states[mode],proof=workers[kind].feedback_slate(slate)
    cost[mode+"/update"].update(calls=1,host_cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-wall)
    return proof


def exposure(compiled,workers,states,event,cards,positions,wire,cost):
    tag=f"{event.panel}/{event.phase}/shared"
    witness=get_probe(compiled,event.fixture,wire,tag+"/probe")
    other=get_probe(compiled,replace(event.fixture,enabled=not event.fixture.enabled),wire,tag+"/donor")
    episodes,examples=[],[]
    for a in p.TRAIN_ACTIONS:
        with native.world(compiled,event.fixture) as machine:
            begin=machine.snapshot()
            returned=machine.act(a)
            end=machine.snapshot()
            rubric=native.assess(event.fixture,begin,end)
            pos=positions.index(a)
            episodes.append(dict(position=pos,before=begin,after=end,result=returned,scored=rubric))
            examples.append(dict(position=pos,success=rubric["success"]))
            wire[tag+"/acted"].update(machine.cost)
    cue=p.canonical_cue(witness)
    receipts={m:update(workers,states,event,cards,examples,m,p.canonical_cue(other) if m=="crossed" else cue,cost)
              for m in ("model","crossed","hash","dense","recent")}
    return dict(probe=witness,donor=other,examples=episodes,updates=receipts)


def episode(compiled,workers,states,event,cards,positions,ident,wire,storage,cost,journal,cfg):
    tag=f"{event.panel}/{event.phase}/{event.kind}/{event.arm}"
    donor=None
    if event.kind=="causal" and event.arm=="shuffled":
        donor=get_probe(compiled,replace(event.fixture,enabled=not event.fixture.enabled),wire,tag+"/donor")
    with native.world(compiled,event.fixture) as machine:
        begin=machine.snapshot()
        moves,visited=[],set()
        forced=machine.act(native.INSPECT) if event.kind=="causal" else None
        cue=p.causal_cue(event.arm,forced,donor) if forced is not None else ""
        current=begin
        peak=count_storage(machine.root)
        output=native.assess(event.fixture,begin,current)
        limit=(cfg["causal_budget"]-1) if forced is not None else cfg["autonomy_budget"]
        for turn in range(limit):
            rankings=[]
            def score(c):
                proof=predict(workers,states,event,cards,c,cost)
                rankings.append(dict(cue=c,proof=proof))
                return proof
            pos=choose(event,positions,visited,cue,score)
            payload=canonical(ident|dict(turn=turn,cue=cue,position=pos,rankings=rankings))
            journal.write(payload+b"\n")
            journal.flush()
            visited.add(pos)
            returned=machine.act(positions[pos])
            current=machine.snapshot()
            output=native.assess(event.fixture,begin,current)
            before_cue=cue
            if forced is None and returned["action"]==native.INSPECT:
                cue=p.canonical_cue(returned)
            moves.append(dict(position=pos,before_cue=before_cue,visible_cue=cue,result=returned,
                              scored=output,locked=hashlib.sha256(payload).hexdigest()))
            peak=max(peak,count_storage(machine.root))
            if output["success"]:
                break
        updates={}
        if event.kind=="self-train" and event.arm in p.LEARNABLE:
            mode=p.LEARNABLE[event.arm]
            examples=[dict(position=m["position"],success=m["scored"]["success"]) for m in moves
                      if m["result"]["action"] in p.TRAIN_ACTIONS]
            proof=update(workers,states,event,cards,examples,mode,cue,cost)
            if proof is not None:
                updates[mode]=proof
        wire[tag].update(machine.cost)
        storage[tag]["max_file_bytes"]=max(storage[tag]["max_file_bytes"],peak)
    return dict(initial=begin,forced=forced,donor=donor,moves=moves,final=current,updates=updates)


def run(out,seed_file):
    receipt=locked(out,seed_file)
    begin=time.time_ns()
    if not receipt["closed_ns"]<begin:
        raise ValueError("native exploration started before freeze")
    clock,cpu=time.monotonic_ns(),time.process_time_ns()
    seed=int(seed_file.read_text())
    cfg=p.config()
    blank=load_core(prior.MODEL).initialize()
    rows=[]
    wire,storage,cost=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    with ExitStack() as stack,(out/"decisions.jsonl").open("xb") as journal:
        compiled=stack.enter_context(native.runtime(wire["schema-setup"]))
        workers={a:stack.enter_context(RoutingStream(prior.MODEL,a)) for a in ("prototype","hash")}
        workers["dense"]=stack.enter_context(PairStream(prior.MODEL,"top-project"))
        for root in range(cfg["roots"]):
            histories=Histories(blank)
            for event in p.schedule(seed,root,cfg):
                ident=p.event_id(event,root)
                positions=p.presentation(seed,root,event.fixture)
                cards=p.options(event.fixture,positions)
                states=histories.branch(event)
                data=(exposure(compiled,workers,states,event,cards,positions,wire,cost) if event.kind=="shared-train"
                      else episode(compiled,workers,states,event,cards,positions,ident,wire,storage,cost,journal,cfg))
                rows.append(ident|dict(fixture=asdict(event.fixture),positions=positions,data=data))
    gz_write(out/"trajectories.jsonl.gz",rows)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                           for a,x in workers.items()})
    paths=("closed.json","decisions.jsonl","trajectories.jsonl.gz")
    save(out/"trajectory-lock.json",dict(started_ns=begin,closed_ns=time.time_ns(),files={n:digest(out/n) for n in paths}))
    save(out/"resources.json",dict(cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-clock,
         native=wire,storage=storage,control=cost,
         streams={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],rss_kib=x.closing["peak_rss_kib"])
                  for a,x in workers.items()},gpu=False,external_models=0,numeric_state_bytes=1024))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("commitment_or_seed",type=Path)
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.out,args.commitment_or_seed.read_text().strip())
    else:
        run(args.out,args.commitment_or_seed)
