"""Record same-object observations and prewrite raw-only native decisions."""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from h05_open_learning_core import load_core
from h05_open_learning_stream import canonical
from h05_prompt_routing_core import split
from h05_paired_stream import PairedStream
from h05_stateful_protocol import count_storage
import h05_paired_protocol as p
from h05_paired_protocol import native,prior
from ps06_particle_belief import digest,gz_write,save


def freeze(out,commitment):
    if p.config()["stage"]!="frozen" or len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("preregistration and seed commitment must be locked")
    out.mkdir(parents=True)
    save(out/"freeze.json",p.signature()|{"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    f=out/"freeze.json"
    if receipt["sha"]!=digest(f) or json.loads(f.read_text())!=p.signature()|{"commitment":digest(secret)}:
        raise ValueError("frozen observation design altered")
    return receipt


def source_many(worker,origin,blank):
    states={"frozen":blank,"wrong-history":blank}
    receipts=[]
    for event in origin:
        fixture=native.source.Fixture(**event["fixture"])
        opts=p.previous.options(fixture,event["positions"])
        data=event["data"]
        examples=[dict(position=q["position"],success=q["scored"]["success"]) for q in data["examples"]]
        proof={}
        for a,cue_ref,archived in (("frozen","probe","model"),("wrong-history","donor","crossed")):
            cue=p.previous.canonical_cue(data[cue_ref])
            slate=p.previous.feedback_packet(fixture,opts,cue,"prototype",examples)
            worker.restore(states[a])
            states[a],proof[a]=worker.feedback_slate(slate)
            if proof[a]!=data["updates"][archived]:
                raise ValueError("unable to reconstruct previously frozen source state")
        receipts.append(proof)
    return states,receipts


def learners(original,blank):
    return {"frozen":original["frozen"],"aligned":original["frozen"],"crossed":original["frozen"],
            "anchor-only":original["frozen"],"raw-only":original["frozen"],"wrong-history":original["wrong-history"],
            "empty-source":blank,"table":p.Frequency()}


def capture(case,wire,label):
    with native.world(case) as machine:
        before=machine.state()
        anchor=machine.act(native.ANCHOR)
        raw=machine.act(native.RAW)
        after=machine.state()
        if before!=after:
            raise ValueError("co-observation altered its object")
        wire[label].update(machine.cost)
    return dict(fixture=asdict(case),anchor=anchor,raw=raw,state=after)


def bind(worker,states,own,other,cost,panel):
    receipts={}
    for arm in p.TRAIN:
        start,cpu=time.monotonic_ns(),time.process_time_ns()
        anchor,raw=p.channels(arm,own,other)
        if arm=="table":
            states[arm].add(anchor,raw)
            proof=hashlib.sha256(states[arm].table.tobytes()).hexdigest()
        else:
            worker.restore(states[arm])
            states[arm],proof=worker.feedback_slate(p.pair_frame(anchor,raw))
        receipts[arm]=dict(anchor=anchor,raw=raw,proof=proof)
        cost[f"{panel}/{arm}/alignment"].update(calls=1,host_cpu_ns=time.process_time_ns()-cpu,
                                               wall_ns=time.monotonic_ns()-start)
    return receipts


def rank(worker,states,peer,event,opts,observation,cost):
    arm=p.state_arm(event)
    start,cpu=time.monotonic_ns(),time.process_time_ns()
    if arm=="lexical":
        score=p.semantics(p.lexical_phase(observation),opts)
        rank=dict(scores=score,order=prior.order(score))
    elif arm=="table":
        values=p.semantics(states[arm].match(observation),opts)
        rank=dict(scores=values,order=prior.order(values))
    else:
        chosen=peer["aligned"] if arm=="peer" else states[arm]
        rank=prior.read_policy(worker,chosen,p.encode(event.fixture,opts,observation),len(opts))
    cost[f"{event.panel}/{event.arm}/rank"].update(calls=1,host_cpu_ns=time.process_time_ns()-cpu,
                                                 wall_ns=time.monotonic_ns()-start)
    return rank


def choose(event,shown,visited,rank_now):
    if event.stage=="autonomy" and not visited and event.arm in ("forced-raw","frozen-probe","table-probe"):
        return shown.index(native.RAW)
    if event.arm=="fixed-retry":
        return next(i for i in (shown.index(native.ENABLE),shown.index(native.DISABLE)) if i not in visited)
    choices=(native.ENABLE,native.DISABLE,native.DAMAGE)
    if event.stage=="autonomy" and event.arm=="free-auto":
        choices+= (native.RAW,)
    allowed=[i for i,a in enumerate(shown) if a in choices and i not in visited]
    return next(i for i in rank_now()["order"] if i in allowed)


@contextmanager
def evaluation_world(event):
    if event.stage=="retention":
        with native.source.world(None,event.fixture) as machine:
            yield machine
    else:
        with native.world(event.fixture) as machine:
            yield machine


def snapshot(event,machine):
    return machine.snapshot() if event.stage=="retention" else machine.state()


def read_out(event,before,after):
    if event.stage=="retention":
        return native.source.assess(event.fixture,before,after)
    return native.verdict(event.fixture,before,after)


def observed_text(event,probe):
    if event.stage=="retention":
        return "on" if probe["cue"] else "off"
    return probe["observation"]


def episode(worker,states,peer,event,opts,shown,journal,cfg,wire,cost,storage):
    tag=f"{event.panel}/{event.stage}/{event.arm}"
    trials,seen=[],set()
    with evaluation_world(event) as machine:
        a=snapshot(event,machine)
        peak=count_storage(machine.root)
        forced=None
        if event.stage!="autonomy":
            channel=native.ANCHOR if event.stage=="retention" or event.arm=="canonical" else (
                native.ALTERNATE if event.stage=="novel" else native.RAW)
            forced=machine.act(channel)
        visible=observed_text(event,forced) if forced is not None else ""
        allowance=cfg["auto_budget"] if event.stage=="autonomy" else cfg["forced_budget"]-1
        for turn in range(allowance):
            planned=[]
            def look():
                result=rank(worker,states,peer,event,opts,visible,cost)
                planned.append(result)
                return result
            choice=choose(event,shown,seen,look)
            decision=canonical(p.event_id(event)|dict(turn=turn,position=choice,visible=visible,rankings=planned))
            journal.write(decision+b"\n")
            journal.flush()
            given=machine.act(shown[choice])
            previous=visible
            if given["action"]==native.RAW:
                visible=given["observation"]
            current=snapshot(event,machine)
            score=read_out(event,a,current)
            trials.append(dict(position=choice,decision=hashlib.sha256(decision).hexdigest(),
                               visible_before=previous,visible_after=visible,result=given,verdict=score))
            peak=max(peak,count_storage(machine.root))
            seen.add(choice)
            if score["success"]:
                break
        wire[tag].update(machine.cost)
        storage[tag]["peak_native_file_bytes"]=max(storage[tag]["peak_native_file_bytes"],peak)
    return dict(initial=a,forced=forced,moves=trials,end=current)


def run(out,secret):
    release=locked(out,secret)
    started=time.time_ns()
    if not release["closed_ns"]<started:
        raise ValueError("alignment began before freeze")
    cfg=p.config()
    seed=int(secret.read_text())
    timer,cpu=time.monotonic_ns(),time.process_time_ns()
    history,historical=p.old_records()
    blank=split(load_core(prior.MODEL).initialize())
    origins,support,actions=[],[],[]
    wire,cost,storage=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    with PairedStream(prior.MODEL,"paired") as worker,(out/"decisions.jsonl").open("xb") as journal:
        for root in range(cfg["roots"]):
            ancestral,proof=source_many(worker,history[root],blank)
            origins.append(dict(root=root,proof=proof))
            states={s:learners(ancestral,blank) for s in native.SURFACES}
            for s,visit,pair in p.pair_schedule(seed,root,cfg):
                measured=[capture(case,wire,f"{s}/paid-co-observation") for case in pair]
                receipts=[bind(worker,states[s],own,other,cost,s) for own,other in zip(measured,reversed(measured),strict=True)]
                support.append(dict(root=root,panel=s,visit=visit,measured=measured,receipts=receipts))
            for event in p.schedule(seed,root,cfg,historical):
                shown=(historical[root,event.fixture.enabled]["positions"] if event.stage=="retention" else p.positions(seed,event))
                opts=p.cards(event.fixture,shown)
                other=next(s for s in native.SURFACES if s!=event.panel)
                data=episode(worker,states[event.panel],states[other],event,opts,shown,journal,cfg,wire,cost,storage)
                actions.append(p.event_id(event)|dict(fixture=asdict(event.fixture),positions=shown,data=data))
    for name,records in (("origins",origins),("support",support),("trajectories",actions)):
        gz_write(out/f"{name}.jsonl.gz",records)
    save(out/"closed.json",dict(policy=worker.opening,counts=worker.closing["counts"],violations=worker.closing["violations"]))
    files=("closed.json","origins.jsonl.gz","support.jsonl.gz","decisions.jsonl","trajectories.jsonl.gz")
    save(out/"trajectory-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in files}))
    save(out/"resources.json",dict(cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-timer,
         native=wire,control=cost,storage=storage,numeric=dict(sent=worker.sent,received=worker.received,
         compute_ns=worker.closing["compute_ns"],rss_kib=worker.closing["peak_rss_kib"]),
         persistent_state_bytes_per_arm=1024,gpu=False,external_models=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("seed_or_commitment",type=Path)
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.directory,args.seed_or_commitment.read_text().strip())
    else:
        run(args.directory,args.seed_or_commitment)
