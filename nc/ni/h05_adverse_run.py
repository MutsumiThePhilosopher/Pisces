"""Record paired and closed-loop native actions before applying real evidence."""
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from h05_open_learning_core import load_core
from h05_open_learning_stream import canonical
from h05_single_class_stream import SingleClassStream
from h05_stateful_protocol import count_storage,eligible
import h05_adverse_protocol as p
from h05_adverse_protocol import native,prior
from ps06_particle_belief import digest,gz_write,save


def freeze(out,commitment):
    if p.config()["stage"]!="frozen" or len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("final preregistration and commitment required")
    out.mkdir(parents=True)
    save(out/"freeze.json",p.signature()|{"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,seed):
    seal=json.loads((out/"freeze-receipt.json").read_text())
    f=out/"freeze.json"
    if seal["sha"]!=digest(f) or json.loads(f.read_text())!=p.signature()|{"commitment":digest(seed)}:
        raise ValueError("frozen material changed")
    return seal


def ranking(arm,workers,group,item,options,packet,scheduled,cost):
    wall,cpu=time.monotonic_ns(),time.process_time_ns()
    if arm in p.NEURAL:
        proof=prior.read_policy(workers[arm],group[arm],packet,len(options))
    elif arm=="fixed":
        proof=dict(order=scheduled)
    else:
        scores=group[arm].score(item,options,packet)
        proof=dict(scores=scores,order=prior.order(scores))
    cost[arm+"/read"].update(calls=1,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-wall)
    return proof


def learn(workers,cost,group,seed,root,event,evidence):
    receipt={}
    for arm in p.sinks(event):
        pick=p.indices(arm,evidence,seed,root,event)
        start,cpu=time.monotonic_ns(),time.process_time_ns()
        if arm in p.NEURAL:
            workers[arm].restore(group[arm])
            group[arm],proof=workers[arm].feedback_slate(p.pack(evidence,pick))
        else:
            for j in pick:
                item,options,packet,index,label=evidence[j]
                group[arm].feedback(item,options,packet,[dict(index=index,success=label=="improved")])
            proof=hashlib.sha256(group[arm].state.tobytes()).hexdigest()
        receipt[arm]=dict(rows=pick,state=proof)
        cost[arm+"/update"].update(calls=1,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-start,
                                    delivered_rows=len(pick))
    return receipt


def run(out,seedfile):
    seal=locked(out,seedfile)
    opened=time.time_ns()
    if not seal["closed_ns"]<opened:
        raise ValueError("native operation started before freeze")
    cfg=p.config()
    seed=int(seedfile.read_text())
    timer,parent_cpu=time.monotonic_ns(),time.process_time_ns()
    empty=load_core(prior.MODEL).initialize()
    cost,wire,storage=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    episodes=[]
    with ExitStack() as stack,(out/"decisions.jsonl").open("xb") as journal:
        workers={a:stack.enter_context(SingleClassStream(prior.MODEL,mode)) for a,mode in p.NEURAL.items()}
        for root in range(cfg["roots"]):
            book=p.Histories(root,empty)
            for event in p.schedule(seed,root,cfg):
                ident=p.identity(event,root)
                group=book.states(event)
                presentation=p.presented(seed,root,event.fixture)
                scheduled=p.fixed_order(root,event,presentation)
                key=f"{event.panel}/{event.stage}/{event.arm}"
                with native.world(event.fixture) as machine:
                    a=machine.snapshot()
                    before=native.goal(event.fixture,a,a)
                    if before[-1]:
                        raise ValueError("already completed fixture")
                    peak=count_storage(machine.root)
                    last=None
                    moves,evidence=[],[]
                    for turn in range(cfg["budget"]):
                        item,options,packet,allowed=p.query(event,presentation,last)
                        proof=ranking(event.arm,workers,group,item,options,packet,scheduled,cost)
                        selection=eligible(proof,allowed)
                        data=canonical(ident|dict(turn=turn,position=selection,proof=proof))
                        journal.write(data+b"\n")
                        journal.flush()
                        result=machine.act(presentation[selection])
                        view=machine.snapshot()
                        after=native.goal(event.fixture,a,view)
                        label=p.grade_move(before,after,result)
                        last=dict(position=selection,prediction=hashlib.sha256(data).hexdigest(),
                                  result=result,score=list(after),label=label)
                        moves.append(last)
                        evidence.append((item,options,packet,selection,label))
                        peak=max(peak,count_storage(machine.root))
                        before=after
                        if after[-1] and event.stage not in p.SOURCE_PHASE:
                            break
                    updates=learn(workers,cost,group,seed,root,event,evidence)
                    episodes.append(ident|dict(fixture=asdict(event.fixture),start=a,moves=moves,end=view,updates=updates))
                    wire[key].update(machine.cost)
                    storage[key]["episodes"]+=1
                    storage[key]["peak_files_bytes"]=max(storage[key]["peak_files_bytes"],peak)
    gz_write(out/"trajectories.jsonl.gz",episodes)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                           for a,x in workers.items()})
    files=("closed.json","decisions.jsonl","trajectories.jsonl.gz")
    save(out/"trajectory-lock.json",dict(started_ns=opened,closed_ns=time.time_ns(),files={n:digest(out/n) for n in files}))
    save(out/"resources.json",dict(cpu_ns=time.process_time_ns()-parent_cpu,wall_ns=time.monotonic_ns()-timer,
         numeric={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],peak_rss_kib=x.closing["peak_rss_kib"])
                  for a,x in workers.items()},control=cost,native=wire,storage=storage,gpu=False,external_models=0,
         primary_state_bytes=1024,simple_state_bytes={a:p.prior_trial.parent.simple_policy(m).state.nbytes
                                                        for a,m in p.SIMPLE.items()}))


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
