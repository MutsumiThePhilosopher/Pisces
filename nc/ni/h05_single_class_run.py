"""Prewrite decisions, perform bounded native operations, then admit actual feedback."""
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
import h05_single_class_protocol as p
from h05_single_class_protocol import native, prior
from h05_stateful_protocol import count_storage,eligible
from ps06_particle_belief import digest,gz_write,save


def freeze(out,commitment):
    if p.config()["stage"]!="frozen" or len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("final preregistration and seed commitment required")
    out.mkdir(parents=True)
    save(out/"freeze.json",p.signature()|{"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            p.signature()|{"commitment":digest(secret)}):
        raise ValueError("frozen source, seed or native implementation changed")
    return receipt


def identifier(event,root):
    return dict(root=root,panel=event.panel,stage=event.stage,episode=event.index,arm=event.arm)


def predict(arm,workers,group,item,options,packet,scheduled,ledger):
    wall,cpu=time.monotonic_ns(),time.process_time_ns()
    if arm in p.NEURAL:
        proof=prior.read_policy(workers[arm],group[arm],packet,len(options))
    elif arm=="fixed":
        proof=dict(order=scheduled)
    else:
        scores=group[arm].score(item,options,packet)
        proof=dict(scores=scores,order=prior.order(scores))
    ledger[arm+"/read"].update(calls=1,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-wall)
    return proof


def update(workers,ledger,destinations,evidence):
    proofs={}
    slate=p.input_slate(evidence)
    for name,(group,arms) in destinations.items():
        proofs[name]={}
        for a in arms:
            cpu,wall=time.process_time_ns(),time.monotonic_ns()
            if a in p.NEURAL:
                workers[a].restore(group[a])
                group[a],proofs[name][a]=workers[a].feedback_slate(slate)
            else:
                for item,options,packet,index,yes in evidence:
                    group[a].feedback(item,options,packet,[dict(index=index,success=yes)])
                proofs[name][a]=hashlib.sha256(group[a].state.tobytes()).hexdigest()
            ledger[a+"/feedback"].update(calls=1,cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-wall)
    return proofs


def run(out,secret):
    closed=locked(out,secret)
    opened=time.time_ns()
    if not closed["closed_ns"]<opened:
        raise ValueError("execution before freeze")
    timer,cpu=time.monotonic_ns(),time.process_time_ns()
    cfg=p.config()
    seed=int(secret.read_text())
    zero=load_core(prior.MODEL).initialize()
    ledger,wire,storage=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    episodes=[]
    with ExitStack() as stack,(out/"decisions.jsonl").open("xb") as journal:
        workers={a:stack.enter_context(SingleClassStream(prior.MODEL,mode)) for a,mode in p.NEURAL.items()}
        for root in range(cfg["roots"]):
            histories=p.Histories(root,zero)
            for event in p.schedule(seed,root,cfg):
                ident=identifier(event,root)
                group=histories.for_policy(event)
                presentation=p.ordering(seed,root,event.case)
                scheduled=p.fixed(root,event,presentation)
                key=f"{event.panel}/{event.stage}/{event.arm}"
                with native.world(event.case) as machine:
                    start=machine.snapshot()
                    before=native.rubric(event.case,start,start)
                    if before[-1]:
                        raise ValueError("trivial initial fixture")
                    evidence,moves,last=[],[],None
                    peak=count_storage(machine.root)
                    for turn in range(cfg["budget"]):
                        item,options,packet,allowed=p.query(event,presentation,last)
                        proof=predict(event.arm,workers,group,item,options,packet,scheduled,ledger)
                        position=eligible(proof,allowed)
                        planned=canonical(ident|dict(turn=turn,position=position,prediction=proof))
                        journal.write(planned+b"\n")
                        journal.flush()
                        reply=machine.act(presentation[position])
                        view=machine.snapshot()
                        after=native.rubric(event.case,start,view)
                        yes=bool(reply["status"]==0 and after[:2]>before[:2])
                        last=dict(position=position,result=reply,view=list(after),
                                  prediction_sha=hashlib.sha256(planned).hexdigest())
                        evidence.append((item,options,packet,position,yes))
                        moves.append(last)
                        peak=max(peak,count_storage(machine.root))
                        before=after
                        if after[-1] and not event.stage.startswith("source-"):
                            break
                    clean=bool(after[-1] and all(e[-1] for e in evidence))
                    destinations=histories.destinations(event,clean)
                    proofs=update(workers,ledger,destinations,evidence) if destinations else {}
                    episodes.append(ident|dict(fixture=asdict(event.case),start=start,moves=moves,end=view,
                                              updates=proofs,clean=clean))
                    wire[key].update(machine.usage)
                    storage[key]["episodes"]+=1
                    storage[key]["max_file_bytes"]=max(storage[key]["max_file_bytes"],peak)
    gz_write(out/"trajectories.jsonl.gz",episodes)
    save(out/"closed.json",{a:dict(policy=w.opening,counts=w.closing["counts"],violations=w.closing["violations"])
                           for a,w in workers.items()})
    files=("closed.json","decisions.jsonl","trajectories.jsonl.gz")
    save(out/"trajectory-lock.json",dict(started_ns=opened,closed_ns=time.time_ns(),files={n:digest(out/n) for n in files}))
    fields={a:dict(sent=w.sent,received=w.received,compute_ns=w.closing["compute_ns"],rss_kib=w.closing["peak_rss_kib"])
            for a,w in workers.items()}
    save(out/"resources.json",dict(parent_cpu_ns=time.process_time_ns()-cpu,wall_ns=time.monotonic_ns()-timer,
        numeric_wire=fields,native=wire,storage=storage,controller=ledger,gpu=False,external_models=0,
        neural_persistent_bytes=1024,baselines_persistent_bytes={a:p.parent.simple_policy(m).state.nbytes
            for a,m in p.BASELINES.items()}, episode_limit=cfg["budget"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("commitment_or_seed",type=Path)
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.out,args.commitment_or_seed.read_text().strip())
    else:
        run(args.out,args.commitment_or_seed)
