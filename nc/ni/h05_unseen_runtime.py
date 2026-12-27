"""Freeze support-free target rankings on held-out Perl and jq runtimes."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import h05_selective_probe as last
from h05_one_probe_routing import ARCHIVE,app,cli,parent,prior
from h05_open_learning_core import load_core
from h05_observed_pair_stream import PairStream
from h05_prompt_routing_core import KEY,split
from h05_prompt_routing_stream import RoutingStream
import h05_unseen_runtime_native as native
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Unseen-Runtime-v1.json"
LATEST=ROOT/"results/h05-open-learning-selective-probe-v1"


def config():
    return json.loads(REG.read_text())


def signature():
    retained=json.loads((LATEST/"stable-signature.json").read_text())
    names=("freeze.json","verified.json")
    if any(retained[n]!=digest(LATEST/n) for n in names):
        raise ValueError("previous selective evidence changed")
    files=(REG,Path(__file__),ROOT/"h05_unseen_runtime_native.py",ROOT/"verify_h05_unseen_runtime.py")
    return dict(inherited=last.signature(),previous={n:retained[n] for n in names},runtime=native.identity(),
                sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in files})


def freeze(out,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("invalid prospective seed hash")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if (digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=
            signature() | {"commitment":digest(secret)}):
        raise ValueError("frozen model, source, runtime or seed changed")
    return receipt


def convention(cfg,w,surface,family):
    source=w%cfg["sources"]
    i=("python","sqlite").index(surface)
    if family=="retained-edge":
        return (w//cfg["sources"]+source//2+i)%2
    if family=="changed-contract":
        return 1-(source+i)%2
    return (w+w//cfg["sources"]+i)%2


def donor_world(cfg,w,family):
    k=cfg["sources"]
    if family=="retained-edge":
        return w+k if w<k else w-k
    return w+1 if w%2==0 else w-1


def bank_proof(workers,state,task,choices,packet):
    q=packet.copy()
    parent.header(q[-1],task,"prototype")
    proof={"plain":prior.read_policy(workers["prototype"],state,q,len(choices))}
    for i in (0,1):
        lane=q.copy()
        lane[-1,KEY]=i+1
        proof[f"bank{i}"]=prior.read_policy(workers["bank"],state,lane,len(choices))
    return proof


def ranked(proof):
    banks=[proof[f"bank{i}"]["order"] for i in (0,1)]
    plain=proof["plain"]["order"]
    slot=last.base.maybe_slot(banks,plain)
    return banks,slot


def forecasts(banks,simple,task):
    out={}
    for arm,key in (("source-interleave","source"),("opposite-history","opposite"),
                    ("crossed-software","crossed"),("zero-interleave","zero")):
        orders,s=ranked(banks[key])
        out[arm]=last.interleave(orders,s)
    orders,s=ranked(banks["source"])
    lead=orders[s][0]
    fallback=last.base.rank_after(orders,s,lead,0)
    out["source-retry"]=[lead,*[i for i in orders[fallback] if i!=lead]][:3]
    out["source-plain"]=orders[s][:3]
    out["oracle-slot"]=orders[0 if task["family"] in ("retained-edge","unseen-boundary") else 1][:3]
    for arm,row in simple.items():
        out[arm]=row["order"][:3]
    return out


def run(out,secret):
    cfg=config()
    receipt=locked(out,secret)
    started=time.time_ns()
    timer=time.monotonic(),time.process_time()
    if started<=receipt["closed_ns"]:
        raise ValueError("planning before seed freeze")
    seed=int(secret.read_text())
    original=load_core(prior.MODEL).initialize()
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    target_catalog=native.identity()
    archived=defaultdict(list)
    for t in rows(ARCHIVE/"experience.jsonl.gz"):
        archived[t["world"],t["item"]["app"]].append(t)
    source_receipts,predictions=[],[]
    states={}
    with ExitStack() as stack:
        db,old_runtime=stack.enter_context(app.runtime())
        workers={"prototype":stack.enter_context(RoutingStream(prior.MODEL,"prototype")),
                 "bank":stack.enter_context(RoutingStream(prior.MODEL,"oracle")),
                 "dense":stack.enter_context(PairStream(prior.MODEL,"top-project")),
                 "source":stack.enter_context(PairStream(prior.MODEL,"mean-carry"))}
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            initial,_,controls,hashes=prior.seed_tree(workers["source"],record["history"],old_catalog,original)
            source_receipts.append(dict(source=source,states=hashes))
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for surface in ("python","sqlite"):
                    ctl=deepcopy(controls)
                    bank,dense=last.base.replay_states(db,workers["prototype"],workers["dense"],initial,
                                                   archived[w,surface],old_runtime,ctl)
                    states[w,surface]=(bank,dense,ctl)
        for w in range(cfg["worlds"]):
            for backend,surface in cfg["ports"].items():
                bank,dense,ctl=states[w,surface]
                for family in cfg["families"]:
                    mode=convention(cfg,w,surface,family)
                    target=native.fixture(seed,w,backend,family,mode)
                    choices,packet=cli.positions(target,target_catalog)
                    if len(choices)>=len(packet):
                        raise ValueError("target catalogue is too large")
                    donor=donor_world(cfg,w,family)
                    other="sqlite" if surface=="python" else "python"
                    memory=dict(source=bank,opposite=states[donor,surface][0],crossed=states[w,other][0],zero=split(original))
                    bank_proofs={a:bank_proof(workers,s,target,choices,packet) for a,s in memory.items()}
                    simple={"dense":prior.read_policy(workers["dense"],dense,packet,len(choices))}
                    for a in ("recent","lexical"):
                        score=ctl.score(a,target,choices,packet)
                        simple[a]=dict(scores=score,order=prior.order(score))
                    actions=forecasts(bank_proofs,simple,target)
                    predictions.append(dict(world=w,source=w%cfg["sources"],surface=surface,convention=mode,donor=donor,
                                            item=target,banks=bank_proofs,simple=simple,actions=actions))
    gz_write(out/"forecasts.jsonl.gz",predictions)
    gz_write(out/"source.jsonl.gz",source_receipts)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                            for a,x in workers.items()})
    names=("forecasts.jsonl.gz","source.jsonl.gz","closed.json")
    save(out/"forecast-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-timer[0],cpu_s=time.process_time()-timer[1],
         streams={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],rss_kib=x.closing["peak_rss_kib"])
                  for a,x in workers.items()},gpu=False,external_models=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","predict"))
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    (run(a.out,a.secret) if a.phase=="predict" else freeze(a.out,a.secret.read_text().strip()))
