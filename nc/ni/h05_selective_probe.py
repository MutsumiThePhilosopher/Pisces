"""Selective acquisition of a one-call support cue under a strict native budget."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import h05_one_probe_routing as base
from h05_one_probe_routing import ARCHIVE,app,cli,parent,prior
from h05_prompt_routing_stream import RoutingStream
from h05_observed_pair_stream import PairStream
from h05_open_learning_core import load_core
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Selective-Probe-v1.json"
LATEST=ROOT/"results/h05-open-learning-one-probe-routing-v1"


def config():
    return json.loads(REG.read_text())


def signature():
    stable=json.loads((LATEST/"stable-signature.json").read_text())
    names=("freeze.json","verified.json")
    if any(stable[n]!=digest(LATEST/n) for n in names):
        raise ValueError("earlier forced-probe evidence changed")
    sources=(REG,Path(__file__),ROOT/"verify_h05_selective_probe.py",ROOT/"verify_h05_one_probe_routing.py")
    return dict(previous={n:stable[n] for n in names},contract=base.signature(),
                sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in sources})


def freeze(out,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("wrong holdout commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            signature() | {"commitment":digest(secret)}):
        raise ValueError("probe protocol, frozen artifacts or holdout changed")
    return receipt


def examples(cfg,seed,world,surface,case,support):
    q,target=base.examples(seed,world,surface,case,support)
    key=case if case=="anchor" else surface+"-change"
    index=(world+world//cfg["sources"])%len(cfg["wordings"][key])
    prompt=cfg["wordings"][key][index]
    return dict(q,prompt=prompt),dict(target,prompt=prompt),index


def interleave(bank,slot):
    path=[]
    for pair in zip(bank[slot],bank[1-slot],strict=True):
        for idx in pair:
            if idx not in path:
                path.append(idx)
            if len(path)==3:
                return path
    raise ValueError("native catalogue has fewer than three unique candidates")


def controller(cfg,proof,similarity,oracle):
    orders=[proof[f"bank{j}"]["order"] for j in (0,1)]
    plain=proof["plain"]["order"]
    slot=base.maybe_slot(orders,plain)
    probe=base.diagnostic_index(orders)
    lead=plain[0]
    fallback=base.rank_after(orders,slot,lead,0)
    eligible=(orders[0][0]!=orders[1][0] and max(similarity)<cfg["confidence_cap"])

    def no_probe(order):
        return dict(pre=order[:3],probe=None,post={"0":[],"1":[]},slots={})

    def contingent(deferred):
        initial=[lead] if deferred else []
        remaining=2-len(initial)
        slots={str(b):base.rank_after(orders,fallback if deferred else slot,probe,b) for b in (0,1)}
        return dict(pre=initial,probe=probe,slots=slots,
                    post={b:[i for i in orders[t] if i not in initial][:remaining] for b,t in slots.items()})

    return {
        "plain":no_probe(plain),"always-probe":contingent(False),"after-failure":contingent(True),
        "retry-switch":no_probe([lead,*[i for i in orders[fallback] if i!=lead]]),
        "interleave":no_probe(interleave(orders,slot)),
        "gated-upfront":contingent(False) if eligible else no_probe(plain),
        "gated-after-failure":contingent(True) if eligible else no_probe(plain),
        "dense":no_probe(proof["dense"]["order"]),"recent":no_probe(proof["recent"]["order"]),
        "oracle":no_probe(orders[oracle]),
    }


def run(out,secret):
    cfg=config()
    receipt=locked(out,secret)
    now=time.time_ns()
    since=time.monotonic(),time.process_time()
    if now<=receipt["closed_ns"]:
        raise ValueError("planning preceded seed commitment")
    seed=int(secret.read_text())
    initial=load_core(prior.MODEL).initialize()
    old=json.loads((prior.CLI/"catalogue.json").read_text())
    archived=defaultdict(list)
    plans,source_receipts=[],[]
    for t in rows(ARCHIVE/"experience.jsonl.gz"):
        archived[t["world"],t["item"]["app"]].append(t)
    with ExitStack() as stack:
        db,catalog=stack.enter_context(app.runtime())
        workers={"prototype":stack.enter_context(RoutingStream(prior.MODEL,"prototype")),
                 "bank":stack.enter_context(RoutingStream(prior.MODEL,"oracle")),
                 "dense":stack.enter_context(PairStream(prior.MODEL,"top-project")),
                 "source":stack.enter_context(PairStream(prior.MODEL,"mean-carry"))}
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            state,_,control,ids=prior.seed_tree(workers["source"],record["history"],old,initial)
            source_receipts.append(dict(source=source,states=ids))
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for i,surface in enumerate(cfg["surfaces"]):
                    keep=(w//cfg["sources"]+source//2+i)%2
                    before=(source+i)%2
                    ctl=deepcopy(control)
                    bank,dense=base.replay_states(db,workers["prototype"],workers["dense"],state,archived[w,surface],
                                            catalog,ctl)
                    for case,slot,convention in (("anchor",0,keep),("change",1,1-before)):
                        for support in cfg["supports"]:
                            cue,target,wording=examples(cfg,seed,w,surface,case,support)
                            proof=base.read_case(workers,bank,dense,ctl,target,catalog)
                            similarity=(bank["keys"]@parent.key(target["prompt"])).tolist()
                            actions=controller(cfg,proof,similarity,slot)
                            plans.append(dict(source=source,world=w,surface=surface,case=case,support=support,
                                              cue=cue,target=target,convention=convention,wording=wording,similarity=similarity,
                                              proof=proof,actions=actions))
    gz_write(out/"contingent-plans.jsonl.gz",plans)
    gz_write(out/"source.jsonl.gz",source_receipts)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                            for a,x in workers.items()})
    save(out/"forecast-lock.json",dict(started_ns=now,closed_ns=time.time_ns(),
            files={n:digest(out/n) for n in ("contingent-plans.jsonl.gz","source.jsonl.gz","closed.json")}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-since[0],cpu_s=time.process_time()-since[1],
            streams={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],rss_kib=x.closing["peak_rss_kib"])
                     for a,x in workers.items()},gpu=False,external_models=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","predict"))
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    (run(a.out,a.secret) if a.phase=="predict" else freeze(a.out,a.secret.read_text().strip()))
