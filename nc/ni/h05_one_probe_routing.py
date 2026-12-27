"""Lock cue-contingent native actions from the unchanged numerical banks."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_prompt_routing as parent
from h05_prompt_routing import app,cli,prior,RULES
from h05_prompt_routing_core import KEY,split
from h05_prompt_routing_stream import RoutingStream
from h05_observed_pair_stream import PairStream
from h05_open_learning_core import load_core
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-One-Probe-Routing-v1.json"
ARCHIVE=ROOT/"results/h05-open-learning-prompt-routing-v1"


def config():
    return json.loads(REG.read_text())


def signature():
    stable=json.loads((ARCHIVE/"stable-signature.json").read_text())
    names=("freeze.json","verified.json","experience.jsonl.gz","closed.json","source.jsonl.gz")
    if any(stable[n]!=digest(ARCHIVE/n) for n in names):
        raise ValueError("archived bank provenance differs")
    sources=(REG,Path(__file__),ROOT/"verify_h05_one_probe_routing.py")
    return dict(previous={n:stable[n] for n in names},contract=parent.signature(),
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


def examples(seed,w,surface,case,support):
    goal=parent.item(seed,w,surface,case,808,True,"new")
    rng=np.random.default_rng([seed,w,cli.token_hash(surface)%2**32,178])
    suffix="".join(rng.choice(list("abCDEFxyz"),5))
    # Distinct operands ensure that a single support call never settles the target.
    target=dict(goal,text="  GROẞE Café Straße "+suffix+"t   ")
    sample=f"  ÉTÉ Straße {suffix}s  " if support=="separating" else f"abcxyz{suffix.lower()}s"
    probe=dict(goal,text=sample)
    if probe["text"]==target["text"]:
        raise ValueError("support and native target collide")
    return probe,target


def rank_index(orders):
    n=len(orders[0])
    return [{a:r for r,a in enumerate(seq)} for seq in orders],n


def diagnostic_index(orders):
    ranks,n=rank_index(orders)
    return min(range(n),key=lambda a:(-abs(ranks[0][a]-ranks[1][a]),min(ranks[0][a],ranks[1][a]),a))


def maybe_slot(orders,plain):
    if plain==orders[0]:
        return 0
    if plain==orders[1]:
        return 1
    raise ValueError("plain controller did not select one frozen bank")


def rank_after(orders,slot,candidate,bit):
    ranks,_=rank_index(orders)
    if ranks[0][candidate]==ranks[1][candidate]:
        return slot
    top=int(ranks[1][candidate]<ranks[0][candidate])
    return top if bit else 1-top


def direct(order,probe,bit):
    others=[i for i in order if i!=probe]
    return [probe,*others] if bit else others


def branches(bank_orders,plain_order,dense,lexical,recent,oracle_slot):
    slot=maybe_slot(bank_orders,plain_order)
    diagnostic=diagnostic_index(bank_orders)
    fixed=lexical[0]
    ranked={0:bank_orders[rank_after(bank_orders,slot,diagnostic,0)][:2],
            1:bank_orders[rank_after(bank_orders,slot,diagnostic,1)][:2]}
    slots={str(b):rank_after(bank_orders,slot,diagnostic,b) for b in (0,1)}
    def plan(probe,scores=None,forged=False):
        return dict(probe=probe,branches={str(b):scores[b] for b in (0,1)},foil=forged)
    return {
        "plain":{"probe":None,"order":plain_order[:3]},
        "dense":{"probe":None,"order":dense[:3]},
        "recent":{"probe":None,"order":recent[:3]},
        "cue-route":plan(diagnostic,ranked)|{"slots":slots},
        "ignore-cue":plan(diagnostic,[plain_order[:2]]*2)|{"slots":{"0":slot,"1":slot}},
        "opposite-workflow-cue":plan(diagnostic,ranked,True)|{"slots":slots},
        "fixed-probe-route":plan(fixed,{b:bank_orders[rank_after(bank_orders,slot,fixed,b)][:2] for b in (0,1)})
                            |{"slots":{str(b):rank_after(bank_orders,slot,fixed,b) for b in (0,1)}},
        "direct-reuse":plan(diagnostic,{b:direct(dense,diagnostic,b)[:2] for b in (0,1)}),
        "lexical-cue":plan(fixed,{b:direct(lexical,fixed,b)[:2] for b in (0,1)}),
        "oracle-matched":plan(diagnostic,[bank_orders[oracle_slot][:2]]*2)|{"slots":{"0":oracle_slot,"1":oracle_slot}}
    }


def replay_states(db,worker,dense,source_state,items,catalog,controls):
    state=split(source_state)
    full=source_state
    for t in items:
        choices,packet=cli.positions(t["item"],catalog)
        for e in t["records"]:
            if parent.sparse.execute(db,t["item"],choices,e["index"],t["convention"])!=e:
                raise ValueError("previous physical experience changed")
        state,a=parent.feed(worker,state,packet,t["records"],t["item"],"prototype")
        full,b=parent.feed(dense,full,packet,t["records"],t["item"],"dense")
        if a!=t["states"]["prototype"] or b!=t["states"]["dense"]:
            raise ValueError("previous numeric learning receipt changed")
        controls.feedback(t["item"],choices,packet,t["records"])
    cfg=parent.config()
    if len(items)!=2*cfg["old_rounds"]+max(cfg["test_steps"]):
        raise ValueError("incomplete archive histories")
    return state,full


def read_case(workers,bank,dense,controls,task,catalog):
    choices,p=cli.positions(task,catalog)
    if len(choices)>=len(p):
        raise ValueError("metadata row overlaps native catalogue")
    plain=p.copy()
    parent.header(plain[-1],task,"prototype")
    proof={"plain":prior.read_policy(workers["prototype"],bank,plain,len(choices)),
           "dense":prior.read_policy(workers["dense"],dense,p,len(choices))}
    for i in (0,1):
        q=p.copy()
        parent.header(q[-1],task,"prototype")
        q[-1,KEY]=i+1
        proof[f"bank{i}"]=prior.read_policy(workers["bank"],bank,q,len(choices))
    for a in ("recent","lexical"):
        score=controls.score(a,task,choices,p)
        proof[a]=dict(scores=score,order=prior.order(score))
    return proof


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
                    bank,dense=replay_states(db,workers["prototype"],workers["dense"],state,archived[w,surface],
                                            catalog,ctl)
                    for case,slot,convention in (("anchor",0,keep),("change",1,1-before)):
                        for support in cfg["supports"]:
                            cue,target=examples(seed,w,surface,case,support)
                            proof=read_case(workers,bank,dense,ctl,target,catalog)
                            bank_orders=[proof[f"bank{j}"]["order"] for j in (0,1)]
                            actions=branches(bank_orders,proof["plain"]["order"],proof["dense"]["order"],
                                             proof["lexical"]["order"],proof["recent"]["order"],slot)
                            plans.append(dict(source=source,world=w,surface=surface,case=case,support=support,
                                              cue=cue,target=target,convention=convention,foil_convention=keep if slot else 1-before,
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
