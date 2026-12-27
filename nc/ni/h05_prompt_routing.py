"""Matched online learning with prompt-conditioned banks and bounded sealed state."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import re
import time

import numpy as np

import h05_observed_pair as previous
from h05_observed_pair import cli,app,item,prior,sparse
from h05_open_learning_core import load_core
from h05_observed_pair_stream import PairStream
from h05_prompt_routing_core import KEY,RULES,split
from h05_prompt_routing_stream import RoutingStream
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Prompt-Routing-v1.json"
PARENT=ROOT/"results/h05-open-learning-observed-pair-v1"
DENSE=("dense","switch-reset","freeze","zero")
SIMPLE=("recent","literal","linear","lexical")


def config():
    return json.loads(REG.read_text())


def signature():
    old=json.loads((PARENT/"stable-signature.json").read_text())
    if any(old[k]!=digest(PARENT/k) for k in ("freeze.json","verified.json")):
        raise ValueError("inherited pair results changed")
    paths=(REG,Path(__file__),*(ROOT/n for n in ("h05_prompt_routing_core.py","h05_prompt_routing_stream.py",
            "h05_prompt_routing_worker.py","verify_h05_prompt_routing.py")))
    return dict(inherited=previous.signature(),previous={k:old[k] for k in ("freeze.json","verified.json")},
                sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths})


def freeze(out,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("invalid prompt trial commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            signature() | {"commitment":digest(secret)}):
        raise ValueError("frozen prompt-routing inputs changed")
    return receipt


def key(prompt):
    words=re.findall("[a-z0-9]+",prompt.lower())
    vector=np.zeros(KEY,np.float32)
    for word in words:
        h=cli.token_hash("word/"+word)
        vector[h%KEY]+=.45 if h & 64 else -.45
        padded="^"+word+"$"
        for i in range(len(padded)-2):
            code=cli.token_hash("gram/"+padded[i:i+3])
            vector[code%KEY]+=1. if code & 64 else -1.
    norm=np.linalg.norm(vector)
    if norm:
        vector/=norm
    return vector


def header(row,task,arm):
    row[:]=0.
    row[:KEY]=key(task["prompt"])
    if arm=="oracle":
        row[KEY]=1 if task["case"]=="anchor" else 2


def feed(worker,state,packet,events,task,arm):
    vector=prior.observed_slate(packet,events).reshape(packet.shape)
    if arm in RULES:
        header(vector[-1],task,arm)
    worker.restore(state)
    return worker.feedback_slate(vector.ravel())


def plans(workers,states,controls,task,catalog,arms):
    choices,packet=cli.positions(task,catalog)
    if len(choices)>=len(packet):
        raise ValueError("prompt header overlaps native catalogue")
    result={}
    for arm in arms:
        if arm in (*DENSE,*RULES):
            q=packet.copy()
            if arm in RULES:
                header(q[-1],task,arm)
            result[arm]=prior.read_policy(workers[arm if arm in RULES else "dense"],states[arm],q,len(choices))
        else:
            value=controls.score(arm,task,choices,packet)
            result[arm]=dict(scores=value,order=prior.order(value))
    return result


def run(out,secret):
    cfg=config()
    frozen=locked(out,secret)
    started=time.time_ns()
    since=time.monotonic(),time.process_time()
    if started<=frozen["closed_ns"]:
        raise ValueError("training preceded prompt-trial commitment")
    seed=int(secret.read_text())
    initial=load_core(prior.MODEL).initialize()
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    practice,answers,source_log=[],[],[]
    with ExitStack() as stack:
        db,catalog=stack.enter_context(app.runtime())
        routed={a:stack.enter_context(RoutingStream(prior.MODEL,a)) for a in RULES}
        workers={**routed,"dense":stack.enter_context(PairStream(prior.MODEL,"top-project")),
                 "source":stack.enter_context(PairStream(prior.MODEL,"mean-carry"))}
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            if source!=record["world"]:
                raise ValueError("archived training source changed")
            old,_,base,hashes=prior.seed_tree(workers["source"],record["history"],old_catalog,initial)
            source_log.append(dict(source=source,states=hashes))
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for ordinal,surface in enumerate(cfg["surfaces"]):
                    keep=(w//cfg["sources"]+source//2+ordinal)%2
                    before=(source+ordinal)%2
                    ctl=deepcopy(base)
                    state={a:split(old) for a in RULES}
                    state["dense"]=old
                    def train(phase,turn,kind,convention,arms):
                        q=item(seed,w,surface,kind,turn,False,phase)
                        trial,choices,packet=sparse.prepare(workers["dense"],cfg,db,catalog,seed,w,phase,
                             turn,q,convention,{"carry":state["dense"]},kind)
                        marks={}
                        for arm in arms:
                            state[arm],marks[arm]=feed(workers[arm if arm in RULES else "dense"],state[arm],
                                                        packet,trial["records"],q,arm)
                        ctl.feedback(q,choices,packet,trial["records"])
                        practice.append(dict(trial,states=marks))
                    for turn in range(cfg["old_rounds"]):
                        train("old",turn,"anchor",keep,(*RULES,"dense"))
                        train("old",turn,"change",before,(*RULES,"dense"))
                    state.update(freeze=state["dense"],**{"switch-reset":initial,"zero":initial})

                    def evaluate(phase,n):
                        for kind,rule in (("anchor",keep),("change",before if phase=="old" else 1-before)):
                            held=item(seed,w,surface,kind,n,True,phase)
                            seen=dict(held,prompt=item(seed,w,surface,kind,n,False,phase)["prompt"])
                            for wording,q in (("heldout",held),("practice",seen)):
                                prediction=plans(workers,state,ctl,q,catalog,cfg["arms"])
                                answers.append(dict(world=w,source=source,surface=surface,phase=phase,step=n,
                                          case=kind,wording=wording,item=q,convention=rule,plans=prediction))

                    evaluate("old",0)
                    for turn in range(max(cfg["test_steps"])+1):
                        if turn:
                            train("new",turn,"change",1-before,(*RULES,"dense","switch-reset"))
                        if turn in cfg["test_steps"]:
                            evaluate("new",turn)
    for n,data in (("experience.jsonl.gz",practice),("forecasts.jsonl.gz",answers),("source.jsonl.gz",source_log)):
        gz_write(out/n,data)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                            for a,x in workers.items()})
    names=("experience.jsonl.gz","forecasts.jsonl.gz","source.jsonl.gz","closed.json")
    save(out/"forecast-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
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
