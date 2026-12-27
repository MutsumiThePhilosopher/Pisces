"""Learn from budgeted real target feedback after sealed cold transfer."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_unseen_runtime as launch
from h05_unseen_runtime import ARCHIVE,app,cli,parent,prior
from h05_open_learning_core import load_core
from h05_observed_pair_stream import PairStream
from h05_prompt_routing_stream import RoutingStream
import h05_target_feedback_native as native
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Target-Feedback-v1.json"
LATEST=ROOT/"results/h05-open-learning-unseen-runtime-v1"
NEURAL=("warm","cold","opposite","frozen")


def config():
    return json.loads(REG.read_text())


def signature():
    prior_results=json.loads((LATEST/"stable-signature.json").read_text())
    previous={name:digest(LATEST/name) for name in ("freeze.json","verified.json")}
    if any(prior_results[n]!=h for n,h in previous.items()):
        raise ValueError("inherited cold-transfer evidence changed")
    paths=(REG,Path(__file__),ROOT/"h05_target_feedback_native.py",ROOT/"verify_h05_target_feedback.py",
           ROOT/"verify_h05_unseen_runtime.py")
    return dict(previous=previous,inherited=launch.signature(),
                sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths})


def freeze(out,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("invalid feedback trial commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            signature() | {"commitment":digest(secret)}):
        raise ValueError("closed protocol, native adapter or private seed changed")
    return receipt


def convention(cfg,w,surface,work):
    if work=="reverse-contract":
        return 1-launch.convention(cfg,w,surface,"changed-contract")
    return (w+w//cfg["sources"]+int(surface=="sqlite"))%2


def donor_world(w):
    return w+1 if w%2==0 else w-1


def exploration(cfg,seed,w,backend,work,round_no,count):
    rng=np.random.default_rng([seed,w,cli.token_hash(backend)%2**32,cli.token_hash(work)%2**32,497])
    wheel=rng.permutation(count)
    n=cfg["attempts_per_round"]
    position=((round_no-1)*n)%count
    return [int(wheel[(position+i)%count]) for i in range(n)]


def case_forecast(worker,state,controls,item,catalog,arms):
    choices,packet=cli.positions(item,catalog)
    scores={}
    for name in arms:
        if name in NEURAL:
            scores[name]=prior.read_policy(worker,state[name],packet,len(choices))
        else:
            if name.endswith("-warm"):
                control,method=controls["warm"],"recent"
            elif name.endswith("-cold"):
                control,method=controls["cold"],"recent"
            else:
                control,method=controls["warm"],name
            v=control.score(method,item,choices,packet)
            scores[name]=dict(scores=v,order=prior.order(v))
    return scores


def run(out,secret):
    cfg=config()
    frozen=locked(out,secret)
    started=time.time_ns()
    timer=time.monotonic(),time.process_time()
    if started<=frozen["closed_ns"]:
        raise ValueError("target experience preceded seed freeze")
    seed=int(secret.read_text())
    fresh=load_core(prior.MODEL).initialize()
    source_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    targets=native.old.identity()
    archived=defaultdict(list)
    for x in rows(ARCHIVE/"experience.jsonl.gz"):
        archived[x["world"],x["item"]["app"]].append(x)
    states,origins,practice,forecasts={},[],[],[]
    with ExitStack() as stack:
        db,old_catalog=stack.enter_context(app.runtime())
        bank=stack.enter_context(RoutingStream(prior.MODEL,"prototype"))
        worker=stack.enter_context(PairStream(prior.MODEL,"top-project"))
        seed_worker=stack.enter_context(PairStream(prior.MODEL,"mean-carry"))
        for i,last in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            initial,_,control,hs=prior.seed_tree(seed_worker,last["history"],source_catalog,fresh)
            origins.append(dict(source=i,states=hs))
            for w in range(i,cfg["worlds"],cfg["sources"]):
                for surface in ("python","sqlite"):
                    ctl=deepcopy(control)
                    _,dense=launch.last.base.replay_states(db,bank,worker,initial,archived[w,surface],old_catalog,ctl)
                    states[w,surface]=(dense,ctl)
        for w in range(cfg["worlds"]):
            for backend,surface in cfg["ports"].items():
                warm,ctl=states[w,surface]
                donor=donor_world(w)
                for work in cfg["workflows"]:
                    mode=convention(cfg,w,surface,work)
                    live=dict(warm=warm,cold=fresh,opposite=states[donor,surface][0],frozen=warm)
                    controls=dict(warm=deepcopy(ctl),cold=prior.Simpler())

                    def test(round_no):
                        q=native.fixture(seed,w,backend,work,round_no,True)
                        retained=parent.item(seed,w,surface,"anchor",560+round_no,True)
                        for kind,item,cat,flag in (("target",q,targets,mode),
                            ("source",retained,old_catalog,launch.convention(cfg,w,surface,"retained-edge"))):
                            predictions=case_forecast(worker,live,controls,item,cat,cfg["controls"])
                            forecasts.append(dict(world=w,source=w%cfg["sources"],backend=backend,surface=surface,
                                  work=work,donor=donor,round=round_no,kind=kind,item=item,mode=flag,predictions=predictions))

                    for turn in range(cfg["practice_rounds"]+1):
                        if turn:
                            q=native.fixture(seed,w,backend,work,turn,False)
                            options,packet=cli.positions(q,targets)
                            order=exploration(cfg,seed,w,backend,work,turn,len(options))
                            evidence=native.selected(q,options,order,mode)
                            slate=prior.observed_slate(packet,evidence)
                            receipts={}
                            for a in cfg["live_updates"]:
                                worker.restore(live[a])
                                live[a],receipts[a]=worker.feedback_slate(slate)
                            for control in controls.values():
                                control.feedback(q,options,packet,evidence)
                            practice.append(dict(world=w,backend=backend,surface=surface,work=work,round=turn,
                                                 item=q,mode=mode,native=evidence,states=receipts))
                        if turn in cfg["checkpoints"]:
                            test(turn)
    for n,data in (("source.jsonl.gz",origins),("practice.jsonl.gz",practice),("forecasts.jsonl.gz",forecasts)):
        gz_write(out/n,data)
    workers={"bank":bank,"dense":worker,"source":seed_worker}
    save(out/"closed.json",{a:dict(policy=w.opening,counts=w.closing["counts"],violations=w.closing["violations"])
                            for a,w in workers.items()})
    names=("source.jsonl.gz","practice.jsonl.gz","forecasts.jsonl.gz","closed.json")
    save(out/"forecast-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-timer[0],cpu_s=time.process_time()-timer[1],
         streams={a:dict(sent=w.sent,received=w.received,compute_ns=w.closing["compute_ns"],rss_kib=w.closing["peak_rss_kib"])
                  for a,w in workers.items()},gpu=False,external_models=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","predict"))
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    (run(a.out,a.secret) if a.phase=="predict" else freeze(a.out,a.secret.read_text().strip()))
