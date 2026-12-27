"""Sparse, paired native revision and retention with one shared numerical state."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_relative_feedback as prior
from h05_relative_feedback import app,cli
from h05_open_learning_core import load_core
from h05_sparse_revision_stream import SparseStream
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Sparse-Revision-v1.json"
PREVIOUS=ROOT/"results/h05-open-learning-relative-feedback-v1"
CHANGE={"python":"python-fold","sqlite":"sqlite-length"}
RULE={"project":"project","trigger-reset":"trigger-reset","carry":"carry",
      "switch-reset":"carry","freeze":"carry","exchange":"carry","zero":"carry"}
SIMPLE=("recent","literal","linear","lexical")


def config():
    return json.loads(REG.read_text())


def signature():
    stability=json.loads((PREVIOUS/"stable-signature.json").read_text())
    for name in ("freeze.json","verified.json"):
        if digest(PREVIOUS/name)!=stability[name]:
            raise ValueError("established evidence changed")
    paths=(REG,Path(__file__),*(ROOT/n for n in ("h05_sparse_revision_core.py","h05_sparse_revision_stream.py",
            "h05_sparse_revision_worker.py","verify_h05_sparse_revision.py","verify_h05_relative_feedback.py",
            "verify_h05_open_learning_cli.py","verify_h05_open_learning_python.py")))
    return dict(inherited=prior.signature(),previous={n:stability[n] for n in ("freeze.json","verified.json")},
                sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths})


def freeze(out,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("invalid experiment commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,secret):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            signature() | {"commitment":digest(secret)}):
        raise ValueError("frozen revision inputs changed")
    return receipt


def item(seed,w,surface,task,step,test,phase="old"):
    base=CHANGE[surface] if task=="change" else surface+"-strip"
    epoch=step+(101 if phase=="new" else 0)+(500 if test else 0)
    obj=app.fixture(seed,w,base,epoch,test)
    if task=="anchor":
        wording="Perform the usual edge-space cleanup." if not test else "Clean the outside of the text according to the retained convention."
        obj=dict(obj,prompt=wording)
    return obj | {"case":task}


def label(item,receipt,mode):
    if item["case"]=="anchor":
        text=item["text"]
        expected=text.lstrip(" ") if mode==0 else text.rstrip(" ")
    else:
        expected=app.expected(item,mode)
    return receipt==app.normalize(expected)


def execute(db,item,choices,index,mode):
    result=app.execute(db,item,choices[index],index,mode)
    return dict(result,success=label(item,result["result"],mode))


def probes(cfg,seed,w,item,phase,turn,lead,count):
    h=cli.token_hash(item["task"])%2**32
    ordered=np.random.default_rng([seed,w,h,int(phase=="new"),265]).permutation(count)
    start=(turn*(cfg["actions_per_round"]-1))%count
    walk=np.r_[ordered[start:],ordered[:start]].tolist()
    return [lead,*[i for i in walk if i!=lead][:cfg["actions_per_round"]-1]]


def prepare(worker,cfg,db,catalog,seed,w,phase,turn,task,convention,states,stage):
    choices,packet=cli.positions(task,catalog)
    proposal=prior.read_policy(worker,states["carry"],packet,len(choices))
    schedule=probes(cfg,seed,w,task,phase,turn,proposal["order"][0],len(choices))
    records=[execute(db,task,choices,i,convention) for i in schedule]
    return dict(world=w,phase=phase,turn=turn,stage=stage,item=task,convention=convention,proposal=proposal,
                records=records), choices,packet


def apply(worker,state,packet,events):
    worker.restore(state)
    return worker.feedback_slate(prior.observed_slate(packet,events))


def forecasts(workers,states,controls,task,catalog,arms):
    choices,packet=cli.positions(task,catalog)
    layout={}
    for arm in arms:
        if arm in RULE:
            layout[arm]=prior.read_policy(workers[RULE[arm]],states[arm],packet,len(choices))
        else:
            score=controls.score(arm,task,choices,packet)
            layout[arm]=dict(scores=score,order=prior.order(score))
    return layout


def run(out,secret):
    cfg=config()
    frozen=locked(out,secret)
    started=time.time_ns()
    since=time.monotonic(),time.process_time()
    if started<=frozen["closed_ns"]:
        raise ValueError("training preceded commitment")
    seed=int(secret.read_text())
    initial=load_core(prior.MODEL).initialize()
    old_catalog=json.loads((prior.CLI/"catalogue.json").read_text())
    practice,answers,source_log=[],[],[]
    with ExitStack() as stack:
        db,catalog=stack.enter_context(app.runtime())
        workers={a:stack.enter_context(SparseStream(prior.MODEL,a)) for a in ("carry","project","trigger-reset")}
        for source,record in enumerate(rows(prior.CLI/"practice.jsonl.gz")):
            if source!=record["world"]:
                raise ValueError("archived source key changed")
            old,_,base,hashes=prior.seed_tree(workers["carry"],record["history"],old_catalog,initial)
            source_log.append(dict(source=source,states=hashes))
            for w in range(source,cfg["worlds"],cfg["sources"]):
                for ordinal,surface in enumerate(cfg["surfaces"]):
                    anchor=(w//cfg["sources"]+source//2+ordinal)%2
                    before=(source+ordinal)%2
                    ctl=deepcopy(base)
                    state={"carry":old,"exchange":old}
                    for turn in range(cfg["old_rounds"]):
                        for category,rule in (("anchor",anchor),("change",before)):
                            q=item(seed,w,surface,category,turn,False)
                            step,choices,packet=prepare(workers["carry"],cfg,db,catalog,seed,w,"old",turn,q,rule,state,category)
                            actual=step["records"]
                            opposite=rule if category=="anchor" else 1-rule
                            swapped=[dict(e,success=label(q,e["result"],opposite)) for e in actual]
                            state["carry"],a=apply(workers["carry"],state["carry"],packet,actual)
                            state["exchange"],b=apply(workers["carry"],state["exchange"],packet,swapped)
                            ctl.feedback(q,choices,packet,actual)
                            practice.append(dict(step,states={"carry":a,"exchange":b}))
                    trunk=state["carry"]
                    state.update(project=trunk,freeze=trunk,**{"trigger-reset":trunk,"switch-reset":initial,"zero":initial})

                    def evaluate(phase,n,category,mode):
                        q=item(seed,w,surface,category,n,True,phase)
                        prediction=forecasts(workers,state,ctl,q,catalog,cfg["arms"])
                        answers.append(dict(world=w,source=source,surface=surface,phase=phase,step=n,
                                            case=category,item=q,convention=mode,plans=prediction))

                    for category,rule in (("anchor",anchor),("change",before)):
                        evaluate("old",0,category,rule)
                    for turn in range(max(cfg["test_steps"])+1):
                        if turn:
                            q=item(seed,w,surface,"change",turn,False,"new")
                            step,choices,packet=prepare(workers["carry"],cfg,db,catalog,seed,w,"new",turn,q,1-before,state,"change")
                            identities={}
                            for arm in ("carry","project","trigger-reset","switch-reset"):
                                state[arm],identities[arm]=apply(workers[RULE[arm]],state[arm],packet,step["records"])
                            ctl.feedback(q,choices,packet,step["records"])
                            practice.append(dict(step,states=identities))
                        if turn in cfg["test_steps"]:
                            evaluate("new",turn,"anchor",anchor)
                            evaluate("new",turn,"change",1-before)
    for name,data in (("experience.jsonl.gz",practice),("forecasts.jsonl.gz",answers),("source.jsonl.gz",source_log)):
        gz_write(out/name,data)
    save(out/"closed.json",{a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"])
                            for a,x in workers.items()})
    names=("experience.jsonl.gz","forecasts.jsonl.gz","source.jsonl.gz","closed.json")
    save(out/"forecast-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-since[0],cpu_s=time.process_time()-since[1],
            streams={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],rss_kib=x.closing["peak_rss_kib"])
                     for a,x in workers.items()},gpu=False,external_models=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","predict"))
    parser.add_argument("out",type=Path)
    parser.add_argument("secret",type=Path)
    args=parser.parse_args()
    (run(args.out,args.secret) if args.phase=="predict" else freeze(args.out,args.secret.read_text().strip()))
