"""Compare relative and older feedback rules on novel native text workflows."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_open_learning_cli as cli
from h05_open_learning_core import FEATURES,SLOTS,WIDTH,load_core
from h05_relative_feedback_stream import RelativeStream
import h05_relative_native as app
from ps06_particle_belief import digest,gz_write,rows,save

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Relative-Feedback-v1.json"
CLI=ROOT/"results/h05-open-learning-cli-pilot-v1"
PARENT=ROOT/"results/h05-open-learning-rank-attribution-v1"
MODEL=CLI/"slow.npz"


def cfg():
    return json.loads(REG.read_text())


def signature():
    prior={}
    for basis,requested in ((CLI,("slow.npz","practice.jsonl.gz","catalogue.json")),
                            (PARENT,("freeze.json","verified.json"))):
        stable=json.loads((basis/"stable-signature.json").read_text())
        prior[basis.name]={n:digest(basis/n) for n in requested}
        if any(stable[n]!=h for n,h in prior[basis.name].items()):
            raise ValueError("inherited public evidence changed")
    names=("h05_relative_feedback.py","h05_relative_feedback_core.py","h05_relative_feedback_worker.py",
           "h05_relative_feedback_stream.py","h05_relative_native.py","verify_h05_relative_feedback.py",
           "h05_open_learning_cli.py","h05_open_learning_core.py","h05_open_learning_worker.py",
           "h05_open_learning_stream.py","ps06_particle_belief.py","ps06_particle_belief_core.py")
    paths=(REG,*(ROOT/n for n in names),cli.G35/"seal.py",cli.G35/"codec.py")
    with app.runtime() as (_,catalog):
        return dict(prior=prior,catalogue=catalog,hashes={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths})


def freeze(out,commitment):
    if len(commitment)!=64 or not set(commitment)<=set("0123456789abcdef"):
        raise ValueError("invalid seed commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",signature() | {"commitment":commitment})
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),closed_ns=time.time_ns()))


def locked(out,seed_file):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if digest(out/"freeze.json")!=receipt["sha"] or json.loads((out/"freeze.json").read_text())!=(
            signature() | {"commitment":digest(seed_file)}):
        raise ValueError("frozen experiment identity changed")
    return receipt


def order(values):
    return sorted(range(len(values)),key=lambda i:(-float(values[i]),i))


def observed_slate(packet,events):
    table=np.zeros((SLOTS,FEATURES+2),np.float32)
    for row,event in zip(table,events):
        row[:]=packet[event["index"]]
        row[-1]=2 if event["success"] else 1
    return table.ravel()


class Simpler:
    def __init__(self):
        self.heuristics=cli.Controls()
        self.fast=np.zeros(FEATURES,np.float32)
        self.trace=self.fast.copy()

    def feedback(self,item,choices,packet,events):
        for e in events:
            i=e["index"]
            self.heuristics.feedback(item,choices[i],packet[i],e["success"])
        good=[packet[e["index"],:FEATURES] for e in events if e["success"]]
        bad=[packet[e["index"],:FEATURES] for e in events if not e["success"]]
        self.fast*=.996
        self.trace*=.97
        if good and bad:
            d=np.mean(good,axis=0)-np.mean(bad,axis=0)
            d=d/max(np.float32(.04),np.linalg.norm(d))
            self.trace+=d**2
            margin=np.clip(self.fast@d/.996,-12,12)
            self.fast+=.43/(1+np.exp(margin))*d/np.sqrt(.08+self.trace)
            np.clip(self.fast,-2,2,out=self.fast)

    def score(self,arm,item,choices,packet):
        size=len(choices)
        if arm=="linear":
            return (packet[:size,:FEATURES]@self.fast).astype(np.float32).tolist()
        return self.heuristics.score(arm,item,choices,packet).astype(np.float32).tolist()


def seed_tree(worker,records,catalog,initial):
    n=4
    state=initial
    control=Simpler()
    worker.restore(initial)
    trace=[]
    for i in range(0,len(records),n):
        group=records[i:i+n]
        item=group[0]["item"]
        choices,packet=cli.positions(item,catalog)
        if any(row["item"]!=item or choices[row["index"]][0]!=row["flag"] for row in group):
            raise ValueError("inherited CLI slate changed")
        state,h=worker.feedback_slate(observed_slate(packet,group))
        trace.append(h)
        control.feedback(item,choices,packet,group)
        if i==8:
            early=state
    return state,early,control,trace


def read_policy(worker,state,packet,size,with_prior=False):
    q=packet.copy()
    if not with_prior:
        q[:,-2]=0
    worker.restore(state)
    ret=worker.read(q.ravel())
    logits=ret["logits"][:size]
    return dict(scores=logits,order=order(logits),state=ret["state_sha256"],query=ret["query_sha256"])


def acquisition(db,workers,states,controls,catalog,item,convention,arms):
    choices,packet=cli.positions(item,catalog)
    probe=read_policy(workers["relative"],states[arms[0]],packet,len(choices))
    records=[app.execute(db,item,choices[i],i,convention) for i in probe["order"]]
    mapping={}
    for arm in arms:
        worker=workers["pointwise" if arm=="pointwise" else "relative"]
        worker.restore(states[arm])
        states[arm],mapping[arm]=worker.feedback_slate(observed_slate(packet,records))
    if controls is not None:
        controls.feedback(item,choices,packet,records)
    return dict(item=item,convention=convention,probe=probe,records=records,states=mapping)


def plans(workers,states,controls,item,catalog,arms):
    choices,packet=cli.positions(item,catalog)
    final={}
    for arm in arms:
        origin="relative" if arm=="relative-prior" else arm
        if origin in states:
            policy=workers["pointwise" if arm=="pointwise" else "relative"]
            final[arm]=read_policy(policy,states[origin],packet,len(choices),arm=="relative-prior")
        else:
            values=controls.score(arm,item,choices,packet)
            final[arm]=dict(scores=values,order=order(values))
    return final


def run(out,seed_file):
    stopwatch=time.monotonic(),time.process_time()
    receipt=locked(out,seed_file)
    started=time.time_ns()
    if started<=receipt["closed_ns"]:
        raise ValueError("native experience before source freeze")
    config=cfg()
    seed=int(seed_file.read_text())
    initial=load_core(MODEL).initialize()
    old_cat=json.loads((CLI/"catalogue.json").read_text())
    old=list(rows(CLI/"practice.jsonl.gz"))
    logs,forecast,transcripts=[],[],[]
    with ExitStack() as stack:
        db,catalog=stack.enter_context(app.runtime())
        workers={arm:stack.enter_context(RelativeStream(MODEL,arm)) for arm in ("relative","pointwise")}
        for i,item in enumerate(old):
            if i!=item["world"] or i>=config["sources"]:
                raise ValueError("CLI source roster changed")
            states={"zero":initial}
            states["relative"],states["frozen"],control,h=seed_tree(workers["relative"],item["history"],old_cat,initial)
            states["exchange"],_,_,x=seed_tree(workers["relative"],item["exchange"],old_cat,initial)
            states["pointwise"],_,_,p=seed_tree(workers["pointwise"],item["history"],old_cat,initial)
            transcripts.append(dict(source=i,relative=h,exchange=x,pointwise=p))
            for w in range(i,config["worlds"],config["sources"]):
                for surface,tasks in config["transfer"].items():
                    for goal in tasks:
                        test=app.fixture(seed,w,goal,901,True)
                        treatment=plans(workers,states,control,test,catalog,config["arms_transfer"])
                        forecast.append(dict(source=i,world=w,surface=surface,stage="transfer",step=0,
                                             item=test,convention=0,plans=treatment))
                for offset,goal in enumerate(config["revision"]):
                    live=dict(states)
                    live["exchange"]=states["relative"]
                    curr_control=deepcopy(control)
                    old_convention=(w+i//2+offset)%2
                    for step in range(config["old_rounds"]):
                        test=app.fixture(seed,w,goal,step,False)
                        actual=acquisition(db,workers,live,curr_control,catalog,test,old_convention,("relative","pointwise"))
                        other=acquisition(db,workers,live,None,catalog,test,1-old_convention,("exchange",))
                        for altered,label in ((actual,"old"),(other,"opposite")):
                            logs.append(dict(world=w,step=step,phase=label,**altered))
                    def test_at(stage,step,convention):
                        fixture=app.fixture(seed,w,goal,900+(100 if stage=="revision" else 0)+step,True)
                        treatment=plans(workers,live,curr_control,fixture,catalog,config["arms_revision"])
                        forecast.append(dict(source=i,world=w,surface=fixture["app"],stage=stage,step=step,
                                             item=fixture,convention=convention,plans=treatment))
                    live["frozen"]=live["relative"]
                    live["reset"]=initial
                    test_at("old",0,old_convention)
                    for step in range(max(config["checkpoints"])+1):
                        if step:
                            task=app.fixture(seed,w,goal,100+step,False)
                            result=acquisition(db,workers,live,curr_control,catalog,task,1-old_convention,
                                               ("relative","pointwise","reset"))
                            logs.append(dict(world=w,step=step,phase="new",**result))
                        if step in config["checkpoints"]:
                            test_at("revision",step,1-old_convention)
    closed={a:dict(policy=x.opening,counts=x.closing["counts"],violations=x.closing["violations"]) for a,x in workers.items()}
    names=("experience.jsonl.gz","forecasts.jsonl.gz","cli-receipts.jsonl.gz")
    for name,data in zip(names,(logs,forecast,transcripts),strict=True):
        gz_write(out/name,data)
    save(out/"closed.json",closed)
    names=(*names,"closed.json")
    save(out/"forecast-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-stopwatch[0],cpu_s=time.process_time()-stopwatch[1],
         streams={a:dict(sent=x.sent,received=x.received,compute_ns=x.closing["compute_ns"],rss_kib=x.closing["peak_rss_kib"])
                  for a,x in workers.items()},gpu=False,external_models=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","predict"))
    p.add_argument("out",type=Path)
    p.add_argument("secret",type=Path)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.out,a.secret.read_text().strip())
    else:
        run(a.out,a.secret)
