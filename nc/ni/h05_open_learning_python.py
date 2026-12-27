"""Cross CLI/Python test and native-feedback revision with one fixed numerical core."""
import argparse
from copy import deepcopy
import inspect
import json
import math
from pathlib import Path
import resource
import statistics
import sys
import time

import numpy as np

import h05_open_learning_cli as cli
from h05_open_learning_core import FEATURES,STATE_BYTES,load_core
from h05_open_learning_stream import Stream
from ps06_particle_belief import digest,gz_write,rows,save

ROOT = Path(__file__).resolve().parent
REG = ROOT/"PREREG/H05-Open-Learning-Python-Transfer-v1.json"
PARENT = ROOT/"results/h05-open-learning-cli-pilot-v1"
MODULES = dict(math=math,statistics=statistics)
MODULE_FOR = dict(mode="statistics",median="statistics",variance="statistics",central="statistics",
                  gcd="math",lcm="math",comb="math",remainder="math",residual="math")
GOALS = {
    "mode": ("Report the value seen most often.","Find the most frequent observation."),
    "median": ("Give the middle value in sorted order.","Report the sample median."),
    "variance": ("Compute variance of the entire population.","Measure the population spread using squared deviations."),
    "gcd": ("Give the greatest common divisor.","Return the largest integer that divides both arguments."),
    "lcm": ("Give the least common multiple.","Return the smallest positive integer divisible by both."),
    "comb": ("Count unordered selections without replacement.","How many different subsets of the given size are possible?"),
    "remainder": ("Round the quotient to the nearest integer; report the residual.","Return the signed IEEE remainder."),
    "central": ("Choose the reference point in the middle of the ordered sample.","Find the central sample reference."),
    "residual": ("Give the standard residual relative to the divisor.","Report the leftover relative to the divisor.")
}
FIXTURE = {"math":(9,4),"statistics":([4,2,8,10],)}


def config():
    return json.loads(REG.read_text())


def catalogue():
    public = {}
    for name, module in MODULES.items():
        choices = []
        for symbol, obj in inspect.getmembers(module):
            if symbol.startswith("_") or not (inspect.isbuiltin(obj) or inspect.isfunction(obj)) or obj.__module__!=name:
                continue
            try:
                signature = inspect.signature(obj)
                signature.bind(*FIXTURE[name])
            except (TypeError,ValueError):
                continue
            doc = inspect.getdoc(obj) or ""
            paragraph = " ".join(doc.split("\n\n")[0].split())
            text = f"{signature} {paragraph}".encode("ascii","replace").decode()
            choices.append([symbol,text])
        location = getattr(module,"__file__",None)
        public[name]=dict(options=choices,implementation="file" if location else "builtin",
                          module_sha256=digest(Path(location or sys.executable)))
    return public


def item(cfg,world,ident,sweep,validation):
    token = cli.token_hash(ident)%2**32
    rng = np.random.default_rng([cfg["seed"],world,token,sweep,int(validation)])
    if ident in ("mode","median","variance","central"):
        marks = rng.choice(np.arange(1,101),size=6,replace=False).tolist()
        if ident=="mode":
            marks[-2:]=[marks[0],marks[0]]
        args=[marks]
    elif ident in ("remainder","residual"):
        divisor=int(rng.integers(5,13))
        args=[2*divisor-1,divisor]
    elif ident=="comb":
        n=int(rng.integers(6,19))
        args=[n,int(rng.integers(2,n-1))]
    else:
        common=int(rng.integers(2,5))
        a,b=rng.choice(np.arange(2,10),size=2,replace=False).tolist()
        args=[common*a,common*b]
    goal=GOALS[ident][int(validation)%2]
    return dict(task=ident,app=MODULE_FOR[ident],prompt=goal,args=args)


def target(item, convention):
    ident, args = item["task"],item["args"]
    if item["app"]=="statistics":
        v=sorted(args[0])
        half=len(v)//2
        if ident=="central":
            return v[half-1+convention]
        if ident=="mode":
            return max(v,key=v.count)
        if ident=="median":
            return (v[half-1]+v[half])/2
        mean=sum(v)/len(v)
        return sum((x-mean)**2 for x in v)/len(v)
    a,b=args
    if ident=="residual":
        return a-b*(a//b if convention==0 else round(a/b))
    if ident=="remainder":
        return a-b*round(a/b)
    if ident=="comb":
        return math.prod(range(a-b+1,a+1))//math.prod(range(1,b+1))
    divisor=max(x for x in range(1,min(a,b)+1) if a%x==b%x==0)
    return divisor if ident=="gcd" else a*b//divisor


def same(result, expected):
    return type(result) in (int,float) and math.isfinite(result) and math.isclose(
        result,expected,rel_tol=1e-12,abs_tol=1e-12)


def action(item, index, options, convention):
    name=options[index][0]
    func=getattr(MODULES[item["app"]],name)
    try:
        value=func(*item["args"])
        result=dict(value=value,error=None)
    except (TypeError,ValueError,OverflowError,ZeroDivisionError) as error:
        result=dict(value=None,error=type(error).__name__)
    return dict(index=index,name=name,result=result,success=same(result["value"],target(item,convention)))


def inheritance():
    p={n:digest(PARENT/n) for n in ("freeze.json","practice.jsonl.gz","catalogue.json","slow.npz","verified.json","stable-signature.json")}
    stable=json.loads((PARENT/"stable-signature.json").read_text())
    if any(p[k]!=stable[k] for k in p.keys() & stable.keys()):
        raise ValueError("inherited CLI model or evidence changed")
    return p


def freeze_identity():
    paths = (REG, Path(__file__), ROOT/"verify_h05_open_learning_python.py",ROOT/"h05_open_learning_stream.py",
             ROOT/"h05_open_learning_worker.py",cli.CORE,ROOT/"h05_open_learning_cli.py",
             ROOT/"verify_h05_open_learning_cli.py",ROOT/"ps06_particle_belief.py",ROOT/"ps06_particle_belief_core.py",
             cli.G35/"codec.py",cli.G35/"seal.py")
    return dict(sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths},
                parent=inheritance(),catalogue=catalogue(),
                runtime=dict(python=sys.version.split()[0],numpy=np.__version__))


def freeze(out):
    out.mkdir(parents=True)
    save(out/"freeze.json",freeze_identity())
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),locked_ns=time.time_ns()))


def locked(out):
    lock=json.loads((out/"freeze.json").read_text())
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if lock!=freeze_identity() or receipt["sha"]!=digest(out/"freeze.json"):
        raise ValueError("frozen model, native catalogue or source changed")
    return lock,receipt


def inherited_states(worker,record,core,old_catalog):
    control=cli.Controls()
    states={"zero":core.initialize()}
    for arm in ("history","exchange"):
        worker.restore(states["zero"])
        for i,row in enumerate(record[arm]):
            options,packet=cli.positions(row["item"],old_catalog)
            index=row["index"]
            state, _=worker.feedback(cli.numeric_event(packet[index],row["success"]))
            if arm=="history":
                control.feedback(row["item"],options[index],packet[index],row["success"])
                if i==11:
                    states["frozen"]=state
        states[arm]=state
    for arm,value in states.items():
        for name,field in value.items():
            np.testing.assert_array_equal(field,record["states"][arm][name])
    return states,control


def evaluate(worker,cfg,catalog,task,convention,arm,state,control):
    options,packet=cli.positions(task,catalog)
    if state is not None:
        worker.restore(state)
    log=[]
    for _ in range(cfg["attempt_budget"]):
        if state is None:
            score=control.score(arm,task,options,packet)
            score[packet[:len(options),-1]==0]=-32
            proof={}
        else:
            proof=worker.read(packet.ravel())
            score=np.asarray(proof["logits"][:len(options)])
            proof={k:proof[k] for k in ("state_sha256","query_sha256")}
        index=int(np.argmax(score))
        if not packet[index,-1]:
            raise ValueError("model requested an unavailable native function")
        event=action(task,index,options,convention)
        log.append(dict(event,scores=np.asarray(score,np.float32).tolist(),**proof))
        if event["success"]:
            break
        packet[index,-1]=0
    return log


def practice(worker,cfg,catalog,world,ident,phase,sweep,convention,state,controls,*,autonomous=False):
    # Correct and opposite initial convention see the same controlled probe order.
    stimulus = item(cfg,world,ident,sweep+(0 if phase=="old" else 100),False)
    options,packet=cli.positions(stimulus,catalog)
    seed=[cfg["seed"],world,cli.token_hash(ident)%2**32,sweep,int(phase=="new")]
    schedule=np.random.default_rng(seed).permutation(len(options)).tolist()
    worker.restore(state)
    available=packet.copy()
    events=[]
    for index in schedule:
        proof={}
        if autonomous:
            reply=worker.read(available.ravel())
            index=int(np.argmax(reply["logits"][:len(options)]))
            proof={k:reply[k] for k in ("query_sha256", "state_sha256")}
            proof["proposal_state_sha256"]=proof.pop("state_sha256")
        event=action(stimulus,index,options,convention)
        state,identity=worker.feedback(cli.numeric_event(packet[index],event["success"]))
        if controls is not None:
            controls.feedback(stimulus,options[index],packet[index],event["success"])
        events.append(dict(event,state_sha256=identity,**proof))
        available[index,-1]=0
    return state,dict(item=stimulus,phase=phase,sweep=sweep,events=events,convention=convention)


def running(out):
    beginning=time.monotonic(),time.process_time()
    cfg=config()
    freeze,seal=locked(out)
    model=PARENT/"slow.npz"
    core=load_core(model)
    catalog=freeze["catalogue"]
    old_catalog=json.loads((PARENT/"catalogue.json").read_text())
    samples=list(rows(PARENT/"practice.jsonl.gz"))
    if len(samples)!=cfg["worlds"]:
        raise ValueError("CLI world bank changed")
    native,exposures=[],[]
    started=time.time_ns()
    if started<=seal["locked_ns"]:
        raise ValueError("test before preregistration freeze")
    with Stream(model) as worker:
        for world,record in enumerate(samples):
            if record["world"]!=world:
                raise ValueError("world identity changed")
            source,initial_controls=inherited_states(worker,record,core,old_catalog)
            def check(panel,task,convention,arms,states,controls,checkpoint):
                for arm in arms:
                    moves=evaluate(worker,cfg,catalog,task,convention,arm,states.get(arm),controls)
                    native.append(dict(world=world,panel=panel,item=task,convention=convention,
                                       checkpoint=checkpoint,arm=arm,moves=moves))

            for panel,goals in cfg["transfer"].items():
                for ident in goals:
                    task=item(cfg,world,ident,900,True)
                    check(panel,task,0,cfg["transfer_arms"],source,initial_controls,0)

            for t,ident in enumerate(cfg["revision"]):
                old=(world+t)%2
                old_controls=deepcopy(initial_controls)
                trained=source["history"]
                opposite=source["history"]
                for j in range(cfg["training_sweeps"]):
                    trained,lo=practice(worker,cfg,catalog,world,ident,"old",j,old,trained,old_controls)
                    opposite,hi=practice(worker,cfg,catalog,world,ident,"old",j,1-old,opposite,None)
                    exposures.extend([dict(lo,world=world,arm="updated"),dict(hi,world=world,arm="exchange")])
                checkpoint=item(cfg,world,ident,700,True)
                check("preswitch",checkpoint,old,("updated","exchange_frozen","linear","literal","recent","lexical"),
                      dict(updated=trained,exchange_frozen=opposite),old_controls,0)

                current=dict(updated=trained,frozen=trained,zero_updated=source["zero"],
                             exchange_updated=opposite,exchange_frozen=opposite,autonomous=trained)
                controls=deepcopy(old_controls)
                for step in range(max(cfg["checkpoints"])+1):
                    if step:
                        for arm in ("updated","zero_updated","exchange_updated","autonomous"):
                            current[arm],receipt=practice(worker,cfg,catalog,world,ident,"new",step-1,1-old,
                                   current[arm],controls if arm=="updated" else None,autonomous=arm=="autonomous")
                            exposures.append(dict(receipt,world=world,arm=arm))
                    if step in cfg["checkpoints"]:
                        task=item(cfg,world,ident,800+step,True)
                        check("revision",task,1-old,cfg["revision_arms"],current,controls,step)
        policy=worker.opening
    ending=worker.closing
    gz_write(out/"native-actions.jsonl.gz",native)
    gz_write(out/"experience.jsonl.gz",exposures)
    stable=dict(policy=policy,counts=ending["counts"],violations=ending["violations"])
    save(out/"closed.json",stable)
    names=("native-actions.jsonl.gz","experience.jsonl.gz","closed.json")
    save(out/"execution-lock.json",dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names}))
    save(out/"resources.json",dict(wall_s=time.monotonic()-beginning[0],cpu_s=time.process_time()-beginning[1],
                                  worker_compute_ns=ending["compute_ns"],worker_rss_kib=ending["peak_rss_kib"],
                                  peak_host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  wire_sent=worker.sent,wire_received=worker.received,
                                  gpu=False,external_models=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    (freeze if a.phase=="freeze" else running)(a.out)
