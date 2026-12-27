"""Real selective read decisions and reversal under one sealed 1024-byte state format."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import h05_contrastive_routing_trial as contrast
import h05_effect_view_trial as earlier
import h05_freshness as freshness
from h05_contrastive_routing_stream import ContrastiveStream
from h05_grounding_protocol import prior
from h05_paired_stream import PairedStream
from h05_native_receipt_world import Fixture, METHODS
from h05_open_learning_core import FEATURES,SLOTS
from h05_paired_stream import PairedStream
from h05_read_value_native import digest_bytes,json_line
from h05_selective_gate_core import CLEAR,LEARN,READ,THRESHOLD,assess,load_core
from h05_selective_gate_stream import SelectiveStream
from h05_selective_native import scene
from ps06_particle_belief import digest,gz_write,rows,save


ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Selective-Observation-v1.json"
METHODS_NEURAL=("neural","swapped","frozen")
METHODS_TABLE=("nearest-freq","nearest-last")
ALL=(*METHODS_NEURAL,"linear",*METHODS_TABLE,"read-all","reuse-all")
SIMPLE=("linear",*METHODS_TABLE,"read-all","reuse-all")


def config():
    return json.loads(REG.read_text())


def identity(parents):
    names=("h05_selective_gate_core.py","h05_selective_gate_stream.py","h05_selective_gate_worker.py",
           "h05_selective_native.py","h05_selective_observation_trial.py","verify_h05_selective_observation_trial.py",
           "h05_effect_view_native.py","h05_effect_view_trial.py")
    return dict(state_bytes=1024,sources={n:digest(ROOT/n) for n in names},prereg=digest(REG),
                ancestors=[contrast.verify_parent(p) for p in parents],
                source_seed=digest(parents[0]/"holdout.seed"),
                versions={n:importlib.metadata.version(n) for n in ("numpy","fonttools","scipy")},
                jq=subprocess.check_output(["jq","--version"],text=True).strip(),slow=digest(prior.MODEL))


def freeze(out,parents,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("Missing target commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",identity(parents) | {"commitment":commitment})
    save(out/"freeze-receipt.json",{"digest":digest(out/"freeze.json"),"time_ns":time.time_ns()})


def lock(out,parents,seed):
    seal=json.loads((out/"freeze-receipt.json").read_text())
    if (digest(out/"freeze.json")!=seal["digest"]
            or json.loads((out/"freeze.json").read_text())!=identity(parents)|{"commitment":digest(seed)}):
        raise ValueError("Frozen selective trial differs")
    return seal


def input_vector(view):
    before=view["before"]
    centered=np.clip((before-112)/36,-1.5,1.5)
    out=np.zeros(FEATURES,np.float32)
    # The size is a public fact. No software names or regime classes enter the numeric gate.
    out[:7]=[1,centered,np.sign(view["acquired"]-before),np.sign(view["final"]-before),
             np.sign(view["at_acquisition"]-view["acquired"]),np.sign(view["written"]-view["final"]),int(view["renamed"])]
    return out


def packet(view=None,op=READ,label=None):
    rows=np.zeros((SLOTS,FEATURES+2),np.float32)
    if view is not None:
        rows[0,:FEATURES]=input_vector(view)
        rows[0,-1]=1 if op==READ else int(label)
    rows[-1,-2 if op==READ else -1]=op
    return rows.ravel()


def fit(worker,state,view=None,label=None):
    worker.restore(state)
    out,proof=worker.feedback_slate(packet(view,LEARN if view is not None else CLEAR,label))
    for field in ("fast","keys"):
        np.testing.assert_array_equal(state[field],out[field])
    return out,proof


class Linear:
    def __init__(self):
        self.payload=np.zeros((2,32),np.float32)
    def learn(self,view,present):
        self.payload[:]=assess(*self.payload,input_vector(view)[:32],present)
    def score(self,view):
        return float(self.payload[0]@input_vector(view)[:32])


class Table:
    """One fixed 1024-byte array of size, counts and last observed outcome."""
    def __init__(self):
        self.cells=np.zeros((64,4),np.int32)
    def learn(self,view,changed):
        size=view["before"]
        found=np.flatnonzero(self.cells[:,0]==size)
        if len(found):
            i=int(found[0])
        else:
            open_slot=np.flatnonzero(self.cells[:,0]==0)
            i=int(open_slot[0]) if len(open_slot) else int(np.argmin(self.cells[:,1]))
            self.cells[i]=[size,0,0,0]
        self.cells[i,1]+=1
        self.cells[i,2]+=int(changed)
        self.cells[i,3]=int(changed)
    def call(self,view,arm):
        valid=self.cells[self.cells[:,1]>0]
        if not len(valid):
            return True
        closest=valid[np.argmin(np.abs(valid[:,0]-view["before"]))]
        return (closest[2]/closest[1] >= 1/(1+np.exp(-THRESHOLD))) if arm=="nearest-freq" else bool(closest[3])


def score(worker,state,arm,lin,table,view):
    if arm in METHODS_NEURAL:
        worker.restore(state)
        read=worker.read(packet(view))
        logit=read["logits"][0]
        return logit>=THRESHOLD,{"score":logit,"state":read["state_sha256"],"query":read["query_sha256"]}
    if arm=="linear":
        value=lin.score(view)
        return value>=THRESHOLD,{"score":value}
    if arm in METHODS_TABLE:
        return bool(table.call(view,arm)),None
    return arm=="read-all",None


def object_for(seed, root, software, stage, visit, size, condition):
    token=freshness.token_hash(f"{seed}/{root}/{software}/{stage}/{visit}/{size}")%10**10
    return Fixture(software,token,METHODS[visit%2],bool(condition),"atomic")


def schedule(levels,orientation,invert):
    # Both middle twins have the same observable file size but opposite true effects.
    settings=[(levels[0], not orientation), (levels[1],False),(levels[1],True),(levels[2],orientation)]
    return [(size,bool(hit)^invert) for size,hit in settings]


def evaluate(scratch,ident,case,worker,state,arm,lin,table,append,learn=False):
    with scene(case,ident["size"],scratch,lambda op,i:append(dict(ident,op=op,index=i))) as (book,start,receipt):
        glimpse=receipt["effect"]
        read,rank=(True,None) if learn else score(worker,state,arm,lin,table,glimpse)
        decision=dict(ident,op="choice",inspect=read,rank=rank)
        proof=append(decision)
        if read:
            seen=book.act("fresh_policy",book.observe)
        else:
            seen=start
        book.act("publish",lambda:book.publish(seen["reinspect_required"]))
        physical=book.verify()
        output=dict(ident,decision=decision,proof=proof,receipt=receipt,old=start,seen=seen,actions=book.operations,
                    final=physical,cost=dict(book.cost))
    return output


def run(out,parents,key):
    seal=lock(out,parents,key)
    now=time.time_ns()
    cfg=config()
    seed=int(key.read_text())
    inherited_seed=int((parents[0]/"holdout.seed").read_text())
    scratch=out/"scratch"
    scratch.mkdir()
    supports,evals,restore=[] ,[],[]
    costs=defaultdict(Counter)
    with ExitStack() as stack:
        worker=stack.enter_context(SelectiveStream(prior.MODEL,"prototype"))
        previous=stack.enter_context(ContrastiveStream(prior.MODEL,"prototype"))
        standard=stack.enter_context(PairedStream(prior.MODEL,"prototype"))
        ledger=stack.enter_context((out/"decisions.jsonl").open("x",encoding="ascii"))
        def append(row):
            line=json_line(row)
            ledger.write(line+"\n")
            ledger.flush()
            return digest_bytes(line.encode())
        # Replay the exact action state through the prior contrastive mechanism; the effect gate never modifies its keys or fast rows.
        start,_=earlier.restore_initial(parents[0],parents[1],parents[2],standard,previous)
        inherited_pairs={(r["root"],r["source"],r["method"]):r["receipt"]["effect"]
                         for r in rows(parents[3]/"support.jsonl.gz")}
        proofs={(r["root"],r["source"]):r["effect"] for r in rows(parents[3]/"updates.jsonl.gz")}
        for root in range(cfg["roots"]):
            orientation=bool((freshness.token_hash(f"{seed}/{root//2}/direction")&1)^(root%2))
            action_orientation=(freshness.token_hash(f"{inherited_seed}/{root//2}/quality")&1)^(root%2)
            for origin,_,_,source,target in cfg["paths"]:
                inherited={m:inherited_pairs[root,origin,m] for m in METHODS}
                state,digest0=earlier.fit(previous,start[root,origin],inherited)
                if digest0 != proofs[root,origin]:
                    raise ValueError("The inherited multimodal action core differed")
                ready,reset=fit(worker,state)
                states=dict.fromkeys(METHODS_NEURAL,ready)
                lin=Linear()
                table=Table()
                init=dict(root=root,source=origin,software=target,reset=reset)
                for visit in range(cfg["support_rounds"]):
                    cases=schedule((76,112,148),orientation,False)
                    shift=(root+visit)%len(cases)
                    ordered=cases[shift:]+cases[:shift]
                    for i,(size,condition) in enumerate(ordered):
                        for arm,changed in (("neural",condition),("swapped",not condition)):
                            ident=dict(root=root,source=origin,software=source,stage="source-training",
                                       visit=4*visit+i,size=size,arm=arm)
                            case=object_for(seed,root,source,ident["stage"],ident["visit"],size,changed)
                            row=evaluate(scratch,ident,case,worker,None,arm,lin,table,append,learn=True)
                            visible=row["receipt"]["effect"]
                            hit=row["seen"]["reinspect_required"] != row["old"]["reinspect_required"]
                            states[arm],row["update"]=fit(worker,states[arm],visible,hit)
                            if arm=="neural":
                                lin.learn(visible,hit)
                                table.learn(visible,hit)
                            supports.append(row)
                            costs[source+"/source-training"].update(row["cost"])
                states["frozen"]=ready
                init["trained"]=dict(neural=proof_of(states["neural"]),swapped=proof_of(states["swapped"]))
                restore.append(init)

                def panel(stage,depth,invert,arms):
                    cases=schedule((88,112,136),orientation,invert)
                    for i,(size,changed) in enumerate(cases):
                        case=object_for(seed,root,target,stage,4*depth+i,size,changed)
                        for arm in arms:
                            ident=dict(root=root,source=origin,software=target,stage=stage,
                                       visit=4*depth+i,size=size,arm=arm)
                            row=evaluate(scratch,ident,case,worker,states.get(arm),arm,lin,table,append)
                            evals.append(row)
                            costs[f"{target}/{stage}/{arm}"].update(row["cost"])

                panel("target",0,False,ALL)
                # Readout retention, not ordinary action-learning retention: the old fast and key arrays are identical.
                for j,m in enumerate(METHODS):
                    case=freshness.event(seed,root,origin,origin,"selective-source-retention",0,m,j==action_orientation)
                    for arm,retained in (("old",state),("gate",states["neural"])):
                        envelope=dict(case[2],arm=arm)
                        row,elapsed=freshness.evaluate(case,scratch,worker,retained,None,"correct",
                                                       lambda event:append(dict(envelope,data=event)))
                        restore.append(dict(row,retention=arm))
                        costs[f"{origin}/retention/{arm}"].update(elapsed)
                # The old weights are frozen across the later reversal, unlike the initial no-feedback control.
                states["frozen"]=states["neural"]
                schedule_depth=cfg["reversal_reports"]
                for depth in range(max(schedule_depth)+1):
                    if depth in schedule_depth:
                        panel("reversal",depth,True,("neural","frozen","linear","nearest-last","read-all"))
                    if depth==max(schedule_depth):
                        continue
                    for i,(size,condition) in enumerate(schedule((88,112,136),orientation,True)):
                        case=object_for(seed,root,target,"rev-observation",4*depth+i,size,condition)
                        ident=dict(root=root,source=origin,software=target,stage="rev-observation",
                                   visit=4*depth+i,size=size,arm="neural")
                        row=evaluate(scratch,ident,case,worker,None,"neural",lin,table,append,learn=True)
                        view=row["receipt"]["effect"]
                        hit=row["seen"]["reinspect_required"] != row["old"]["reinspect_required"]
                        states["neural"],row["update"]=fit(worker,states["neural"],view,hit)
                        lin.learn(view,hit)
                        table.learn(view,hit)
                        supports.append(row)
                        costs[target+"/reversal-calibration"].update(row["cost"])
    shutil.rmtree(scratch)
    for name,val in (("support",supports),("actions",evals),("retention",restore)):
        gz_write(out/(name+".jsonl.gz"),val)
    files=("support.jsonl.gz","actions.jsonl.gz","retention.jsonl.gz","decisions.jsonl")
    save(out/"execution-lock.json",dict(start=now,end=time.time_ns(),freeze=seal["digest"],files={n:digest(out/n) for n in files}))
    save(out/"resources.json",dict(native=costs,model=worker.opening,closed=worker.closing,wire_out=worker.sent,wire_in=worker.received,
         persistent_bytes=1024,working_extra_bytes=3584,shared_prior_observation_bytes=1,gpu=False))


def proof_of(state):
    from verify_h05_open_learning_python import checkpoint
    return checkpoint(state)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("parents",nargs=4,type=Path)
    parser.add_argument("seed",type=Path)
    cmd=parser.parse_args()
    if cmd.mode=="freeze":
        freeze(cmd.out,cmd.parents,cmd.seed.read_text().strip())
    else:
        run(cmd.out,cmd.parents,cmd.seed)
