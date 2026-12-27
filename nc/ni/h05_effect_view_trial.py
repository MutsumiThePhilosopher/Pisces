"""Test action-state transfer from physically measured update effects across native software."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np

import h05_contrastive_routing_trial as contrast
import h05_effect_view_native as native
import h05_freshness as h
import h05_native_receipt_world as spec
import h05_receipt_alignment as old
from h05_contrastive_routing_core import PAIR_BATCH, EXTRA_WORK_BYTES, load_core
from h05_contrastive_routing_stream import ContrastiveStream
from h05_grounding_protocol import prior
from h05_open_learning_core import FEATURES,SLOTS
from h05_paired_stream import PairedStream
from h05_prompt_routing import key as cue_vector
from h05_read_value_native import digest_bytes, json_line
from ps06_particle_belief import digest,gz_write,rows,save


ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Receipt-View-Invariance-v1.json"
LEARNED = ("effect","crossed","frozen-effect","text-only")
CONTROLS = ("nearest-effect","physical-rule","read-all")


def config():
    return json.loads(REG.read_text())


def identity(source, prior_alignment, study):
    names=("h05_effect_view_native.py","h05_effect_view_trial.py","verify_h05_effect_view_trial.py",
           "h05_contrastive_native.py","h05_contrastive_routing_core.py","h05_contrastive_routing_stream.py",
           "h05_contrastive_routing_trial.py","h05_native_receipt_world.py")
    return dict(files={n:digest(ROOT/n) for n in names},prereg=digest(REG),
                source=contrast.verify_parent(source), prior=contrast.verify_parent(prior_alignment),
                published=contrast.verify_parent(study), source_seed=digest(source/"holdout.seed"),
                versions={n:importlib.metadata.version(n) for n in ("numpy","scipy","fonttools","PyYAML")},
                slow=digest(prior.MODEL))


def freeze(out,source,prior_alignment,study,commitment):
    if len(commitment)!=64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("Missing fresh target commitment")
    out.mkdir(parents=True)
    save(out/"freeze.json",identity(source,prior_alignment,study) | {"commitment":commitment})
    save(out/"freeze-receipt.json",{"digest":digest(out/"freeze.json"),"at_ns":time.time_ns()})


def locked(out,source,prior_alignment,study,seed):
    receipt=json.loads((out/"freeze-receipt.json").read_text())
    if (digest(out/"freeze.json") != receipt["digest"]
            or json.loads((out/"freeze.json").read_text()) != identity(source,prior_alignment,study) | {"commitment":digest(seed)}):
        raise ValueError("Sealed effect-view inputs differ")
    return receipt


def features(view):
    x=np.zeros(32,np.float32)
    x[:7]=[np.sign(view["acquired"]-view["before"]),
           np.sign(view["final"]-view["before"]),
           np.sign(view["at_acquisition"]-view["acquired"]),
           np.sign(view["written"]-view["final"]),
           np.sign(view["at_end"]-view["final"]), int(view["renamed"]),1]
    return x/np.linalg.norm(x)


def batch_frame(pairs,crossed=False):
    order=tuple(reversed(spec.METHODS)) if crossed else spec.METHODS
    matrix=np.zeros((SLOTS,FEATURES+2),np.float32)
    for i,name in enumerate(spec.METHODS):
        matrix[i,:32]=cue_vector(name)
        matrix[i+2,:32]=features(pairs[order[i]])
    matrix[-1,-1]=PAIR_BATCH
    return matrix.ravel()


def fit(worker,state,pairs,crossed=False):
    worker.restore(state)
    new,checksum=worker.feedback_slate(batch_frame(pairs,crossed))
    for field in ("fast","trace"):
        np.testing.assert_array_equal(new[field],state[field])
    return new,checksum


class RecordedEffect:
    """Retain two numeric examples and recent source outcomes inside one 1024-byte budget."""

    def __init__(self, source_table):
        self.buffer=bytearray(1024)
        self.buffer[:512]=source_table.buffer[:512]

    def observe(self,method,receipt):
        i=512+128*spec.METHODS.index(method)
        self.buffer[i:i+128]=features(receipt["effect"]).astype("<f4").tobytes()

    def read(self,arm,receipt):
        view=receipt["effect"]
        if arm == "read-all":
            return True
        if arm == "physical-rule":
            if view["renamed"]:
                return True
            label=spec.METHODS[int(view["acquired"]<view["before"])]
        else:
            slots=np.frombuffer(self.buffer[512:768],dtype="<f4").reshape(2,32)
            scores=slots @ features(view)
            if scores[0] == scores[1]:
                return True
            label=spec.METHODS[int(scores[1]>scores[0])]
        return contrast.source_guess(self,label)


def make_plan(worker,state,control,arm,receipt,software):
    if arm in CONTROLS:
        return control.read(arm,receipt),None
    packet=h.stimuli({"software":software,"method":receipt["raw"]})
    if arm != "text-only":
        packet[-1,:32]=features(receipt["effect"])
    rank=prior.read_policy(worker,state,packet,2)
    return not rank["scores"][0]>rank["scores"][1],rank


def material(seed,root,software,stage,method,changed,style):
    # Same initial file shape and expected final length for both methods within a matched case.
    token=h.token_hash(f"{seed}/{root}/{software}/{stage}/{style}") % 10**10
    return spec.Fixture(software,token,method,bool(changed),style)


def clip(root,source,stage,arm,fixture):
    return dict(root=root,source=source,stage=stage,arm=arm,software=fixture.software,
                method=fixture.method,style=fixture.style, token=fixture.token)


def evaluate(out,scratch,worker,state,control,arm,root,origin,scene,fixture,append):
    ident=clip(root,origin,scene,arm,fixture)
    with native.world(fixture,scratch,lambda op,i:append(dict(ident,op=op,index=i))) as (book,initial,receipt):
        inspect,rank=make_plan(worker,state,control,arm,receipt,fixture.software)
        intent=dict(ident,op="choice",inspect=inspect,rank=rank)
        proof=append(intent)
        current=book.act("fresh_native_view",book.observe) if inspect else initial
        book.act("publish_result",lambda:book.publish(current["reinspect_required"]))
        return dict(ident,decision=intent,proof=proof,receipt=receipt,actions=book.operations,
                    final=book.verify(),cost=dict(book.cost))


def restore_initial(source,prior_alignment,study,standard,batch):
    states,table=old.inherit(source,standard,load_core(prior.MODEL))
    older=defaultdict(dict)
    recent=defaultdict(dict)
    for row in rows(prior_alignment/"alignment.jsonl.gz"):
        older[row["root"],row["software"]][row["method"]]=row["native"]["raw"]
    for row in rows(study/"pairs.jsonl.gz"):
        recent[row["root"],row["software"]][row["method"]]=row["receipt"]["raw"]
    current={}
    for row in rows(study/"updates.jsonl.gz"):
        root,origin,earlier,latest=(row[n] for n in ("root","source","prior","software"))
        stage,digest1=contrast.joint(batch,states[root,origin],older[root,earlier])
        after,digest2=contrast.joint(batch,stage,recent[root,latest])
        if (digest1,digest2) != (row["prior_joint"],row["continued"]):
            raise ValueError("The handed-off numeric action state did not reconstruct")
        current[root,origin]=after
    return current,table


def run(out,source,prior_alignment,study,seedfile):
    cfg=config()
    seal=locked(out,source,prior_alignment,study,seedfile)
    started=time.time_ns()
    seed=int(seedfile.read_text())
    old_seed=int((source/"holdout.seed").read_text())
    scratch=out/"scratch"
    scratch.mkdir()
    supports,states_index,target,retention=[],[],[],[]
    costs=defaultdict(Counter)
    tick=time.monotonic_ns()
    with ExitStack() as stack:
        standard=stack.enter_context(PairedStream(prior.MODEL,"prototype"))
        worker=stack.enter_context(ContrastiveStream(prior.MODEL,"prototype"))
        ledger=stack.enter_context((out/"decisions.jsonl").open("x",encoding="ascii"))

        def append(record):
            string=json_line(record)
            ledger.write(string+"\n")
            ledger.flush()
            return digest_bytes(string.encode())

        base,tables=restore_initial(source,prior_alignment,study,standard,worker)
        for root in range(cfg["roots"]):
            orientation=(h.token_hash(f"{old_seed}/{root//2}/quality")&1) ^ (root%2)
            for origin,_,earlier,new in cfg["source_paths"]:
                old_state=base[root,origin]
                control=RecordedEffect(tables[root,origin])
                observed={}
                for m in spec.METHODS:
                    condition=h.token_hash(f"{seed}/{root}/{earlier}/{m}/calibration")&1
                    case=material(seed,root,earlier,"source-effect",m,condition,"stream")
                    identity=clip(root,origin,"source-effect","shared",case)
                    with native.world(case,scratch,lambda op,i:append(dict(identity,op=op,index=i))) as (book,_,receipt):
                        control.observe(m,receipt)
                        observed[m]=receipt["effect"]
                        supports.append(dict(identity,receipt=receipt,actions=book.operations,cost=dict(book.cost)))
                        costs[earlier+"/source-effect"].update(book.cost)
                effect,p=fit(worker,old_state,observed)
                crossed,c=fit(worker,old_state,observed,True)
                states_index.append(dict(root=root,source=origin,software=new,effect=p,crossed=c))
                state={"effect":effect,"crossed":crossed,"frozen-effect":old_state,"text-only":old_state}
                for m,method in enumerate(spec.METHODS):
                    condition=m==orientation
                    for style in ("descriptor","atomic"):
                        case=material(seed,root,new,"fresh",method,condition,style)
                        for arm in (*LEARNED,*CONTROLS):
                            row=evaluate(out,scratch,worker,state.get(arm),control,arm,root,origin,"target",case,append)
                            target.append(row)
                            costs[f"{new}/{style}/{arm}"].update(row["cost"])
                    case=contrast.specimen(seed,root,earlier,"source-retention",method,condition,"long")
                    for arm,retained in (("prior",old_state),("after",effect)):
                        event=contrast.evaluate(scratch,worker,retained,None,arm,root,origin,"source-retention",case,append)
                        retention.append(event)
                        costs[f"{earlier}/source-retention/{arm}"].update(event["cost"])
    shutil.rmtree(scratch)
    for label,events in (("support",supports),("updates",states_index),("trajectories",target),("retention",retention)):
        gz_write(out/(label+".jsonl.gz"),events)
    names=("support.jsonl.gz","updates.jsonl.gz","trajectories.jsonl.gz","retention.jsonl.gz","decisions.jsonl")
    save(out/"execution-lock.json",dict(started=started,finished=time.time_ns(),freeze=seal["digest"],
                                       files={name:digest(out/name) for name in names}))
    save(out/"resources.json",dict(numeric_state_bytes=1024,receipt_bytes=1024,extra_numeric_work_bytes=EXTRA_WORK_BYTES,
         current_observation_bytes=1,native=costs,model=dict(seal=worker.opening,closing=worker.closing,
         wire_in=worker.sent,wire_out=worker.received), wall_ns=time.monotonic_ns()-tick,gpu=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("prior",type=Path)
    parser.add_argument("study",type=Path)
    parser.add_argument("key",type=Path)
    args=parser.parse_args()
    if args.phase=="freeze":
        freeze(args.out,args.source,args.prior,args.study,args.key.read_text().strip())
    else:
        run(args.out,args.source,args.prior,args.study,args.key)
