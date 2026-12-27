"""Paired contrastive routing on new native software with explicit continuity checks."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import h05_freshness as h
import h05_native_receipt_world as native
import h05_receipt_alignment as old
import h05_contrastive_native as fresh
from h05_contrastive_routing_core import EXTRA_WORK_BYTES, PAIR_BATCH, load_core as contrastive
from h05_contrastive_routing_stream import ContrastiveStream
from h05_grounding_protocol import prior
from h05_open_learning_core import FEATURES,SLOTS
from h05_paired_core import load_core as previous_core
from h05_paired_stream import PairedStream
from h05_prompt_routing import key as cue_vector
from h05_read_value_native import digest_bytes,json_line
from ps06_particle_belief import digest,gz_write,rows,save


ROOT = Path(__file__).resolve().parent
REG = ROOT/"PREREG/H05-Receipt-Contrastive-Routing-v1.json"
NUMERIC = ("joint","centroid","frozen","crossed","continued","prior","after")
SIMPLE = ("literal","native-rule","read-all","default-loader")


def config():
    return json.loads(REG.read_text())


def verify_parent(folder):
    stable = json.loads((folder/"stable-signature.json").read_text())
    if any(digest(folder/name) != v for name,v in stable.items()):
        raise ValueError("Inherited receipt or experience archive changed")
    return stable


def identity(source,previous):
    names = ("h05_contrastive_routing_core.py","h05_contrastive_routing_worker.py","h05_contrastive_routing_stream.py",
             "h05_contrastive_native.py","h05_contrastive_routing_trial.py","verify_h05_contrastive_routing_trial.py",
             "h05_native_receipt_world.py","h05_paired_core.py","h05_receipt_alignment.py","h05_freshness.py")
    return dict(sources={n:digest(ROOT/n) for n in names},prereg=digest(REG),slow=digest(prior.MODEL),
                versions={n:importlib.metadata.version(n) for n in ("numpy","scipy","PyYAML","pandas")},
                pandoc=subprocess.check_output(["pandoc","--version"],text=True).splitlines()[0],
                tar=digest(Path("/usr/bin/tar")), source=verify_parent(source),previous=verify_parent(previous),
                source_seed=digest(source/"holdout.seed"), prior_seed=digest(previous/"holdout.seed"))


def freeze(out,source,previous,commitment):
    if len(commitment) != 64 or set(commitment)-set("0123456789abcdef"):
        raise ValueError("A frozen fresh holdout is required")
    out.mkdir(parents=True)
    save(out/"freeze.json",identity(source,previous) | {"commitment":commitment})
    save(out/"freeze-receipt.json",{"digest":digest(out/"freeze.json"),"time_ns":time.time_ns()})


def locked(out,source,previous,seed):
    seal=json.loads((out/"freeze-receipt.json").read_text())
    if (digest(out/"freeze.json") != seal["digest"]
            or json.loads((out/"freeze.json").read_text()) != identity(source,previous) | {"commitment":digest(seed)}):
        raise ValueError("Committed route trial settings changed")
    return seal


def packet(pairs, crossed=False):
    anchors = native.METHODS
    order = tuple(reversed(anchors)) if crossed else anchors
    numerical = np.zeros((SLOTS,FEATURES+2),np.float32)
    for i,name in enumerate(anchors):
        numerical[i,:32] = cue_vector(name)
        numerical[i+2,:32] = cue_vector(pairs[order[i]])
    numerical[-1,-1] = PAIR_BATCH
    return numerical.ravel()


def joint(worker,state,pairs,crossed=False):
    worker.restore(state)
    after,proof = worker.feedback_slate(packet(pairs,crossed))
    for k in ("trace","fast"):
        np.testing.assert_array_equal(after[k],state[k])
    return after,proof


def program_method(receipt):
    words=receipt["raw"].split()
    if receipt["kind"] == "native-open-flags":
        return native.METHODS[int(not int(words[words.index("flags")+1]) & os.O_APPEND)]
    return old.native_method(receipt)


def source_guess(table,method):
    last = None
    for i in range(0,512,16):
        cell = table.buffer[i:i+16].split()
        if cell and cell[0].decode("ascii") == method:
            last = int(cell[1])
    return bool(last) if last is not None else True


def plan(worker,state,table,arm,receipt,software):
    if arm in NUMERIC:
        rank = prior.read_policy(worker,state,h.stimuli({"software":software,"method":receipt["raw"]}),2)
        return not rank["scores"][0] > rank["scores"][1],rank
    if arm == "native-rule":
        return source_guess(table,program_method(receipt)),None
    if arm == "literal":
        return table.guess("literal",receipt),None
    return arm == "read-all",None


def specimen(seed,root,software,phase,method,changed,style):
    salt=h.token_hash(f"{seed}/{root}/{software}/{phase}/{method}/{style}") % 10**10
    return native.Fixture(software,salt,method,changed,style)


def tag(root,source,phase,arm,fixture):
    return old.refs(root,source,fixture.software,phase,arm,fixture)


def evaluate(out,worker,state,table,arm,root,source,phase,fixture,append):
    ident=tag(root,source,phase,arm,fixture)
    with fresh.world(fixture,out,lambda op,i:append(dict(ident,op=op,index=i))) as (book,initial,receipt):
        inspect,rank=plan(worker,state,table,arm,receipt,fixture.software)
        choose=dict(ident,op="choice",inspect=inspect,rank=rank)
        proof=append(choose)
        current=book.act("fresh_native_view",book.observe) if inspect else initial
        if arm == "default-loader":
            book.act("publish_result",lambda:book.publish(False,builtin=True))
        else:
            old.publish(book,current["reinspect_required"])
        return dict(ident,choice=choose,proof=proof,receipt=receipt,actions=book.operations,
                    score=book.verify(),cost=dict(book.cost))


def run(out,source,previous,seedfile):
    seal=locked(out,source,previous,seedfile)
    t0=time.time_ns()
    seed=int(seedfile.read_text())
    source_seed=int((source/"holdout.seed").read_text())
    old_seed=int((previous/"holdout.seed").read_text())
    older={(r["root"],r["software"],r["method"]):r for r in rows(previous/"alignment.jsonl.gz")}
    supports, updates, trials, retention=[],[],[],[]
    scratch=out/"scratch"
    scratch.mkdir()
    wire=defaultdict(Counter)
    network_start=time.monotonic_ns()
    with ExitStack() as stack:
        standard=stack.enter_context(PairedStream(prior.MODEL,"prototype"))
        batch=stack.enter_context(ContrastiveStream(prior.MODEL,"prototype"))
        ledger=stack.enter_context((out/"decisions.jsonl").open("x",encoding="ascii"))
        def append(event):
            line=json_line(event)
            ledger.write(line+"\n")
            ledger.flush()
            return digest_bytes(line.encode())
        inherited,tables=old.inherit(source,standard,previous_core(prior.MODEL))
        for root in range(config()["roots"]):
            orientation=(h.token_hash(f"{source_seed}/{root//2}/quality") & 1) ^ (root % 2)
            for origin,known,new in config()["software"]:
                base=inherited[root,origin]
                table=tables[root,origin]
                pairs={m:older[root,known,m]["native"]["raw"] for m in native.METHODS}
                before,old_proof=joint(batch,base,pairs)
                mean=base
                for m in native.METHODS:
                    mean,proof=old.bind(standard,mean,m,pairs[m])
                    if proof != older[root,known,m]["aligned"]:
                        raise ValueError("Existing centroid calibration did not reconstruct")
                entry=dict(root=root,source=origin,prior=known,software=new,prior_joint=old_proof)
                for arm,state in (("joint",before),("centroid",mean),("frozen",base)):
                    for m in native.METHODS:
                        changed=native.METHODS.index(m)==orientation
                        for style in ("long","short"):
                            fixture=old.fixture(old_seed,root,known,"evaluation",m,0,changed,style)
                            row=evaluate(scratch,batch,state,table,arm,root,origin,"known-mechanism",fixture,append)
                            trials.append(row)
                            wire[f"{known}/known-mechanism/{arm}"].update(row["cost"])

                fresh_pairs={}
                for m in native.METHODS:
                    changed=bool(h.token_hash(f"{seed}/{root}/{new}/{m}/support") & 1)
                    fixture=specimen(seed,root,new,"pair",m,changed,"long")
                    info=tag(root,origin,"pair","shared",fixture)
                    with fresh.world(fixture,scratch,lambda op,i:append(dict(info,op=op,index=i))) as (book,_,receipt):
                        fresh_pairs[m]=receipt["raw"]
                        table.add(receipt["raw"],m)
                        supports.append(dict(info,receipt=receipt,actions=book.operations,cost=dict(book.cost)))
                        wire[f"{new}/pairs"].update(book.cost)
                one,entry["joint"]=joint(batch,base,fresh_pairs)
                crossed,entry["crossed"]=joint(batch,base,fresh_pairs,True)
                continuing,entry["continued"]=joint(batch,before,fresh_pairs)
                mean_fresh=base
                for m in native.METHODS:
                    mean_fresh,entry[f"centroid-{m}"]=old.bind(standard,mean_fresh,m,fresh_pairs[m])
                updates.append(entry)
                plans=(("joint",one),("centroid",mean_fresh),("frozen",base),("crossed",crossed),
                       ("literal",None),("native-rule",None),("read-all",None),("continued",continuing))
                if new == "pandoc":
                    plans=(*plans,("default-loader",None))
                for m in native.METHODS:
                    changed=native.METHODS.index(m)==orientation
                    for style in ("long","short"):
                        test=specimen(seed,root,new,"fresh",m,changed,style)
                        for arm,state in plans:
                            row=evaluate(scratch,batch,state,table,arm,root,origin,"fresh-target",test,append)
                            trials.append(row)
                            wire[f"{new}/fresh-target/{arm}"].update(row["cost"])
                    prior_case=specimen(seed,root,known,"after-other-site",m,changed,"long")
                    for arm,state in (("prior",before),("after",continuing)):
                        row=evaluate(scratch,batch,state,table,arm,root,origin,"first-site-retention",prior_case,append)
                        trials.append(row)
                        wire[f"{known}/first-site-retention/{arm}"].update(row["cost"])
                    original=h.event(seed,root,origin,origin,"contrastive-source-retention",0,m,changed)
                    for arm,state in (("prior",base),("after",continuing)):
                        envelope=dict(original[2],arm=arm)
                        ans,elapsed=h.evaluate(original,scratch,batch,state,None,"correct",
                                               lambda event:append(dict(envelope,data=event)))
                        retention.append(dict(ans,intervention=arm))
                        wire[f"{origin}/source-retention/{arm}"].update(ans["logical_io"])
                        wire[f"{origin}/source-retention/{arm}"].update(elapsed)
    shutil.rmtree(scratch)
    for name,data in (("pairs",supports),("updates",updates),("trajectories",trials),("retention",retention)):
        gz_write(out/(name+".jsonl.gz"),data)
    names=("decisions.jsonl","pairs.jsonl.gz","updates.jsonl.gz","trajectories.jsonl.gz","retention.jsonl.gz")
    save(out/"trajectory-lock.json", dict(start_ns=t0,end_ns=time.time_ns(),freeze=seal["digest"],
                                         files={n:digest(out/n) for n in names}))
    def meter(w):
        return dict(seal=w.opening,closing=w.closing,sent=w.sent,received=w.received)
    save(out/"resources.json", dict(persistent_numeric=1024,persistent_receipts=1024,additional_numeric_work=EXTRA_WORK_BYTES,
         current_observation_bytes=1,native=wire,standard=meter(standard),batch=meter(batch),
         wall_ns=time.monotonic_ns()-network_start,gpu=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","run"))
    cli.add_argument("out",type=Path)
    cli.add_argument("source",type=Path)
    cli.add_argument("previous",type=Path)
    cli.add_argument("material",type=Path)
    args=cli.parse_args()
    if args.phase == "freeze":
        freeze(args.out,args.source,args.previous,args.material.read_text().strip())
    else:
        run(args.out,args.source,args.previous,args.material)
