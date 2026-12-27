"""Independent replay and causal scoring for observed file-effect views."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

import h05_contrastive_routing_trial as contrast
import h05_effect_view_trial as study
import h05_freshness as h
import h05_native_receipt_world as native
import h05_receipt_alignment as old
from h05_contrastive_routing_core import load_core
from h05_grounding_protocol import prior
from h05_open_learning_core import FEATURES
from h05_prompt_routing import key as cue_vector
from h05_prompt_routing_core import BANK
from ps06_particle_belief import digest,rows,save
from verify_h05_open_learning_python import checkpoint
from verify_h05_receipt_alignment import index,replay
from verify_h05_single_class import interval


METRICS=("complete","inspections","actions","file_metadata","logical_read_bytes","logical_write_bytes")


def numerics(source, prior_alignment, earlier, model):
    states,tables=replay(source,model)
    prior_pairs=defaultdict(dict)
    current_pairs=defaultdict(dict)
    for item in rows(prior_alignment/"alignment.jsonl.gz"):
        prior_pairs[item["root"],item["software"]][item["method"]]=item["native"]["raw"]
    for item in rows(earlier/"pairs.jsonl.gz"):
        current_pairs[item["root"],item["software"]][item["method"]]=item["receipt"]["raw"]
    out={}
    for r in rows(earlier/"updates.jsonl.gz"):
        root,origin=r["root"],r["source"]
        first=model.feedback(states[root,origin],contrast.packet(prior_pairs[root,r["prior"]]))
        again=model.feedback(first,contrast.packet(current_pairs[root,r["software"]]))
        if (checkpoint(first),checkpoint(again)) != (r["prior_joint"],r["continued"]):
            raise ValueError("The archived action state changed")
        out[root,origin]=again
    return out,tables


def transaction(model,state,views,expected,crossed):
    packet=study.batch_frame(views,crossed)
    changed=model.feedback(state,packet)
    if checkpoint(changed)!=expected:
        raise ValueError("Sealed numeric effect binding differed")
    np.testing.assert_array_equal(state["fast"],changed["fast"])
    np.testing.assert_array_equal(state["trace"],changed["trace"])
    anchors=np.asarray([cue_vector(name) for name in native.METHODS])
    intended = np.argmax(state["keys"] @ anchors.T, axis=0)
    if not np.array_equal(np.argmax(changed["keys"] @ anchors.T,axis=0),intended):
        raise ValueError("A preserved anchor changed slot")
    assigned=tuple(reversed(native.METHODS)) if crossed else native.METHODS
    cues=np.asarray([study.features(views[n]) for n in assigned])
    if checkpoint(changed) != checkpoint(state):
        if not np.array_equal(np.argmax(changed["keys"] @ cues.T,axis=0),intended):
            raise ValueError("An accepted effect projection did not keep its paired preference")
    return changed


def ledger_ok(receipt,ledger,ident,decision=None):
    order=[]
    for i,action in enumerate(receipt["actions"]):
        j,row=ledger.pop(action["proof"])
        if row != dict(ident,op=action["op"],index=i) or action["index"] != i:
            raise ValueError("A native call differs from the prospective record")
        order.append(j)
    if sorted(order) != order or len(order)<2:
        raise ValueError("Unexpected action ordering")
    if decision:
        k,row=ledger.pop(receipt["proof"])
        if not order[1]<k<order[2] or row != decision:
            raise ValueError("A policy choice was not recorded before acting")


def raw_effect(row,style):
    official=row["actions"][1]["receipt"]
    if official != row["receipt"]:
        raise ValueError("An emitted native observation was substituted")
    seen=official["effect"]
    if seen["final"] != seen["before"] + 96 or seen["at_end"] != seen["final"]:
        raise ValueError("Endpoint equalization or recorded cursor changed")
    if style == "atomic":
        if (seen["acquired"],seen["at_acquisition"],seen["written"],seen["renamed"]) != (0,0,seen["final"],True):
            raise ValueError("The neutral view did not remain neutral")
    elif seen["renamed"]:
        raise ValueError("Unexpected staging in a descriptor or stream task")


def read_choice(model,state,visible,rank,arm):
    q=h.stimuli({"software":visible["software"],"method":visible["receipt"]["raw"]})
    if arm!="text-only":
        q[-1,:32]=study.features(visible["receipt"]["effect"])
    if checkpoint(state)!=rank["state"]:
        raise ValueError("Decision differs from replayed numerical state")
    slot=model.route(state,q[-1])
    embedded=model.encode(q[:2,:FEATURES])[:,slot*BANK:(slot+1)*BANK]
    np.testing.assert_allclose(rank["scores"],embedded@state["fast"][slot],atol=8e-7,rtol=1e-6)
    return not rank["scores"][0]>rank["scores"][1],slot


def score(row):
    product=row["final"]
    accepted=product["protected_ok"] and product["got"] == product["wanted"]
    calls=row["cost"]
    inspections=sum(step["op"]=="fresh_native_view" for step in row["actions"])
    if accepted != product["complete"] or inspections != int(row["decision"]["inspect"]) or len(row["actions"]) != calls["calls"]:
        raise ValueError("Physical acceptance and accounting differed")
    return [int(accepted),inspections,calls["calls"],calls["metadata_observations"],
            calls.get("logical_read_bytes",0),calls["logical_write_bytes"]]


def old_score(row):
    fields=row["score"]
    if row["software"] == "pandoc":
        pass_gate=fields["protected_ok"] and fields["native_div"] == fields["expected_div"] and fields["literal_fence"] != fields["native_div"]
    else:
        err=fields["max_abs_error"]
        pass_gate=fields["protected_ok"] and fields["shape"]==[3,3] and fields["coordinates"]==8 and err is not None and err<1.e-10
    if pass_gate != fields["complete"]:
        raise ValueError("Prior document or matrix readback changed")
    return int(pass_gate)


def verify(out,source,prior_alignment,earlier,seedfile):
    seal=study.locked(out,source,prior_alignment,earlier,seedfile)
    mark=json.loads((out/"execution-lock.json").read_text())
    if (not seal["at_ns"]<mark["started"]<mark["finished"]<time.time_ns() or seal["digest"]!=mark["freeze"]
            or any(digest(out/n)!=d for n,d in mark["files"].items())):
        raise ValueError("Frozen trials were changed after execution")
    cfg=study.config()
    seed=int(seedfile.read_text())
    oldseed=int((source/"holdout.seed").read_text())
    model=load_core(prior.MODEL)
    states,tables=numerics(source,prior_alignment,earlier,model)
    ledger=index(out)
    support,updates,trials,retention=(iter(rows(out/(name+".jsonl.gz"))) for name in ("support","updates","trajectories","retention"))
    sums,old=defaultdict(dict),defaultdict(dict)
    counts,matched=Counter(),defaultdict(Counter)
    for root in range(cfg["roots"]):
        orientation=(h.token_hash(f"{oldseed}/{root//2}/quality")&1)^(root%2)
        for origin,_,src,dst in cfg["source_paths"]:
            initial=states[root,origin]
            control=study.RecordedEffect(tables[root,origin])
            pair={}
            for m in native.METHODS:
                chance=h.token_hash(f"{seed}/{root}/{src}/{m}/calibration")&1
                case=study.material(seed,root,src,"source-effect",m,chance,"stream")
                tag=study.clip(root,origin,"source-effect","shared",case)
                row=next(support)
                if any(row[k]!=v for k,v in tag.items()):
                    raise ValueError("Source effect interval changed")
                ledger_ok(row,ledger,tag)
                raw_effect(row,"stream")
                control.observe(m,row["receipt"])
                pair[m]=row["receipt"]["effect"]
                counts.update(support=1,operations=len(row["actions"]))
            proof=next(updates)
            if (proof["root"],proof["source"],proof["software"])!=(root,origin,dst):
                raise ValueError("A sealed numeric effect update changed scope")
            state={
                "effect":transaction(model,initial,pair,proof["effect"],False),
                "crossed":transaction(model,initial,pair,proof["crossed"],True),
                "frozen-effect":initial,
                "text-only":initial,
            }
            held_atomic={}
            for i,m in enumerate(native.METHODS):
                changed=i==orientation
                for style in ("descriptor","atomic"):
                    case=study.material(seed,root,dst,"fresh",m,changed,style)
                    same=None
                    for arm in (*study.LEARNED,*study.CONTROLS):
                        row=next(trials)
                        tag=study.clip(root,origin,"target",arm,case)
                        if any(row[k]!=v for k,v in tag.items()):
                            raise ValueError("Fresh case or declared control shifted")
                        if same is not None and row["receipt"] != same:
                            raise ValueError("History interventions saw different native receipts")
                        same=row["receipt"]
                        ledger_ok(row,ledger,tag,row["decision"])
                        raw_effect(row,style)
                        if arm in study.LEARNED:
                            reading,slot=read_choice(model,state[arm],row,row["decision"]["rank"],arm)
                            if arm == "effect":
                                wanted=model.route(initial,h.stimuli({"software":dst,"method":m})[-1])
                                matched[dst+"/"+style].update(right_slot=int(wanted==slot),numeric_choices=1)
                        else:
                            reading=control.read(arm,row["receipt"])
                        if reading!=row["decision"]["inspect"]:
                            raise ValueError("Observed decision does not follow the replayed policy")
                        if style=="atomic" and arm=="effect":
                            held_atomic[m]=row["receipt"]
                        sums[dst,style,arm][root,m]=score(row)
                        counts.update(evaluated=1,operations=len(row["actions"]))
                case=contrast.specimen(seed,root,src,"source-retention",m,changed,"long")
                for arm,retained in (("prior",initial),("after",state["effect"])):
                    tag=contrast.tag(root,origin,"source-retention",arm,case)
                    row=next(retention)
                    if any(row[k]!=v for k,v in tag.items()):
                        raise ValueError("The replayed earlier task moved")
                    ledger_ok(row,ledger,tag,row["choice"])
                    value,rank=contrast.plan(None,None,None,"read-all",row["receipt"],src)
                    reading,_=read_choice(model,retained,row,row["choice"]["rank"],"text-only")
                    if reading!=row["choice"]["inspect"]:
                        raise ValueError("Source retained policy changed from replay")
                    old[src,arm][root,m]=old_score(row)
                    counts.update(retention=1,operations=len(row["actions"]))
            if held_atomic[native.METHODS[0]] != held_atomic[native.METHODS[1]]:
                raise ValueError("Atomic counterfactual twin was not observationally identical")
            counts.update(identical_atomic_pairs=1)
    if ledger or any(next(it,None) is not None for it in (support,updates,trials,retention)):
        raise ValueError("Unverified extra material")
    n=cfg["roots"]
    draws=np.random.default_rng(340238).integers(n,size=(8000,n))
    report, paired, gates, retained_score={}, {}, {}, {}
    for dst,style in sorted({k[:2] for k in sums}):
        title=dst+"/"+style
        arms={a:np.array([[v[r,m] for m in native.METHODS] for r in range(n)])
              for (sw,fmt,a),v in sums.items() if (sw,fmt)==(dst,style)}
        report[title]={a:dict(zip(METRICS,x.sum(axis=(0,1)).astype(int).tolist(),strict=True)) for a,x in arms.items()}
        paired[title]={a:{metric:interval((arms["effect"]-x).mean(axis=1)[:,i],draws)
                           for i,metric in enumerate(METRICS)} for a,x in arms.items() if a!="effect"}
        easiest=max(study.CONTROLS,key=lambda a:(report[title][a]["complete"],-report[title][a]["actions"]))
        diff=paired[title][easiest]
        gates[title]=dict(best=easiest,noninferior=diff["complete"]["ci95"][0]>=-.05,lower_cost=diff["actions"]["ci95"][1]<0,
                         causal=all(paired[title][a]["complete"]["ci95"][0]>0 for a in ("crossed","frozen-effect")))
    for src in sorted({s for s,_ in old}):
        arms={a:np.array([[v[r,m] for m in native.METHODS] for r in range(n)])
              for (name,a),v in old.items() if name==src}
        retained_score[src]=dict(complete={a:int(x.sum()) for a,x in arms.items()},
                                 effect=interval((arms["after"]-arms["prior"]).mean(axis=1),draws))
    return dict(stage="frozen_development",counts=counts,target=report,effects=paired,gates=gates,routing=matched,
                prior_software_retention=retained_score,PS_06_08_09="not_run",seven_day="not_run")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("prior",type=Path)
    parser.add_argument("earlier",type=Path)
    parser.add_argument("seed",type=Path)
    args=parser.parse_args()
    save(args.out/"verified.json",verify(args.out,args.source,args.prior,args.earlier,args.seed))
    lock=json.loads((args.out/"execution-lock.json").read_text())
    save(args.out/"stable-signature.json",lock["files"] | {"verified.json":digest(args.out/"verified.json")})
