"""Independently reconstruct selective learning and score its native traces."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np

import h05_effect_view_trial as earlier
import h05_freshness as freshness
import h05_selective_observation_trial as study
from h05_grounding_protocol import prior
from h05_native_receipt_world import METHODS
from h05_selective_gate_core import THRESHOLD,load_core
from ps06_particle_belief import digest,rows,save
from verify_h05_contrastive_routing_trial import check_geometry
from verify_h05_open_learning_python import checkpoint
from verify_h05_receipt_alignment import index,replay,retained
from verify_h05_single_class import interval


KEYS=("complete","inspections","actions","metadata","read_bytes","write_bytes","ambiguous_reads")


def initial(parents,model):
    src,legacy,contrastive,effect=parents
    states,_=replay(src,model)
    legacy_pairs=defaultdict(dict)
    new_pairs=defaultdict(dict)
    effect_pairs=defaultdict(dict)
    for r in rows(legacy/"alignment.jsonl.gz"):
        legacy_pairs[r["root"],r["software"]][r["method"]]=r["native"]["raw"]
    for r in rows(contrastive/"pairs.jsonl.gz"):
        new_pairs[r["root"],r["software"]][r["method"]]=r["receipt"]["raw"]
    for r in rows(effect/"support.jsonl.gz"):
        effect_pairs[r["root"],r["source"]][r["method"]]=r["receipt"]["effect"]
    proofs={(r["root"],r["source"]):r["effect"] for r in rows(effect/"updates.jsonl.gz")}
    out={}
    for r in rows(contrastive/"updates.jsonl.gz"):
        root,origin=r["root"],r["source"]
        score=Counter()
        first=check_geometry(model,states[root,origin],legacy_pairs[root,r["prior"]],False,r["prior_joint"],score)
        second=check_geometry(model,first,new_pairs[root,r["software"]],False,r["continued"],score)
        state=model.feedback(second,earlier.batch_frame(effect_pairs[root,origin]))
        if checkpoint(state)!=proofs[root,origin]:
            raise ValueError("Carried numeric source state did not reconstruct")
        out[root,origin]=state
    return out


def consume(row,ident,ledger):
    indices=[]
    for i,a in enumerate(row["actions"]):
        pos,event=ledger.pop(a["proof"])
        if event!=dict(ident,op=a["op"],index=i) or a["index"]!=i:
            raise ValueError("Physical action detached from its pre-execution record")
        indices.append(pos)
    d,expected=ledger.pop(row["proof"])
    if expected!=row["decision"] or not indices[1]<d<indices[2] or sorted(indices)!=indices:
        raise ValueError("Native processing was not prospective")
    if row["receipt"]!=row["actions"][1]["receipt"] or row["old"]!=row["actions"][0]["receipt"]:
        raise ValueError("Model did not see the genuine public receipt")
    view=row["receipt"]["effect"]
    if (view["before"]!=ident["size"] or view["acquired"] or view["at_acquisition"] or not view["renamed"]
            or view["written"]!=view["final"] or view["final"]!=view["before"]+96):
        raise ValueError("Native observation has different physical evidence")


def check_score(model,state,view,r):
    x=study.input_vector(view)
    projected=np.tanh(x@model.projection+model.bias).astype(np.float32)[:32]/np.float32(np.sqrt(128))*np.float32(3)
    projected[0]=1
    value=float(projected@(state["trace"][0]-4))
    if checkpoint(state)!=r["state"] or not np.isclose(value,r["score"],atol=8.e-7,rtol=1.e-6):
        raise ValueError("Sealed gate score changed under replay")
    return r["score"]>=THRESHOLD


def learned(model,state,view,label,proof):
    updated=model.feedback(state,study.packet(view,study.LEARN,label))
    x=model.feature(study.input_vector(view))
    p=1/(1+np.exp(-np.clip((state["trace"][0]-4)@x,-12,12)))
    moment=np.clip(.97*state["trace"][1]+x*x,0,8)
    unbounded=.997*(state["trace"][0]-4)+.31*(label-p)*x/np.sqrt(.06+.97*state["trace"][1]+x*x)
    np.testing.assert_allclose(updated["trace"][0],4+np.clip(unbounded,-4,4),rtol=1.e-6,atol=1.e-7)
    np.testing.assert_allclose(updated["trace"][1],moment,rtol=1.e-6,atol=1.e-7)
    np.testing.assert_array_equal(state["fast"],updated["fast"])
    np.testing.assert_array_equal(state["keys"],updated["keys"])
    if checkpoint(updated)!=proof:
        raise ValueError("Outcome updates did not independently replay")
    return updated


def grade(row,case):
    product=row["final"]
    inspected=any(a["op"]=="fresh_policy" for a in row["actions"])
    if inspected and row["seen"]!=row["actions"][2]["receipt"]:
        raise ValueError("Policy choice did not observe its native evidence")
    if not inspected and row["seen"]!=row["old"]:
        raise ValueError("Policy used hidden current data without paying")
    r=product["protected_ok"] and product["got"]==product["wanted"]
    if r!=product["complete"] or inspected!=row["decision"]["inspect"] or len(row["actions"])!=row["cost"]["calls"]:
        raise ValueError("Wrong physical acceptance or cost")
    return [int(r),int(inspected),row["cost"]["calls"],row["cost"]["metadata_observations"],
            row["cost"].get("logical_read_bytes",0),row["cost"]["logical_write_bytes"],
            int(inspected and row["size"]==112)]


def verify(out,parents,seedfile):
    cfg=study.config()
    seal=study.lock(out,parents,seedfile)
    exc=json.loads((out/"execution-lock.json").read_text())
    if (not seal["time_ns"]<exc["start"]<exc["end"]<time.time_ns() or seal["digest"]!=exc["freeze"]
            or any(digest(out/n)!=v for n,v in exc["files"].items())):
        raise ValueError("Trial causal order or frozen evidence changed")
    src_seed=int((parents[0]/"holdout.seed").read_text())
    seed=int(seedfile.read_text())
    model=load_core(prior.MODEL)
    source=initial(parents,model)
    ledger=index(out)
    supports,tests,retention=(iter(rows(out/(n+".jsonl.gz"))) for n in ("support","actions","retention"))
    score=defaultdict(dict)
    ret=defaultdict(dict)
    counts=Counter()

    for root in range(cfg["roots"]):
        orientation=bool((freshness.token_hash(f"{seed}/{root//2}/direction")&1)^(root%2))
        action_orientation=(freshness.token_hash(f"{src_seed}/{root//2}/quality")&1)^(root%2)
        for origin,_,_,sen,dst in cfg["paths"]:
            base=source[root,origin]
            init=next(retention)
            fresh=model.feedback(base,study.packet(op=study.CLEAR))
            if (init["root"],init["source"],init["software"],init["reset"])!=(root,origin,dst,checkpoint(fresh)):
                raise ValueError("Gate reset changed inherited state or scope")
            state=dict.fromkeys(study.METHODS_NEURAL,fresh)
            lin=study.Linear()
            table=study.Table()

            def calibration(software,stage,visit,size,arm,wanted):
                ident=dict(root=root,source=origin,software=software,stage=stage,visit=visit,size=size,arm=arm)
                case=study.object_for(seed,root,software,stage,visit,size,wanted)
                row=next(supports)
                if any(row[k]!=v for k,v in ident.items()):
                    raise ValueError("Changed source calibration scope")
                consume(row,ident,ledger)
                if not row["decision"]["inspect"] or row["old"]["reinspect_required"]:
                    raise ValueError("Calibration did not observe current policy")
                view=row["receipt"]["effect"]
                hit=bool(row["seen"]["reinspect_required"])
                if hit!=case.changed or grade(row,case)[0]!=1:
                    raise ValueError("Actual source evidence does not match the registered controlled effect")
                state[arm]=learned(model,state[arm],view,hit,row["update"])
                if arm=="neural":
                    lin.learn(view,hit)
                    table.learn(view,hit)
                counts.update(support=1,calls=len(row["actions"]))

            def panel(stage,depth,arms,invert):
                middle={}
                for i,(size,changed) in enumerate(study.schedule((88,112,136),orientation,invert)):
                    logical=study.object_for(seed,root,dst,stage,4*depth+i,size,changed)
                    same=None
                    for arm in arms:
                        ident=dict(root=root,source=origin,software=dst,stage=stage,visit=4*depth+i,size=size,arm=arm)
                        row=next(tests)
                        if any(row[k]!=v for k,v in ident.items()):
                            raise ValueError("Target identity or independent condition moved")
                        consume(row,ident,ledger)
                        if same is not None and row["receipt"]!=same:
                            raise ValueError("Paired interventions viewed different current evidence")
                        same=row["receipt"]
                        view=same["effect"]
                        if size==112:
                            middle[i]=np.array(study.input_vector(view))
                        if arm in study.METHODS_NEURAL:
                            verify_read=check_score(model,state[arm],view,row["decision"]["rank"])
                        else:
                            verify_read,_=study.score(None,None,arm,lin,table,view)
                        if bool(verify_read)!=row["decision"]["inspect"]:
                            raise ValueError("Recorded policy differs from the checked policy")
                        score[dst,stage,depth,arm][root,i]=grade(row,logical)
                        counts.update(evaluated=1,calls=len(row["actions"]))
                a,b=middle.values()
                np.testing.assert_array_equal(a,b)
                counts.update(identical_ambiguous_pairs=1)

            for visit in range(cfg["support_rounds"]):
                cases=study.schedule((76,112,148),orientation,False)
                shift=(root+visit)%4
                for i,(size,condition) in enumerate(cases[shift:]+cases[:shift]):
                    calibration(sen,"source-training",4*visit+i,size,"neural",condition)
                    calibration(sen,"source-training",4*visit+i,size,"swapped",not condition)
            if init["trained"]!={a:checkpoint(state[a]) for a in ("neural","swapped")}:
                raise ValueError("Trained head checkpoint changed")
            panel("target",0,study.ALL,False)
            for j,m in enumerate(METHODS):
                case=freshness.event(seed,root,origin,origin,"selective-source-retention",0,m,j==action_orientation)
                for arm,s in (("old",base),("gate",state["neural"])):
                    row=next(retention)
                    if (row["root"],row["source"],row["method"],row["retention"])!=(root,origin,m,arm):
                        raise ValueError("Prior readout retention object differs")
                    ret[origin,arm][root,m]=retained(row,ledger,model,s,dict(case[2],arm=arm),case[0])
                    counts.update(retention=1,calls=len(row["actions"]))
            state["frozen"]=state["neural"]
            depth_limit=max(cfg["reversal_reports"])
            for depth in range(depth_limit+1):
                if depth in cfg["reversal_reports"]:
                    panel("reversal",depth,("neural","frozen","linear","nearest-last","read-all"),True)
                if depth<depth_limit:
                    for i,(size,condition) in enumerate(study.schedule((88,112,136),orientation,True)):
                        calibration(dst,"rev-observation",4*depth+i,size,"neural",condition)

    if ledger or any(next(it,None) is not None for it in (supports,tests,retention)):
        raise ValueError("Unverified actions remain")

    n=cfg["roots"]
    draws=np.random.default_rng(45177).integers(n,size=(8000,n))
    totals,paired,gates,retention_score={},{},{},{}
    for p in sorted({k[:3] for k in score}):
        key="/".join(map(str,p))
        group={k[-1]:np.asarray([[v[root,i] for i in range(4)] for root in range(n)])
               for k,v in score.items() if k[:3]==p}
        totals[key]={a:dict(zip(KEYS,v.sum(axis=(0,1)).astype(int).tolist(),strict=True)) for a,v in group.items()}
        effects={a:{m:interval((group["neural"]-v).mean(axis=1)[:,i],draws)
                    for i,m in enumerate(KEYS)} for a,v in group.items() if a!="neural"}
        paired[key]=effects
        best=max((a for a in study.SIMPLE if a in group),key=lambda a:(totals[key][a]["complete"],-totals[key][a]["actions"]))
        gates[key]=dict(best=best,noninferior=effects[best]["complete"]["ci95"][0]>=-.05,
                        lower_cost=effects[best]["actions"]["ci95"][1]<0)
    for s in sorted({k[0] for k in ret}):
        group={a:np.asarray([[v[r,m] for m in METHODS] for r in range(n)]) for (name,a),v in ret.items() if name==s}
        retention_score[s]=dict(complete={a:int(v[:,:,0].sum()) for a,v in group.items()},
                                paired=interval((group["gate"]-group["old"]).mean(axis=1)[:,0],draws))
    return dict(stage="frozen_development",counts=counts,panels=totals,effects=paired,gates=gates,
                held_source_readout=retention_score,PS_06_08_09="not_run",seven_day="not_run")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("parents",nargs=4,type=Path)
    cli.add_argument("seed",type=Path)
    a=cli.parse_args()
    save(a.out/"verified.json",verify(a.out,a.parents,a.seed))
    end=json.loads((a.out/"execution-lock.json").read_text())
    save(a.out/"stable-signature.json",end["files"]|{"verified.json":digest(a.out/"verified.json")})
