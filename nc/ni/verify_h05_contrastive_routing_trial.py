"""Verify sealed numerical routes, prospective decisions and native outcomes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

import h05_contrastive_routing_trial as study
from h05_contrastive_routing_core import load_core
import h05_freshness as h
import h05_native_receipt_world as native
import h05_receipt_alignment as old
from h05_grounding_protocol import prior
from h05_prompt_routing import key as cue_vector
from ps06_particle_belief import digest, rows, save
from verify_h05_receipt_alignment import index, check_rank, retained, replay
from verify_h05_open_learning_python import checkpoint
from verify_h05_single_class import interval


METRICS = ("complete","inspections","calls","native_failures","logical_read_bytes","logical_write_bytes")


def check_geometry(model,state,pairs,crossed,expected,stats):
    packet=study.packet(pairs,crossed)
    updated=model.feedback(state,packet)
    if checkpoint(updated) != expected:
        raise ValueError("Numerical batch result did not replay")
    anchor=np.asarray([cue_vector(a) for a in native.METHODS])
    labels=tuple(reversed(native.METHODS)) if crossed else native.METHODS
    raw=np.asarray([cue_vector(pairs[a]) for a in labels])
    slots=np.argmax(state["keys"] @ anchor.T,axis=0)
    acquired=np.array_equal(np.argmax(updated["keys"] @ raw.T,axis=0),slots)
    stats.update(updates=1, changed=int(not np.array_equal(updated["keys"],state["keys"])), receipt_separation=int(acquired))
    np.testing.assert_array_equal(updated["fast"],state["fast"])
    np.testing.assert_array_equal(updated["trace"],state["trace"])
    if not np.array_equal(np.argmax(updated["keys"] @ anchor.T,axis=0),slots):
        raise ValueError("An established source anchor changed bank")
    if not np.array_equal(updated["keys"],state["keys"]):
        if not acquired:
            raise ValueError("The new keys cannot separate accepted native cues")
        # Independent geometric check in the original anchor-nullspace by a two-row solve.
        a=anchor.astype(np.float64)
        basis=np.linalg.lstsq(a, a @ raw.astype(np.float64).T, rcond=None)[0]
        signed=raw.astype(np.float64)-basis.T
        signed[1] *= -1
        old_w=(state["keys"][slots[0]]-state["keys"][slots[1]]).astype(np.float64)
        target=min((a@old_w)[0],-(a@old_w)[1])*.5
        gaps=target - raw.astype(np.float64) @ old_w * np.array([1.,-1.])
        candidates=[]
        for active in ((0,),(1,),(0,1)):
            sub=np.array(active)
            delta=np.linalg.lstsq(signed[sub],gaps[sub],rcond=None)[0]
            if np.max(np.abs(signed[sub]@delta - gaps[sub])) < 1.e-6 and np.all(signed@delta >= gaps-1.e-6):
                candidates.append(delta)
        if not candidates:
            raise ValueError("Accepted projection has no independent feasible solution")
        best=min(candidates,key=np.linalg.norm)
        expected_direction=old_w+best
        observed=updated["keys"][slots[0]]
        np.testing.assert_allclose(observed,expected_direction/np.linalg.norm(expected_direction),atol=2.e-6,rtol=2.e-6)
    return updated


def attach(row,ledger,ident,plan):
    indices=[]
    for i,step in enumerate(row["actions"]):
        point,value=ledger.pop(step["proof"])
        if i != step["index"] or value != dict(ident,op=step["op"],index=i):
            raise ValueError("Native action did not match its prospective receipt")
        indices.append(point)
    if indices != sorted(indices) or row["receipt"] != row["actions"][1]["receipt"]:
        raise ValueError("Chronology or policy-visible receipt changed")
    if plan:
        j,record=ledger.pop(row["proof"])
        first=3 if row["software"] == "tar" else 2
        if not indices[first-1] < j < indices[first] or record != row["choice"]:
            raise ValueError("Policy chose after acting")


def physical(row):
    observed=row["score"]
    if row["software"] == "tar":
        accepted=observed["objects"] == observed["expected"] and not observed["duplicates"]
    elif row["software"] == "yaml-schema":
        accepted=observed["objects"] == observed["expected"] and observed["companion"] == observed["expected_companion"]
    elif row["software"] == "pandoc":
        accepted=observed["protected_ok"] and observed["expected_div"] == observed["native_div"] and observed["native_div"] != observed["literal_fence"]
    else:
        err=observed["max_abs_error"]
        accepted=observed["protected_ok"] and observed["shape"] == [3,3] and observed["coordinates"] == 8 and err is not None and err < 1.e-10
    if accepted != observed["complete"]:
        raise ValueError("Independent product readback did not match recorded success")
    costs=row["cost"]
    paid=sum(action["op"] == "fresh_native_view" for action in row["actions"])
    if paid != int(row["choice"]["inspect"]) or costs["calls"] != len(row["actions"]):
        raise ValueError("Native reads or calls not accounted")
    return [int(accepted),paid,costs["calls"],costs.get("native_failures",0),costs.get("logical_read_bytes",0),costs.get("logical_write_bytes",0)]


def verify(out,source,previous,material):
    close=study.locked(out,source,previous,material)
    execution=json.loads((out/"trajectory-lock.json").read_text())
    if (not close["time_ns"] < execution["start_ns"] < execution["end_ns"] < time.time_ns()
            or execution["freeze"] != close["digest"] or any(digest(out/n) != v for n,v in execution["files"].items())):
        raise ValueError("Frozen execution evidence failed")
    start_seed=int((source/"holdout.seed").read_text())
    archive_seed=int((previous/"holdout.seed").read_text())
    seed=int(material.read_text())
    model=load_core(prior.MODEL)
    inherited,tables=replay(source,model)
    archived={(r["root"],r["software"],r["method"]):r for r in rows(previous/"alignment.jsonl.gz")}
    ledger=index(out)
    pairs,updates,tests,hold=(iter(rows(out/(n+".jsonl.gz"))) for n in ("pairs","updates","trajectories","retention"))
    values,base_values,geometry=defaultdict(dict),defaultdict(dict),defaultdict(Counter)
    counts=Counter()
    cfg=study.config()

    def grade(root,src,phase,arm,state,table,fixture):
        row=next(tests)
        ident=study.tag(root,src,phase,arm,fixture)
        if any(row[k] != v for k,v in ident.items()) or study.program_method(row["receipt"]) != fixture.method:
            raise ValueError("Frozen native fixture or operation method moved")
        attach(row,ledger,ident,True)
        if arm in study.NUMERIC:
            inspected=check_rank(model,state,{"software":fixture.software,"method":row["receipt"]["raw"]},row["choice"]["rank"])
        else:
            inspected,_=study.plan(None,None,table,arm,row["receipt"],fixture.software)
        if inspected != row["choice"]["inspect"]:
            raise ValueError("Native choice did not replay")
        values[fixture.software,phase,fixture.style,arm][root,fixture.method]=physical(row)
        counts.update(trials=1,native_operations=len(row["actions"]))

    for root in range(cfg["roots"]):
        orientation=(h.token_hash(f"{start_seed}/{root//2}/quality")&1) ^ (root%2)
        for src,known,new in cfg["software"]:
            state=inherited[root,src]
            table=tables[root,src]
            record=next(updates)
            if (record["root"],record["source"],record["prior"],record["software"]) != (root,src,known,new):
                raise ValueError("Route state intervention does not match current scope")
            old_pairs={m:archived[root,known,m]["native"]["raw"] for m in native.METHODS}
            prior_state=check_geometry(model,state,old_pairs,False,record["prior_joint"],geometry[known+"/joint"])
            centroid=state
            for m in native.METHODS:
                row=archived[root,known,m]
                centroid=model.feedback(centroid,old.pair_frame(m,row["native"]["raw"]))
                if checkpoint(centroid) != row["aligned"]:
                    raise ValueError("Archived mean state did not reconstruct")
            for arm,s in (("joint",prior_state),("centroid",centroid),("frozen",state)):
                for j,m in enumerate(native.METHODS):
                    for style in ("long","short"):
                        test=old.fixture(archive_seed,root,known,"evaluation",m,0,j == orientation,style)
                        grade(root,src,"known-mechanism",arm,s,table,test)
            new_pairs={}
            for m in native.METHODS:
                changed=bool(h.token_hash(f"{seed}/{root}/{new}/{m}/support")&1)
                test=study.specimen(seed,root,new,"pair",m,changed,"long")
                row=next(pairs)
                ident=study.tag(root,src,"pair","shared",test)
                if any(row[x] != v for x,v in ident.items()) or study.program_method(row["receipt"]) != m:
                    raise ValueError("Paired native calibration did not replay")
                attach(row,ledger,ident,False)
                new_pairs[m]=row["receipt"]["raw"]
                table.add(row["receipt"]["raw"],m)
                counts.update(support=1,native_operations=len(row["actions"]))
            one=check_geometry(model,state,new_pairs,False,record["joint"],geometry[new+"/joint"])
            crossed=check_geometry(model,state,new_pairs,True,record["crossed"],geometry[new+"/crossed"])
            after=check_geometry(model,prior_state,new_pairs,False,record["continued"],geometry[new+"/continued"])
            mean_fresh=state
            for m in native.METHODS:
                mean_fresh=model.feedback(mean_fresh,old.pair_frame(m,new_pairs[m]))
                if checkpoint(mean_fresh) != record[f"centroid-{m}"]:
                    raise ValueError("Fresh mean state did not reconstruct")
            plans=(("joint",one),("centroid",mean_fresh),("frozen",state),("crossed",crossed),("literal",None),
                   ("native-rule",None),("read-all",None),("continued",after))
            if new == "pandoc":
                plans=(*plans,("default-loader",None))
            for j,m in enumerate(native.METHODS):
                changed=j==orientation
                for style in ("long","short"):
                    test=study.specimen(seed,root,new,"fresh",m,changed,style)
                    for arm,s in plans:
                        grade(root,src,"fresh-target",arm,s,table,test)
                test=study.specimen(seed,root,known,"after-other-site",m,changed,"long")
                for arm,s in (("prior",prior_state),("after",after)):
                    grade(root,src,"first-site-retention",arm,s,table,test)
                spec=h.event(seed,root,src,src,"contrastive-source-retention",0,m,changed)
                for arm,s in (("prior",state),("after",after)):
                    row=next(hold)
                    if (row["root"],row["source"],row["method"],row["intervention"]) != (root,src,m,arm):
                        raise ValueError("Original source behavior fixture changed")
                    base_values[src,arm][root,m]=retained(row,ledger,model,s,dict(spec[2],arm=arm),spec[0])
                    counts.update(retention=1,native_operations=len(row["actions"]))
    if ledger or any(next(stream,None) is not None for stream in (pairs,updates,tests,hold)):
        raise ValueError("Unverified material escaped prospective scoring")

    panels,effects,gates,source_retention={}, {}, {}, {}
    n=cfg["roots"]
    draws=np.random.default_rng(177294).integers(n,size=(8000,n))
    for key in sorted({case[:3] for case in values}):
        label="/".join(key)
        group={arm:np.array([[v[r,m] for m in native.METHODS] for r in range(n)])
               for (*k,arm),v in values.items() if tuple(k) == key}
        panels[label]={a:dict(zip(METRICS,v.sum(axis=(0,1)).astype(int).tolist(),strict=True)) for a,v in group.items()}
        target="joint" if "joint" in group else "after"
        effects[label]={a:{m:interval((group[target]-v).mean(axis=1)[:,i],draws) for i,m in enumerate(METRICS)}
                        for a,v in group.items() if a != target}
        if key[1] == "fresh-target":
            best=max((a for a in study.SIMPLE if a in group),
                     key=lambda a:(panels[label][a]["complete"],-panels[label][a]["calls"]))
            best_effect=effects[label][best]
            gates[label]=dict(best=best, completes=best_effect["complete"]["ci95"][0] >= -.05,
                             lower_cost=best_effect["calls"]["ci95"][1] < 0,
                             causal=all(effects[label][a]["complete"]["ci95"][0] > 0 for a in ("frozen","crossed")))
    for source_name in {t[0] for t in base_values}:
        data={a:np.array([[v[r,m] for m in native.METHODS] for r in range(n)])
              for (x,a),v in base_values.items() if x == source_name}
        source_retention[source_name]=dict(complete={a:int(v[:,:,0].sum()) for a,v in data.items()},
            delta=interval((data["after"]-data["prior"]).mean(axis=1)[:,0],draws))
    return dict(stage="frozen_development",counts=counts,geometry=geometry,panels=panels,paired=effects,gates=gates,
                source_retention=source_retention,PS_06_08_09="not_run",seven_day="not_run")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("source",type=Path)
    cli.add_argument("previous",type=Path)
    cli.add_argument("seed",type=Path)
    args=cli.parse_args()
    save(args.out/"verified.json",verify(args.out,args.source,args.previous,args.seed))
    execution=json.loads((args.out/"trajectory-lock.json").read_text())
    save(args.out/"stable-signature.json",execution["files"] | {"verified.json":digest(args.out/"verified.json")})
