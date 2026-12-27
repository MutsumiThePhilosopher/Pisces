"""Independent causal and physical verifier for the native receipt panel."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

import h05_freshness as h
import h05_native_receipt_world as native
import h05_receipt_alignment as study
from h05_grounding_protocol import prior
from h05_open_learning_core import FEATURES
from h05_paired_core import load_core
from h05_paired_protocol import pair_frame
from h05_prompt_routing_core import BANK
from ps06_particle_belief import digest, rows, save
from verify_h05_freshness import readback
from verify_h05_open_learning_python import checkpoint
from verify_h05_single_class import interval


MEASURES = ("complete","inspections","calls","native_failures","lost_companion","logical_read_bytes","logical_write_bytes")


def index(out):
    events = {}
    with (out/"decisions.jsonl").open(encoding="ascii") as ledger:
        for i,line in enumerate(ledger):
            raw = line.rstrip("\n")
            fingerprint = study.digest_bytes(raw.encode())
            if fingerprint in events:
                raise ValueError("Duplicate decision identity")
            events[fingerprint] = i,json.loads(raw)
    return events


def decisions(row, ledger, phase):
    ids = []
    for i,action in enumerate(row["actions"]):
        number,item = ledger.pop(action["proof"])
        if item["op"] != action["op"] or action["index"] != i or item["index"] != i:
            raise ValueError("Physical operation diverged from its prospective record")
        if any(item[k] != row[k] for k in ("root","source","software","phase","arm","token","method","style")):
            raise ValueError("Physical receipt identity changed")
        ids.append(number)
    if sorted(ids) != ids:
        raise ValueError("Execution ordering diverged from the decision log")
    if phase == "evaluation":
        before,record = ledger.pop(row["proof"])
        intervention_count = 3 if row["software"] == "tar" else 2
        if record != row["decision"] or not ids[intervention_count-1] < before < ids[intervention_count]:
            raise ValueError("Read choice was recorded after its operation")
    if row["actions"][1]["receipt"] != row["native"]:
        raise ValueError("The model did not see the actual native revision receipt")


def replay(previous, model):
    tables = defaultdict(study.Table)
    states = defaultdict(model.initialize)
    for row in rows(previous/"training.jsonl.gz"):
        if (row["stage"],row["arm"]) != ("source","correct"):
            continue
        key = row["root"],row["source"]
        states[key] = model.feedback(states[key], h.outcome_packet(row["visible"], row["stale"]))
        if checkpoint(states[key]) != row["numeric"]:
            raise ValueError("Inherited source state changed")
        tables[key].source(row["visible"]["method"],row["stale"])
    return states,tables


def check_rank(model, state, visible, rank):
    if checkpoint(state) != rank["state"]:
        raise ValueError("Closed rank was made under a different state")
    packet = h.stimuli(visible)
    slot = model.route(state, packet[-1])
    projection = model.encode(packet[:2,:FEATURES])[:,slot*BANK:(slot+1)*BANK]
    scores = projection @ state["fast"][slot]
    np.testing.assert_allclose(rank["scores"],scores,atol=8e-7,rtol=1e-6)
    return not rank["scores"][0] > rank["scores"][1]


def physical(row):
    final = row["final"]
    if row["software"] == "tar":
        complete = final["expected"] == final["objects"] and final["duplicates"] == 0
        loss = "protected.dat" in final["expected"] and final["objects"].get("protected.dat") != final["expected"]["protected.dat"]
    else:
        loss = final["expected_companion"] != final["companion"]
        complete = final["objects"] == final["expected"] and not loss
    if complete != final["complete"]:
        raise ValueError("Independent archive or record validation differed")
    cost = row["cost"]
    selected = sum(step["op"] == "fresh_native_view" for step in row["actions"])
    if selected != int(row["decision"]["inspect"]) or len(row["actions"]) != cost["calls"]:
        raise ValueError("The physical policy did not pay the documented amounts")
    return [int(complete), selected, cost["calls"], cost.get("native_failures",0), int(loss),
            cost.get("logical_read_bytes",0), cost.get("logical_write_bytes",0)]


def retained(row, ledger, model, state, original, fixture):
    steps = []
    for turn, action in enumerate(row["actions"]):
        i, logged = ledger.pop(action["decision"])
        observed = dict(software=fixture.software, root=fixture.root, burden=fixture.burden, conflict=fixture.conflict,
                        arm="correct", turn=turn, action=action["action"])
        if logged != dict(original,data=observed):
            raise ValueError("Retention execution identity differed")
        steps.append(i)
    before, logged = ledger.pop(row["plan_hash"])
    if logged != dict(original,data=row["plan"]) or not steps[1] < before < steps[2]:
        raise ValueError("Retention choice is not prospective")
    if row["plan"]["inspect"] != check_rank(model,state,row["visible"],row["plan"]["rank"]):
        raise ValueError("A retention choice did not replay")
    return readback(row)


def verify(out, previous, material):
    cfg = study.config()
    freeze = study.lock(out, previous, material)
    seal = json.loads((out/"trajectory-lock.json").read_text())
    if (not freeze["closed_ns"] < seal["opened_ns"] < seal["finished_ns"] < time.time_ns()
            or seal["freeze"] != freeze["digest"] or any(digest(out/n) != v for n,v in seal["files"].items())):
        raise ValueError("A committed trajectory artifact changed")
    seed = int(material.read_text())
    origin_seed = int((previous/"holdout.seed").read_text())
    model = load_core(prior.MODEL)
    states,tables = replay(previous,model)
    ledger = index(out)
    alignment, testing, hold = (iter(rows(out/n)) for n in ("alignment.jsonl.gz","trajectories.jsonl.gz","retention.jsonl.gz"))
    result, keep, counts = defaultdict(dict), defaultdict(dict), Counter()
    for root in range(cfg["roots"]):
        orientation = (h.token_hash(f"{origin_seed}/{root//2}/quality") & 1) ^ (root % 2)
        for source,target in cfg["software"]:
            base = states[root,source]
            arms = dict.fromkeys(study.LEARNERS,base)
            table = tables[root,source]
            for visit in range(cfg["pair_count_per_operation"]):
                for mode in native.METHODS:
                    coin = h.token_hash(f"{seed}/{root}/{target}/{mode}/{visit}") & 1
                    fixture = study.fixture(seed,root,target,"alignment",mode,visit,coin,"long")
                    row = next(alignment)
                    tag = study.refs(root,source,target,"alignment","shared",fixture)
                    if any(row[k] != v for k,v in tag.items()) or study.native_method(row["native"]) != mode:
                        raise ValueError("An actual selected calibration operation changed")
                    decisions(row,ledger,"alignment")
                    for arm,hint in (("aligned",mode),("crossed",next(v for v in native.METHODS if v != mode))):
                        arms[arm] = model.feedback(arms[arm],pair_frame(hint,row["native"]["raw"]))
                        for k in ("fast","trace"):
                            np.testing.assert_array_equal(arms[arm][k],base[k])
                        if checkpoint(arms[arm]) != row[arm]:
                            raise ValueError("Paired native state reconstruction failed")
                    table.add(row["native"]["raw"],mode)
                    counts.update(support=1, operations=len(row["actions"]))
            arms["zero-action"] = {
                **arms["aligned"],"fast":np.zeros_like(base["fast"]),"trace":np.zeros_like(base["trace"])
            }
            for style in ("long","short"):
                for j,mode in enumerate(native.METHODS):
                    fixture = study.fixture(seed,root,target,"evaluation",mode,0,j == orientation,style)
                    actual_receipt = None
                    for arm in cfg["arms"]:
                        row = next(testing)
                        tag = study.refs(root,source,target,"evaluation",arm,fixture)
                        if any(row[k] != v for k,v in tag.items()) or study.native_method(row["native"]) != mode:
                            raise ValueError("A preregistered target object changed")
                        if actual_receipt is not None and row["native"] != actual_receipt:
                            raise ValueError("Intervention arms received different current receipts")
                        actual_receipt = row["native"]
                        decisions(row,ledger,"evaluation")
                        if arm in study.LEARNERS:
                            name = mode if arm == "anchor-ceiling" else row["native"]["raw"]
                            inspection = check_rank(model,arms[arm],{"software":target,"method":name},row["decision"]["rank"])
                        else:
                            inspection = table.guess(arm,row["native"])
                        if inspection != row["decision"]["inspect"]:
                            raise ValueError("Frozen native plan did not replay")
                        result[target,style,arm][root,mode] = physical(row)
                        counts.update(evaluation=1,operations=len(row["actions"]))
            for method in native.METHODS:
                for arm in ("aligned","crossed","unbound"):
                    row = next(hold)
                    if (row["root"],row["source"],row["method"],row["intervention"]) != (root,source,method,arm):
                        raise ValueError("Source retention object changed")
                    spec = h.event(seed,root,source,source,"alignment-source-retention",0,method,
                                   native.METHODS.index(method) == orientation)
                    keep[source,arm][root,method] = retained(row,ledger,model,arms[arm],dict(spec[2],arm=arm),spec[0])
                    counts.update(retention=1,operations=len(row["actions"]))
    if ledger or any(next(v,None) is not None for v in (alignment,testing,hold)):
        raise ValueError("Extra unverified evidence remains")

    n = cfg["roots"]
    draws = np.random.default_rng(693524).integers(n,size=(8000,n))
    cells, deltas, gates, old, old_delta = {},{}, {}, {}, {}
    for target,style in sorted({key[:2] for key in result}):
        key = target+"/"+style
        data = {a:np.array([[values[r,m] for m in native.METHODS] for r in range(n)]) for (t,s,a),values in result.items()
                if (t,s) == (target,style)}
        cells[key] = {a:dict(zip(MEASURES,np.sum(v,axis=(0,1)).astype(int).tolist(),strict=True)) for a,v in data.items()}
        contrasts = {a:{label:interval((data["aligned"]-v).mean(axis=1)[:,i],draws)
                        for i,label in enumerate(MEASURES)} for a,v in data.items() if a != "aligned"}
        deltas[key] = contrasts
        best = max(study.SIMPLE,key=lambda a:(cells[key][a]["complete"],-cells[key][a]["lost_companion"],-cells[key][a]["calls"]))
        gates[key] = dict(best=best, behavior=all(contrasts[a]["complete"]["ci95"][0] > 0 for a in ("unbound","crossed")),
                          noninferior=contrasts[best]["complete"]["ci95"][0] >= -.05,
                          lower_cost=contrasts[best]["calls"]["ci95"][1] < 0)
    for source in {k[0] for k in keep}:
        scores = {a:np.array([[v[r,m] for m in native.METHODS] for r in range(n)])
                  for (s,a),v in keep.items() if s == source}
        old[source] = {a:dict(zip(("complete","inspections","calls","collateral","read_bytes","write_bytes","failures","post_revision_calls"),
                                  v.sum(axis=(0,1)).astype(int).tolist(),strict=True)) for a,v in scores.items()}
        old_delta[source] = interval((scores["aligned"]-scores["unbound"]).mean(axis=1)[:,0],draws)
    return dict(stage="frozen_development", counts=counts, panels=cells, paired=deltas, gates=gates,
                source_retention=old, source_retention_paired=old_delta, PS_06_08_09="not_run", seven_day="not_run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("seed",type=Path)
    args = parser.parse_args()
    save(args.out/"verified.json",verify(args.out,args.previous,args.seed))
    lock = json.loads((args.out/"trajectory-lock.json").read_text())
    save(args.out/"stable-signature.json",lock["files"] | {"verified.json":digest(args.out/"verified.json")})
