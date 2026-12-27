"""Verify native receipts, closed state replay, causal contrasts and resource outcomes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

import h05_freshness as study
import h05_read_value_native as native
from h05_grounding_protocol import prior
from h05_open_learning_core import FEATURES
from h05_paired_core import load_core
from h05_prompt_routing_core import BANK
from ps06_particle_belief import digest, rows, save
from verify_h05_open_learning_python import checkpoint
from verify_h05_single_class import interval


METRICS = ("succeeded", "inspect", "actions", "collateral", "logical_read_bytes", "logical_write_bytes",
           "native_failures", "post_revision_actions")
SIMPLE = (*study.MEMORY, "read-all", "reuse-all", "prepare-all", "fixed-invalidator")


def declarations(out):
    records = {}
    with (out/"decisions.jsonl").open(encoding="ascii") as stream:
        for i,line in enumerate(stream):
            line = line.rstrip("\n")
            signature = native.digest_bytes(line.encode())
            if signature in records:
                raise ValueError("Identical decision frame was recorded twice")
            records[signature] = i, json.loads(line)
    return records


def action_ids(row, declared, plan=False):
    indices = []
    for step in row["actions"]:
        occurrence, value = declared.pop(step["decision"])
        if value["action"] != step["action"] or value["turn"] != len(indices) or value["arm"] != row["arm"]:
            raise ValueError("Recorded action violated its prospective declaration")
        indices.append(occurrence)
    if indices != sorted(indices):
        raise ValueError("Native action ordering changed")
    if row["actions"][0]["action"] != "initial_native_view" or row["actions"][1]["action"] != "native_revision":
        raise ValueError("Experimental revision or current evidence changed")
    if plan:
        i, planned = declared.pop(row["plan_hash"])
        if not indices[1] < i < indices[2] or planned != row["plan"]:
            raise ValueError("Native choice was not recorded before paid action")


def readback(row):
    found = row["readback"]
    intact = found["companion_actual"] == found["companion_expected"] and found["inputs_preserved"]
    correct = found["actual"] == found["expected"]
    costs = row["logical_io"]
    if len(row["actions"]) != costs["actions"]:
        raise ValueError("Unaccounted native operation")
    inspected = row["actions"][2]["action"] == "fresh_native_view"
    if inspected != row["plan"]["inspect"]:
        raise ValueError("Neural decision and physical inspection differed")
    return [int(intact and correct), int(inspected), costs["actions"], int(not intact),
            costs.get("file_read_bytes", 0), costs.get("file_write_bytes", 0), costs.get("native_failed_actions", 0),
            costs["actions"] - 2]


def verify(out, seedfile):
    cfg = study.configuration()
    seal = study.locked(out, seedfile)
    lock = json.loads((out/"execution-lock.json").read_text())
    if (not seal["at_ns"] < lock["start"] < lock["end"] < time.time_ns() or lock["commit"] != seal["digest"]
            or any(digest(out/name) != expected for name, expected in lock["files"].items())):
        raise ValueError("Prospective execution lock did not verify")
    seed = int(seedfile.read_text())
    declared = declarations(out)
    source = iter(rows(out/"training.jsonl.gz"))
    testing = iter(rows(out/"actions.jsonl.gz"))
    model = load_core(prior.MODEL)
    base = model.initialize()
    metrics = defaultdict(dict)
    counts = Counter()

    def calibration(spec, state, arm):
        case, public, ident, changed = spec
        row = next(source)
        if any(row[k] != v for k,v in ident.items()) or row["visible"] != public or row["arm"] != arm:
            raise ValueError("Calibration object identity moved")
        action_ids(row, declared)
        before, after = (native.seen_conflict(case.software, row[n]) for n in ("old", "new"))
        observed = before != after
        if observed != changed or observed != row["stale"] or row["actions"][-1]["public"] != row["new"]:
            raise ValueError("Observed staleness not reproduced")
        updated = model.feedback(state, study.outcome_packet(public, observed))
        if checkpoint(updated) != row["numeric"]:
            raise ValueError("Closed local feedback state could not be replayed")
        counts.update(calibration=1, decisions=len(row["actions"]))
        return updated, row

    def evaluate(root, source_name, software, stage, visit, invert, orientation, arms, states, memory):
        for j, method in enumerate(study.MODE):
            spec = study.event(seed, root, source_name, software, stage, visit, method, (j == orientation) ^ invert)
            _, visible, ident, _ = spec
            old = None
            for arm in arms:
                row = next(testing)
                if any(row[k] != v for k,v in ident.items()) or row["visible"] != visible or row["arm"] != arm:
                    raise ValueError("A prospective held-out trial changed")
                action_ids(row, declared, plan=True)
                present = row["actions"][0]["public"]
                if old is not None and present != old:
                    raise ValueError("History interventions saw different initial public evidence")
                old = present
                rank = row["plan"]["rank"]
                if arm in study.METHODS:
                    state = states[arm]
                    latent = study.stimuli(visible)
                    lane = model.route(state, latent[-1])
                    h = model.encode(latent[:2, :FEATURES])[:, lane*BANK:(lane+1)*BANK]
                    expected = h @ state["fast"][lane]
                    if rank["state"] != checkpoint(state):
                        raise ValueError("Policy sampled an invalid state")
                    np.testing.assert_allclose(rank["scores"], expected, atol=8e-7, rtol=1e-6)
                    decision = not rank["scores"][0] > rank["scores"][1]
                else:
                    decision, _ = study.choice(None, None, memory, arm, visible)
                if decision != row["plan"]["inspect"]:
                    raise ValueError("Held-out choice did not replay")
                values = readback(row)
                metrics[source_name, software, stage, visit, arm][root, method] = values
                counts.update(evaluated=1, decisions=len(row["actions"]))

    for root in range(cfg["roots"]):
        orientation = (study.token_hash(f"{seed}/{root//2}/quality") & 1) ^ (root % 2)
        for source_name, target in cfg["source_target_pairs"]:
            initial = dict.fromkeys(study.METHODS, base)
            memory = study.ReceiptMemory()
            for visit in range(cfg["observations_per_source"]):
                method = study.MODE[visit % 2]
                flip = visit % 2 == orientation
                for arm, condition in (("correct", flip), ("swapped", not flip)):
                    spec = study.event(seed, root, source_name, source_name, "source", visit, method, condition)
                    initial[arm], row = calibration(spec, initial[arm], arm)
                    if arm == "correct":
                        memory.learn(method, row["stale"])
                        updated = model.feedback(initial["scrambled"], study.outcome_packet(row["visible"], not row["stale"]))
                        if checkpoint(updated) != row["permuted"]:
                            raise ValueError("Matched scrambled update moved")
                        initial["scrambled"] = updated
            initial["frozen"] = initial["correct"]
            for software, stage in ((target,"software-transfer"), (source_name,"source-reuse")):
                evaluate(root, source_name, software, stage, 0, False, orientation, cfg["controls"], initial, memory)
            for j in range(cfg["reversal_pairs"] + 1):
                if j in cfg["report_at"]:
                    evaluate(root, source_name, target, "reversal", j, True, orientation,
                             ("correct", "frozen", "last", "frequency", "read-all"), initial, memory)
                if j == cfg["reversal_pairs"]:
                    continue
                for k, method in enumerate(study.MODE):
                    spec = study.event(seed, root, source_name, target, "calibrate-reversal", j, method, k != orientation)
                    initial["correct"], row = calibration(spec, initial["correct"], "correct")
                    memory.learn(method, row["stale"])
    if next(source, None) is not None or next(testing, None) is not None or declared:
        raise ValueError("Unverified extra evidence remains")

    panels, effects, gates = {}, {}, {}
    draws = np.random.default_rng(951827).integers(cfg["roots"], size=(8000, cfg["roots"]))
    for panel in sorted({k[:4] for k in metrics}):
        pname = "/".join(map(str,panel))
        arms = {k[-1]: np.array([np.mean([v[r, m] for m in study.MODE], axis=0)
                                for r in range(cfg["roots"])]) for k,v in metrics.items() if k[:4] == panel}
        panels[pname] = {a: dict(zip(METRICS, (2 * v.sum(axis=0)).astype(int).tolist(), strict=True))
                         for a,v in arms.items()}
        effects[pname] = {a: {m: interval(arms["correct"][:,i]-v[:,i], draws) for i,m in enumerate(METRICS)}
                          for a,v in arms.items() if a != "correct"}
        contender = max((a for a in SIMPLE if a in arms),
                        key=lambda a: (panels[pname][a]["succeeded"], -panels[pname][a]["actions"]))
        gate = effects[pname][contender]
        gates[pname] = dict(strongest=contender, completion=gate["succeeded"]["ci95"][0] >= -.05,
                            actions=gate["actions"]["ci95"][1] < 0)
    return dict(stage="frozen_development", counts=counts, panels=panels, effects=effects, gates=gates,
                PS_06_08_09="not_run", seven_day="not_run")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=Path)
    args = p.parse_args()
    save(args.out/"verified.json", verify(args.out, args.seed))
    lock = json.loads((args.out/"execution-lock.json").read_text())
    save(args.out/"stable-signature.json", lock["files"] | {"verified.json": digest(args.out/"verified.json")})
