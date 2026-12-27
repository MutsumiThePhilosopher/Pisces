"""Post-handoff native rerun separating shared cue identity from action wording."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic_ns

import h05_freshness as h
import h05_read_value_native as native
from h05_grounding_protocol import prior
from h05_open_learning_cli import features
from h05_open_learning_core import FEATURES
from h05_paired_core import load_core
from h05_paired_stream import PairedStream
from h05_prompt_routing import key as cue_vector
from ps06_particle_belief import digest, gz_write, rows, save
from verify_h05_freshness import readback


ALIAS = {
    "make": {"incremental": "append a line to build.cfg", "replacement": "overwrite the build configuration"},
    "pandas": {"incremental": "concat and write new tariff rows", "replacement": "rewrite the tariff table"},
}
MODES = ("canonical", "raw-text", "raw-key", "raw-both")


def changed_packet(visible, arm):
    packet = h.stimuli(visible)
    method, software = visible["method"], visible["software"]
    phrase = ALIAS[software][method]
    if arm in ("raw-text", "raw-both"):
        question = f"Review after {phrase} in {software}."
        for i, action in enumerate(h.ACTIONS):
            packet[i, :FEATURES] = features(question, action, f"{action} after {phrase}")[0]
    if arm in ("raw-key", "raw-both"):
        packet[-1, :32] = cue_vector(phrase)
    return packet


def numeric_replay(source, worker, base):
    states = defaultdict(lambda: base)
    for row in rows(source/"training.jsonl.gz"):
        if row["stage"] != "source" or row["arm"] != "correct":
            continue
        prefix = row["root"], row["source"]
        states[prefix], checksum = h.learn(worker, states[prefix], row["visible"], row["stale"])
        if checksum != row["numeric"]:
            raise ValueError("Development probe received a different learned history")
    return states


def run(source, out, seedfile):
    h.locked(source, seedfile)
    stable = json.loads((source/"stable-signature.json").read_text())
    if any(digest(source/name) != expected for name, expected in stable.items()):
        raise ValueError("Locked causal study artifacts changed")
    seed = int(seedfile.read_text())
    verified = {(r["root"],r["source"],r["visible"]["method"]):r for r in rows(source/"actions.jsonl.gz")
                if (r["stage"],r["arm"]) == ("software-transfer","correct")}
    start = monotonic_ns()
    model = load_core(prior.MODEL)
    out.mkdir(parents=True)
    facts, costs = [], defaultdict(Counter)
    with PairedStream(prior.MODEL, "prototype") as worker, (out/"decisions.jsonl").open("x", encoding="ascii") as ledger:
        def append(record):
            line = native.json_line(record)
            ledger.write(line+"\n")
            ledger.flush()
            return native.digest_bytes(line.encode())

        states = numeric_replay(source, worker, model.initialize())
        for (root, software, method), row in sorted(verified.items()):
            target = row["software"]
            orientation = (h.token_hash(f"{seed}/{root//2}/quality") & 1) ^ (root % 2)
            condition = h.MODE.index(method) == orientation
            spec = h.event(seed, root, software, target, "software-transfer", 0, method, condition)
            _, visible, ident, _ = spec
            state = states[root, software]
            initial_route = model.route(state, h.stimuli(visible)[-1])
            for arm in MODES:
                with h.scope(spec, out, arm, append) as (env, read_fn, before):
                    packet = changed_packet(visible, arm)
                    route = model.route(state, packet[-1])
                    result = prior.read_policy(worker, state, packet, len(h.ACTIONS))
                    inspect = not result["scores"][0] > result["scores"][1]
                    if arm == "canonical" and (result != row["plan"]["rank"] or inspect != row["plan"]["inspect"]):
                        raise ValueError("Canonical readout could not be replayed")
                    plan = dict(ident, arm=arm, operation="decision", inspect=inspect, rank=result)
                    proof = append(plan)
                    new = env.take("fresh_native_view", read_fn) if inspect else before
                    h.apply(env, arm, native.seen_conflict(target, new))
                    measured = dict(ident, arm=arm, plan=plan, plan_hash=proof, actions=env.receipts,
                                    readback=env.independent(), logical_io=dict(env.work),
                                    route=route, same_route=route == initial_route)
                    values = readback(measured)
                    if arm == "canonical" and measured["readback"] != row["readback"]:
                        raise ValueError("Native baseline did not replay at identical stimulus")
                    facts.append(measured)
                    costs[target+"/"+arm].update(trials=1, complete=values[0], reads=values[1], calls=values[2],
                                                 collateral=values[3], native_failures=values[6],
                                                 original_route=int(route == initial_route))
    gz_write(out/"audit-native.jsonl.gz", facts)
    save(out/"audit.json", dict(stage="DEVELOPMENT_ONLY", frozen_evidence=stable, total_native_trials=len(facts), totals=costs,
         role_aliases=ALIAS, numerics="Only the display and/or route label was replaced. The core and physical execution were held fixed."))
    save(out/"resource.json", dict(wall_ns=monotonic_ns()-start, closed=worker.closing, sent=worker.sent, received=worker.received))
    names = ("decisions.jsonl", "audit-native.jsonl.gz", "audit.json")
    save(out/"stable-signature.json", {n:digest(out/n) for n in names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=Path)
    args = parser.parse_args()
    run(args.source, args.out, args.seed)
