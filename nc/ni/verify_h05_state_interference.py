"""Rebuild numerical interventions and settle locked forecasts with native outputs."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

import h05_observed_pair_core as core
from h05_prompt_routing_core import load_core, split
from h05_open_learning_stream import canonical
import h05_state_interference_protocol as p
from h05_state_interference_protocol import app, cli, native, previous, prior
from h05_state_interference import locked
from h05_target_feedback import ARCHIVE
from ps06_particle_belief import digest, gz_write, rows, save
from verify_h05_observed_pair import revision_update
from verify_h05_open_learning_python import checkpoint
from verify_h05_prompt_routing import bank_feedback
from verify_h05_relative_feedback import reference_update, verify_scores
from verify_h05_sparse_revision import actual
from verify_h05_target_feedback import account, metrics, independent_goal

METRICS = ("first", "within_three", "calls")
EFFECTS = {
    "fast-without-trace": {"inherit-fast": 1, "inherit-neither": -1},
    "trace-without-fast": {"inherit-trace": 1, "inherit-neither": -1},
    "fast-with-trace": {"inherit-both": 1, "inherit-trace": -1},
    "trace-with-fast": {"inherit-both": 1, "inherit-fast": -1},
    "interaction": {"inherit-both": 1, "inherit-neither": 1, "inherit-fast": -1, "inherit-trace": -1},
    "inherited-vs-zero": {"inherit-both": 1, "inherit-neither": -1},
    "retention-qualification": {"frozen": 1, "zero-frozen": -1},
}


def rebuild(cfg, seq, model, ref, proto, zero, db, catalog, counts, ledger):
    source_catalog = json.loads((prior.CLI / "catalogue.json").read_text())
    archive = defaultdict(list)
    for x in rows(ARCHIVE / "experience.jsonl.gz"):
        archive[x["world"], x["item"]["app"]].append(x)
    recovered = {}
    for i, row in enumerate(rows(prior.CLI / "practice.jsonl.gz")):
        origin = next(seq)
        if origin["source"] != i or i != row["world"]:
            raise ValueError("source root identity mismatch")
        numeric = zero
        simple = {a: p.Baseline(a) for a in p.SIMPLE}
        counts["source"]["restore"] += 1
        for k, expected in enumerate(origin["states"]):
            slate = row["history"][4*k:4*k+4]
            item = slate[0]["item"]
            opts, packet = cli.positions(item, source_catalog)
            for ctl in simple.values():
                ctl.feedback(item, opts, packet, slate)
            numeric = reference_update(ref, numeric, prior.observed_slate(packet, slate), expected)
            counts["source"]["feedback"] += 1
        if 4*len(origin["states"]) != len(row["history"]):
            raise ValueError("incomplete source reconstruction")
        for w in range(i, cfg["worlds"], cfg["sources"]):
            for surface in cfg["ports"].values():
                routing, dense = split(numeric), numeric
                ctl = deepcopy(simple)
                for record in archive[w, surface]:
                    item = record["item"]
                    opts, packet = cli.positions(item, catalog)
                    mark = record["convention"]
                    then = time.process_time_ns()
                    replayed = [actual(db, item, opts, e["index"], mark) for e in record["records"]]
                    ledger[f"archive/{surface}"]["host_cpu_ns"] += time.process_time_ns()-then
                    account(ledger[f"archive/{surface}"], item, replayed)
                    if replayed != record["records"]:
                        raise ValueError("inherited native source evidence differs")
                    slate = prior.observed_slate(packet, replayed)
                    routing, _ = bank_feedback(proto, routing, "prototype", slate.reshape(packet.shape), item,
                                               record["states"]["prototype"])
                    dense, _, _, _ = revision_update(model, ref, dense, slate, record["states"]["dense"])
                    for name in ("bank", "archive"):
                        counts[name].update(restore=1, feedback=1)
                    for method in ctl.values():
                        method.feedback(item, opts, packet, replayed)
                recovered[w, surface] = dense, ctl
    return recovered


def cut(state, donor, zero):
    # Reconstruct the masks independently of the runner's table.
    return {"inherit-both": state,
            "inherit-fast": dict(fast=state["fast"], trace=zero["trace"]),
            "inherit-trace": dict(fast=zero["fast"], trace=state["trace"]),
            "inherit-neither": zero, "opposite-history": donor, "frozen": state, "zero-frozen": zero}


def views(opts, seed, w, backend):
    alias = p.alternatives(opts, seed, w, backend, "stable-aliases")
    new = p.alternatives(opts, seed, w, backend, "new-aliases")
    names = [set(a[0] for a in option) for option in (opts, alias, new)]
    if len(set.union(*names)) != 3 * len(opts) or any(
            [a[1] for a in option] != [a[1] for a in opts] for option in (alias, new)):
        raise ValueError("alias scenarios are not disjoint, description-preserving bijections")
    return dict(zip(p.TARGET_PANELS, (opts, alias, new), strict=True))


def accepted(item, raw, flag):
    family = "changed-contract" if item["work"] == "reverse-contract" else "unseen-boundary"
    goal = independent_goal(dict(item, family=family), flag)
    return [r | {"success": type(r["result"]) is type(goal) and r["result"] == goal} for r in raw]


def outcomes_for(panel, item, flag, original, db, catalog, backend, cache, wire, ledger):
    if panel in p.TARGET_PANELS:
        if "target" not in cache:
            raw = p.native_batch(item, original, list(range(len(original))), wire[backend], whole=True)
            cache["target"] = accepted(item, raw, flag)
        return cache["target"]
    opts = catalog[item["app"]]["options"]
    start = time.process_time_ns()
    results = [actual(db, item, opts, j, flag) for j in range(len(opts))]
    ledger[f"source-test/{item['app']}"]["host_cpu_ns"] += time.process_time_ns()-start
    account(ledger[f"source-test/{item['app']}"], item, results)
    return results


def analysis(cfg, samples):
    n = cfg["sources"]
    draw = np.random.default_rng(681933).integers(n, size=(5000, n))
    matrices, effects, gates = {}, {}, {}
    for key, byarm in samples.items():
        arr = {arm: np.asarray([np.mean(groups[i], axis=0) for i in range(n)]) for arm, groups in byarm.items()}
        matrices[key] = {a: dict(zip(METRICS, map(float, v.mean(axis=0)), strict=True)) for a, v in arr.items()}
        effects[key] = {}
        for name, weights in EFFECTS.items():
            delta = sum(arr[a]*weight for a, weight in weights.items())
            lo, hi = np.quantile(delta[draw].mean(axis=1), [.025, .975], axis=0)
            effects[key][name] = {m: dict(mean=float(delta[:, j].mean()), ci95=[float(lo[j]), float(hi[j])])
                                  for j, m in enumerate(METRICS)}
        if key.endswith("/native-labels/4"):
            best = max(p.SIMPLE, key=lambda a: matrices[key][a]["first"])
            candidates = ("inherit-both", "inherit-fast", "inherit-trace")
            gates[key] = {}
            for a in candidates:
                versus = {}
                for label, b in (("cold", "inherit-neither"), ("simple", best)):
                    d = arr[a][:, 0] - arr[b][:, 0]
                    q = np.quantile(d[draw].mean(axis=1), [.025, .975])
                    versus[label] = dict(mean=float(d.mean()), ci95=list(map(float, q)),
                                         pass_gate=bool(d.mean() >= .10 and q[0] > 0) if label == "cold" else bool(q[0] >= -.05))
                gates[key][a] = dict(best_simple=best, **versus)
        if key.endswith("/familiar-cue/0") or key.endswith("/familiar-cue/4"):
            check = effects[key]["retention-qualification"]["first"]
            gates[key] = {"qualified": check["mean"] >= .10 and check["ci95"][0] > 0}
            for a in ("inherit-both", "inherit-fast", "inherit-trace"):
                d = arr[a][:, 0] - arr["frozen"][:, 0]
                q = np.quantile(d[draw].mean(axis=1), [.025, .975])
                gates[key][a] = dict(mean=float(d.mean()), ci95=list(map(float, q)), noninferior=bool(q[0] >= -.05))
    return matrices, effects, gates


def verify(out, secret):
    cfg = p.config()
    receipt = locked(out, secret)
    lock = json.loads((out / "forecast-lock.json").read_text())
    if not receipt["closed_ns"] < lock["started_ns"] < lock["closed_ns"] < time.time_ns() or any(
            digest(out / n) != sig for n, sig in lock["files"].items()):
        raise ValueError("forecasts were not locked before native evaluation")
    start, cpu = time.monotonic_ns(), time.process_time_ns()
    seed = int(secret.read_text())
    core.select("mean-carry")
    ref = core.load_core(prior.MODEL)
    core.select("top-project")
    model = core.load_core(prior.MODEL)
    proto = load_core(prior.MODEL)
    zero = ref.initialize()
    target = native.old.identity()
    origin, starts, practices,forecasts = (iter(rows(out / f"{n}.jsonl.gz"))
                                         for n in ("source", "starts", "practice", "forecasts"))
    counts = {a: Counter(restore=0, read=0, feedback=0) for a in (*p.NUMERIC, "bank", "archive", "source")}
    ledger, wire = defaultdict(Counter), defaultdict(Counter)
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    settled, exposure = [], []
    with app.runtime() as (db, catalog):
        inherited = rebuild(cfg, origin, model, ref, proto, zero, db, catalog, counts, ledger)
        for w in range(cfg["worlds"]):
            donor = previous.donor_world(w)
            for backend, surface in cfg["ports"].items():
                state, start_controls = inherited[w, surface]
                original = target[backend]["options"]
                options = views(original, seed, w, backend)
                for work in cfg["workflows"]:
                    identity = dict(world=w, source=w % cfg["sources"], backend=backend, surface=surface, work=work, donor=donor)
                    mode = previous.convention(cfg, w, surface, work)
                    live = {label: cut(state, inherited[donor,surface][0], zero) for label in p.TARGET_PANELS[:2]}
                    simple = {label: deepcopy(start_controls) for label in live}
                    if next(starts) != identity | {"states": {a: checkpoint(s) for a, s in live["native-labels"].items()}}:
                        raise ValueError("fast and trace intervention masks differ")
                    hits = []
                    for turn in range(cfg["practice_rounds"] + 1):
                        if turn:
                            training = next(practices)
                            item = native.fixture(seed, w, backend, work, turn, False)
                            keys = identity | dict(round=turn, item=item, mode=mode)
                            if any(training[k] != v for k, v in keys.items()) or set(training["states"]) != set(live):
                                raise ValueError("training inputs are not matched")
                            indices = previous.exploration(cfg, seed, w, backend, work, turn, len(original))
                            executed = p.native_batch(item, original, indices, wire[f"replay/{backend}"])
                            real = accepted(item, executed, mode)
                            if real != training["native"]:
                                raise ValueError("actual selected native feedback changed")
                            hits.extend(e["success"] for e in real)
                            for label, byarm in live.items():
                                opts = options[label]
                                packet = p.packet_for(item, opts)
                                slate = prior.observed_slate(packet, real)
                                proof = training["states"][label]
                                if set(proof) != set(p.LIVE):
                                    raise ValueError("unregistered training arms")
                                for a in p.LIVE:
                                    byarm[a], _, _, _ = revision_update(model, ref, byarm[a], slate, proof[a])
                                    counts[a].update(feedback=1, restore=1)
                                for policy in simple[label].values():
                                    policy.feedback(item, opts, packet, real)
                        if turn not in cfg["checkpoints"]:
                            continue
                        exposure.append(identity | dict(round=turn, correct=sum(hits), failed=len(hits)-sum(hits),
                                                        first=(hits.index(True)+1) if True in hits else None))
                        cache = {}
                        for panel, task, mark in p.probes(cfg, seed, w, backend, surface, work, turn):
                            forecast = next(forecasts)
                            keys = identity | dict(round=turn, item=task, mode=mark, panel=panel)
                            if any(forecast[k] != v for k,v in keys.items()) or set(forecast["predictions"]) != set(p.ARMS):
                                raise ValueError("sealed evaluation case, identity or arms differ")
                            opt = options[panel] if panel in options else catalog[surface]["options"]
                            label = "stable-aliases" if panel in ("stable-aliases", "new-aliases") else "native-labels"
                            packet = p.packet_for(task, opt)
                            results = outcomes_for(panel, task, mark, original, db, catalog, backend, cache, wire, ledger)
                            if not any(r["success"] for r in results):
                                raise ValueError("test case has no correct candidate")
                            verdict, bucket = {}, f"{backend}/{work}/{panel}/{turn}"
                            for a, f in forecast["predictions"].items():
                                if a in p.NUMERIC:
                                    verify_scores(model, live[label][a], opt, packet, f)
                                    counts[a].update(read=1, restore=1)
                                else:
                                    expected = simple[label][a].score(task, opt, packet)
                                    np.testing.assert_allclose(f["scores"], expected, atol=7e-7, rtol=1e-6)
                                    if f["order"] != sorted(range(len(expected)), key=lambda j: (-expected[j], j)):
                                        raise ValueError("simple action ranking differs")
                                values = metrics(f["order"], results)
                                samples[bucket][a][identity["source"]].append(values)
                                accepted_calls = f["order"][:values[2]]
                                counter = ledger[f"logical/{bucket}/{a}"]
                                account(counter, task, [results[j] for j in accepted_calls])
                                counter["action_label_bytes"] += sum(len(opt[j][0].encode()) for j in accepted_calls)
                                counter["option_text_bytes"] += sum(len(x[1].encode()) for x in opt)
                                counter["prompt_bytes"] += len(task["prompt"].encode())
                                verdict[a] = values
                            settled.append(keys | dict(receipts=results, scores=verdict))
    if any(next(seq, None) is not None for seq in (origin, starts, practices, forecasts)):
        raise ValueError("extra forecast or training records")
    closed = json.loads((out / "closed.json").read_text())
    for a, x in closed.items():
        policy = x["policy"]
        seal = policy["policy"]
        if (x["counts"] != counts[a] or x["violations"] or policy["state_bytes"] != 1024
                or policy["model_sha256"] != digest(prior.MODEL) or seal["fds"] != [0, 1, 2]
                or seal["network_after_seal"] or seal["open_files_after_seal"] or not seal["tsync"]
                or any(policy["probes"][k]["errno"] != 1 for k in ("native_open", "native_socket", "native_dup_stdin"))):
            raise ValueError("worker authorization or receipt counts changed")
    panels, effects, gates = analysis(cfg, samples)
    gz_write(out / "native-settlement.jsonl.gz", settled)
    stable_wire = {name: {k:v for k,v in stat.items() if not k.endswith("_ns")} for name, stat in wire.items()}
    stable_ledger = {name: {k:v for k,v in stat.items() if not k.endswith("_ns")} for name, stat in ledger.items()}
    save(out / "verified.json", dict(panels=panels, effects=effects, gates=gates, counts=counts, exposure=exposure,
             worlds=cfg["worlds"], forecasts=len(settled), wire=stable_wire, ledger=stable_ledger,
             ps_06_08_09="NOT_RUN", seven_day="NOT_RUN", production="NOT_RUN"))
    save(out / "settlement-lock.json", dict(forecast=digest(out / "forecast-lock.json"),
             settlement=digest(out / "native-settlement.jsonl.gz"), verified=digest(out / "verified.json"), closed_ns=time.time_ns()))
    save(out / "verification-resources.json", dict(wall_ns=time.monotonic_ns()-start, cpu_ns=time.process_time_ns()-cpu,
                                                        wire=wire, in_process_source=ledger))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed_file", type=Path)
    args = parser.parse_args()
    verify(args.out, args.seed_file)
