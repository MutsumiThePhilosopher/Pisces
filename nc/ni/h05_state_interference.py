"""Record prospective H05 forecasts under a two-by-two numeric state intervention."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import time

from h05_target_feedback import ARCHIVE
from h05_open_learning_core import load_core
from h05_observed_pair_stream import PairStream
from h05_prompt_routing_stream import RoutingStream
import h05_state_interference_protocol as p
from h05_state_interference_protocol import app, cli, launch, native, previous, prior
from ps06_particle_belief import digest, gz_write, rows, save
from verify_h05_open_learning_python import checkpoint


def freeze(out, commitment):
    if len(commitment) != 64 or set(commitment) - set("0123456789abcdef"):
        raise ValueError("invalid preregistered commitment")
    if json.loads(p.REG.read_text())["stage"] != "frozen":
        raise ValueError("finish preregistration before freezing outputs")
    out.mkdir(parents=True)
    save(out / "freeze.json", p.signature() | {"commitment": commitment})
    save(out / "freeze-receipt.json", dict(sha=digest(out / "freeze.json"), closed_ns=time.time_ns()))


def locked(out, secret):
    receipt = json.loads((out / "freeze-receipt.json").read_text())
    frozen = out / "freeze.json"
    if digest(frozen) != receipt["sha"] or json.loads(frozen.read_text()) != p.signature() | {"commitment": digest(secret)}:
        raise ValueError("interference study freeze changed")
    return receipt


def controls():
    return {a: p.Baseline(a) for a in p.SIMPLE}


def update_controls(baselines, item, options, packet, events, costs):
    for a, policy in baselines.items():
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        policy.feedback(item, options, packet, events)
        costs[a + "/feedback"].update(calls=1, wall_ns=time.monotonic_ns() - start,
                                       cpu_ns=time.process_time_ns() - cpu)


def one_origin(workers, db, old_cli, catalogue, archive, fresh, i, record, costs):
    initial, _, _, hashes = prior.seed_tree(workers["source"], record["history"], old_cli, fresh)
    baselines = controls()
    for j in range(0, len(record["history"]), 4):
        group = record["history"][j:j+4]
        item = group[0]["item"]
        options, packet = cli.positions(item, old_cli)
        update_controls(baselines, item, options, packet, group, costs)
    states = {}
    for (w, surface), history in archive.items():
        if w % 12 != i:
            continue
        selected = deepcopy(baselines)
        _, dense = launch.last.base.replay_states(db, workers["bank"], workers["archive"],
                          initial, history, catalogue, prior.Simpler())
        for episode in history:
            item = episode["item"]
            options, packet = cli.positions(item, catalogue)
            update_controls(selected, item, options, packet, episode["records"], costs)
        states[w, surface] = (dense, selected)
    return states, dict(source=i, states=hashes)


def branches(archived, donor, fresh):
    variants = {arm: {k: (archived if k in fields else fresh)[k] for k in fresh}
                for arm, fields in p.FACTORIAL.items()}
    return variants | {"opposite-history": donor, "frozen": archived, "zero-frozen": fresh}


def read(workers, states, simple, item, options, packet, costs):
    forecasts = {}
    for arm, state in states.items():
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        forecasts[arm] = prior.read_policy(workers[arm], state, packet, len(options))
        costs[arm+"/read"].update(calls=1, wall_ns=time.monotonic_ns()-start, cpu_ns=time.process_time_ns()-cpu)
    for a, mod in simple.items():
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        scores = mod.score(item, options, packet)
        forecasts[a] = dict(scores=scores, order=prior.order(scores))
        costs[a+"/read"].update(calls=1, wall_ns=time.monotonic_ns()-start, cpu_ns=time.process_time_ns()-cpu)
    return forecasts


def run(out, secret):
    cfg = p.config()
    receipt = locked(out, secret)
    started = time.time_ns()
    if started <= receipt["closed_ns"]:
        raise ValueError("planning preceded freeze")
    seed = int(secret.read_text())
    clock, cpu = time.monotonic_ns(), time.process_time_ns()
    fresh = load_core(prior.MODEL).initialize()
    old_cli = json.loads((prior.CLI / "catalogue.json").read_text())
    target = native.old.identity()
    archive = defaultdict(list)
    for record in rows(ARCHIVE / "experience.jsonl.gz"):
        archive[record["world"], record["item"]["app"]].append(record)
    states, source, starts, practice, forecasts = {}, [], [], [], []
    costs, native_costs = defaultdict(Counter), defaultdict(Counter)
    with ExitStack() as stack:
        db, app_catalog = stack.enter_context(app.runtime())
        workers = {a: stack.enter_context(PairStream(prior.MODEL, "top-project")) for a in (*p.NUMERIC, "archive")}
        workers["source"] = stack.enter_context(PairStream(prior.MODEL, "mean-carry"))
        workers["bank"] = stack.enter_context(RoutingStream(prior.MODEL, "prototype"))
        for i, record in enumerate(rows(prior.CLI / "practice.jsonl.gz")):
            restored, root = one_origin(workers, db, old_cli, app_catalog, archive, fresh, i, record, costs)
            states.update(restored)
            source.append(root)
        for w in range(cfg["worlds"]):
            donor = previous.donor_world(w)
            for backend, surface in cfg["ports"].items():
                archived, ctl = states[w, surface]
                original = target[backend]["options"]
                for work in cfg["workflows"]:
                    ids = dict(world=w, source=w % cfg["sources"], backend=backend, surface=surface, work=work, donor=donor)
                    mode = previous.convention(cfg, w, surface, work)
                    live = {label: branches(archived, states[donor, surface][0], fresh)
                            for label in ("native-labels", "stable-aliases")}
                    learners = {label: deepcopy(ctl) for label in live}
                    starts.append(ids | {"states": {a: checkpoint(s) for a, s in live["native-labels"].items()}})
                    for turn in range(cfg["practice_rounds"] + 1):
                        if turn:
                            q = native.fixture(seed, w, backend, work, turn, False)
                            indices = previous.exploration(cfg, seed, w, backend, work, turn, len(original))
                            outcomes = p.native_batch(q, original, indices, native_costs[f"{backend}/{work}"])
                            goal = native.expectation(q, mode)
                            for e in outcomes:
                                e["success"] = type(e["result"]) is type(goal) and e["result"] == goal
                            updates = {}
                            for label, arms in live.items():
                                options = p.alternatives(original, seed, w, backend, label)
                                packet = p.packet_for(q, options)
                                slate = prior.observed_slate(packet, outcomes)
                                hashes = {}
                                for a in p.LIVE:
                                    started_arm, cpu_arm = time.monotonic_ns(), time.process_time_ns()
                                    workers[a].restore(arms[a])
                                    arms[a], hashes[a] = workers[a].feedback_slate(slate)
                                    costs[a+"/feedback"].update(calls=1, wall_ns=time.monotonic_ns()-started_arm,
                                                                 cpu_ns=time.process_time_ns()-cpu_arm)
                                updates[label] = hashes
                                update_controls(learners[label], q, options, packet, outcomes, costs)
                            practice.append(ids | dict(round=turn, item=q, mode=mode, native=outcomes, states=updates))
                        if turn not in cfg["checkpoints"]:
                            continue
                        for panel, item, flag in p.probes(cfg, seed, w, backend, surface, work, turn):
                            label = "stable-aliases" if panel in ("stable-aliases", "new-aliases") else "native-labels"
                            options = (p.alternatives(original, seed, w, backend, panel)
                                       if panel in p.TARGET_PANELS else app_catalog[surface]["options"])
                            packet = p.packet_for(item, options)
                            predictions = read(workers, live[label], learners[label], item, options, packet, costs)
                            forecasts.append(ids | dict(round=turn, panel=panel, item=item, mode=flag, predictions=predictions))
    streams = {a: dict(sent=x.sent, received=x.received, compute_ns=x.closing["compute_ns"], rss_kib=x.closing["peak_rss_kib"])
               for a, x in workers.items()}
    have = ((sum(v.nbytes for v in warm.values()), sum(mod.state.nbytes for mod in ctl.values()))
            for warm, ctl in states.values())
    records = [sum(pair) for pair in have]
    baseline_bytes = {name: algo.state.nbytes for name, algo in controls().items()}
    for n, data in (("source", source), ("starts", starts), ("practice", practice), ("forecasts", forecasts)):
        gz_write(out / f"{n}.jsonl.gz", data)
    save(out / "closed.json", {a: dict(policy=x.opening, counts=x.closing["counts"], violations=x.closing["violations"])
                               for a, x in workers.items()})
    files = ("closed.json", "source.jsonl.gz", "starts.jsonl.gz", "practice.jsonl.gz", "forecasts.jsonl.gz")
    save(out / "forecast-lock.json", dict(started_ns=started, closed_ns=time.time_ns(), files={n: digest(out / n) for n in files}))
    save(out / "resources.json", dict(wall_ns=time.monotonic_ns()-clock, cpu_ns=time.process_time_ns()-cpu,
         native=native_costs, host_costs=costs, streams=streams, external_models=0, gpu=False,
         baselines_persistent_bytes=baseline_bytes, per_neural_bytes=1024, archive_snapshot_bytes=sum(records),
         concurrent_episode_extra_upper_bytes=2*(len(p.LIVE)*1024+sum(baseline_bytes.values())),
         training_packet_bytes=cli.SLOTS*(cli.FEATURES+2)*4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "predict"))
    parser.add_argument("out", type=Path)
    parser.add_argument("seed_file", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.out, args.seed_file.read_text().strip())
    else:
        run(args.out, args.seed_file)
