"""Execute stateful held-out actions from timestamp-free committed forecasts."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from h05_open_learning_core import load_core
from h05_observed_pair_stream import PairStream
from h05_open_learning_stream import canonical
import h05_stateful_protocol as p
from h05_stateful_protocol import env, prior
from ps06_particle_belief import digest, gz_write, save


def freeze(out, seed_commitment):
    if p.config()["stage"] != "frozen" or len(seed_commitment) != 64 or set(seed_commitment)-set("0123456789abcdef"):
        raise ValueError("registration and seed commitment must be frozen")
    out.mkdir(parents=True)
    save(out / "freeze.json", p.signature() | {"commitment":seed_commitment})
    save(out / "freeze-receipt.json", dict(sha=digest(out / "freeze.json"), closed_ns=time.time_ns()))


def locked(out, seed):
    receipt = json.loads((out / "freeze-receipt.json").read_text())
    f = out / "freeze.json"
    if receipt["sha"] != digest(f) or json.loads(f.read_text()) != p.signature() | {"commitment":digest(seed)}:
        raise ValueError("frozen code, native identity, evidence or seed differs")
    return receipt


class Experiences:
    """One world's isolated arm histories. The worker gets a single checkpoint at a time."""

    def __init__(self, zero, root):
        self.zero, self.root = zero, root
        self.archive = {f"archive-{c}": {a: self.fresh(a) for a in p.SOURCE_SINKS} for c in (0,1)}
        self.target = {}

    def fresh(self, arm):
        if arm in p.NEURAL:
            return self.zero
        if arm == "fixed":
            return None
        return p.simple_policy(arm)

    def group(self, event):
        if event.phase == "source":
            return self.archive[event.source]
        key = event.surface, event.source
        if key not in self.target:
            match = self.archive[f"archive-{self.root%2}"]
            other = self.archive[f"archive-{1-self.root%2}"]
            states = {a: self.fresh(a) for a in p.ARMS}
            states.update({a:deepcopy(match[a]) for a in p.SOURCE_SINKS})
            states.update(opposite=other["warm"], frozen=match["warm"])
            self.target[key] = states
        return self.target[key]


def decision(workers, group, event, item, options, packet, fixed, ledger):
    arm = event.arm
    wall, cpu = time.monotonic_ns(), time.process_time_ns()
    if arm in p.NEURAL:
        proof = prior.read_policy(workers[arm], group[arm], packet, len(options))
    elif arm == "fixed":
        proof = {"order":fixed}
    else:
        values = group[arm].score(item, options, packet)
        proof = dict(scores=values, order=prior.order(values))
    ledger[f"{arm}/read"].update(calls=1, host_cpu_ns=time.process_time_ns()-cpu, wall_ns=time.monotonic_ns()-wall)
    return proof


def learn(workers, group, evidence, event, ledger):
    saved = {}
    for arm in event.sinks:
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        if arm in p.NEURAL:
            workers[arm].restore(group[arm])
            group[arm], saved[arm] = workers[arm].feedback_slate(p.update_slate(evidence))
        else:
            for item, options, packet, selected, better in evidence:
                group[arm].feedback(item, options, packet, [dict(index=selected, success=better)])
            saved[arm] = hashlib.sha256(group[arm].state.tobytes()).hexdigest()
        ledger[f"{arm}/feedback"].update(calls=1, host_cpu_ns=time.process_time_ns()-cpu, wall_ns=time.monotonic_ns()-start)
    return saved


def run(out, seed_file):
    receipt = locked(out, seed_file)
    started = time.time_ns()
    if receipt["closed_ns"] >= started:
        raise ValueError("trajectory started before freeze")
    seed = int(seed_file.read_text())
    cfg = p.config()
    zero = load_core(prior.MODEL).initialize()
    measured, resources, storage = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    records = []
    cpu, wall = time.process_time_ns(), time.monotonic_ns()
    journal = out / "decisions.jsonl"
    with ExitStack() as stack, journal.open("xb") as committed:
        workers = {a:stack.enter_context(PairStream(prior.MODEL,"top-project")) for a in p.NEURAL}
        for root in range(cfg["roots"]):
            books = Experiences(zero, root)
            for event in p.plan(seed, root, cfg):
                identity = dict(root=root, surface=event.surface, phase=event.phase, arm=event.arm, episode=event.episode)
                byarm = books.group(event)
                positions = p.option_order(seed, root, event)
                rotation = p.fixed_order(seed, root, event)
                group = f"{event.surface}/{event.phase}/{event.arm}"
                with env.session(event.fixture) as world:
                    start = world.snapshot()
                    before = p.rubric(world, start, start)
                    if before[2]:
                        raise ValueError("fixture was solved without contact")
                    moves, evidence, old_step = [], [], None
                    peak = p.count_storage(world.root)
                    for turn in range(cfg["budget"]):
                        item, opts, packet, allowed = p.numeric_context(event,positions,old_step,turn)
                        prediction = decision(workers, byarm, event, item, opts, packet, rotation, measured)
                        position = p.eligible(prediction, allowed)
                        issued = identity | dict(turn=turn, position=position, prediction=prediction)
                        payload = canonical(issued)
                        pending = hashlib.sha256(payload).hexdigest()
                        committed.write(payload+b"\n")
                        committed.flush()
                        result = world.act(positions[position])
                        current = world.snapshot()
                        after = p.rubric(world, start, current)
                        better = bool(after[:2] > before[:2] and result["status"] == 0)
                        feedback = dict(position=position, forecast=pending, result=result, after=list(after))
                        moves.append(feedback)
                        evidence.append((item,opts,packet,position,better))
                        old_step, before = feedback, after
                        peak = max(peak, p.count_storage(world.root))
                        if after[2] and event.phase != "source":
                            break
                    update = learn(workers, byarm, evidence, event, measured)
                    records.append(identity | dict(fixture=env.as_record(event.fixture), start=start, moves=moves, end=current,
                                                   updates=update))
                    resources[group].update(world.usage)
                    storage[group]["episodes"] += 1
                    storage[group]["highest_native_file_bytes"] = max(storage[group]["highest_native_file_bytes"],peak)
    results = out / "trajectories.jsonl.gz"
    gz_write(results, records)
    save(out / "closed.json", {a:dict(policy=x.opening, counts=x.closing["counts"], violations=x.closing["violations"])
                               for a,x in workers.items()})
    files = (journal.name, results.name, "closed.json")
    save(out / "trajectory-lock.json", dict(started_ns=started, closed_ns=time.time_ns(), files={n:digest(out/n) for n in files}))
    save(out / "resources.json", dict(host_cpu_ns=time.process_time_ns()-cpu, wall_ns=time.monotonic_ns()-wall,
         policy_host=measured, native=resources, storage=storage, gpu=False, external_models=0,
         neural_persistent_bytes=1024, neural_packet_bytes=p.SLOTS*(p.FEATURES+2)*4, episode_buffer_rows=cfg["budget"],
         controls_bytes={a:p.simple_policy(a).state.nbytes for a in p.SIMPLE},
         streams={a:dict(sent=x.sent, received=x.received, rss_kib=x.closing["peak_rss_kib"],
                         compute_ns=x.closing["compute_ns"]) for a,x in workers.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","run"))
    parser.add_argument("out", type=Path)
    parser.add_argument("seed_or_commitment", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.out, args.seed_or_commitment.read_text().strip())
    else:
        run(args.out,args.seed_or_commitment)
