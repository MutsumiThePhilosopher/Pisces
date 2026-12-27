"""Generate, lock and predict synthetic binary scenes without revealing labels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from ps06_particle_belief_core import (EDGES, PARTICLES, SIZE, TICKS, WIDTH,
    ParticleCore, population, resample_step, static_importance, weighted_marginal)

ROOT = Path(__file__).resolve().parent
PREREG = ROOT / "PREREG/PS06-Particle-Belief-v1.json"
CORE = ParticleCore()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, outcome):
    path.write_text(json.dumps(outcome, sort_keys=True, indent=2, allow_nan=False) + "\n")


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def gz_write(path, records):
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for record in records:
            stream.write(canonical(record).encode() + b"\n")


def layout(rng, family):
    base = [(i, (i + 1) % SIZE) for i in range(SIZE)]
    if family == "cross-chords":
        base += [(i, i + 6) for i in range(6)]
    elif family == "coupled-lobes":
        base[5], base[11] = (5, 0), (11, 6)
        base += [(i, i + 3) for i in (0, 1, 2, 6)] + [(1, 9), (4, 7)]
    else:
        raise ValueError("unknown synthetic graph family")
    edges = rng.permutation(SIZE)[np.array(base)]
    return edges.astype(np.uint8)[rng.permutation(EDGES)]


def worlds(seed, spec, limit):
    """One independent unit shares layout and nominal question across two histories."""
    for index, family in enumerate(spec["families"]):
        for pair in range(limit):
            rng = np.random.default_rng(np.random.SeedSequence((seed, index, pair)))
            edges = layout(rng, family)
            locations = rng.permutation(SIZE)
            targets, hints = locations[2:7], locations[:2]
            answers = rng.choice([-1, 1], size=2)
            hint_accuracy = spec["hint_accuracy"]
            hint_strength = .5 * np.log(hint_accuracy / (1 - hint_accuracy))
            hint_vector = np.zeros(WIDTH, dtype=np.float32)
            hint_vector[1 + hints] = hint_strength * answers
            for twin in range(2):
                truth = rng.choice([-1, 1], size=SIZE)
                # Condition on the same two visible soft cues in both histories.
                truth[hints] = np.where(rng.random(2) < hint_accuracy, answers, -answers)
                accuracy = rng.uniform(*spec["unary_accuracy"], size=SIZE)
                clicks = np.where(rng.random(SIZE) < accuracy, truth, -truth)
                field = clicks * .5 * np.log(accuracy / (1 - accuracy))
                accuracy = rng.uniform(*spec["edge_accuracy"], size=EDGES)
                signs = truth[edges[:, 0]] * truth[edges[:, 1]]
                signs = np.where(rng.random(EDGES) < accuracy, signs, -signs)
                coupling = signs * .5 * np.log(accuracy / (1 - accuracy))
                yield {
                    "family": family, "pair": pair, "twin": twin, "edges": edges.tolist(),
                    "field": field.tolist(), "coupling": coupling.tolist(), "q": hint_vector.tolist(),
                    "pool": targets.tolist(), "near": int(locations[-1]),
                    "truth": truth.tolist(),
                }


def state_for(record, replica):
    state = CORE.initialize(replica)
    for key in ("edges", "field", "coupling"):
        state[key][:] = record[key]
    state["particles"] = population(state, state["field"])
    return state


def question(record, idle):
    q = np.asarray(record["q"], dtype=np.float32).copy()
    q[0] = idle
    return q


def unfold(state, field, particles):
    """An explicit fixed-depth nonrecursive comparator using the same operations."""
    a = resample_step(state, field, particles, 1)
    b = resample_step(state, field, a, 2)
    c = resample_step(state, field, b, 3)
    d = resample_step(state, field, c, 4)
    e = resample_step(state, field, d, 5)
    f = resample_step(state, field, e, 6)
    g = resample_step(state, field, f, 7)
    return resample_step(state, field, g, 8)


def rollout(state, q, idle):
    hint = q[1:1+SIZE]
    if idle:
        mid2 = CORE.advance(state, 0, 2)
        mid4 = CORE.advance(mid2, 0, 2)
        last = CORE.advance(mid4, 0, 4)
        trace = {key: CORE.begin_query(item, q) for key, item in (
            ("zero", state), ("two", mid2), ("four", mid4), ("eight", last))}
    else:
        start = CORE.begin_query(state, q)
        mid2 = CORE.think(start, 2)
        mid4 = CORE.think(mid2, 2)
        trace = {"zero": start, "two": mid2, "four": mid4, "eight": CORE.think(mid4, 4)}
    work = {key: CORE.readout(value) for key, value in trace.items()}
    start = trace["zero"]
    unfolded = unfold(state, start["field"], start["particles"])
    work["unfold"] = CORE.readout({**start, "particles": unfolded})
    for pairs, name in ((False, "unary"), (True, "pair-proposal")):
        proposals, logits = static_importance(state, start["field"], pairs)
        if idle:
            logits += proposals @ hint
        work[name] = weighted_marginal(proposals, logits)
    work["direct"] = (1 / (1 + np.exp(-2 * (state["field"] + hint)))).astype(np.float32)
    return work, trace


def treatment(record, idle, state, history, donor_history):
    q = question(record, idle)
    estimates, trace = history
    midpoint = trace["four"]
    start = trace["zero"]
    donor = donor_history[1]["four"]["particles"]
    if idle:
        transferred = {**state, "particles": donor, "tick": np.array([4], dtype=np.int32)}
        end = CORE.begin_query(CORE.advance(transferred, 0, 4), q)
    else:
        end = CORE.think({**midpoint, "particles": donor}, 4)
    estimates["swapped"] = CORE.readout(end)
    rebuilt = start["particles"]
    schedule = np.linspace(0.0, 1.0, 5)
    for step in range(1, 5):
        rebuilt = resample_step(state, start["field"], rebuilt, step, stream=3, schedule=schedule)
    estimates["cleared"] = CORE.readout({**start, "particles": rebuilt})
    return {key: val.tolist() for key, val in estimates.items()}


def forecasts(path, spec):
    source = iter(rows(path / "public-inputs.jsonl.gz"))
    for left, right in zip(source, source, strict=True):
        if (left["family"], left["pair"], left["twin"]) != (right["family"], right["pair"], 0) or right["twin"] != 1:
            raise ValueError("missing matched history")
        for replica in spec["seeds"]:
            states = [state_for(rec, replica) for rec in (left, right)]
            for idle in (False, True):
                traces = [rollout(st, question(rec, idle), idle)
                          for st, rec in zip(states, (left, right), strict=True)]
                for twin, (rec, st) in enumerate(zip((left, right), states, strict=True)):
                    estimates = treatment(rec, idle, st, traces[twin], traces[1 - twin])
                    yield {"family": rec["family"], "pair": rec["pair"], "twin": twin,
                           "replica": replica, "mode": "idle" if idle else "ask", "forecast": estimates,
                           "distinct_particles": {k: int(np.unique(w["particles"], axis=0).shape[0])
                                                  for k, w in traces[twin][1].items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("freeze", "predict"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed-file", type=Path)
    p.add_argument("--commitment", type=Path)
    p.add_argument("--development-pairs", type=int)
    a = p.parse_args()
    spec = json.loads(PREREG.read_text())
    path = a.out
    dependencies = ("ps06_particle_belief.py", "ps06_particle_belief_core.py",
                    "verify_ps06_particle_belief.py", "ps06_particle_belief_seal.py")
    freeze = {"prereg": digest(PREREG), "code": {f: digest(ROOT / f) for f in dependencies},
              "seed_commitment": a.commitment.read_text().strip(), "development_pairs": a.development_pairs}
    if a.phase == "freeze":
        path.mkdir(parents=True, exist_ok=False)
        save(path / "freeze.json", freeze)
        np.savez(path / "profile.npz", contract=np.array([SIZE, EDGES, PARTICLES, TICKS]))
        return
    if freeze != json.loads((path / "freeze.json").read_text()) or digest(a.seed_file) != freeze["seed_commitment"]:
        raise ValueError("code or seed commitment changed")
    started = time.perf_counter(), time.process_time()
    seed = int(a.seed_file.read_text())
    count = a.development_pairs or spec["pairs_per_family"]
    public = ({k: v for k, v in record.items() if k != "truth"} for record in worlds(seed, spec, count))
    gz_write(path / "public-inputs.jsonl.gz", public)
    gz_write(path / "forecasts.jsonl.gz", forecasts(path, spec))
    locked = {key: digest(path / key) for key in ("public-inputs.jsonl.gz", "forecasts.jsonl.gz", "freeze.json", "profile.npz")}
    save(path / "eval-lock.json", locked)
    save(path / "resources.json", {"wall_s": time.perf_counter() - started[0],
         "cpu_s": time.process_time() - started[1], "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "external_models": 0, "gpu": False})


if __name__ == "__main__":
    main()
