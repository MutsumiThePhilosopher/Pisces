"""Held-out delay sweep with separate wall-time and dense compute controls."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from delay_intervention import augment, corpora
from gru import GRU
from iteration_replay import ENCODER, STEPS, features, fitted
from sequence_replay import EPOCHS, PAIRS, QUIET, UNITS, WIDTH, dataset

PLAN = json.loads(Path(__file__).with_name("quiet_sweep_plan.json").read_bytes())


def split():
    training, labels, old = corpora()
    excluded = set(map(tuple, training["short"]))
    for seed, layout, novel in ((338,"familiar",False),(346,"alternating",True)):
        excluded.update(map(tuple, dataset(seed, PAIRS, layout=layout, novel=novel, excluded=excluded)[0]))
    for name in ("original-16", "fresh-0"):
        x = old[name][0]
        excluded.update(map(tuple, np.concatenate((x[:, :12], x[:, -STEPS:]), axis=1)))
    base, y, families = dataset(PLAN["held_out_seed"], PAIRS, layout="alternating", novel=True, excluded=excluded)
    full = augment(base, PLAN["noise_seed"], max(PLAN["delays"]))
    return training["suffix"], labels, full[:, :-STEPS], y, families


def quiet(model, state, steps, text=None):
    blank = np.broadcast_to(ENCODER[QUIET], (len(state), 1, WIDTH))
    for _ in range(steps):
        if text:
            values = np.round(state, 1) if text == "rounded" else state
            state = np.asarray(json.loads(json.dumps(values.tolist())), dtype=np.float32)
        state = model.forward(blank, initial_state=state)[0]
    return state


def wall(fn, x, n=15):
    fn(x)
    times = []
    for _ in range(n):
        start = perf_counter_ns()
        fn(x)
        times.append(perf_counter_ns()-start)
    return round(median(times)/1000, 3)


def run(seed, train, labels, full, y, families):
    model = GRU(WIDTH, UNITS, seed)
    model.fit(ENCODER[train], labels, seed=seed, epochs=EPOCHS)
    def encode(x):
        return model.forward(ENCODER[x])[0]
    states = encode(train[:, :-STEPS])
    calibration = states[:PLAN["batch"]]
    def frozen(x):
        return model.probability(x) >= .5
    linear = fitted(states, labels, lambda x:x)
    def recurrent(steps, text=None):
        return lambda x: frozen(quiet(model, x, steps, text))
    targets = {n:wall(recurrent(n), calibration) for n in PLAN["steps"]}
    widths = {n:n*3*(WIDTH+UNITS)//2 for n in PLAN["steps"]}
    feed = {w:fitted(states, labels, features(w, seed)) for w in sorted(set(PLAN["widths"]) | set(widths.values()))}
    costs = {w:wall(feed[w], calibration) for w in PLAN["widths"]}
    chosen = {n:min(costs, key=lambda w:abs(costs[w]-target)) for n,target in targets.items()}

    def score(fn, text=False):
        prediction = fn(x)
        right = (prediction == y).reshape(-1, 2)
        return dict(errors=np.flatnonzero(prediction != y).tolist(), pairs=int(right.all(axis=1).sum()),
                    wall_us=wall(fn, x, 3 if text else 15))

    tests = {}
    for delay in PLAN["delays"]:
        x = encode(full[:, :12+delay])
        rows = dict(frozen=score(frozen), linear=score(linear))
        for n in PLAN["steps"]:
            arms = dict(iterate=score(recurrent(n)), equal_macs=score(feed[widths[n]]),
                        near_time=score(feed[chosen[n]]), exact=score(recurrent(n,"exact"),True),
                        rounded=score(recurrent(n,"rounded"),True))
            ratio = arms["near_time"]["wall_us"]/arms["iterate"]["wall_us"]
            arms["near_time"]["matched"] = abs(ratio-1) <= .2
            rows[n] = arms
        tests[delay] = rows
    return dict(seed=seed, calibration_us=costs, target_us=targets, timed_width=chosen, dense_width=widths,
                tests=tests)


def study():
    data = split()
    return dict(inputs=[sha256(a.tobytes()).hexdigest() for a in data],
                runs=[run(seed, *data) for seed in PLAN["seeds"]])


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",",":")))
