"""Measure quiet-state updates against frozen and independently fitted readouts."""

import hashlib
import json
from statistics import median
import time

import numpy as np

from gru import GRU
from sequence_replay import NOISE_A, NOISE_C, EPOCHS, PAIRS, QUIET, SEEDS, UNITS, WIDTH, dataset, measures

STEPS = 4
MACS = STEPS * 3 * UNITS * (WIDTH + UNITS) + UNITS
ENCODER = np.eye(WIDTH, dtype=np.float32)


def iterate(model, state, transport=None):
    quiet = np.broadcast_to(ENCODER[QUIET], (len(state), 1, WIDTH))
    for _ in range(STEPS):
        if transport:
            values = state if transport == "exact" else np.round(state, 1)
            state = np.asarray(json.loads(json.dumps(values.tolist())), dtype=np.float32)
        state, _ = model.forward(quiet, initial_state=state)
    return state


def ridge(features, y):
    centered = features - features.mean(axis=0)
    weight = np.linalg.solve(centered.T @ centered + .01*np.eye(features.shape[1]), centered.T @ (y-.5))
    weight = weight.astype(np.float32)
    bias = float(features.mean(axis=0) @ weight)
    return lambda x: (x @ weight) - bias


def features(width, seed):
    rng = np.random.default_rng(seed)
    up = GRU.random_weights(rng, UNITS, width)
    down = GRU.random_weights(rng, width, UNITS)
    return lambda x: np.tanh(x @ up) @ down


def timed(function, state, repeats=15):
    function(state)
    samples = []
    for _ in range(repeats):
        start = time.process_time_ns()
        function(state)
        samples.append(time.process_time_ns()-start)
    return round(median(samples)/1000, 2)


def fitted(train, labels, transform):
    read = ridge(transform(train), labels)
    return lambda x: read(transform(x)) >= 0


def calibrate(train, labels, seed, target):
    # Match CPU time on training inputs only, before scoring test data.
    widths = (128, 204, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 2048)
    costs = {}
    for width in widths:
        predictor = fitted(train, labels, features(width, seed))
        costs[width] = timed(predictor, train[:128])
    return min(costs, key=lambda w: abs(costs[w]-target)), costs


def run(seed, training, corpora):
    model = GRU(WIDTH, UNITS, seed)
    model.fit(ENCODER[training[0]], training[1], seed=seed, epochs=EPOCHS)
    def encode(streams):
        assert np.all(streams[:, -STEPS:] == QUIET)
        return model.forward(ENCODER[streams[:, :-STEPS]])[0]

    train, labels = encode(training[0]), training[1]
    recurrent = lambda x: model.probability(iterate(model, x)) >= .5
    target = timed(recurrent, train[:128])
    width, costs = calibrate(train, labels, seed, target)
    equal = (MACS-UNITS)//(2*UNITS)
    arms = dict(iterate=recurrent, frozen=lambda x: model.probability(x) >= .5,
                refit=fitted(train, labels, lambda x: x),
                same_macs=fitted(train, labels, features(equal, seed)),
                near_time=fitted(train, labels, features(width, seed)),
                exact_text=lambda x: model.probability(iterate(model, x, "exact")) >= .5,
                short_text=lambda x: model.probability(iterate(model, x, "rounded")) >= .5)
    result = {}
    for name, (streams, answers, families) in corpora.items():
        x = encode(streams)
        final = iterate(model, x)
        assert np.array_equal(final, model.forward(ENCODER[streams])[0])
        reference = recurrent(x)
        rows = {}
        for key, predict in arms.items():
            decision = predict(x)
            rows[key] = dict(score=measures(decision, answers, families),
                             correct=int((decision == answers).sum()),
                             changed=int((decision != reference).sum()),
                             cpu_us=timed(predict, x, 5 if key.endswith("text") else 25),
                             errors=np.flatnonzero(decision != answers).tolist())
        for key, mode in (("exact_text", "exact"), ("short_text", "rounded")):
            rows[key]["mean_final_l2"] = float(np.linalg.norm(iterate(model, x, mode)-final, axis=1).mean())
        ratio = rows["near_time"]["cpu_us"]/rows["iterate"]["cpu_us"]
        rows["near_time"]["time_ratio"] = round(ratio, 4)
        rows["near_time"]["within_20_percent"] = abs(ratio-1) <= .2
        result[name] = rows
    return dict(seed=seed, calibration_us=costs, target_us=target, width=width,
                timed_macs=2*UNITS*width+UNITS, groups=result)


def experiment():
    training = dataset(328, 64)
    excluded = set(map(tuple, training[0]))
    corpora = {}
    for name, seed, layout, novel in (("familiar", 338, "familiar", False),
                                       ("shift", 346, "alternating", True)):
        corpus = dataset(seed, PAIRS, layout=layout, novel=novel, excluded=excluded)
        corpora[name] = corpus
        excluded.update(map(tuple, corpus[0]))
    # Exploratory harder set after observing ceiling accuracy. Within each pair,
    # the inserted distractors are identical and carry no new task evidence.
    base, answers, families = dataset(903, PAIRS, layout="alternating", novel=True, excluded=excluded)
    noise = np.random.default_rng(904).integers(NOISE_A, NOISE_C+1, size=(len(base)//2, 16), dtype=np.int8)
    delayed = np.concatenate([base[:, :-STEPS], noise.repeat(2, axis=0), base[:, -STEPS:]], axis=1)
    corpora["delayed"] = delayed, answers, families
    return dict(protocol="quiet-state-budget-v1", recurrent_macs=MACS, batch=4*PAIRS,
                hashes={name: hashlib.sha256(c[0].tobytes()).hexdigest()
                        for name, c in dict(train=training, **corpora).items()},
                results=[run(seed, training, corpora) for seed in SEEDS])


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
