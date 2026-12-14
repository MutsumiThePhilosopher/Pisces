"""A CPU pilot of Genesis-style same-last-frame order and intent pairs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from gru import GRU

CHECK, VERIFIED, OPEN_A, DONE_A, OPEN_B, DONE_B, NOISE_A, NOISE_B, NOISE_C, QUIET = range(10)
WIDTH = 10
UNITS = 24
SEEDS = (3, 11, 23)
EPOCHS = 100
PAIRS = 32


def core(family, label, layout):
    if family == "F02":
        first, second = (CHECK, VERIFIED) if label == 0 else (VERIFIED, CHECK)
        return [first, QUIET, second, QUIET] if layout == "alternating" else [QUIET, first, QUIET, second]
    first = (DONE_A, OPEN_A) if label == 0 else (OPEN_A, DONE_A)
    second = (OPEN_B, DONE_B) if label == 0 else (DONE_B, OPEN_B)
    if layout == "alternating":
        return [first[0], second[0], first[1], second[1]]
    return list(first + second if layout == "a-first" else second + first)


def ordered_rule(family, stream):
    if family == "F02":
        return int(next(token for token in reversed(stream) if token in (CHECK, VERIFIED)) == CHECK)
    unfinished = {}
    for token in stream:
        if token in (OPEN_A, DONE_A, OPEN_B, DONE_B):
            unfinished[int(token in (OPEN_B, DONE_B))] = token in (OPEN_A, OPEN_B)
    return next(activity for activity, pending in unfinished.items() if pending)


def dataset(seed, count, *, layout="familiar", quiet=4, novel=False, excluded=()):
    rng = np.random.default_rng(seed)
    streams, labels, families = [], [], []
    seen = set(excluded)
    noise_menu = (NOISE_A, NOISE_B, NOISE_C) if novel else (NOISE_A, NOISE_B)
    for family in ("F02", "F03"):
        accepted = 0
        for _ in range(count * 80):
            if accepted == count:
                break
            order = str(rng.choice(("a-first", "b-first"))) if layout == "familiar" else layout
            distractors = rng.choice(noise_menu, size=(4, 2)).tolist()
            pair = []
            for label in (0, 1):
                facts = core(family, label, order)
                stream = [token for fact, noise in zip(facts, distractors) for token in (fact, *noise)] + [QUIET] * quiet
                assert ordered_rule(family, stream) == label
                pair.append(stream)
            assert pair[0][-1] == pair[1][-1] and Counter(pair[0]) == Counter(pair[1])
            keys = set(map(tuple, pair))
            if keys & seen:
                continue
            seen.update(keys)
            streams.extend(pair)
            labels.extend((0, 1))
            families.extend((family, family))
            accepted += 1
        if accepted != count:
            raise ValueError(f"not enough distinct {family} streams for this split")
    return np.array(streams, dtype=np.int8), np.array(labels, dtype=np.float32), np.array(families)


def measures(predictions, labels, families):
    result = {}
    for family in ("F02", "F03"):
        selected = families == family
        right = (predictions[selected] == labels[selected]).reshape(-1, 2)
        result[family] = {"choices_correct": int(right.sum()), "choices": right.size,
                          "pairs_correct": int(right.all(axis=1).sum()), "pairs": len(right)}
    return result


def evaluate(model, corpus, encoder):
    streams, labels, families = corpus
    states, _ = model.forward(encoder[streams])
    original = model.probability(states) >= .5
    reversed_indices = np.arange(len(states)) ^ 1
    exchanged = model.probability(states[reversed_indices]) >= .5
    reset = model.probability(np.zeros_like(states)) >= .5
    result = {"history_state": measures(original, labels, families), "state_exchanged": measures(exchanged, labels, families),
              "state_reset": measures(reset, labels, families), "transferred_choices": int((exchanged == original[reversed_indices]).sum()),
              "choices": len(labels), "state_bytes_per_case": states[0].nbytes}
    if streams.shape[1] > 16:
        usual_states, _ = model.forward(encoder[streams[:, :16]])
        result["freeze_after_four_quiet"] = measures(model.probability(usual_states) >= .5, labels, families)
        result["paired_l2_at_four_quiet"] = float(np.linalg.norm(usual_states[::2] - usual_states[1::2], axis=1).mean())
        result["paired_l2_at_final"] = float(np.linalg.norm(states[::2] - states[1::2], axis=1).mean())
    return result


def experiment(weights_dir=None):
    encoder = np.eye(WIDTH, dtype=np.float32)
    training = dataset(328, 64)
    excluded = set(map(tuple, training[0]))
    corpora = {}
    for name, seed, layout, quiet, novel in (("familiar", 338, "familiar", 4, False),
                                             ("alternating", 340, "alternating", 4, False),
                                             ("long_quiet", 342, "familiar", 24, False),
                                             ("combined", 346, "alternating", 24, True)):
        corpus = dataset(seed, PAIRS, layout=layout, quiet=quiet, novel=novel, excluded=excluded)
        corpora[name] = corpus
        excluded.update(map(tuple, corpus[0]))
    started = time.process_time()
    results = []
    for seed in SEEDS:
        model = GRU(WIDTH, UNITS, seed)
        model.fit(encoder[training[0]], training[1], seed=seed, epochs=EPOCHS)
        if weights_dir:
            np.savez(weights_dir / f"gru-{seed}.npz", **model.weights)
        results.append({"seed": seed, "parameters": sum(weight.size for weight in model.weights.values()),
                        "weight_sha256": hashlib.sha256(b"".join(weight.tobytes() for weight in model.weights.values())).hexdigest(),
                        "train": evaluate(model, training, encoder),
                        "groups": {name: evaluate(model, corpus, encoder) for name, corpus in corpora.items()}})
    return {"protocol": "cpu-structured-order-v1", "source_protocol": "GEN-P0-v1", "seeds": list(SEEDS),
            "epochs": EPOCHS, "numpy": np.__version__, "train_sha256": hashlib.sha256(training[0].tobytes()).hexdigest(),
            "heldout_sha256": {name: hashlib.sha256(corpus[0].tobytes()).hexdigest() for name, corpus in corpora.items()},
            "python_cpu_seconds": round(time.process_time() - started, 4), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights-dir", type=Path)
    args = parser.parse_args()
    if args.weights_dir:
        args.weights_dir.mkdir(mode=0o700, parents=True)
    report = json.dumps(experiment(args.weights_dir), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
