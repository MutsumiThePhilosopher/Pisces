"""Test recurrent memory through longer quiet intervals and a correcting wake."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from gru import GRU
from sequence_replay import EPOCHS, NOISE_A, PAIRS, QUIET, SEEDS, UNITS, WIDTH, dataset, measures, ordered_rule

BASE_QUIET = 4
LONG_TRAIN_QUIET = 16
TEST_QUIET = (4, 12, 24, 64, 128)


def extend_quiet(streams, steps):
    return np.pad(streams, ((0, 0), (0, steps - BASE_QUIET)), constant_values=QUIET)


def follow_up(corpus, steps, suffix_indices, *, no_new_facts=None):
    streams, labels, families = corpus
    assert np.array_equal(families, families[suffix_indices])
    suffix, targets = streams[suffix_indices], labels[suffix_indices]
    if no_new_facts is not None:
        suffix = np.where(no_new_facts[:, None] & (suffix < NOISE_A), NOISE_A, suffix)
        targets = np.where(no_new_facts, labels, targets)
    first_observation = np.full((len(streams), 1), NOISE_A, dtype=streams.dtype)
    resumed = np.concatenate((extend_quiet(streams, steps), first_observation, suffix), axis=1)
    for index in range(0, len(resumed), 2):
        left, right = resumed[index:index + 2]
        assert left[-1] == right[-1] and sorted(left) == sorted(right)
        answers = [ordered_rule(families[index], stream) for stream in (left, right)]
        assert answers == targets[index:index + 2].tolist()
    return resumed, targets, families


def cap_quiet(stream):
    kept = []
    consecutive = 0
    for token in stream:
        consecutive = consecutive + 1 if token == QUIET else 0
        if consecutive <= BASE_QUIET:
            kept.append(token)
    return kept


def encode_states(model, encoder, streams, cap):
    if not cap:
        return model.forward(encoder[streams])[0], streams.size
    by_length = {}
    for index, stream in enumerate(streams):
        retained = cap_quiet(stream)
        by_length.setdefault(len(retained), []).append((index, retained))
    states = np.empty((len(streams), model.units), dtype=np.float32)
    steps = 0
    for length, bucket in by_length.items():
        indices, retained = zip(*bucket)
        states[list(indices)] = model.forward(encoder[np.asarray(retained)])[0]
        steps += length * len(bucket)
    return states, steps


def score(model, encoder, corpus, cap):
    streams, labels, families = corpus
    states, steps = encode_states(model, encoder, streams, cap)
    choices = model.probability(states) >= .5
    exchanged = model.probability(states[np.arange(len(states)) ^ 1]) >= .5
    reset = model.probability(np.zeros_like(states)) >= .5
    result = {"history_state": measures(choices, labels, families),
              "exchanged_state": measures(exchanged, labels, families),
              "reset_state": measures(reset, labels, families),
              "event_steps_per_stream": streams.shape[1], "total_recurrent_updates": steps,
              "mean_pair_state_distance": float(np.linalg.norm(states[::2] - states[1::2], axis=1).mean())}
    return states, result


def evaluate(model, encoder, corpora, cap):
    result = {}
    for name, corpus in corpora.items():
        base, labels, families = corpus
        retention = {}
        for duration in TEST_QUIET:
            streams = extend_quiet(base, duration)
            states, outcome = score(model, encoder, (streams, labels, families), cap)
            if duration == BASE_QUIET:
                reference = states
            outcome["states_identical_to_four_quiet"] = int(np.all(states == reference, axis=1).sum())
            retention[str(duration)] = outcome
        indices = np.arange(len(base))
        correcting = {str(duration): score(model, encoder, follow_up(corpus, duration, indices ^ 1), cap)[1]
                      for duration in (4, 24, 128)}
        reaffirmed = score(model, encoder, follow_up(corpus, 128, indices), cap)[1]
        incidental = follow_up(corpus, 128, indices, no_new_facts=np.ones(len(base), dtype=bool))
        assert np.array_equal(incidental[0][::2, -base.shape[1]:], incidental[0][1::2, -base.shape[1]:])
        result[name] = {"retention": retention, "correcting_wake": correcting, "reaffirming_wake_128": reaffirmed,
                        "wake_without_new_facts_128": score(model, encoder, incidental, cap)[1]}
    return result


def run():
    encoder = np.eye(WIDTH, dtype=np.float32)
    training = dataset(328, 64)
    train_indices = np.arange(len(training[0]))
    # Alternate correcting and reaffirming pairs within each training family.
    suffix_indices = train_indices ^ ((train_indices // 2) % 2)
    followup_training, followup_labels, _ = follow_up(training, BASE_QUIET, suffix_indices)
    mix = (train_indices // 2) % 3
    mixed_training, mixed_labels, _ = follow_up(training, BASE_QUIET, train_indices ^ (mix == 1), no_new_facts=mix == 2)
    seen = set(map(tuple, training[0]))
    corpora = {}
    for name, seed, layout, novel in (("familiar", 338, "familiar", False), ("new_noise", 346, "alternating", True)):
        corpus = dataset(seed, PAIRS, layout=layout, novel=novel, excluded=seen)
        corpora[name] = corpus
        seen.update(map(tuple, corpus[0]))

    study = {}
    for seed in SEEDS:
        raw = GRU(WIDTH, UNITS, seed)
        longer = GRU(WIDTH, UNITS, seed)
        practiced = GRU(WIDTH, UNITS, seed)
        mixed = GRU(WIDTH, UNITS, seed)
        fit_seconds = {}
        conditions = (("four_quiet", raw, training[0], training[1]),
                      ("sixteen_quiet", longer, extend_quiet(training[0], LONG_TRAIN_QUIET), training[1]),
                      ("followup", practiced, followup_training, followup_labels),
                      ("mixed_followup", mixed, mixed_training, mixed_labels))
        for name, model, streams, labels in conditions:
            started = time.process_time()
            model.fit(encoder[streams], labels, seed=seed, epochs=EPOCHS)
            fit_seconds[name] = round(time.process_time() - started, 4)
        study[str(seed)] = {"fit_cpu_seconds": fit_seconds,
                            "reference": evaluate(raw, encoder, corpora, cap=False),
                            "longer_training": evaluate(longer, encoder, corpora, cap=False),
                            "cap_quiet_at_four": evaluate(raw, encoder, corpora, cap=True),
                            "cap_with_followup_practice": evaluate(practiced, encoder, corpora, cap=True),
                            "cap_with_mixed_followup_practice": evaluate(mixed, encoder, corpora, cap=True)}
    return {"protocol": "quiet-retention-and-correcting-wake-v3", "training_streams": len(training[0]),
            "train_sha256": hashlib.sha256(training[0].tobytes()).hexdigest(), "training_epochs": EPOCHS,
            "training_steps_per_stream": {"reference": training[0].shape[1],
                                          "longer": training[0].shape[1] + LONG_TRAIN_QUIET - BASE_QUIET,
                                          "followup_practice": followup_training.shape[1], "mixed_practice": mixed_training.shape[1]},
            "heldout_sha256": {name: hashlib.sha256(corpus[0].tobytes()).hexdigest() for name, corpus in corpora.items()},
            "numpy": np.__version__, "seeds": study}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
