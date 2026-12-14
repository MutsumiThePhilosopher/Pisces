"""Contrast shared recurrent state and per-item state under interleaved work."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from gru import GRU
from sequence_replay import EPOCHS, SEEDS

SUBJECTS = 6
GLOBAL_UNITS = 24
ITEM_UNITS = 4
TRAIN_PAIRS = 384
TEST_PAIRS = 64


@dataclass
class Batch:
    events: np.ndarray
    queries: np.ndarray
    prerequisites: np.ndarray
    labels: np.ndarray


def fixture(seed, pairs, objects, *, interleaved, tail=0, correction=None, dependency=False):
    rng = np.random.default_rng(seed)
    events, queries, prerequisites, labels = [], [], [], []
    for pair_index in range(pairs):
        order = rng.choice(SUBJECTS, size=objects, replace=False)
        query = order[0]
        variable = order[1] if dependency else query
        other = [subject for subject in order if subject not in (query, variable)]
        finishing = {subject: int(rng.integers(2)) for subject in order}
        if dependency:
            finishing[query] = 1
        if interleaved:
            steps = np.r_[rng.permutation(order), rng.permutation(order)]
        else:
            steps = np.repeat(rng.permutation(order), 2)
        background = [(subject, int(rng.integers(2)), 1) for subject in rng.choice(other, size=tail)]

        pair = []
        for initial in (0, 1):
            finishing[variable] = initial
            encountered = set()
            stream = []
            for subject in steps:
                fact = finishing[subject] if subject in encountered else 1 - finishing[subject]
                stream.append((subject, fact, 1))
                encountered.add(subject)
            stream.extend(background)
            if correction is not None:
                trusted = int(correction == "confirmed" or (correction == "mixed" and pair_index % 2 == 0))
                stream.extend(((variable, initial, trusted), (variable, 1 - initial, trusted)))
            final = {subject: value for subject, value, allowed in stream if allowed}
            answer = int(final[query] and not final[variable]) if dependency else final[query]
            pair.append(stream)
            events.append(stream)
            queries.append(query)
            prerequisites.append(variable)
            labels.append(answer)
        assert sorted(pair[0]) == sorted(pair[1]) and labels[-2] != labels[-1]
    return Batch(np.asarray(events), np.asarray(queries), np.asarray(prerequisites), np.asarray(labels, dtype=np.float32))


def global_inputs(batch):
    query = np.column_stack((batch.queries, np.full(len(batch.queries), 2), np.ones(len(batch.queries), dtype=int)))
    sequence = np.concatenate((batch.events, query[:, None, :]), axis=1)
    subjects = np.eye(SUBJECTS, dtype=np.float32)[sequence[:, :, 0]]
    facts = np.eye(3, dtype=np.float32)[sequence[:, :, 1]]
    return np.concatenate((subjects, facts), axis=-1), sequence[:, :, 2].astype(bool)


def update_items(model, batch, *, respect_scope=True):
    states = np.zeros((len(batch.queries), SUBJECTS, model.units), dtype=np.float32)
    rows = np.arange(len(states))
    encoder = np.eye(2, dtype=np.float32)
    for subjects, facts, trusted in batch.events.transpose(1, 2, 0):
        mask = trusted[:, None].astype(bool) if respect_scope else None
        value, _ = model.forward(encoder[facts[:, None]], initial_state=states[rows, subjects], update_mask=mask)
        states[rows, subjects] = value
    return states


def metrics(choices, labels):
    correct = choices == labels
    return {"choices_correct": int(correct.sum()), "choices": len(correct),
            "pairs_correct": int(correct.reshape(-1, 2).all(axis=1).sum()), "pairs": len(correct) // 2}


def fit(training, seed):
    grouped, valid = global_inputs(training)
    queried = training.events[:, :, 0] == training.queries[:, None]
    events = training.events[queried].reshape(len(training.queries), -1, 3)
    flat = GRU(SUBJECTS + 3, GLOBAL_UNITS, seed)
    flat.fit(grouped, training.labels, seed=seed, epochs=EPOCHS, update_mask=valid)
    bound = GRU(2, ITEM_UNITS, seed)
    bound.fit(np.eye(2, dtype=np.float32)[events[:, :, 1]], training.labels, seed=seed, epochs=EPOCHS,
              update_mask=events[:, :, 2].astype(bool))
    return flat, bound


def score(flat, bound, batch):
    rows = np.arange(len(batch.queries))
    paired = rows ^ 1
    frames, allowed = global_inputs(batch)
    shared, _ = flat.forward(frames, update_mask=allowed)
    states = update_items(bound, batch)
    with_untrusted = update_items(bound, batch, respect_scope=False)
    selected = states[rows, batch.queries]
    decisions = bound.probability(selected) >= .5
    neighbors_swapped = np.roll(states, 2, axis=0)
    neighbors_swapped[rows, batch.queries] = selected
    swapped = bound.probability(neighbors_swapped[rows, batch.queries]) >= .5
    return {"shared_state": metrics(flat.probability(shared) >= .5, batch.labels),
            "per_item": metrics(decisions, batch.labels),
            "per_item_without_scope": metrics(bound.probability(with_untrusted[rows, batch.queries]) >= .5, batch.labels),
            "swapped_queried_state": metrics(bound.probability(selected[paired]) >= .5, batch.labels),
            "rows_with_other_item_states_changed": int(np.any(states != neighbors_swapped, axis=(1, 2)).sum()),
            "decisions_changed_after_swapping_other_items": int((swapped != decisions).sum())}


def prerequisite_score(bound, batch):
    states = update_items(bound, batch)
    rows = np.arange(len(states))
    selected = states[rows, batch.queries]
    assert np.array_equal(selected[::2], selected[1::2])
    own = bound.probability(selected) >= .5
    other = bound.probability(states[rows, batch.prerequisites]) >= .5
    return {"queried_item_only": metrics(own, batch.labels), "both_items_with_explicit_link": metrics(own & ~other, batch.labels)}


def study():
    training = fixture(538, TRAIN_PAIRS, 2, interleaved=False)
    practice = fixture(538, TRAIN_PAIRS, 2, interleaved=False, correction="mixed")
    assert set(training.events[:, :, 0].flat) == set(range(SUBJECTS))
    assert np.array_equal(training.events, practice.events[:, :training.events.shape[1]])
    conditions = {}
    for items in (2, 4, 6):
        common = {"seed": 550 + items, "pairs": TEST_PAIRS, "objects": items, "interleaved": True, "tail": 32}
        retained = fixture(**common)
        changed = fixture(**common, correction="confirmed")
        quoted = fixture(**common, correction="quoted")
        assert np.array_equal(changed.events[:, :, :2], quoted.events[:, :, :2])
        assert np.array_equal(changed.labels, 1 - quoted.labels)
        conditions[str(items)] = {"interleaved_background": retained, "confirmed_correction": changed, "quoted_correction": quoted}
    relation = fixture(576, TEST_PAIRS, 4, interleaved=True, tail=32, dependency=True)
    report = {}
    for seed in SEEDS:
        flat, bound = fit(training, seed)
        practiced_flat, practiced_bound = fit(practice, seed)
        arms = {"initial_events_only": (flat, bound), "correction_practice": (practiced_flat, practiced_bound)}
        tests = {
            count: {
                name: {arm: score(shared, item, batch) for arm, (shared, item) in arms.items()}
                for name, batch in cases.items()
            }
            for count, cases in conditions.items()
        }
        report[str(seed)] = {"shared_parameters": sum(value.size for value in flat.weights.values()),
                             "per_item_parameters_shared_across_items": sum(value.size for value in bound.weights.values()),
                             "shared_state_bytes": GLOBAL_UNITS * 4, "per_item_state_bytes": ITEM_UNITS * 4,
                             "training_scores": {"initial_events_only": score(flat, bound, training),
                                                 "correction_practice": score(practiced_flat, practiced_bound, practice)},
                             "tests": tests,
                             "prerequisite": prerequisite_score(practiced_bound, relation)}
    return {"protocol": "per-item-memory-interleaving-v2", "train_pairs": TRAIN_PAIRS,
            "training_active_items": 2, "known_subject_indices": SUBJECTS, "results": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(study(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
