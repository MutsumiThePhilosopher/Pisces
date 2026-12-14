"""Paired visual histories ending on an identical two-region screen."""

from itertools import product
import json

import numpy as np

from coupled_attention import Focus, regress, text_bridge, traces
from gru import GRU
from temporal_learning import render
from temporal_replay import selected_index

PATTERNS = ([2, 3], list(range(1, 15, 2)), [2, 3, 8, 9])
SHIFTED = ([3, 4, 5], list(range(2, 13, 2)), [2, 3, 9, 10])
ARMS = ("same", "text", "projection", "unaligned", "masked", "swapped")


def bank(start, count, patterns):
    signals = []
    for i in range(count):
        for pattern in patterns:
            frames, _ = render(start+len(signals), [pattern])
            (_, signal), = traces(frames)
            signals.append(signal)
    return np.stack(signals), np.tile([0., 1., .5], count).astype(np.float32)


def histories(states, seed, n, gap):
    rng = np.random.default_rng(seed)
    sequences, outcomes = [], []
    for _ in range(n):
        first, second = [states[rng.integers(len(states)//3)*3+k] for k in (0, 1)]
        distractors = [states[rng.integers(len(states)//3)*3+2] for _ in range(gap)]
        for label in (0, 1):
            pair = [first, second] if label else [second, first]
            sequences.append([pair[0], distractors[0], pair[1], *distractors[1:]])
            outcomes.append(label)
    return np.array(sequences), np.array(outcomes, dtype=np.float32)


def train(signals, labels, seed, mixed=False):
    models = []
    for key in (seed, seed+101):
        model = GRU(1, 12, key)
        model.fit(signals, labels, seed=key, epochs=100, batch_size=24)
        models.append(model)
    slow, fast = models
    reference = slow.forward(signals)[0]
    other = fast.forward(signals)[0]
    bridge = regress(other, reference)
    vocab = np.stack([reference[k::3].mean(axis=0) for k in range(3)])
    sequences, outcomes = histories(reference, seed, 96, 2)
    mask = None
    if mixed:
        batches = [histories(reference, seed+gap, 24, gap) for gap in (2, 3, 4, 5)]
        mask = np.concatenate([np.tile(np.arange(7) < x.shape[1], (len(x), 1)) for x, _ in batches])
        sequences = np.concatenate([np.pad(x, ((0, 0), (0, 7-x.shape[1]), (0, 0))) for x, _ in batches])
        outcomes = np.concatenate([y for _, y in batches])
    context = GRU(12, 16, seed+202)
    context.fit(sequences, outcomes, seed=seed, epochs=45, update_mask=mask)
    targets = np.stack([other[k::3].mean(axis=0) for k in range(2)])
    feedback = regress(context.forward(sequences, update_mask=mask)[0], targets[outcomes.astype(int)])
    return slow, fast, context, bridge, vocab, feedback


def score(models, test, screens, gap):
    reference, fast, context, bridge, vocab, feedback = models
    signals, _ = test
    source = fast.forward(signals)[0]
    projected = bridge(source)
    arms = dict(same=reference.forward(signals)[0], text=text_bridge(fast, source, vocab),
                projection=projected, unaligned=source, masked=projected, swapped=projected)
    report = {}
    for name in ARMS:
        history, truth = histories(arms[name], 918, len(screens), gap)
        states = context.forward(history)[0]
        estimates = context.probability(states) >= .5
        queries = feedback(states)
        focus = Focus(fast)
        failures, correct, pairs = [], 0, 0
        for i, (regions, points) in enumerate(screens):
            picks = []
            for j in (0, 1):
                index = i*2+j
                if name != "masked":
                    focus.write(queries[index ^ int(name == "swapped")])
                picks.append(selected_index(focus.select(regions), points))
                assert focus.query is None
            correct += sum(a == b for a, b in zip(picks, (0, 1)))
            pairs += int(picks == [0, 1])
            if picks != [0, 1]:
                failures.append([i, *picks])
        report[name] = dict(context_correct=int((estimates == truth).sum()), selected=correct,
                            pairs=pairs, failures=failures)
    return report


def study():
    train_data = bank(15100, 24, PATTERNS)
    tests = {}
    for start, patterns, name in ((16100, PATTERNS, "familiar"), (17100, SHIFTED, "shifted")):
        screens = []
        for i in range(24):
            frames, points = render(start+200+i, patterns[:2])
            screens.append((traces(frames), points))
        tests[name] = (bank(start, 12, patterns), screens)
    report = {}
    for seed in (3, 11, 23):
        report[seed] = {}
        for mode in ("fixed", "mixed"):
            models = train(*train_data, seed, mixed=mode == "mixed")
            report[seed][mode] = {name: score(models, *tests[key], gap) for name, key, gap in
                                  (("familiar", "familiar", 2), ("shifted", "shifted", 2),
                                   ("longer", "familiar", 6), ("extended", "shifted", 10))}
    return report


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
