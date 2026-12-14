"""Sequential reversal, delayed updates and retention on synthetic screen clips."""

from collections import Counter
import json
import random

import numpy as np

from practice import Practice
from temporal_focus import LearnedAttention
from temporal_learning import render
from temporal_replay import selected_index

RHYTHMS = ([2, 3], [2, 3, 8, 9], list(range(1, 15, 2)), [1, 5, 9, 13])
NOVEL = ([2, 3, 4], [2, 3, 9, 10], list(range(1, 13, 2)), [1, 5, 9])
EXTRA = ([3], [1, 2, 6, 7], list(range(2, 12, 2)), [1, 6, 11])
INITIAL = (True, False, True, False)
REVERSED = (False, True, True, False)


def clips(seed):
    rng = random.Random(seed)
    for start, order, truth in ((0, list(range(4))*12, INITIAL), (100, [0, 1]*12, REVERSED)):
        rng.shuffle(order)
        for i, kind in enumerate(order):
            frames, _ = render(seed*1000+start+i, [RHYTHMS[kind]])
            (_, vector), = LearnedAttention.features(frames)
            yield vector, truth[kind]


def views(seed):
    for i in range(24):
        for j, (name, patterns, ids) in enumerate((
                ("reversal", RHYTHMS, [0, 1]), ("stable", RHYTHMS, [2, 3]),
                ("novel_reversal", NOVEL, [0, 1]), ("novel_stable", NOVEL, [2, 3]),
                ("quiet", RHYTHMS, [0, 3]), ("extra_reversal", EXTRA, [0, 1]),
                ("extra_stable", EXTRA, [2, 3]))):
            if i % 2:
                ids = ids[::-1]
            frames, points = render(seed*1000+300+i*5+j if j < 5 else seed*1000+600+i*2+j, [patterns[k] for k in ids])
            targets = [n for n, k in enumerate(ids) if REVERSED[k]]
            yield name, list(LearnedAttention.features(frames)), points, targets[0] if targets else None


def experiment(seed):
    examples = list(clips(seed))
    tests = list(views(seed))
    result = {}
    for arm in ("frozen", "history", "recent", "online", "periodic", "shuffled", "smooth", "smooth_shuffled"):
        model = Practice(interval=1 if arm == "online" else 4, smooth=arm.startswith("smooth"))
        old = LearnedAttention()
        labels = [target for _, target in examples]
        if arm.endswith("shuffled"):
            tail = labels[48:]
            random.Random(seed+93).shuffle(tail)
            labels[48:] = tail
        trace = []
        for n, ((vector, truth), label) in enumerate(zip(examples, labels, strict=True)):
            if n >= 48:
                if arm in ("recent", "history"):
                    estimate = nearest(old.history, vector)
                else:
                    estimate = model.choose([(True, vector)]) is not None
                trace.append(int(estimate == truth))
            if arm in ("recent", "history"):
                old.history = (old.history + [(vector, float(label))])[-16 if arm == "recent" else -256:]
            elif n < 48 or arm != "frozen":
                model.observe(vector, label)
        scores = {}
        errors = []
        for i, (name, candidates, points, target) in enumerate(tests):
            if arm in ("recent", "history"):
                ranked = [(nearest(old.history, v, raw=True), item) for item, v in candidates]
                score, item = max(ranked, key=lambda pair: pair[0], default=(0, None))
                choice = item if score > .65 else None
            else:
                choice = model.choose(candidates)
            picked = selected_index(choice, points)
            bucket = scores.setdefault(name, Counter())
            bucket["correct" if picked == target else "abstain" if picked is None else "wrong"] += 1
            if picked != target:
                errors.append([i, picked, target])
        result[arm] = dict(trace=trace, scores=scores, errors=errors, centers=len(model.centers))
    return result


def nearest(history, vector, raw=False):
    distances = [(float(np.linalg.norm(v-vector)), y) for v, y in history]
    cutoff = sorted(d for d, _ in distances)[6]
    score = float(np.mean([y for d, y in distances if d <= cutoff+1e-8]))
    return score if raw else score > .65


if __name__ == "__main__":
    print(json.dumps({s: experiment(s) for s in (631, 643, 659)}, separators=(",", ":")))
