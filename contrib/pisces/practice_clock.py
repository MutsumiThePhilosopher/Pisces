"""Compare equal practice histories at changed capture rates on synthetic pixels."""

from copy import deepcopy
import json
import random

from practice import Practice
from practice_replay import clips, render, selected_index, RHYTHMS, NOVEL


def learners(seed):
    history = list(clips(seed))
    initial = Practice(smooth=True, relative_floor=.01)
    for vector, label in history[:48]:
        initial.observe(vector, label)
    models = dict(frozen=initial, periodic=deepcopy(initial), shuffled=deepcopy(initial))
    labels = [label for _, label in history[48:]]
    random.Random(seed+93).shuffle(labels)
    for (vector, label), shuffled in zip(history[48:], labels, strict=True):
        models["periodic"].observe(vector, label)
        models["shuffled"].observe(vector, shuffled)
    return models


def capture(frames, seed, mode):
    rng = random.Random(seed)
    stream = []
    for i, frame in enumerate(frames):
        if mode == "gap" and i == 7:
            continue
        offsets = [0]
        if mode == "dense":
            offsets += [50]
        elif mode == "irregular":
            offsets = [0 if i == 0 else rng.randrange(21)]
            if rng.randrange(2):
                offsets.append(rng.randrange(35, 85))
        stream.extend((i*100+offset, frame) for offset in offsets)
    return tuple(zip(*stream))


def study():
    report = {}
    for seed in (731, 743, 757):
        models = learners(seed)
        for i in range(8):
            for j, (name, rhythms, pair, target) in enumerate((
                    ("reversal", RHYTHMS, (0, 1), 1), ("stable", RHYTHMS, (2, 3), 0),
                    ("novel", NOVEL, (0, 1), 1), ("quiet", RHYTHMS, (0, 3), None))):
                sample = seed*1000+400+i*4+j
                if i % 2:
                    pair = pair[::-1]
                    target = None if target is None else 1-target
                frames, points = render(sample, [rhythms[k] for k in pair])
                for mode in ("original", "dense", "irregular", "gap"):
                    ticks, images = capture(frames, sample, mode)
                    model = models["periodic"]
                    raw = list(model.features(images))
                    timed = list(model.timed_features(images, ticks, period=100, samples=18))
                    for arm, learner in dict(raw=model, **models).items():
                        picked = selected_index(learner.choose(raw if arm == "raw" else timed), points)
                        row = report.setdefault(mode, {}).setdefault(arm, {}).setdefault(
                            name, dict(correct=0, abstained=0, wrong=0, first_error=None))
                        key = "correct" if picked == target else "abstained" if picked is None else "wrong"
                        row[key] += 1
                        if picked != target and row["first_error"] is None:
                            row["first_error"] = [sample, picked, target]
    return report


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
