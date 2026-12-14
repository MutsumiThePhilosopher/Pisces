"""Compare visual priorities across paired prior outcome histories."""

from collections import Counter
import hashlib
import json

import numpy as np

from temporal_focus import LearnedAttention, TemporalFocus
from temporal_replay import movie, selected_index


def render(seed, rhythms):
    base, points = movie(seed, "quiet", 0)
    rng = np.random.default_rng(seed)
    shift = int(rng.integers(0, 3))
    frames = [base[0].copy() for _ in range(18)]
    for (x, y), rhythm in zip(points, rhythms):
        radius = int(rng.integers(5, 11))
        color = rng.integers(145, 255, 3)
        for t in rhythm:
            frames[t + shift][y-radius:y+radius, x-radius:x+radius] = color
    return frames, points


def trial():
    rhythms = {"brief": [2, 3], "pulse": [2, 3, 8, 9], "loop": list(range(1, 15, 2)),
               "ambiguous": [1, 5, 9, 13]}
    learned, reversed_prior = LearnedAttention(), LearnedAttention()
    baseline = TemporalFocus()
    for seed in range(80):
        kind = list(rhythms)[seed % 4]
        frames, _ = render(seed, [rhythms[kind]])
        useful = seed % 8 < 4 if kind == "ambiguous" else kind in {"brief", "pulse"}
        learned.feedback(frames, useful)
        reversed_prior.feedback(frames, not useful)
    report = {}
    scenarios = {"brief": ([2, 3],), "pulse": ([2, 3, 8, 9],), "loop": (rhythms["loop"],),
                 "ambiguous": (rhythms["ambiguous"],), "new_timing": ([1, 2, 7, 8, 12, 13],),
                 "competing": (rhythms["brief"], rhythms["loop"])}
    for name, patterns in scenarios.items():
        labels = {arm: Counter() for arm in ("baseline", "learned", "reversed")}
        records = []
        for seed in range(1800, 1824):
            frames, points = render(seed, patterns)
            row = [seed]
            for arm, model in (("baseline", baseline), ("learned", learned), ("reversed", reversed_prior)):
                item = model.select(frames)
                chosen = selected_index(item, points)
                label = {None: "abstain", 0: "first", 1: "second"}.get(chosen, "elsewhere")
                labels[arm][label] += 1
                row.append(label)
            records.append(row)
        report[name] = {"choices": labels, "sha256": hashlib.sha256(json.dumps(records).encode()).hexdigest()}
    return report


if __name__ == "__main__":
    print(json.dumps(trial(), indent=2))
