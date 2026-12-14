"""Three sources with randomized positions and unseen next frames."""

from collections import Counter
import json

import numpy as np

from visual_curiosity import VisualCuriosity


def trial(seed, cost=.04, swap=False, shuffle=False, holdout=False):
    rng = np.random.default_rng(seed)
    positions = rng.permutation(3)
    labels = ["familiar", "new", "noise"]
    if swap:
        labels[:2] = labels[1::-1]
    names = dict(zip(positions, labels))
    model = VisualCuriosity()
    report = Counter()
    sequence = np.tile([0, 0, 1, 1], 40)
    if shuffle:
        rng.shuffle(sequence)
    prefix = int(rng.integers(128, 192)) if holdout else 160
    for step in range(-prefix, 160):
        values = {"noise": rng.integers(2), "familiar": (step // 2) % 2,
                  "new": sequence[step] if step >= 0 else 0}
        # Swapping histories leaves the standard evaluation pixels identical.
        pixels = np.array([values[names[i]] for i in range(3)], dtype=np.uint8)
        frame = np.tile(np.repeat(pixels, 12)[None, :, None], (12, 1, 3))*255
        if holdout:
            frame = np.where(frame, 200, 55) + rng.integers(-30, 31, frame.shape)
            frame = frame.astype(np.uint8)
        proposal, checked = model.observe(frame, cost)
        if step < 0:
            continue
        if proposal:
            report[names[proposal["tile"]]] += 1
            if step >= 120:
                report["late"] += 1
        if checked and step > 0:
            report["checked"] += 1
            report["correct"] += int(checked["actual"] == checked["predicted"])
    return report


def experiment():
    rows = {}
    for name, opts in [("standard", {}), ("swapped", dict(swap=True)),
                       ("shuffled", dict(shuffle=True)), ("expensive", dict(cost=.3))]:
        runs = [trial(seed, **opts) for seed in range(40)]
        rows[name] = dict(totals=sum(runs, Counter()), trials_with_new=sum(r["new"] > 0 for r in runs),
                          false_probe_seeds=[i for i,r in enumerate(runs) if r["noise"] or r["familiar"]])
    for shuffle in (False, True):
        runs = {seed: trial(seed, shuffle=shuffle, holdout=True) for seed in range(500, 540)}
        rows["holdout_shuffled" if shuffle else "holdout"] = dict(
            totals=sum(runs.values(), Counter()), trials_with_new=sum(r["new"] > 0 for r in runs.values()),
            exceptions={seed: r for seed, r in runs.items() if r["noise"] or r["familiar"]
                        or bool(r["new"]) == shuffle or r["correct"] != r["checked"]})
    return rows


def guest_summary(paths):
    from vm_senses import GuestView

    view = GuestView()
    rows, tiles = [], []
    for path in paths:
        rows.append(view.see(path))
        tiles.append(view.curiosity.context % 2)
    return dict(frames=len(rows), motion_frames=sum(bool(r["changes"]) for r in rows),
                probes=sum(bool(r["probe"]) for r in rows),
                varying_binary_tiles=int(np.any(np.diff(tiles, axis=0), axis=0).sum()))


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
