"""Replay changed dynamics at a familiar location with a fixed read budget."""
from collections import Counter
import hashlib
import json
import sys
import random

import numpy as np

from active_curiosity import ActiveCuriosity


def trial(seed, *, cost=.09, shuffle=False, palette=None, tile=12, trace=None):
    rng = random.Random(seed)
    keys = list(range(3))
    rng.shuffle(keys)
    changed, familiar, noise = keys
    if palette is None:
        palette = [np.full((12, 12, 3), level, np.uint8) for level in (0, 255)]
    agent = ActiveCuriosity(sorted(keys), 16, tile=tile)
    old = [0, 0, 1, 1] * 32
    new = [0, 1] * 16
    random_bits = [rng.randrange(2) for _ in range(32)]
    if shuffle:
        rng.shuffle(new)
    streams = {changed: new, familiar: [0, 1] * 16, noise: random_bits}
    for source in sorted(keys):
        # Every two-bit context at the changed source already has 31+ visits.
        history = {changed: old, familiar: [0, 1] * 64, noise: []}[source]
        for bit in history + streams[source][:16]:
            agent.preview(source, palette[bit])
    offsets = Counter()
    hits = 0
    while (request := agent.request(cost)) is not None:
        source = request["source"]
        bit = streams[source][16 + offsets[source]]
        feedback = agent.receive(request, palette[bit])
        if trace is not None:
            trace.append(dict(source=source, bounds=request["bounds"], **feedback))
        hits += int(feedback["actual"] == feedback["predicted"])
        offsets[source] += 1
    return dict(changed=offsets[changed], familiar=offsets[familiar], noise=offsets[noise],
                correct=hits, remaining=agent.remaining)


def sweep():
    report = {}
    for arm, options in (("switch", {}), ("shuffle", dict(shuffle=True)), ("cost", dict(cost=.25))):
        trials = {seed: trial(seed, **options) for seed in range(100, 140)}
        totals = {key: sum(row[key] for row in trials.values()) for key in trials[100]}
        report[arm] = dict(totals=totals,
                           selected=sum(row["changed"] > 0 for row in trials.values()),
                           error_seeds=[seed for seed, r in trials.items() if r["correct"] + r["remaining"] < 16],
                           noise_seeds=[seed for seed, row in trials.items() if row["noise"]])
    return report


def desktop(paths):
    """Reuse two whole screenshots. Only the temporal order is simulated."""
    from PIL import Image

    palette = []
    for path in paths:
        with Image.open(path) as image:
            palette.append(np.asarray(image.convert("RGB").resize((288, 180), Image.Resampling.BOX)))
    trace = []
    result = trial(140, palette=palette, tile=24, trace=trace)
    return dict(protocol="offline-screen-switch-v1", trace=trace, result=result,
                frame_hashes=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in palette])


if __name__ == "__main__":
    if len(sys.argv) not in (1, 3):
        raise SystemExit("usage: curiosity_switch.py [before.png after.png]")
    print(json.dumps(desktop(sys.argv[1:]) if len(sys.argv) == 3 else sweep(), indent=2))
