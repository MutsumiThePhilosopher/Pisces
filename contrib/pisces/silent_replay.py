"""Counterfactual screen histories with an identical final pair of frames."""
from collections import Counter
import json

import numpy as np


def trial(seed, swap=False, reverse=False, baseline=False):
    rng = np.random.default_rng(seed)
    shape = (240, 352, 3)
    blank = rng.integers(0, 80, shape, dtype=np.uint8)
    cells = rng.choice(7*11, 2, replace=False)
    targets = []
    for cell, side in zip(cells, (3, 15)):
        row, col = divmod(int(cell), 11)
        # Vary both hue and subpixel alignment relative to the old 4x sampler.
        x = col*32 + int(rng.integers(1, 16))
        y = row*32 + int(rng.integers(1, 16))
        targets.append((y, x, side, rng.integers(160, 256, 3, dtype=np.uint8)))
    if not baseline:
        from persistent_focus import PersistentFocus
        model = PersistentFocus()
    counts = Counter()
    step = 0
    for episode in range(16):
        correct = int(swap) ^ int(reverse and episode >= 8)
        for tick in range(10):
            current = blank.copy()
            for index, (y, x, side, color) in enumerate(targets):
                if tick == 3 or (index == correct and tick in (4, 5, 6)):
                    current[y:y+side, x:x+side] = color
            if not baseline:
                result = model.observe(step*.35, current)
            if tick == 3:
                if baseline:
                    # A fixed choice from the strongest current thumbnail change.
                    mask = np.any(current[::4, ::4] != blank[::4, ::4], axis=2)
                    blocks = np.add.reduceat(mask, np.arange(0, len(mask), 8), axis=0)
                    scores = np.add.reduceat(blocks, np.arange(0, mask.shape[1], 8), axis=1)
                    selected = int(scores.argmax()) if scores.any() else None
                else:
                    choice = result.get("look")
                    selected = choice[0]*11+choice[1] if choice else None
                phase = "warm" if episode < 4 else "first" if episode < 8 else "switch" if episode < 12 else "late"
                outcome = "skip" if selected is None else "hit" if selected == cells[correct] else "miss"
                counts[phase+"_"+outcome] += 1
            step += 1
    return counts


def sweep(baseline=False):
    return {arm: dict(sum((trial(seed, swap, reverse, baseline) for seed in range(24)), Counter()))
            for arm, swap, reverse in (("small", False, False), ("large", True, False),
                                       ("small_first", False, True), ("large_first", True, True))}


if __name__ == "__main__":
    import sys
    print(json.dumps(sweep("--baseline" in sys.argv), indent=2))
