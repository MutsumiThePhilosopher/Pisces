"""Pair acoustic clusters with later, unlabeled visual changes in an offline replay."""

from collections import Counter
import json

import numpy as np

from sound_replay import KNOWN, load, train, variant


def scene(rng, region):
    # The observer gets only image arrays. Background and event location are synthetic.
    before = rng.integers(0, 180, (120, 180, 3), dtype=np.uint8)
    after = before.copy()
    if region is not None:
        x = (35 if region == 0 else 145) + int(rng.integers(-8, 9))
        y = 26 + int(rng.integers(-6, 7))
        after[y-6:y+6, x-12:x+12] = 230
    return before, after


def evaluate(sounds, reverse=False):
    rng = np.random.default_rng(4885)
    memory, _, _ = train(sounds, 1421, .94)
    pairings = {"message-new-instant": int(reverse), "complete": int(not reverse), "bell": None}
    for name in rng.permutation(list(pairings) * 16):
        index, _ = memory.hear(variant(sounds[name], rng, 26))
        memory.pair(index, *scene(rng, pairings[name]))

    results = {}
    for scenario, name in (("incoming", "message-new-instant"), ("finished", "complete"),
                           ("unrelated", "bell"), ("orphan_sound", "message-new-instant"),
                           ("silent_change", None), ("conflict", "complete")):
        scores = Counter()
        for i in range(20):
            now = 10 * i + 1000 * len(results)
            index = memory.hear(variant(sounds[name], rng, 21))[0] if name else None
            expected = pairings.get(name)
            actual = expected
            if scenario == "orphan_sound":
                actual = None
            if scenario in ("silent_change", "conflict"):
                actual = int(reverse)
            hint = memory.orient(index, now)
            repeat = memory.orient(index, now + .25)
            assert repeat is None
            before, after = scene(rng, actual)
            observed = np.any(after != before, axis=2)
            # A full-frame visual scan still runs when the sound suggests nothing.
            hit = False
            if hint is not None:
                x, y = round(hint[0] * 180), round(hint[1] * 120)
                hit = observed[max(0,y-14):y+14, max(0,x-24):x+24].any()
                scores["left" if x < 90 else "right"] += 1
            scores["visual_change"] += int(observed.any())
            scores["change_in_suggested_region"] += int(hit)
            scores["fallback_detected"] += int(not hit and observed.any())
        results[scenario] = scores
    return results


if __name__ == "__main__":
    sounds = {name: load(name) for name in KNOWN}
    print(json.dumps({"normal": evaluate(sounds), "swapped": evaluate(sounds, True)}, indent=2))
