"""Counterfactual audiovisual replay with synthetic screen sequences, no app labels."""

from collections import Counter
import hashlib
import json

import numpy as np

from sound_replay import KNOWN, load, train, variant
from temporal_focus import TemporalFocus

TONES = ("message-new-instant", "complete")


def movie(seed, mode, side, size=16):
    rng = np.random.default_rng(seed)
    h, w = 108, 192
    base = rng.integers(30, 70, (h, w, 3), dtype=np.uint8)
    points = [(int(rng.integers(18, 75)), int(rng.integers(18, 90))),
              (int(rng.integers(117, 174)), int(rng.integers(18, 90)))]
    rng.shuffle(points)
    patches = []
    for i, (x, y) in enumerate(points):
        area = (slice(y-size//2, y+size//2), slice(x-size//2, x+size//2))
        patches.append(area)
        base[area] = ((54, 151, 218), (178, 95, 200))[i]
    frames = []
    for t in range(10):
        frame = base.copy()
        for i, area in enumerate(patches):
            if mode == "quiet" or (mode == "single" and i != side):
                continue
            on = t in (1, 2, 5, 6) if mode != "once" else t in (2, 3)
            if on:
                frame[area] = (255, 212, 122)
        if mode == "moving" and t not in (0, 9):
            frame[4:9, t*12:t*12+7] = 255
        frames.append(frame)
    return frames, points


def selected_index(item, points):
    if item is None:
        return None
    left, top, right, bottom = item["bounds"]
    for index, (x, y) in enumerate(points):
        if left <= x < right and top <= y < bottom:
            return index
    return -1


def experiment():
    sounds = {name: load(name) for name in KNOWN}
    memory, _, _ = train(sounds, 1421, .94)
    rng = np.random.default_rng(332)
    normal, swapped = TemporalFocus(), TemporalFocus()
    for seed in range(20):
        side = seed % 2
        index = memory.hear(variant(sounds[TONES[side]], rng, 24))[0]
        normal.observe(movie(seed, "single", side)[0], index)
        swapped.observe(movie(seed, "single", 1-side)[0], index)
    report = {}
    for condition in ("silent", "aligned", "history_swapped", "wrong_sound", "sound_only",
                      "one_flash", "animation_only", "moving", "undersampled", "same_appearance"):
        totals = Counter()
        trace = []
        for seed in range(900, 932):
            side = seed % 2
            mode = {"silent": "single", "sound_only": "quiet", "one_flash": "once",
                    "animation_only": "single", "moving": "moving"}.get(condition, "both")
            frames, points = movie(seed, mode, side, 12 if seed % 3 else 20)
            if condition == "same_appearance":
                for frame in frames:
                    frame[(frame == [178, 95, 200]).all(axis=2)] = (54, 151, 218)
            if condition == "undersampled":
                frames = frames[::4]
            tone = TONES[1-side if condition == "wrong_sound" else side]
            index = memory.hear(variant(sounds[tone], np.random.default_rng(seed), 24))[0]
            if condition in ("silent", "animation_only"):
                index = None
            observer = swapped if condition == "history_swapped" else normal
            item = observer.select(frames, index)
            actual = selected_index(item, points)
            truth = None if condition in ("sound_only", "animation_only") else side
            if actual is None:
                label = "quiet" if truth is None else "miss"
            elif truth is None:
                label = "distractor"
            else:
                label = "hit" if actual == truth else "other"
            totals[label] += 1
            assert observer.select([frames[-1]] * 4, index) is None
            trace.append([seed, actual, label, hashlib.sha256(np.asarray(frames).tobytes()).hexdigest()])
        report[condition] = dict(counts=totals, sha256=hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                                 example=trace[0])
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
