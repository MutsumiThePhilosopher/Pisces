"""Replay transferred references over continuous, independently varied background PCM."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from sound_memory import RATE, SoundMemory
from sound_replay import load
from sound_stream import events
from sound_transfer import pack, unpack

CUES = ("message-new-instant", "bell", "complete", "camera-shutter")


def fixture(seed, level):
    sounds = [load(name) for name in CUES]
    source = SoundMemory(.94)
    for sound in sounds[:3]:
        for gain in (.5, .7, .9):
            source.hear(np.pad(sound*gain, (4800, 4800)), learn=True)
    bank = pack(source, [2, 0, 1])
    rng = np.random.default_rng(seed)
    order = rng.permutation(list(range(5))*8)
    signal = rng.normal(0, level, (len(order)+1)*2*RATE)
    windows = []
    for i, cue in enumerate(order, 1):
        start = i*2*RATE + int(rng.integers(800, 4800))
        gain = float(rng.uniform(.25, .95))
        if cue < 4:
            sound = sounds[cue]
            signal[start:start+len(sound)] += sound*gain
        windows.append((start//16, int(cue)))
    pcm = (signal.clip(-1, 1)*32767).astype("<i2").tobytes()
    return bank, pcm, windows


def score(rows, windows):
    counts = Counter()
    failures = []
    consumed = set()
    for i, (start, cue) in enumerate(windows):
        # One detection within 1.6 s of onset. Do not credit late or merged clips.
        hits = [(j, e["reference"]) for j, e in enumerate(rows)
                if start < e["end_ms"] <= start+1600]
        consumed.update(j for j, _ in hits)
        refs = [ref for _, ref in hits]
        if cue < 3:
            expected = (1, 2, 0)[cue]
            reason = ("miss" if not refs else "multiple" if len(refs) > 1 else
                      "unknown" if refs == [None] else "correct" if refs == [expected] else "wrong")
        elif cue == 3:
            reason = "false_match" if any(r is not None for r in refs) else "novel" if refs else "novel_miss"
        else:
            reason = "noise_event" if refs else "quiet"
        counts[reason] += 1
        if reason not in ("correct", "novel", "quiet"):
            failures.append([i, cue, reason, refs])
    outside = [[e["end_ms"], e["reference"]] for j, e in enumerate(rows) if j not in consumed]
    return dict(counts=dict(counts), failures=failures, outside=outside, events=len(rows))


def study(seed):
    report = {}
    for level in (0., .006, .015):
        bank, pcm, windows = fixture(seed, level)
        trial = dict(pcm=sha256(pcm).hexdigest())
        for name, adaptive in (("fixed", False), ("adaptive", True)):
            refs = unpack(bank, sha256(bank).hexdigest())
            rows = list(events(BytesIO(pcm), SoundMemory(.94), refs, adaptive=adaptive))
            trial[name] = score(rows, windows)
        report[str(level)] = trial
    return report


if __name__ == "__main__":
    print(json.dumps(study(8213), indent=2))
