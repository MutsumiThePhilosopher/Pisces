"""Public examiner materials for audible desktop events during speech playback."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from chapter_source import SPEC
from sound_memory import RATE, SoundMemory
from sound_replay import load
from sound_stream import events

A = ("message-new-instant", "device-added", "bell")
B = ("message", "complete", "dialog-warning")
NOVEL = ("camera-shutter", "device-removed", "trash-empty", "dialog-information")
LEVELS = (.30, .55, .90)
tone = lru_cache(maxsize=16)(load)


def wire(signal):
    return np.rint(np.clip(signal, -1., 1.)*32767).astype("<i2").tobytes()


def speech(root, chapter):
    import soundfile as sf
    manifest = "chapter-sources" if chapter in SPEC["development"]+SPEC["holdout"] else "playback-sources"
    meta = json.loads((Path(__file__).parent/f"evidence/{manifest}.json").read_bytes())["chapters"][chapter]
    data = []
    digest = sha256()
    for i in range(meta["clips"]):
        path = root/"chapters"/chapter/f"{i:04d}.flac"
        digest.update(path.read_bytes())
        block, rate = sf.read(path, dtype="float32")
        if rate != RATE or block.ndim != 1:
            raise ValueError("expected mono playback")
        data.append(block)
    if digest.hexdigest() != meta["parts_sha256"]:
        raise ValueError("speech changed")
    samples = np.concatenate(data)
    return samples*(.05/np.sqrt(np.mean(samples**2)))


def practice(names, rng):
    # Continuous stream without cue markers. Once-only events interleave.
    trials = [str(name) for name in rng.permutation(list(names)*6+list(NOVEL[:2]))]
    result = rng.normal(0., .00015, RATE*70).astype(np.float32)
    time = RATE
    truth = []
    for name in trials:
        time += int(rng.integers(2000, 18000))
        samples = tone(name)
        truth.append((time//16, name))
        result[time:time+len(samples)] += rng.uniform(.4, .95)*samples
        time += len(samples) + int(rng.integers(12000, 23000))
    return wire(result[:time+RATE]), truth


def build(voice, seed):
    rng = np.random.default_rng(seed)
    practice_a = practice(A, rng)
    practice_b = practice(B, rng)
    tests = [(n, g) for n in A+B for g in LEVELS for _ in range(2)]
    tests += [(n, g) for n in NOVEL for g in (.45, .85)]
    schedule = []
    quiet = np.zeros_like(voice)
    for i, index in enumerate(rng.permutation(len(tests))):
        name, gain = tests[index]
        start = int((i+rng.uniform(.18, .76))*len(voice)/len(tests))
        samples = tone(name)*gain
        quiet[start:start+len(samples)] += samples
        segment = voice[start:start+len(samples)]
        ratio = 20*np.log10(max(1e-6, np.std(samples))/max(1e-6, np.std(segment)))
        schedule.append((start//16, name, gain, round(float(ratio), 1)))
    return practice_a, practice_b, dict(mixed=wire(quiet+voice), speech=wire(voice), quiet=wire(quiet)), schedule


def learn(bank, data):
    return [(row["end_ms"], row["cluster"]) for row in events(BytesIO(data), bank, adaptive=True)]


def assignment(learned, truth):
    """Name clusters on the examiner side only. Retain the misses."""
    votes = defaultdict(Counter)
    labels = {}
    for t, key in learned:
        candidates = [name for start, name in truth if start < t <= start+1650]
        if len(candidates) == 1:
            votes[key][candidates[0]] += 1
    for key, counts in votes.items():
        winner, count = counts.most_common(1)[0]
        if count >= 3 and count > sum(counts.values())/2:
            labels[key] = winner
    return labels, {str(key): dict(counts) for key, counts in votes.items()}


def existing(bank, data):
    # The original detector first finds a clip, then consults its references.
    for row in events(BytesIO(data), SoundMemory(.94), references=bank, adaptive=True):
        key = row["reference"]
        if key is not None and bank.counts[key] >= 3:
            yield row["end_ms"], key


def score(rows, schedule, mapping, trained, minutes):
    used = set()
    counts = Counter()
    by_class, by_gain = defaultdict(Counter), defaultdict(Counter)
    failures = []
    delays = []
    for i, (start, name, gain, db) in enumerate(schedule):
        matches = [(j, t-start, mapping.get(k, "?")) for j, (t, k) in enumerate(rows) if start < t <= start+1600]
        used.update(j for j, _, _ in matches)
        if name in trained:
            category = ("missed" if not matches else "multiple" if len(matches)>1 else
                        "correct" if matches[0][-1] == name else "wrong")
        else:
            category = "false" if matches else "rejected"
        counts[category] += 1
        by_class[name][category] += 1
        if category not in ("rejected", "false"):
            by_gain[str(gain)][category] += 1
        if category == "correct":
            delays.append(matches[0][1])
        elif category != "rejected":
            failures.append([i, name, gain, db, category, [m[-1] for m in matches]])
    extra = [[t, mapping.get(key, "?")] for i, (t, key) in enumerate(rows) if i not in used]
    return dict(counts=counts, by_class=by_class, by_gain=by_gain, failures=failures, extras=extra,
                detected=len(rows), median_ms=int(np.median(delays)) if delays else None,
                minutes=round(minutes, 4))
