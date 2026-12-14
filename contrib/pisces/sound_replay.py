"""Blind acoustic clustering and held-out recognition on freedesktop samples."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from sound_memory import RATE, SoundMemory

ROOT = Path("/usr/share/sounds/freedesktop/stereo")
KNOWN = ("message", "message-new-instant", "device-added", "device-removed", "bell",
         "complete", "dialog-information", "dialog-warning")
NOVEL = ("camera-shutter", "audio-volume-change", "alarm-clock-elapsed")


def load(name):
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i",
                                   ROOT / (name + ".oga"), "-ac", "1", "-ar", str(RATE),
                                   "-t", "1.5", "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype="<f4")


def variant(sound, rng, snr, warp=1.):
    signal = np.interp(np.arange(0, len(sound), warp), np.arange(len(sound)), sound)
    signal *= rng.uniform(.08, .9) / max(abs(signal).max(), .001)
    noise = np.sqrt(np.mean(signal**2)) * 10**(-snr/20)
    padded = np.pad(signal, (rng.integers(1600, 6400), 6400))
    return padded + rng.normal(0, noise, len(padded))


def train(sounds, seed=606, minimum=.84):
    memory = SoundMemory(minimum)
    rng = np.random.default_rng(seed)
    assignments = {}
    for name in rng.permutation(list(KNOWN)*8):
        index, _ = memory.hear(variant(sounds[name], rng, rng.uniform(20, 36)), learn=True)
        assignments.setdefault(index, Counter())[str(name)] += 1
    # Mapping belongs only to the scorer. Never supplied to the observer.
    mapping = {k: v.most_common(1)[0][0] for k, v in assignments.items() if k is not None}
    return memory, mapping, assignments


def experiment(minimum=.84, seed=990, training_seed=606):
    sounds = {name: load(name) for name in KNOWN + NOVEL}
    memory, mapping, assignments = train(sounds, training_seed, minimum)
    report = {"hashes": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in sounds.items()},
              "clusters": {str(k): dict(v) for k,v in assignments.items()}, "results": {}}
    for regime, names, snr, warp in (("ordinary", KNOWN, 24, 1.), ("noisy", KNOWN, 6, 1.),
                                      ("speed", KNOWN, 18, 1.06), ("novel", NOVEL, 18, 1.)):
        rng = np.random.default_rng(seed)
        counts, confusion = Counter(), {}
        for name in names:
            predictions = Counter()
            for _ in range(20):
                index, _ = memory.hear(variant(sounds[name], rng, snr, warp))
                actual = mapping.get(index, "unknown")
                predictions[actual] += 1
                if name not in KNOWN:
                    counts["rejected" if actual == "unknown" else "false_match"] += 1
                else:
                    counts["correct" if actual == name else "unknown" if index is None else "wrong"] += 1
            confusion[name] = predictions
        report["results"][regime] = dict(counts=counts, confusion=confusion)
    assert memory.hear(np.zeros(RATE))[0] is None
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if args.validation:
        data = {str(t): experiment(t, 2277, 1421) for t in (.84, .94)}
    else:
        data = experiment()
    print(json.dumps(data, indent=2))
