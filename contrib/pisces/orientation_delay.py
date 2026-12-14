"""Replay unlabelled acoustic clusters and delayed pixel motion. No desktop input."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from sound_memory import SoundMemory
from sound_replay import load
from vm_senses import LocalOrientation


def replay(sounds, seed, independent=False):
    rng = np.random.default_rng(seed)
    memory = SoundMemory(.94)
    model = LocalOrientation()
    frame = np.zeros((96, 160, 3), np.uint8)
    # Only the generator and scorer see the positions and delay schedule.
    places = rng.choice(np.arange(10, 60), len(sounds), replace=False)
    cues = rng.integers(len(sounds), size=180)
    control = rng.permutation(cues)
    rows = []
    for i, cue in enumerate(cues):
        delay = 1 if i < 90 else 4
        actual = (control if independent else cues)[i-delay] if i >= delay else None
        target = int(places[actual]) if actual is not None else None
        after = frame.copy()
        after[:12, :12] ^= 255
        if target is not None:
            y, x = divmod(target, 10)
            after[y*16:y*16+4, x*16:x*16+4] ^= 255
        cluster, _ = memory.hear(sounds[cue]*rng.uniform(.5, 1.), learn=True)
        if cluster is None:
            raise ValueError("no cluster")
        focus = model.observe(frame, after, [dict(cluster=cluster)])
        frame = after
        selected = None
        if focus:
            x, y, _, _ = focus["bounds"]
            selected = y//16*10 + x//16
        rows.append(("skip" if selected is None else "hit" if selected == target else "miss",
                     focus.get("lag", 0) if focus else None))
    return rows


def study(sounds):
    report = {}
    for arm, independent in (("paired", False), ("shuffled", True)):
        runs = [replay(sounds, seed, independent) for seed in range(32, 40)]
        report[arm] = {}
        for name, start, end in (("early", 0, 32), ("first", 32, 90), ("shift", 90, 126), ("second", 126, 180)):
            rows = [row for run in runs for row in run[start:end]]
            report[arm][name] = dict(outcomes=dict(Counter(r[0] for r in rows)),
                                     lags=dict(Counter(str(r[1]) for r in rows if r[1] is not None)))
    return report


def palette(root=None):
    if root is None:
        return [np.pad(load(name), (4800, 4800)) for name in ("message-new-instant", "complete", "bell")]
    import wave
    result = []
    for name in ("440.wav", "880.wav"):
        with wave.open(str(Path(root)/name), "rb") as stream:
            if stream.getparams()[:3] != (1, 2, 48000):
                raise ValueError("expected 48 kHz mono PCM16")
            samples = np.frombuffer(stream.readframes(stream.getnframes()), "<i2") / 32768
            result.append(np.pad(samples[::3], (4800, 4800)))
    return result


if __name__ == "__main__":
    print(json.dumps(study(palette(*sys.argv[1:])), indent=2))
