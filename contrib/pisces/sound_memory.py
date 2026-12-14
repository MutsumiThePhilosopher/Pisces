"""Incremental acoustic prototypes from mono 16 kHz waveform observations."""

from collections import defaultdict

import numpy as np

RATE = 16000


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def describe(samples):
    # Time-frequency observations, with no file, app or event identifiers.
    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("expected finite mono samples")
    if len(signal) < 512:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(signal, 512)[::160]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(512)))[:, 2:194]
    power = np.linalg.norm(spectrum, axis=1)
    floor = np.quantile(power, .15)
    active = np.flatnonzero(power > max(.015, 2.5 * floor, .08 * power.max()))
    if len(active) < 2:
        return None
    section = spectrum[active[0]:active[-1]+1]
    background = np.quantile(spectrum, .15, axis=0)
    clean = np.maximum(section - 2 * background, 0)
    bands = clean.reshape(len(clean), 64, 3).sum(axis=2)
    # Preserve order even when two sounds use the same notes in reverse.
    pools = [bands.mean(axis=0)]
    pools.extend(block.mean(axis=0) if len(block) else np.zeros(64)
                 for block in np.array_split(bands, 6))
    return unit(np.concatenate(pools))


class SoundMemory:
    def __init__(self, minimum=.84):
        self.minimum = minimum
        self.centers = []
        self.counts = []
        self.outcomes = defaultdict(list)
        self.last = {}

    def hear(self, samples, learn=False):
        vector = describe(samples)
        if vector is None:
            return None, 0.
        scores = [float(center @ vector) for center in self.centers]
        similarity = max(scores, default=0.)
        if similarity < self.minimum:
            if not learn:
                return None, similarity
            index = len(self.centers)
            self.centers.append(vector)
            self.counts.append(1)
        else:
            index = int(np.argmax(scores))
            if learn:
                self.centers[index] = unit(self.centers[index] * self.counts[index] + vector)
                self.counts[index] += 1
        return index, similarity

    def pair(self, index, before, after):
        if index is None or before.shape != after.shape:
            return
        delta = np.max(np.abs(after.astype(float) - before), axis=2)
        h, w = delta.shape
        if np.count_nonzero(delta) > h*w*.35:
            return
        total = delta.sum()
        if not total:
            self.outcomes[index].append(None)
            return
        x = float(delta.sum(axis=0) @ np.arange(w) / total / w)
        y = float(delta.sum(axis=1) @ np.arange(h) / total / h)
        self.outcomes[index].append((x, y))

    def orient(self, index, now):
        """A temporary look suggestion only. Never assert a message was received."""
        if index is None or now - self.last.get(index, -1e9) < 2:
            return None
        history = self.outcomes[index][-24:]
        points = [p for p in history if p is not None]
        if len(points) < 3 or len(points) < .65 * len(history):
            return None
        center = np.median(points, axis=0)
        if np.median(np.linalg.norm(np.array(points) - center, axis=1)) > .16:
            return None
        self.last[index] = now
        return center.tolist()
