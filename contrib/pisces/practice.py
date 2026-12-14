"""Bounded online visual attention with periodic updates to local response estimates."""

import numpy as np

from temporal_focus import LearnedAttention


class Practice:
    def __init__(self, interval=4, capacity=8, smooth=False, *, relative_floor=0.):
        self.relative_floor = relative_floor
        self.smooth = smooth
        if interval < 1 or capacity < 1:
            raise ValueError("positive interval and capacity required")
        self.interval = interval
        self.capacity = capacity
        self.centers = []
        self.scores = []
        self.pending = []

    def encode(self, vector):
        if not self.smooth:
            return vector
        # Average neighboring lags and retain the density of transitions.
        return np.r_[np.convolve(vector[:-1], [.25, .5, .25], mode="same"), vector[-1]*3]

    def observe(self, vector, useful):
        if vector.shape != (13,) or not np.isfinite(vector).all() or type(useful) is not bool:
            raise ValueError("expected one valid motion descriptor and binary feedback")
        self.pending.append((self.encode(vector).copy(), float(useful)))
        if len(self.pending) == self.interval:
            self.consolidate()

    def consolidate(self):
        for vector, target in self.pending:
            distances = [np.linalg.norm(vector-center) for center in self.centers]
            if len(self.centers) < self.capacity and min(distances, default=np.inf) > .12:
                self.centers.append(vector)
                self.scores.append(.5)
                index = len(self.centers) - 1
            else:
                index = int(np.argmin(distances))
                self.centers[index] += .1 * (vector - self.centers[index])
            self.scores[index] += .35 * (target - self.scores[index])
        self.pending.clear()

    def choose(self, candidates):
        if not self.centers:
            return None
        best, threshold = None, .65
        for item, vector in candidates:
            distances = np.linalg.norm(np.asarray(self.centers)-self.encode(vector), axis=1)
            idx = int(np.argmin(distances))
            confidence = .5 + (self.scores[idx]-.5) * np.exp(-distances[idx]**2 / .32)
            if confidence > threshold:
                best, threshold = item, confidence
        return best

    def features(self, frames):
        return LearnedAttention.features(frames, relative_floor=self.relative_floor)

    def feedback(self, frames, useful):
        rows = list(self.features(frames))
        if len(rows) == 1:
            self.observe(rows[0][1], useful)

    def select(self, frames):
        return self.choose(self.features(frames))

    def timed_features(self, frames, ticks, *, period, samples):
        """Use the nearest observed frame within a quarter of each practice tick."""
        if (type(period) is not int or period <= 0 or type(samples) is not int or samples < 4
                or len(frames) != len(ticks) or any(type(t) is not int for t in ticks)
                or any(b <= a for a, b in zip(ticks, ticks[1:]))):
            raise ValueError("expected aligned frames and increasing integer timestamps")
        if len(ticks) < samples:
            return
        indices = []
        i = 0
        for n in range(samples):
            target = ticks[0] + n*period
            while i+1 < len(ticks) and abs(ticks[i+1]-target) < abs(ticks[i]-target):
                i += 1
            if 4*abs(ticks[i]-target) > period:
                return
            indices.append(i)
        for item, vector in self.features([frames[j] for j in indices]):
            item["peak_index"] = indices[item["peak_index"]]
            yield item, vector
