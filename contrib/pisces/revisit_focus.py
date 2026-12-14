"""Visual attention from local change rates and tests of a return to an earlier view."""
from collections import deque
import math

import numpy as np


def contrast(a, b):
    delta = np.zeros(a.shape[:2], bool)
    for c in range(3):
        delta |= np.abs(a[:, :, c].astype(np.int16)-b[:, :, c]) > 32
    return delta


def cell(p):
    y, x = p
    return np.s_[32*y:32*y+32, 32*x:32*x+32]


class MotionQuestions:
    """A rare local event can belong to a much more frequent process.

    Propose a connection only between places that have already moved together.
    The proposal must then predict a later co-movement before it can direct
    attention. An independent change immediately suspends the connection.
    """
    def __init__(self):
        self.past = deque(maxlen=64)
        self.surprises = {}
        self.trials = {}
        self.links = {}
        self.tick = 0

    def predict(self, moved, expected):
        self.tick += 1
        explained = set()
        results = []
        for table in (self.links, self.trials):
            for p, (q, since) in list(table.items()):
                if self.tick-since > self.past.maxlen:
                    del table[p]
                    results.append([*p, *q, "unknown"])
                elif moved[p]:
                    del table[p]
                    if moved[q]:
                        # A new trial never erases the event used to test it.
                        if table is self.links and expected[q] >= 1:
                            explained.add(p)
                        self.links[p] = q, self.tick
                        if table is self.trials:
                            results.append([*p, *q, "together"])
                    else:
                        results.append([*p, *q, "separate"])
        return explained, results

    def record(self, moved, expected, candidates, idle):
        self.past.append(moved)
        for key in list(self.surprises):
            if self.tick-self.surprises[key] > self.past.maxlen:
                del self.surprises[key]
        for _, p in candidates:
            if p not in self.links and p not in self.trials:
                self.surprises[p] = self.tick
        if not idle or not self.surprises or len(self.past) < 4:
            return
        # Spend a quiet frame on one question, selected by the gap between
        # conditional and marginal movement in the bounded history.
        past = np.asarray(self.past)
        options = []
        for p in self.surprises:
            y, x = p
            times = past[:, y, x]
            if times.sum() < 2:
                continue
            for i in range(max(0, y-1), min(y+2, moved.shape[0])):
                for j in range(max(0, x-1), min(x+2, moved.shape[1])):
                    q = i, j
                    if expected[q] < 1 or q == p:
                        continue
                    seen = past[:, i, j]
                    if seen[times].all() and not seen.all():
                        options.append(((1-seen.mean())*times.sum(), p, q))
        if not options:
            return
        _, p, q = max(options)
        self.trials[p] = q, self.tick
        del self.surprises[p]
        return dict(tile=list(p), together_with=list(q), test="next_change")


class RevisitFocus:
    """One look per frame. No application, corner, color or event labels."""

    def __init__(self, history=True, revisit=True, study=True, effort=2.0):
        self.history, self.revisit = history, revisit
        self.effort = effort
        self.study = study
        self.previous = None

    def reset(self, image):
        grid = tuple((d+31)//32 for d in image.shape[:2])
        self.count = np.zeros(grid)
        self.exposure = 0.
        self.opened = {}
        self.study_model = MotionQuestions()

    def choose(self, stamp, choices):
        return max(choices)[1]

    def observe(self, stamp, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected RGB bytes")
        previous, self.previous = self.previous, image.copy()
        elapsed = stamp-getattr(self, "stamp", stamp)
        self.stamp = stamp
        if previous is None or previous.shape != image.shape or not 0 < elapsed < 1:
            self.reset(image)
            return {}
        delta = contrast(previous, image)
        if delta.mean() > .35:
            self.reset(image)
            return {}
        h, w = delta.shape
        strips = np.add.reduceat(delta, np.arange(0, h, 32), axis=0)
        size = np.add.reduceat(strips, np.arange(0, w, 32), axis=1)
        moved = size >= 3
        if not self.history:
            if not moved.any():
                return {}
            return dict(look=list(map(int, np.unravel_index(size.argmax(), size.shape))))

        # Estimate how often a location would move again while we attended to it.
        # A static history counts as exposure. An unobserved interval does not.
        discount = math.exp(-elapsed/20)
        self.count *= discount
        self.exposure = self.exposure*discount + elapsed
        expected = self.count*self.effort/(self.exposure+self.effort)
        choices = []
        result = {}
        explained = set()
        if self.study:
            explained, checked = self.study_model.predict(moved, expected)
            if checked:
                result["checked"] = checked
        for p in [k for k, (t, _) in self.opened.items() if stamp-t >= 20]:
            self.opened.pop(p)
        for i, j in np.argwhere(moved):
            p = int(i), int(j)
            patch = cell(p)
            if self.revisit and p in self.opened:
                _, before = self.opened[p]
                residual = contrast(before, image[patch])
                if residual.sum() < 3:
                    self.opened.pop(p)
                    continue
            elif self.revisit and expected[p] < 1:
                self.opened[p] = stamp, previous[patch].copy()
            if expected[p] < 1 and p not in explained:
                choices.append((size[p]*math.exp(-expected[p]), p))
        self.count += moved
        if choices:
            winner = self.choose(stamp, choices)
            result["look"] = list(winner)
        if self.study:
            query = self.study_model.record(moved, expected, choices, not choices)
            if query:
                result["ask"] = query
        return result
