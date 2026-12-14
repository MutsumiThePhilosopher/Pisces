"""Probe possible action effects in an independently authorized resettable sandbox."""
from collections import deque
from math import comb
import random

import numpy as np


class Agency:
    """Learn local motion contingent on acting, with occasional matched abstentions."""

    def __init__(self, seed, budget):
        self.rng = random.Random(seed)
        self.remaining = budget
        self.trials = deque(maxlen=24)
        self.expected = None
        self.pending = None
        self.schedule = []
        self.reference = None
        self.since_pause = 0

    def propose(self, frame):
        if self.pending is not None:
            raise ValueError("unsettled observation")
        if not self.remaining:
            return None
        if self.reference is None or not np.array_equal(frame, self.reference):
            self.reference = frame.copy()
            self.restart()
        if self.expected is not None:
            action = self.since_pause < 4
        else:
            if not self.schedule:
                self.schedule = [True, False]
                self.rng.shuffle(self.schedule)
            action = self.schedule.pop()
        self.remaining -= 1
        self.since_pause = self.since_pause+1 if action else 0
        self.pending = action
        return dict(act=action, predicted=self.expected, investigating=self.expected is None)

    def restart(self):
        self.trials.clear()
        self.schedule.clear()
        self.expected = None

    def observe(self, status, after):
        action, self.pending = self.pending, None
        if action is None:
            raise ValueError("no pending observation")
        if status != ("acknowledged" if action else "waited") or after is None or after.shape != self.reference.shape:
            self.restart()
            return "unknown"
        delta = np.any(np.abs(self.reference.astype(np.int16) - after) > 32, axis=2)
        h, w = delta.shape
        strips = np.add.reduceat(delta, np.arange(0, h, 16), axis=0)
        mask = np.add.reduceat(strips, np.arange(0, w, 16), axis=1) >= 3
        if self.expected is not None:
            if bool(mask[self.expected]) != action:
                self.restart()
                return "prediction_failed"
            return "consistent"
        self.trials.append((action, mask))
        active = [m for a, m in self.trials if a]
        passive = [m for a, m in self.trials if not a]
        if len(active) == len(passive) and len(active) >= 6:
            # Require strong separation and correct for searching over tiles.
            exclusive = np.all(active, axis=0) & ~np.any(passive, axis=0)
            if exclusive.any() and exclusive.size/comb(len(self.trials), len(active)) <= .05:
                self.expected = tuple(map(int, np.argwhere(exclusive)[0]))
                return "contingent"
        return "unresolved"
