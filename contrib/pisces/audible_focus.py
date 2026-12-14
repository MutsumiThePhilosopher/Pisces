"""Learn which changing pixels, if any, accompany an unnamed recurrent sound."""

from collections import defaultdict, deque

import numpy as np
from scipy.ndimage import find_objects, label

from acoustic_pair import Paired
from acoustic_signature import SignatureMemory
from sound_stream import Detector


class OpenEars:
    """Learn from ordinary episodes while recurrent matches can cut through speech."""
    def __init__(self):
        self.bank = SignatureMemory()
        self.segments = Detector(self.bank, adaptive=True)
        self.matcher = Paired(self.bank)
        self.active = ()
        self.last = {}
        self.at = 0

    def hear(self, raw):
        if len(raw) != 640:
            raise ValueError("expected one 20ms PCM16 block")
        self.at += 20
        cue = self.segments.feed(raw)
        onsets = [(k, "repeated") for _, k, _ in self.matcher.feed(raw)]
        if cue:
            key = cue["cluster"]
            onsets.append((key, "segment"))
            active = tuple(i for i, n in enumerate(self.bank.counts) if n >= 3)
            if active != self.active:
                self.matcher = Paired(self.bank)
                self.active = active
        for key, source in onsets:
            if self.at-self.last.get(key, -3000) >= 1700:
                self.last[key] = self.at
                yield self.at, key, source


def activity(previous, current):
    """Spatial change only. No window geometry or focus state enters here."""
    x = np.abs(current.astype(np.int16)-previous).max(axis=2) > 24
    rows = np.add.reduceat(x, np.arange(0, len(x), 4), axis=0)
    cells = np.add.reduceat(rows, np.arange(0, rows.shape[1], 4), axis=1)
    return cells >= 3


def component(mask):
    field, n = label(mask)
    if not n:
        return
    counts = np.bincount(field.ravel())[1:]
    best = int(counts.argmax())
    rows, cols = find_objects(field)[best]
    y0, y1, x0, x1 = rows.start*16, rows.stop*16, cols.start*16, cols.stop*16
    if (y1-y0)*(x1-x0) > 290*84:
        return
    return [x0, y0, x1, y1]


class HeardLocation:
    """A past prediction can nominate one bounded read. New motion must support it."""
    def __init__(self):
        self.before = None
        self.now = None
        self.samples = deque(maxlen=18)
        self.baseline = deque(maxlen=80)
        self.learned = defaultdict(lambda: deque(maxlen=12))
        self.pending = deque(maxlen=8)

    def expected(self, key, now):
        observations = self.learned[key]
        if len(observations) < 3:
            return
        frequency = np.mean(np.stack(observations), axis=0)
        background = np.mean(self.baseline, axis=0) if self.baseline else 0.
        mask = (frequency >= .65) & (frequency-background >= .28)
        return component(mask)

    def cue(self, at, key, source, *, intervention="normal"):
        if self.before is None:
            return
        # The prediction is immutable before examining the new motion window.
        other = key
        if intervention == "exchange":
            eligible = sorted(k for k in self.learned if self.expected(k, at) is not None)
            if key in eligible:
                other = eligible[(eligible.index(key)+1)%len(eligible)]
        guess = self.expected(other, at) if intervention != "masked" else None
        self.pending.append(dict(at=at, key=key, source=source, guess=guess, support=len(self.learned[key])))

    def see(self, at, frame):
        miniature = frame[::4, ::4]
        if (self.before is None or self.before.shape != miniature.shape or self.now is None
                or at - self.now > 650 or at < self.now):
            self.__init__()
            self.before, self.now = miniature.copy(), at
            return []
        mask = activity(self.before, miniature)
        self.samples.append((at, mask))
        self.before, self.now = miniature.copy(), at
        results = []
        while self.pending and self.pending[0]["at"]+250 <= at:
            row = self.pending.popleft()
            nearby = np.logical_or.reduce([x for t, x in self.samples if t >= row["at"]-1430])
            visual = component(nearby)
            guess = row["guess"]
            hit = False
            if guess:
                x0, y0, x1, y1 = [p//16 for p in guess]
                hit = bool(nearby[y0:y1, x0:x1].mean() >= .55)
            # Learn even on the first few trials when no guess is possible.
            self.learned[row["key"]].append(nearby)
            row.update(decided=at, visual=visual, checked=hit)
            results.append(row)
        if not self.baseline or at-self.last_sample >= 1750:
            self.baseline.append(np.logical_or.reduce([x for t, x in self.samples if t >= at-1750]))
            self.last_sample = at
        return results
