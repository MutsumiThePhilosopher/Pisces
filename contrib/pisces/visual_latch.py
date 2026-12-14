"""Retain the strongest observed departure for the next slow visual read."""

import numpy as np

from frame_click import fingerprint


class VisualLatch:
    def __init__(self, gate, *, capacity=1, threshold=24):
        if type(capacity) is not int or capacity not in (1, 2):
            raise ValueError("expected one or two historical slots")
        if type(threshold) is not int or not 0 <= threshold <= 255:
            raise ValueError("invalid channel threshold")
        self.capacity, self.threshold = capacity, threshold
        self.gate = gate
        self.reset()

    def reset(self):
        self.gate.revoke()
        self.reference = self.latest = None
        self.peaks = []
        self.count = 0
        self.focus = None

    def focus_next(self, bounds):
        """Accept a slow reader's spatial query for one upcoming window."""
        if self.reference is None or self.count or self.focus is not None:
            raise ValueError("focus needs a completed read and an empty window")
        width, height = self.reference[:2]
        left, top, right, bottom = bounds
        if (any(type(v) is not int for v in (left, top, right, bottom))
                or not (0 <= left < right <= width and 0 <= top < bottom <= height)):
            raise ValueError("invalid focus bounds")
        self.focus = (left, top, right, bottom)

    def feed(self, frame):
        # Every delivered sample reaches the click gate, even below the visual threshold.
        self.gate.observe(frame)
        try:
            width, height, _ = fingerprint(frame)
        except (ValueError, TypeError):
            self.reset()
            raise
        if self.reference is not None and self.reference[:2] != (width, height):
            self.reset()
        if self.reference is None:
            self.reference = frame
        self.count += 1
        previous, self.latest = self.latest, frame
        if frame == self.reference or frame == previous:
            return
        baseline = np.frombuffer(self.reference[2], dtype=np.uint8).reshape(-1, 3)
        current = np.frombuffer(frame[2], dtype=np.uint8).reshape(-1, 3)
        difference = np.abs(current - baseline.astype(np.int16))
        changed = (difference > self.threshold).any(axis=1)
        strength = int(np.count_nonzero(changed))
        if strength and all(frame != entry[2] for entry in self.peaks):
            local = 0
            if self.focus:
                left, top, right, bottom = self.focus
                local = int(changed.reshape(height, width)[top:bottom, left:right].sum())
            self.peaks.append((strength, self.count, frame, local))
            self.peaks.sort(key=lambda entry: (-entry[3], -entry[0]))
            del self.peaks[self.capacity:]

    def read(self):
        if self.latest is None:
            return None
        # A remembered peak is historical context, never a live target for input.
        past = [frame for _, _, frame, _ in sorted(self.peaks, key=lambda entry: entry[1])
                if frame != self.latest]
        result = dict(current=self.latest, past=past[0] if past else None,
                      changed_pixels=self.peaks[0][0] if self.peaks else 0, samples=self.count)
        if self.capacity > 1:
            result["history"] = past
        self.reference = self.latest
        self.latest = None
        self.peaks = []
        self.count = 0
        self.focus = None
        return result
