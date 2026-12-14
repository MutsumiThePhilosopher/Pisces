"""Return a short-lived reading signal to visual competition without retaining words."""
from collections import deque
from dataclasses import dataclass
import math

from revisit_focus import RevisitFocus
from visual_shape import window


@dataclass(frozen=True)
class Visit:
    epoch: object
    stamp: float
    tile: tuple
    bounds: tuple


class RecentReadout(RevisitFocus):
    """Input is serialized. A slow reader may report its result between frames."""
    def __init__(self, mode="read"):
        if mode not in {"read", "area", "shift", "masked"}:
            raise ValueError("unknown feedback mode")
        super().__init__()
        self.mode = mode
        self.clear()

    def clear(self):
        self.previous = None
        self.opened = {}
        self.epoch = object()
        self.recent = deque(maxlen=8)
        self.pending = deque(maxlen=8)
        self.stamp = None
        self.study_model = self.count = None

    def reset(self, image):
        super().reset(image)
        self.epoch = object()
        self.recent.clear()
        self.pending.clear()

    def choose(self, stamp, choices):
        # The first-pass candidates remain the same. No second look is created.
        def rerank(item):
            size, tile = item
            i, j = tile
            weight = 0.
            for visit, strength in self.recent:
                left, top, right, bottom = visit.bounds
                if self.mode == "shift":
                    h, w = self.previous.shape[:2]
                    y, x = (32*i+16+h//2) % h, (32*j+16+w//2) % w
                else:
                    y, x = 32*i+16, 32*j+16
                if x+16 > left and x-16 < right and y+16 > top and y-16 < bottom:
                    age = stamp-visit.stamp
                    if 0 < age <= 6:
                        weight = max(weight, strength*math.exp(-age/self.effort))
            return size*(1+weight), tile
        return max(map(rerank, choices))[1]

    def select(self, stamp, image, permit):
        if permit() is not True:
            self.clear()
            return
        if self.stamp is None:
            self.stamp = stamp
        previous = self.previous
        chosen = self.observe(stamp, image).get("look")
        if chosen is None:
            return
        tile = tuple(chosen)
        bounds = window(image, previous, self, tile)
        left, top, right, bottom = bounds
        if permit() is not True:
            self.clear()
            return
        ticket = Visit(self.epoch, stamp, tile, bounds)
        self.pending.append(ticket)
        return ticket, image[top:bottom, left:right].copy()

    def accept(self, ticket, text, confidence, permit):
        if permit() is not True:
            self.clear()
            return False
        if ticket.epoch is not self.epoch or ticket not in self.pending:
            return False
        self.pending.remove(ticket)
        if self.mode == "masked":
            return True
        if self.mode == "area":
            weight = 2.
        else:
            evidence = sum(c.isalnum() for c in text)
            weight = min(2., math.log1p(evidence))*min(100, max(0, confidence))/100
        if weight:
            self.recent.append((ticket, weight))
        return True
