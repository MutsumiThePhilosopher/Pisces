"""Require local agreement between spectral shape and a recurrent timing pattern."""

from collections import deque
import math

from acoustic_signature import Scanner
from recurrent_audio import Recognizer
from sound_memory import RATE

POLL = 512
MINIMUM = .78


class Paired:
    """One competition per brief burst, using only PCM received so far."""
    def __init__(self, memory, *, minimum=MINIMUM):
        self.shape = Recognizer(memory)
        self.timing = Scanner(memory)
        self.columns = [(k, self.shape.keys.index(k), j) for j, k in enumerate(self.timing.keys)
                        if k in self.shape.keys]
        self.minimum = minimum
        self.pending = bytearray()
        self.samples = 0
        self.shape_scores = deque()
        self.timing_scores = deque()
        self.opened = None
        self.best = None
        self.last = {}
        self.hold = 0

    def feed(self, data, final=False):
        self.pending.extend(data)
        if final and len(self.pending)%2:
            raise ValueError("truncated PCM16")
        emitted = []
        while len(self.pending) >= POLL*2 or (final and self.pending):
            block = self.pending[:2*POLL]
            del self.pending[:len(block)]
            self.samples += len(block)//2
            now = self.samples*1000//RATE
            for queue, reader in ((self.shape_scores, self.shape), (self.timing_scores, self.timing)):
                queue.extend(reader.frames(block, final=final and not self.pending))
                while queue and queue[0][0] < now-128:
                    queue.popleft()
            if now < self.hold or not self.shape_scores or not self.timing_scores:
                continue
            for key, i, j in self.columns:
                if now-self.last.get(key, -2000) < 1250:
                    continue
                left = max(float(row[i]) for _, row in self.shape_scores)
                right = max(float(row[j]) for _, row in self.timing_scores)
                if min(left, right) < .5:
                    continue
                strength = math.sqrt(left*right)
                if strength >= self.minimum and (not self.best or strength > self.best[1]):
                    if self.opened is None:
                        self.opened = now
                    self.best = (key, strength)
            if self.opened is not None and now-self.opened >= 160:
                key, strength = self.best
                emitted.append((now, key, strength))
                self.last[key] = now
                self.hold = now+192
                self.opened = self.best = None
        return emitted


def combined(bank, pcm):
    scanner = Paired(bank)
    for i in range(0, len(pcm), 8192):
        for t, key, _ in scanner.feed(pcm[i:i+8192], final=i+8192 >= len(pcm)):
            yield t, key
