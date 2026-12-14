"""Retain sparse signed timing features for recurrent digital sounds within a session."""

import numpy as np

from recurrent_audio import RecurrentMemory
from sound_memory import RATE

SPAN = 3072
BLOCK = 1024
NFFT = SPAN+BLOCK
TAPS = 384
LIMIT = .63


def emphasize(samples):
    return samples[1:] - .93*samples[:-1]


def sketch(samples):
    """Store timing and direction of strong changes, omitting amplitude."""
    delta = emphasize(np.asarray(samples, dtype=np.float32))
    center = int(np.abs(delta).argmax())
    start = max(0, center - SPAN//4)
    region = delta[start:start+SPAN]
    result = np.zeros(SPAN, dtype=np.int8)
    keep = np.argsort(np.abs(region))[-TAPS:]
    keep = keep[np.abs(region[keep]) >= np.abs(delta[center])*.08]
    result[keep] = np.sign(region[keep]).astype(np.int8)
    return result


class SignatureMemory(RecurrentMemory):
    """Combine signed evidence from the same unsupervised cluster."""
    def __init__(self):
        super().__init__()
        self.taps = []

    def hear(self, samples, learn=False):
        key, score = super().hear(samples, learn=learn)
        if key is None or not learn:
            return key, score
        v = sketch(samples)
        if key == len(self.taps):
            self.taps.append(v.astype(np.int16))
        else:
            # Different calls may put a peak one or several samples away.
            prior = self.taps[key]
            agreement = np.fft.irfft(np.fft.rfft(prior)*np.fft.rfft(v).conj())
            shift = int(agreement.argmax())
            if shift > SPAN//2:
                shift -= SPAN
            if abs(shift) < SPAN//4:
                aligned = np.roll(v, shift)
                if shift > 0:
                    aligned[:shift] = 0
                elif shift < 0:
                    aligned[shift:] = 0
                if abs(prior).max() > 16000:
                    prior[:] //= 2
                prior += aligned
        return key, score

    def recurring_signatures(self):
        for key, value in enumerate(self.taps):
            if self.counts[key] < 3:
                continue
            mask = np.abs(value) > .5*np.abs(value).max()
            if mask.sum() >= 32:
                yield key, np.where(mask, np.sign(value), 0).astype(np.float32)


class Scanner:
    """Compare a bounded history to all recurrent patterns on the incoming stream."""
    def __init__(self, bank, *, threshold=LIMIT):
        active = list(bank.recurring_signatures())
        self.keys = [k for k, _ in active]
        if active:
            x = np.stack([v for _, v in active])
            self.patterns = np.fft.rfft(x, n=NFFT).conj()
            self.masks = np.fft.rfft(np.abs(x), n=NFFT).conj()
            self.counts = np.sum(np.abs(x), axis=1, keepdims=True)
        self.threshold = threshold
        self.pending = bytearray()
        self.tail = np.zeros(SPAN+1, dtype=np.float32)
        self.samples = 0
        self.last = {}

    def frames(self, data, final=False):
        self.pending.extend(data)
        if final and len(self.pending)%2:
            raise ValueError("truncated PCM16")
        emitted = []
        while len(self.pending) >= BLOCK*2 or (final and self.pending):
            count = min(BLOCK, len(self.pending)//2)
            raw = np.frombuffer(self.pending, "<i2", count).astype(np.float32)/32768
            del self.pending[:count*2]
            self.samples += count
            if not self.keys:
                continue
            samples = np.concatenate((self.tail, raw))
            self.tail[:] = samples[-len(self.tail):]
            delta = emphasize(samples)
            numerator = np.fft.irfft(self.patterns * np.fft.rfft(delta, n=NFFT))[:, 1:count+1]
            energy = np.fft.irfft(self.masks * np.fft.rfft(delta**2, n=NFFT))[:, 1:count+1]
            scores = numerator / np.sqrt(self.counts*np.maximum(energy, self.counts*1e-7))
            emitted.append((self.samples*1000//RATE, scores.max(axis=1)))
        return emitted

    def feed(self, data, final=False):
        emitted = []
        for now, scores in self.frames(data, final):
            best = int(scores.argmax())
            key = self.keys[best]
            if scores[best] >= self.threshold and now - self.last.get(key, -2000) >= 1000:
                self.last[key] = now
                emitted.append((now, key, float(scores[best])))
        return emitted


def recognize(bank, pcm, threshold=LIMIT):
    scanner = Scanner(bank, threshold=threshold)
    for i in range(0, len(pcm), 8192):
        for t, key, _ in scanner.feed(pcm[i:i+8192], final=i+8192 >= len(pcm)):
            yield t, key
