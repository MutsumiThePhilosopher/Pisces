"""Learn recurring short spectral sequences and recognize them without a pause."""

import numpy as np

from sound_memory import RATE, SoundMemory

HOP = 64                         # 4 ms at 16 kHz
SIZE = 256
WIDTH = 120
STEPS = 48
BATCH = 20
MAX_CENTERS = 32
WINDOW = np.hanning(SIZE).astype(np.float32)
FREQ = np.abs(1 - .93*np.exp(-2j*np.pi*np.arange(1, WIDTH+1)/SIZE)).astype(np.float32)
LIMIT = .84


def features(samples):
    """Per-frame spectral shape with light pre-emphasis against slow variation."""
    windows = np.lib.stride_tricks.sliding_window_view(samples, SIZE)[::HOP]
    spectrum = np.abs(np.fft.rfft(windows*WINDOW))[:, 1:WIDTH+1].astype(np.float32)
    spectrum *= FREQ
    energy = np.sqrt(np.sum(spectrum**2, axis=1))
    spectrum -= spectrum.mean(axis=1, keepdims=True)
    norm = np.maximum(.01, np.sqrt(np.sum(spectrum**2, axis=1, keepdims=True)))
    return spectrum/norm, energy


def trace(samples):
    x, energy = features(np.asarray(samples, dtype=np.float32))
    # The peak supplies an approximate phase origin across repetitions. Give
    # weak frames little weight so simultaneous background speech can continue.
    offset = max(0, int(energy.argmax()) - 8)
    x, energy = x[offset:offset+STEPS], energy[offset:offset+STEPS]
    weight = np.where(energy > .12*energy.max(), energy, 0)
    result = np.zeros((STEPS, WIDTH), dtype=np.float32)
    result[:len(x)] = x*(weight/max(float(weight.sum()), .01))[:, None]
    return result


def normalize(template):
    return template / max(float(np.linalg.norm(template, axis=1).sum()), .0001)


class RecurrentMemory(SoundMemory):
    """Retain only spectral features. A single sound is ineligible for recognition."""
    def __init__(self):
        super().__init__(.94)
        self.templates = []

    def hear(self, samples, learn=False):
        # Limit collection without recycling an established sound identity.
        full = len(self.centers) >= MAX_CENTERS
        key, score = super().hear(samples, learn=learn and not full)
        if key is None or not learn:
            return key, score
        piece = trace(samples)
        if full:
            self.counts[key] += 1
        if key == len(self.templates):
            self.templates.append(piece)
        else:
            self.templates[key] = normalize(self.templates[key]*(self.counts[key]-1) + piece)
        return key, score

    def recurrent(self):
        return [(i, matrix) for i, matrix in enumerate(self.templates) if self.counts[i] >= 3]


class Recognizer:
    """Read a frozen feature bank, allowing calls at arbitrary PCM boundaries."""
    def __init__(self, bank, *, threshold=LIMIT):
        active = bank.recurrent()
        self.keys = [k for k, _ in active]
        self.projections = np.asarray([m.ravel() for _, m in active], dtype=np.float32)
        self.threshold = threshold
        self.last = {}
        self.tail = np.zeros((STEPS-1, WIDTH), dtype=np.float32)
        self.pending = bytearray()
        self.samples = 0

    def frames(self, data, final=False):
        self.pending.extend(data)
        if final and len(self.pending)%2:
            raise ValueError("truncated PCM16")
        emitted = []
        while len(self.pending) >= (SIZE+(BATCH-1)*HOP)*2 or (final and len(self.pending)>=SIZE*2):
            frames = min(BATCH, (len(self.pending)//2-SIZE)//HOP+1)
            need = SIZE+(frames-1)*HOP
            raw = np.frombuffer(self.pending, "<i2", need).astype(np.float32)/32768
            del self.pending[:frames*HOP*2]
            self.samples += frames*HOP
            if not self.keys:
                continue
            y = np.vstack((self.tail, features(raw)[0]))
            self.tail[:] = y[-(STEPS-1):]
            rows = np.lib.stride_tricks.sliding_window_view(y.ravel(), WIDTH*STEPS)[::WIDTH]
            scores = np.ascontiguousarray(rows) @ self.projections.T
            at = (self.samples+SIZE-HOP)*1000//RATE
            emitted.append((at, scores.max(axis=0)))
        if final:
            self.pending.clear()
        return emitted

    def feed(self, data, final=False):
        emitted = []
        for at, scores in self.frames(data, final):
            best = int(scores.argmax())
            key = self.keys[best]
            if scores[best] >= self.threshold and at - self.last.get(key, -2000) >= 1000:
                self.last[key] = at
                emitted.append((at, key, float(scores[best])))
        return emitted


def stream(bank, pcm, threshold=LIMIT):
    detector = Recognizer(bank, threshold=threshold)
    for i in range(0, len(pcm), 8192):
        for t, key, _ in detector.feed(pcm[i:i+8192], final=i+8192 >= len(pcm)):
            yield t, key
