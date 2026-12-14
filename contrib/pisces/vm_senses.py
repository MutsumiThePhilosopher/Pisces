"""Convert private QEMU video frames and output-only PCM to Pisces observations."""

from collections import deque
from functools import lru_cache
from io import BytesIO
from math import comb
from pathlib import Path
import wave

import numpy as np

from sound_memory import RATE, SoundMemory
from sound_stream import Detector, events
from visual_curiosity import VisualCuriosity


@lru_cache(maxsize=4096)
def overlap_tail(total, sounds, changes, hits):
    """Chance of at least this much overlap after shuffling the intervals."""
    return sum(comb(sounds, k) * comb(total-sounds, changes-k)
               for k in range(hits, min(sounds, changes)+1)) / comb(total, changes)


MAX_LAG = 6


class LocalOrientation:
    """Estimate which tiles change more often with a local sound than without it."""

    def __init__(self):
        self.history = deque(maxlen=32)
        self.span = 0

    def predict(self, key):
        """Compare timing hypotheses using only completed intervals."""
        if len(self.history) < 6:
            return None
        keys, masks = zip(*self.history)
        masks = np.stack(masks)
        best = None
        # The current cue predicts the current interval at lag zero.
        # A gap invalidates delayed pairs until contiguous samples return.
        for lag in range(min(MAX_LAG, self.span, len(keys)-6)+1):
            cue = keys[-lag] if lag else key
            if cue is None:
                continue
            start = max(0, len(keys)-self.span) if lag else 0
            same = np.asarray([v == cue for v in keys[start:len(keys)-lag]])
            count = int(same.sum())
            n = len(same)
            if min(count, n-count) < 3:
                continue
            aligned = masks[start+lag:]
            hits = aligned[same].sum(axis=0)
            changes = aligned.sum(axis=0)
            rate = hits/count
            lift = rate - (changes-hits)/(n-count)
            for y, x in zip(*np.nonzero((rate >= .65) & (lift >= .5))):
                p = overlap_tail(n, count, int(changes[y,x]), int(hits[y,x]))
                # Preserve the established fast path for perfect synchronous pairs.
                perfect_now = lag == 0 and lift[y,x] == 1
                if not perfect_now and p * (MAX_LAG+1) * lift.size > .05:
                    continue
                candidate = p, lag, int(y), int(x)
                if best is None or candidate < best:
                    best = candidate
        return best

    def observe(self, before, after, cues):
        if len(cues) > 1 or before.shape != after.shape:
            self.span = 0
            return None
        key = cues[0]["cluster"] if cues else None
        h, w = before.shape[:2]
        tile = 16
        # Score the prediction before allowing the new pixels to update the history.
        choice = self.predict(key)
        changed = np.max(np.abs(after.astype(np.int16)-before), axis=2) > 32
        if changed.mean() > .35:
            self.history.clear()
            self.span = 0
            return None
        counts = np.add.reduceat(changed, np.arange(0,h,tile), axis=0)
        mask = np.add.reduceat(counts, np.arange(0,w,tile), axis=1) >= 3
        self.history.append((key, mask))
        self.span = min(len(self.history), self.span+1)
        if choice is None:
            return None
        _, lag, row, col = choice
        x, y = col*tile, row*tile
        bounds = [x, y, min(w,x+tile), min(h,y+tile)]
        return dict(bounds=bounds, size=[w,h], lag=lag, changed=bool(mask[row,col]))


class GuestView:
    def __init__(self):
        self.frames = deque(maxlen=10)
        self.size = None
        self.previous_sample = None
        self.orientation = LocalOrientation()
        self.curiosity = VisualCuriosity()

    def sample(self, path, audio, wav, now):
        view = self.see(path)
        previous_offset = audio.offset
        partial = bool(audio.carry)
        cues = audio.poll(wav)
        view.update(audio=cues, sound_focus=None)
        gap = None if self.previous_sample is None else now-self.previous_sample
        self.previous_sample = now
        if len(self.frames) < 2 or gap is None or not 0 < gap <= 7:
            self.orientation.history.clear()
            self.orientation.span = 0
        elif not partial and not audio.carry and 0 < audio.offset - previous_offset < 640*500:
            view["sound_focus"] = self.orientation.observe(self.frames[-2], self.frames[-1], cues)
        else:
            self.orientation.span = 0
        return view

    def see(self, path):
        from PIL import Image
        from temporal_focus import motion_regions

        with Image.open(path) as screen:
            if screen.size != self.size:
                self.frames.clear()
                self.orientation = LocalOrientation()
                self.curiosity = VisualCuriosity()
                self.size = screen.size
            screen.thumbnail((384, 240))
            self.frames.append(np.asarray(screen.convert("RGB")))
        regions = motion_regions(list(self.frames))
        probe, check = self.curiosity.observe(self.frames[-1])
        return {"size": self.size, "frames": len(self.frames), "probe": probe, "check": check,
                "changes": [region["bounds"] for region in regions]}


def listen(path):
    with wave.open(str(Path(path)), "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, RATE, 2):
            raise ValueError("expected 16 kHz mono PCM16")
        length = source.getnframes()
        if length > 610 * RATE:
            raise ValueError("audio exceeds trial limit")
        audio = source.readframes(length)
        if len(audio) != length * 2:
            raise ValueError("truncated audio")
    return {"samples": length, "events": list(events(BytesIO(audio), SoundMemory(.94)))}


class GuestAudio:
    """Read completed blocks while QEMU still owns the unfinalized WAV header."""

    def __init__(self, references=None, *, adaptive=True):
        self.references = references
        self.offset = 44
        self.memory = SoundMemory(.94)
        self.detector = Detector(self.memory, references, adaptive=adaptive)

    @property
    def carry(self):
        return bool(self.detector.clip)

    def poll(self, path):
        # QEMU wav backend uses a fixed 44-byte PCM header until close.
        with Path(path).open("rb") as source:
            header = source.read(44)
            if len(header) != 44:
                return []
            if (header[:4] != b"RIFF" or header[36:40] != b"data"
                    or header[20:24] != b"\x01\x00\x01\x00"
                    or int.from_bytes(header[24:28], "little") != RATE or header[34:36] != b"\x10\x00"):
                raise ValueError("unexpected guest WAV format")
            source.seek(self.offset)
            chunk = source.read(640*500)
        chunk = chunk[:len(chunk)//640*640]
        if not chunk:
            return []
        self.offset += len(chunk)
        result = []
        for start in range(0, len(chunk), 640):
            event = self.detector.feed(chunk[start:start+640])
            if event is not None:
                result.append(event)
        return result
