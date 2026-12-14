"""Bounded private X11/PulseAudio sampling. Emit no frame, text or waveform."""
import argparse
from collections import deque
import json
import os
import select
import struct
import subprocess
import time

import numpy as np

from persistent_focus import PersistentFocus
from sound_memory import SoundMemory
from sound_stream import Detector
from vm_senses import LocalOrientation


def pixels(raw):
    """Read the little-endian true-color ZPixmap layout used by the private X server."""
    h = struct.unpack_from(">25I", raw)
    w, height, bits, stride = h[4], h[5], h[11], h[12]
    offset = h[0] + 12*h[19]
    if (h[1:3] != (7, 2) or h[6:8] != (0, 0) or bits not in (24, 32)
            or h[14:17] != (0xff0000, 0xff00, 0xff) or h[0] < 100 or not w or not height
            or stride < w*(bits//8) or len(raw) != offset+height*stride):
        raise ValueError("unsupported XWD frame")
    data = np.ndarray((height, w, 3), dtype=np.uint8, buffer=raw, offset=offset,
                      strides=(stride, bits//8, 1))
    return data[:, :, ::-1]


def capture():
    raw = subprocess.check_output(["xwd", "-root", "-silent"], timeout=2)
    return pixels(raw)


class Observer:
    """Buffer reduced frames until a clip's acoustic identity is available."""
    def __init__(self):
        self.detector = Detector(SoundMemory(.94), adaptive=True)
        self.orientation = LocalOrientation()
        self.frames = deque()
        self.events = deque()
        self.onset = None
        self.previous = None

    def feed(self, block, timestamp):
        if len(block) != 640:
            raise ValueError("expected 20ms PCM16")
        cue = self.detector.feed(block)
        if self.onset is None and self.detector.clip:
            self.onset = timestamp
        if cue is not None:
            self.events.append((self.onset, cue["cluster"]))
        if not self.detector.clip:
            self.onset = None

    def see(self, timestamp, image):
        self.frames.append((timestamp, image))
        return self.flush()

    def flush(self):
        while self.frames and (self.onset is None or self.frames[0][0] < self.onset):
            end, frame = self.frames.popleft()
            cues = []
            while self.events and self.events[0][0] <= end:
                cues.append(dict(cluster=self.events.popleft()[1]))
            prior, self.previous = self.previous, (end, frame)
            if prior is None or prior[1].shape != frame.shape or not 0 < end-prior[0] < 1:
                self.orientation = LocalOrientation()
                continue
            focus = self.orientation.observe(prior[1], frame, cues)
            delta = np.abs(frame.astype(np.int16) - prior[1]).max(axis=2) > 32
            h, w = delta.shape
            grouped = np.add.reduceat(delta, np.arange(0, h, 16), axis=0)
            cells = np.argwhere(np.add.reduceat(grouped, np.arange(0, w, 16), axis=1) >= 3)
            yield dict(t=round(end, 3), clusters=[c["cluster"] for c in cues],
                       tiles=cells.tolist() if len(cells) <= 24 else None,
                       changed=int(delta.sum()), focus=focus)


def visual_policy(review=False):
    if review:
        from revisit_focus import RevisitFocus
        return RevisitFocus()
    return PersistentFocus()


def run(seconds, review=False):
    if not 1 <= seconds <= 120:
        raise ValueError("expected 1–120 seconds")
    observer = Observer()
    visual = visual_policy(review)
    cmd = ["parec", "-d", "pisces.monitor", "--raw", "--rate=16000",
           "--format=s16le", "--channels=1", "--latency-msec=40"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0) as process:
        try:
            start = time.monotonic()
            due = 0
            pending = b""
            samples = 0
            while (now := time.monotonic()-start) < seconds:
                if now >= due:
                    image = capture()
                    stamp = time.monotonic()-start
                    due = stamp+.32
                else:
                    image = None
                    select.select([process.stdout], [], [], min(.05, due-now))
                while select.select([process.stdout], [], [], 0)[0]:
                    raw = os.read(process.stdout.fileno(), 16384)
                    if not raw:
                        raise RuntimeError("monitor disconnected")
                    pending += raw
                complete = len(pending)//640*640
                end = time.monotonic()-start
                for pos in range(0, complete, 640):
                    observer.feed(pending[pos:pos+640], end-(complete-pos-640)/32000)
                    samples += 320
                pending = pending[complete:]
                if image is not None:
                    attention = visual.observe(stamp, image)
                    if attention:
                        print(json.dumps(dict(t=round(stamp, 3), visual=attention)), flush=True)
                    for row in observer.see(stamp, image[::4, ::4].copy()):
                        print(json.dumps(row), flush=True)
            print(json.dumps(dict(samples=samples, unfinished_frames=len(observer.frames),
                                  incomplete_clip=observer.onset is not None)), flush=True)
        finally:
            process.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", type=int)
    parser.add_argument("--review", action="store_true",
                        help="test local co-movement hypotheses on idle visual frames")
    args = parser.parse_args()
    run(args.seconds, review=args.review)
