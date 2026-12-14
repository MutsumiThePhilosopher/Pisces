"""Online short-event learning. PCM stdin or an explicitly selected output monitor."""

import argparse
from collections import deque
import json
import re
import subprocess
import sys

import numpy as np

from sound_memory import RATE, SoundMemory


class Detector:
    """Keep framing and the local noise estimate across PCM polling boundaries."""

    def __init__(self, memory, references=None, *, adaptive=False):
        self.memory = memory
        self.references = references
        self.adaptive = adaptive
        self.levels = deque(maxlen=100)
        self.history = deque(maxlen=15)
        self.clip = []
        self.quiet = self.block = 0

    def feed(self, raw):
        if not raw or len(raw) > 640 or len(raw) % 2:
            raise ValueError("expected up to 20 ms of PCM16")
        frame = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
        self.block += 1
        level = float(np.sqrt(np.mean(frame**2)))
        threshold = .004
        if self.adaptive:
            # A low percentile tolerates short foreground bursts. Keep updating
            # even while active so a sustained change can become the new floor.
            self.levels.append(level)
            if len(self.levels) >= 15:
                threshold = max(threshold, 2 * sorted(self.levels)[len(self.levels)//5])
        active = level > threshold
        if not self.clip and not active:
            self.history.append(frame)
            return None
        if not self.clip:
            self.clip = list(self.history)
            self.history.clear()
        self.clip.append(frame)
        self.quiet = 0 if active else self.quiet + 1
        if self.quiet < 15 and len(self.clip) < 120:
            return None
        samples = np.concatenate(self.clip)
        self.clip.clear()
        self.quiet = 0
        index, score = self.memory.hear(samples, learn=True)
        if index is None:
            return None
        event = dict(end_ms=20*self.block, cluster=index, similarity=round(score, 5),
                     observations=self.memory.counts[index])
        if self.references is not None:
            event["reference"], _ = self.references.hear(samples)
        return event


def events(stream, memory, references=None, *, adaptive=False):
    detector = Detector(memory, references, adaptive=adaptive)
    raw = b""
    while True:
        chunk = stream.read(640-len(raw))
        raw += chunk
        if not raw:
            return
        if chunk and len(raw) < 640:
            continue
        event = detector.feed(raw)
        raw = b""
        if event is not None:
            yield event


def monitor_command(source, seconds):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*\.monitor", source):
        raise ValueError("only a named PulseAudio output monitor is accepted")
    if not 1 <= seconds <= 60:
        raise ValueError("duration must be 1..60 seconds")
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "pulse", "-i", source,
            "-t", str(seconds), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]


def listen(stream, *, adaptive=False):
    memory = SoundMemory(.94)
    for event in events(stream, memory, adaptive=adaptive):
        print(json.dumps(event), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--monitor")
    parser.add_argument("--seconds", type=int, default=15)
    args = parser.parse_args()
    if args.monitor:
        command = monitor_command(args.monitor, args.seconds)
        try:
            sinks = json.loads(subprocess.check_output(
                ["pactl", "--format=json", "list", "sinks"], timeout=5))
        except (OSError, ValueError, subprocess.SubprocessError):
            raise SystemExit("cannot verify output monitor")
        if not any(sink.get("monitor_source") == args.monitor for sink in sinks):
            raise SystemExit("not a verified output monitor")
        with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
            try:
                listen(child.stdout, adaptive=args.adaptive)
                if child.wait(timeout=5):
                    raise SystemExit("output monitor unavailable")
            finally:
                if child.poll() is None:
                    child.terminate()
    else:
        listen(sys.stdin.buffer, adaptive=args.adaptive)
