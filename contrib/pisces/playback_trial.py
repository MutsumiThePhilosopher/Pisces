"""Real, isolated two-stream desktop playback. Recorder receives only private output PCM."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess as sp
import threading
import time

from acoustic_pair import Paired
from acoustic_signature import SignatureMemory
from audio_room import close, room, SINK, MONITOR, RAW
from overlap_scene import A, B, NOVEL, SPEC, RATE, assignment, learn, score, speech, wire, existing
from sound_replay import ROOT
from sound_stream import Detector


class Hearing:
    """No file names, player times, source identities, or choices enter the listener."""
    def __init__(self, learned=None):
        self.rows = []
        self.training = learned is None
        if self.training:
            self.bank = SignatureMemory()
            self.detector = Detector(self.bank, adaptive=True)
        else:
            self.detector = Paired(learned)

    def accept(self, block):
        if self.training:
            row = self.detector.feed(block)
            if row:
                self.rows.append((row["end_ms"], row["cluster"]))
        else:
            self.rows.extend((t, key) for t, key, _ in self.detector.feed(block))


class Tape:
    """Capture only our generated public playback. Save samples only in an explicit trial folder."""
    def __init__(self, listener, source):
        self.listener = listener
        self.source = source
        self.ready = threading.Event()
        self.data = bytearray()
        self.error = None
        self.start = None
        self.cpu_ns = 0
        self.delays = []

    @property
    def elapsed(self):
        return len(self.data)//(2*RATE//1000)

    def read(self):
        try:
            while len(block := self.source.read(640)) == 640:
                now = time.monotonic_ns()
                if self.start is None:
                    self.start = now-20_000_000
                self.data.extend(block)
                mark = time.thread_time_ns()
                self.listener.accept(block)
                self.cpu_ns += time.thread_time_ns()-mark
                self.delays.append((time.monotonic_ns()-self.start)//1_000_000-self.elapsed)
                if self.elapsed >= 700:
                    self.ready.set()
        except Exception as e:
            self.error = e
            self.ready.set()

    def report(self):
        if self.error:
            raise self.error
        span = (max(self.delays)-min(self.delays)) if self.delays else 0
        return dict(ms=self.elapsed, sha256=sha256(self.data).hexdigest(), live_cpu_ms=self.cpu_ns//1_000_000,
                    clock_span_ms=span)


@contextmanager
def monitor(env, listener):
    proc = sp.Popen(["parec", "--device="+MONITOR, *RAW], env=env, stdout=sp.PIPE)
    tape = Tape(listener, proc.stdout)
    thread = threading.Thread(target=tape.read, daemon=True)
    thread.start()
    try:
        if not tape.ready.wait(8) or tape.error:
            raise RuntimeError("no output from private monitor") from tape.error
        yield tape
        if proc.poll() is not None:
            raise RuntimeError("monitor stopped")
    finally:
        close(proc)
        thread.join(4)
        proc.stdout.close()
    if thread.is_alive():
        raise RuntimeError("monitor did not close")


def prompts(env, tape, items, rng, interval):
    log = []
    for name, gain in items:
        path = ROOT/(name+".oga")
        # PulseAudio's integer volume is cubic relative to linear PCM amplitude.
        volume = round(65536*gain**(1/3))
        command = ["paplay", "--device="+SINK, "--volume="+str(volume), "--latency-msec=40", str(path)]
        delay = rng.uniform(*interval)
        start = tape.elapsed
        sp.run(command, env=env, timeout=5, check=True)
        end = tape.elapsed
        log.append((start, name, gain, end-start))
        time.sleep(max(.7, delay-(end-start)/1000))
        if tape.error:
            raise tape.error
    return log


def trial(usr, root, dest, chapter, seed, quick=False):
    rng = random.Random(seed)
    sounds = list(A+B) if not quick else [A[0]]
    train = [(name, rng.uniform(.5, .95)) for name in sounds for _ in range(5)]
    probes = [(name, gain) for name in sounds for gain in (.30, .55, .90)] + [(n, .72) for n in NOVEL]
    if quick:
        probes = probes[:2]
    rng.shuffle(train)
    rng.shuffle(probes)
    voice = wire(speech(root, chapter))
    dest.mkdir(mode=0o700)
    with room(usr) as (env, config):
        enrollment = Hearing()
        with monitor(env, enrollment) as practice:
            original = prompts(env, practice, train, rng, (2.05, 2.55))
            time.sleep(1)
        info = practice.report()
        print("practice", info["ms"], len(enrollment.rows), flush=True)
        with (dest/"practice.pcm").open("xb") as f:
            f.write(practice.data)
        bank = enrollment.bank
        playback = Hearing(bank)
        with monitor(env, playback) as test:
            async_player = sp.Popen(["pacat", "--playback", "--device="+SINK, *RAW],
                                    env=env, stdin=sp.PIPE)
            def play():
                try:
                    async_player.stdin.write(voice)
                    async_player.stdin.close()
                except BrokenPipeError:
                    pass
            thread = threading.Thread(target=play, daemon=True)
            thread.start()
            try:
                time.sleep(2 if quick else 20)
                schedule = prompts(env, test, probes, rng, (3.7, 6.3))
                time.sleep(2 if quick else 20)
                if async_player.poll() is not None or not thread.is_alive():
                    raise RuntimeError("book playback ended early")
            finally:
                close(async_player)
                thread.join(3)
                async_player.stdin.close()
        info2 = test.report()
        with (dest/"probe.pcm").open("xb") as f:
            f.write(test.data)
    record = dict(chapter=chapter, seed=seed, quick=quick, config=config, practice=info, test=info2,
                  practice_events=original, probe_events=schedule,
                  learned=enrollment.rows, live=playback.rows)
    with (dest/"session.json").open("x") as f:
        json.dump(record, f, indent=2)
    return record


def grade(folder):
    record = json.loads((folder/"session.json").read_bytes())
    raw, sample = (folder/"practice.pcm").read_bytes(), (folder/"probe.pcm").read_bytes()
    if (sha256(raw).hexdigest() != record["practice"]["sha256"]
            or sha256(sample).hexdigest() != record["test"]["sha256"]):
        raise ValueError("audio digest changed")
    memory = SignatureMemory()
    votes = learn(memory, raw)
    if [list(row) for row in votes] != record["learned"]:
        raise ValueError("enrollment replay changed")
    mapping, support = assignment(votes, [item[:2] for item in record["practice_events"]])
    cached = Hearing(memory)
    for i in range(0, len(sample), 640):
        cached.accept(sample[i:i+640])
    if [list(row) for row in cached.rows] != record["live"]:
        raise ValueError("decisions differ from live")
    known = set(x[1] for x in record["practice_events"])
    intervals = [(t, name, gain, None) for t, name, gain, _ in record["probe_events"]]
    def outcome(rows):
        return score(rows, intervals, mapping, known, len(sample)/(2*RATE*60))
    # The baseline needs a frozen reference and a separate segmentation memory.
    return dict(session=record, enrollment=support, stream=outcome(cached.rows),
                original=outcome(list(existing(memory, sample))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--usr", type=Path)
    parser.add_argument("--root", type=Path)
    extra = json.loads((Path(__file__).parent/"playback_voices.json").read_bytes())["speakers"]
    parser.add_argument("--chapter", choices=SPEC["development"]+SPEC["holdout"]+extra)
    parser.add_argument("--seed", type=int, default=942171)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.grade:
        print(json.dumps(grade(args.folder), indent=2))
    else:
        trial(args.usr, args.root, args.folder, args.chapter, args.seed, args.quick)
