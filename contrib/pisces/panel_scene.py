"""Record public playback, private test applications and real Xfce attention flashes."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import time
import zlib

import numpy as np
from PIL import ImageGrab

from audio_room import close, room, SINK, RAW
from panel_lab import desktop, launch, urgency
from playback_trial import monitor
from sound_replay import ROOT

TILES = ("message-new-instant", "complete")
TITLES = {"en": ("Inbox", "Calendar"), "zh": ("收件箱", "日历")}


def schedule(seed, swap):
    rng = random.Random(seed)
    clock = 3.
    first = [(k, "pair") for k in (0, 1) for _ in range(6)] + [(2, "elsewhere")]*2
    test = [(k, "pair") for k in (0, 1) for _ in range(5)]
    test += [(k, kind) for k in (0, 1) for kind in ("sound", "silent")] + [(2, "elsewhere")]*2
    for phase, items in (("practice", first), ("probe", test)):
        rng.shuffle(items)
        if phase == "probe":
            yield dict(at=clock, kind="speech")
            clock += 10.
        for k, kind in items:
            cue = "camera-shutter" if k == 2 else TILES[k^swap]
            yield dict(at=round(clock, 3), phase=phase, kind=kind, channel=k,
                       clip=None if kind=="silent" else cue, light=k if kind in ("pair", "silent") else None,
                       gain=round(rng.uniform(.57, .95), 4), duration=round(rng.uniform(1.8, 2.5), 3))
            clock += rng.uniform(4.2, 5.4)


class MonitorOnly:
    def accept(self, block):
        pass


def grab():
    return np.asarray(ImageGrab.grab(xdisplay=os.environ["DISPLAY"]))


def longest(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return max(zip(changes[::2], changes[1::2]), key=lambda r: r[1]-r[0])


def referee(apps):
    """Derive the actual flashed areas outside of the observer's recording."""
    boxes = []
    for k in (0, 1):
        baseline = grab().astype(np.int16)
        urgency(apps, k, True)
        tries = []
        for _ in range(8):
            time.sleep(.115)
            diff = np.abs(grab()-baseline).max(axis=2)>24
            if diff.any():
                tries.append(diff)
        urgency(apps, k, False)
        time.sleep(.7)
        votes = np.stack(tries).sum(0) >= 3
        y0, y1 = longest(votes.sum(axis=1) >= 60)
        x0, x1 = longest(votes[y0:y1].sum(axis=0) >= 6)
        if y1-y0 < 16 or x1-x0 < 80:
            raise RuntimeError("insufficient calibration flash")
        boxes.append(list(map(int, (x0,y0,x1,y1))))
    if boxes[0] == boxes[1]:
        raise RuntimeError("calibration did not distinguish clients")
    return boxes


@contextmanager
def sounds(env, book):
    live = []
    def start(job):
        if job["kind"] == "speech":
            with book.open("rb") as source:
                proc = sp.Popen(["pacat", "--playback", "--device="+SINK, *RAW], env=env, stdin=source)
        else:
            volume = round(65536*job["gain"]**(1/3))
            proc = sp.Popen(["paplay", "--device="+SINK, "--volume="+str(volume),
                             "--latency-msec=40", str(ROOT/(job["clip"]+".oga"))], env=env)
        live.append((job["kind"], proc))
    try:
        yield start
        for kind, proc in live:
            if kind == "speech" and proc.poll() is not None:
                raise RuntimeError("book ended early")
            if kind != "speech" and proc.wait(timeout=4) != 0:
                raise RuntimeError("desktop playback failed")
    finally:
        for _, proc in live:
            close(proc)


def record(options):
    dest = options.dest
    dest.mkdir(mode=0o700)
    jobs = list(schedule(options.seed, int(options.swap)))
    names = options.names or TITLES[options.lang]
    if options.reverse:
        names = names[::-1]
    with desktop(names, writing=True, seed=options.seed, lang=options.lang) as apps, room(options.usr) as (env, devices):
        calibration = referee(apps)
        print("examiner", calibration, flush=True)
        previous, stamp = 0, 0
        frames, prompts = [], []
        end = jobs[-1]["at"] + 9.
        active = None
        with monitor(env, MonitorOnly()) as tape, sounds(env, options.book) as start:
            origin = tape.elapsed
            tick = origin
            while (elapsed := (tape.elapsed-origin)/1000) < end:
                if tape.error or time.monotonic_ns() > tape.start+(end+10)*1_000_000_000:
                    raise RuntimeError("interrupted playback")
                if active and elapsed >= active[0]:
                    urgency(apps, active[1], False)
                    active = None
                if jobs and jobs[0]["at"] <= elapsed:
                    job = jobs.pop(0)
                    job["requested"] = tape.elapsed
                    if job.get("clip") or job["kind"] == "speech":
                        start(job)
                    if job.get("light") is not None:
                        urgency(apps, job["light"], True)
                        active = elapsed+job["duration"], job["light"]
                    prompts.append(job)
                if tape.elapsed >= tick:
                    current = grab()
                    stamp = tape.elapsed
                    digest = zlib.compress(np.bitwise_xor(current, previous).tobytes(), 1)
                    (dest/f"{len(frames):04}.z").write_bytes(digest)
                    frames.append([stamp, hashlib.sha256(digest).hexdigest()])
                    previous = current
                    tick += 180
                else:
                    time.sleep(.009)
        with (dest/"output.pcm").open("xb") as f:
            f.write(tape.data)
        data = dict(audio=tape.report(), devices=devices, shape=previous.shape, frames=frames,
                    book=hashlib.sha256(options.book.read_bytes()).hexdigest(),
                    examiner=dict(boxes=calibration, prompts=prompts, titles=names, seed=options.seed,
                                  language=options.lang, swap=options.swap, reverse=options.reverse))
        (dest/"trace.json").write_text(json.dumps(data))
        print(len(frames), "frames", len(prompts), "requests", data["audio"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("usr", type=Path)
    parser.add_argument("book", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--names", nargs=2)
    parser.add_argument("--lang", choices=TITLES, default="en")
    for option in ("bottom", "light", "swap", "reverse", "child"):
        parser.add_argument("--"+option, action="store_true")
    args = parser.parse_args()
    if args.child:
        record(args)
    else:
        launch(Path(__file__).resolve(), sys.argv[1:], bottom=args.bottom, dark=not args.light)
