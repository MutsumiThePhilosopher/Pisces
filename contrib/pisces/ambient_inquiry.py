"""Bounded follow-up to acoustic transfer gaps using installed FFmpeg manuals."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from ambient_replay import fixture, score
from sound_memory import RATE, SoundMemory
from sound_stream import events
from sound_transfer import unpack

SOURCE = Path(__file__).with_name("evidence")/"ambient-validation.json"
# Only these two scalar controls may cross from discovery into a local experiment.
CONTROLS = {"afftdn": ("noise_floor", "noise floor"), "afwtdn": ("sigma", "noise sigma")}
LEVELS = (0., .006, .015)


def gap(data, cost):
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("invalid research cost")
    correct = {x: data[str(x)]["adaptive"]["counts"].get("correct", 0) for x in LEVELS}
    worst = min(LEVELS[1:], key=correct.get)
    lost = correct[0.] - correct[worst]
    if lost <= cost:
        return None
    return dict(level=worst, lost=lost, cost=cost,
                question="Can noise reduction restore familiar sounds without extra false matches?")


def ffmpeg(*args, pcm=b""):
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", *args],
                          input=pcm, capture_output=True, timeout=25, check=True).stdout


def discover():
    index = ffmpeg("-filters")
    candidates = {}
    for line in index.decode().splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        _, name, kind, text = parts
        if kind == "A->A" and re.search(r"denoise|reduce .*noise", text, re.I):
            candidates[name] = text.strip()
    sources = {}
    for name in sorted(candidates.keys() & CONTROLS.keys()):
        manual = ffmpeg("-h", "filter="+name)
        control, phrase = CONTROLS[name]
        for line in manual.decode().splitlines():
            if line.split()[:1] == [control] and phrase in line.lower():
                sources[name] = dict(digest=sha256(manual).hexdigest(), excerpt=line.strip())
                break
    return dict(index=sha256(index).hexdigest(), candidates=candidates, sources=sources)


def transform(name, pcm):
    if name not in CONTROLS:
        raise ValueError("unsupported filter")
    # Only the first second, before any test cues, estimates the stationary floor.
    rms = float(np.std(np.frombuffer(pcm[:2*RATE], dtype="<i2")) / 32768)
    value = max(-80., min(-20., 20*math.log10(max(rms, .0001)))) if name == "afftdn" else rms
    option = f"{name}={CONTROLS[name][0]}={value:.6f}"
    audio = ffmpeg("-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
                   "-i", "pipe:0", "-filter_threads", "1", "-af", option, "-f", "s16le",
                   "pipe:1", pcm=pcm)
    if abs(len(audio)-len(pcm)) > RATE:
        raise ValueError("unexpected duration")
    return audio, option


def compare(seed, level, names):
    bank, pcm, windows = fixture(seed, level)
    trials = {}
    for name in ["raw", *names]:
        audio, option = (pcm, None) if name == "raw" else transform(name, pcm)
        refs = unpack(bank, sha256(bank).hexdigest())
        rows = list(events(BytesIO(audio), SoundMemory(.94), refs, adaptive=True))
        result = score(rows, windows)
        counts = result["counts"]
        errors = sum(counts.get(k, 0) for k in ("wrong", "false_match", "noise_event", "multiple"))
        errors += len(result["outside"])
        trials[name] = dict(correct=counts.get("correct", 0), errors=errors, option=option,
                            digest=sha256(audio).hexdigest(), **result)
    return trials


def safe(trials, name):
    return (trials[name]["errors"] <= trials["raw"]["errors"]
            and trials[name]["correct"] >= trials["raw"]["correct"]
            and trials[name]["counts"].get("novel", 0) >= trials["raw"]["counts"].get("novel", 0))


def investigate(data, cost=3):
    topic = gap(data, cost)
    if topic is None:
        return dict(status="stop", reason="insufficient gap")
    docs = discover()
    report = dict(topic=topic, docs=docs, status="unresolved")
    if not docs["sources"]:
        return report
    level = topic["level"]
    trial = compare(7419, level, docs["sources"])
    report["pilot"] = trial
    eligible = [n for n in docs["sources"] if safe(trial, n)
                and trial[n]["correct"] > trial["raw"]["correct"]]
    if not eligible:
        return report
    winner = max(eligible, key=lambda n: trial[n]["correct"])
    report["candidate"] = winner
    checks = {str(x): compare(9217, x, [winner]) for x in LEVELS}
    report["validation"] = checks
    target = checks[str(level)]
    if all(safe(t, winner) for t in checks.values()) and (
            target[winner]["correct"] > target["raw"]["correct"]):
        report["status"] = "supported_on_fixture"
    return report


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    print(json.dumps(dict(source=sha256(raw).hexdigest(), **investigate(json.loads(raw))), indent=2))
