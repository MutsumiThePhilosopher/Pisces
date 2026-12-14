"""Measure the two available reads of each visual selection on a generated desktop.

The scoring file is separate from training. Model inputs contain neither
text nor time schedules, location, program, event, renderer, or language IDs.
"""
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from notice_capture import stimuli
from notice_readout_replay import grade, words
from notice_score import observations
from resident_reader import Reader
from visual_shape import ShapedReadout


def visual_sample(pixels, gap):
    """Measure texture before a read. No device- or renderer-specific features."""
    image = Image.fromarray(pixels).convert("L")
    width, height = image.size
    grey = np.asarray(image, np.float32)/255
    values = [math.log1p(width), math.log1p(height), math.log1p(gap),
              grey.mean(), grey.std(), np.mean(grey < .1), np.mean(grey > .9)]
    for axis in (0, 1):
        edges = np.abs(np.diff(grey, axis=axis))
        values.extend([edges.mean(), edges.std(), np.mean(edges > .18)])
    low = image.resize((8, 4), Image.Resampling.BILINEAR)
    return [round(float(v), 5) for v in [*values, *(np.asarray(low).ravel()/255)]]


def readout(reader, patch, scale):
    start = time.process_time_ns()
    text, confidence = reader.read(patch, scale=scale)
    elapsed = (time.process_time_ns()-start)//1000
    count = sum(c.isalnum() for c in text)
    # A local proxy for what this read yielded, observable without an answer key.
    return dict(quality=round(min(1, count/10)*confidence/100, 4), cpu_us=elapsed), words(text)


def referee(trace, timestamps, answers):
    events = trace["events"]
    trials = stimuli(trace["seed"], trace["rounds"], trace.get("corpus", "original"))
    hits = [[None, None] for _ in timestamps]
    for i, ((_, _, _, title, body), event) in enumerate(zip(trials, events, strict=True)):
        until = min(event["ack"]+.8, events[i+1]["t"]) if i+1<len(events) else event["ack"]+.8
        expected = words(title+" "+body)
        for j, stamp in enumerate(timestamps):
            if event["ack"] <= stamp < until:
                for k in (0, 1):
                    if expected == answers[j][k]:
                        hits[j][k] = i
    for k in (0, 1):
        actual = {h[k] for h in hits if h[k] is not None}
        check = grade(trace, [(s, a[k]) for s, a in zip(timestamps, answers, strict=True)])
        if actual != set(range(len(events)))-set(check["missed"]):
            raise ValueError("referee mismatch")
    return dict(total=len(events), hits=hits, kinds=[event["kind"] for event in events])


def run(folder):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    lang = "chi_sim" if trace.get("corpus") == "zh" else "eng"
    focus = ShapedReadout()
    rows, answers, timestamps = [], [], []
    feature_us = 0
    with closing(Reader(lang)) as model:
        warmup = time.process_time_ns()
        model.read(np.full((44, 180, 3), 255, np.uint8))
        warmup = (time.process_time_ns()-warmup)//1000
        for stamp, image in observations(folder, trace):
            patch = focus.read(stamp, image, lambda: True, lambda x: x)
            if patch is None:
                continue
            gap = stamp-timestamps[-1] if timestamps else 0.
            start = time.process_time_ns()
            features = visual_sample(patch, gap)
            feature_us += (time.process_time_ns()-start)//1000
            # Rotate the first read between the two modes.
            order = (1, 2) if len(rows)%2 == 0 else (2, 1)
            results = {s: readout(model, patch, s) for s in order}
            timestamps.append(stamp)
            rows.append(dict(dt=round(gap, 6), x=features,
                             outcomes=[results[s][0] for s in (1, 2)]))
            answers.append([results[s][1] for s in (1, 2)])
    samples = dict(source=sha256(raw).hexdigest(), warmup_us=warmup, feature_us=feature_us, rows=rows)
    return samples, referee(trace, timestamps, answers)


def store(folder, dest):
    series, labels = run(folder)
    payload = json.dumps(series, separators=(",", ":")).encode()
    labels["measured"] = sha256(payload).hexdigest()
    with (dest/(folder.name+".json")).open("xb") as stream:
        stream.write(payload)
    with (dest/(folder.name+".score")).open("x") as stream:
        json.dump(labels, stream)
    print(folder.name, len(series["rows"]), "selections", flush=True)


if __name__ == "__main__":
    store(Path(sys.argv[1]), Path(sys.argv[2]))
