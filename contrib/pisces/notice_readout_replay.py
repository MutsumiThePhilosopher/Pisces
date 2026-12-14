"""Score local OCR of one small broadcast per look. Only for the generated test desktop."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from notice_capture import stimuli
from notice_score import observations
from visual_attention import read_regions
from visual_readout import VisualReadout, aperture


def words(text):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.lower())


def collect(folder, trace):
    model = VisualReadout()
    outputs = {mode: [] for mode in ("center", "tracked", "shifted")}
    cache = {}
    for stamp, image in observations(folder, trace):
        choice = model.select(stamp, image, permitted=True)
        if choice is None:
            continue
        (cx, cy), (x, y) = choice
        height, width = image.shape[:2]
        points = dict(center=(cx, cy), tracked=(x, y),
                      shifted=((x+width//2)%width, (y+height//2)%height))
        for name, point in points.items():
            packet = aperture(image, point)
            key = sha256(packet.tobytes()).digest()
            if key not in cache:
                cache[key] = words(next(read_regions([{"pixels": packet}]))["text"])
            outputs[name].append((stamp, cache[key]))
    return outputs


def grade(trace, rows):
    events = trace["events"]
    trials = stimuli(trace["seed"], trace["rounds"], trace.get("corpus", "original"))
    completed, located = Counter(), Counter()
    missed = []
    for i, (ref, e) in enumerate(zip(trials, events, strict=True)):
        expected, _, kind, title, content = ref
        if expected != e["scheduled"] or kind != e["kind"]:
            raise ValueError("test stimulus mismatch")
        deadline = min(e["ack"]+.8, events[i+1]["t"]) if i+1 < len(events) else e["ack"]+.8
        candidates = [w for t, w in rows if e["ack"] <= t < deadline]
        if candidates:
            located[kind] += 1
        if words(title+" "+content) in candidates:
            completed[kind] += 1
        else:
            missed.append(i)
    return dict(requests=len(events), reads=len(rows), aligned=sum(located.values()),
                exact=sum(completed.values()), by_kind=dict(completed), missed=missed)


def run(folder):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    outputs = collect(folder, trace)
    outputs["muted"] = []
    return dict(trace=sha256(raw).hexdigest(), arms={k: grade(trace, v) for k, v in outputs.items()})


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
