"""Replay temporary desktop pixels and score against the separate OS records."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

import numpy as np


def observations(folder, trace):
    image = np.zeros(trace["shape"], dtype=np.uint8)
    for i, frame in enumerate(trace["frames"]):
        data = (folder/f"{i:04}.z").read_bytes()
        if sha256(data).hexdigest() != frame["sha256"]:
            raise ValueError(f"frame {i} changed")
        pixels = np.frombuffer(zlib.decompress(data), np.uint8).reshape(image.shape)
        image = image ^ pixels
        image.flags.writeable = False
        yield frame["t"], image


def activity(previous, current, rects):
    rows = set()
    for x, y, w, h in rects:
        vs = np.s_[max(y, 0):max(y+h, 0), max(x, 0):max(x+w, 0)]
        moved = np.max(np.abs(current[vs].astype(np.int16)-previous[vs]), axis=2) > 32
        ys, xs = np.where(moved)
        counts = Counter(zip((ys+max(y, 0))//32, (xs+max(x, 0))//32))
        rows.update(tuple(map(int, k)) for k, value in counts.items() if value >= 3)
    return rows


def reference(folder, trace):
    prior = None
    old_rects = []
    for i, (stamp, image) in enumerate(observations(folder, trace)):
        rects = trace["frames"][i]["rects"]
        active = ending = set()
        if prior is not None:
            active = activity(prior, image, rects)
            ending = activity(prior, image, old_rects)-active
        yield stamp, active, ending
        prior, old_rects = image, rects


def score(events, reference_rows, choices):
    if len(choices) != len(reference_rows):
        raise ValueError("incomplete run")
    remaining = {}
    for i, e in enumerate(events):
        until = min(e["ack"]+.8, events[i+1]["t"]) if i+1 < len(events) else e["ack"]+.8
        remaining[i] = {j: active for j, (stamp, active, _) in enumerate(reference_rows)
                        if e["ack"] <= stamp < until and active}
    total = Counter(e["kind"] for e in events)
    visible = Counter(events[i]["kind"] for i, value in remaining.items() if value)
    hits = Counter()
    other = Counter()
    delays = []
    mistakes = []
    for j, (choice, (stamp, active, ending)) in enumerate(zip(choices, reference_rows)):
        if choice is None:
            continue
        tile = tuple(choice)
        matches = [i for i, options in remaining.items() if tile in options.get(j, ())]
        if matches:
            i, = matches
            del remaining[i]
            hits[events[i]["kind"]] += 1
            delays.append(round(1000*(stamp-events[i]["t"])))
        else:
            cause = "disappearance" if tile in ending else "other_visible" if tile in active else "background"
            other[cause] += 1
            if len(mistakes) < 3:
                mistakes.append([j, choice, cause])
    minutes = (reference_rows[-1][0]-reference_rows[0][0])/60
    report = dict(requests=dict(total), observable=dict(visible), hits=dict(hits), all_hits=sum(hits.values()),
                  unmatched=dict(other), unmatched_per_minute=round(sum(other.values())/minutes, 2),
                  median_ms=round(float(np.median(delays))) if delays else None,
                  missed=list(remaining), early_errors=mistakes)
    return report


def replay(folder, models):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    decisions = {name: [] for name in models}
    questions = {name: Counter() for name in models}
    for stamp, image in observations(folder, trace):
        for name, model in models.items():
            row = model.observe(stamp, image)
            decisions[name].append(row.get("look"))
            if row.get("ask"):
                questions[name]["asked"] += 1
            if isinstance(row.get("checked"), list):
                questions[name].update(item[-1] for item in row["checked"])
    # No window metadata, notification IDs, signal names, schedules or scores
    # are supplied to any of the policies.
    referee = list(reference(folder, trace))
    return dict(source=sha256(raw).hexdigest(), frames=len(referee),
                inquiry={k: dict(v) for k, v in questions.items() if v},
                policies={k: score(trace["events"], referee, v) for k, v in decisions.items()})


if __name__ == "__main__":
    from persistent_focus import PersistentFocus
    print(json.dumps(replay(Path(sys.argv[1]), {"persistence": PersistentFocus()}), indent=2))
