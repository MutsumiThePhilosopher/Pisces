"""Inspect scheduled test misses with privileged rectangles, only after scoring."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from notice_capture import stimuli
from notice_readout_replay import words
from notice_score import observations, activity
from revisit_focus import RevisitFocus
from visual_shape import crop
from visual_attention import read_regions


def diagnose(folder):
    raw = (folder/"trace.json").read_bytes()
    trace = json.loads(raw)
    results = json.loads(folder.with_name(folder.name+"-shape.json").read_text())
    if sha256(raw).hexdigest() != results["source"]:
        raise ValueError("wrong session")
    events = trace["events"]
    trials = list(stimuli(trace["seed"], trace["rounds"], trace["corpus"]))
    misses = results["policies"]["variable"]["missed"]
    model = RevisitFocus()
    cases = {i: dict(kind=events[i]["kind"], request=i, title=trials[i][3],
                     body=trials[i][4], readings=[]) for i in misses}

    def read(patch):
        return next(read_regions([{"pixels": patch}], language=results["reader"]))["text"]

    for j, (stamp, image) in enumerate(observations(folder, trace)):
        before = model.previous
        chosen = model.observe(stamp, image).get("look")
        if chosen is None:
            continue
        for i in misses:
            if stamp < events[i]["ack"] or stamp >= events[i]["ack"]+.8:
                continue
            if i+1 < len(events) and stamp >= events[i+1]["t"]:
                continue
            # Check if the selected cell really contained the new pixels.
            for rect in trace["frames"][j]["rects"]:
                if tuple(chosen) not in activity(before, image, [rect]):
                    continue
                x, y, w, h = rect
                patch = crop(image, before, model, tuple(chosen))
                actual = read(patch)
                full = read(image[y:y+h, x:x+w])
                target = words(trials[i][3]+" "+trials[i][4])
                cases[i]["readings"].append(dict(when=j, shape=list(patch.shape[:2]),
                    full_shape=[h,w], recognized=actual, full_window=full,
                    recovered_by_full_window=words(full) == target))
    for case in cases.values():
        case["finding"] = "not_localized" if not case["readings"] else (
            "full_window_helped" if any(r["recovered_by_full_window"] for r in case["readings"])
            else "unresolved_even_in_full_window")
    return list(cases.values())


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1])), ensure_ascii=False, indent=2))
