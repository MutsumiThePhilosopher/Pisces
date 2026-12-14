"""Compare predictions to actual Xfce flash areas without passing labels to the listener."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def inside(box, target):
    x0, y0, x1, y1 = box
    a, b, c, d = target
    return a <= (x0+x1)/2 < c and b <= (y0+y1)/2 < d


def words(text):
    return "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", text.casefold()))


def grade(folder, responses):
    raw = (folder/"trace.json").read_bytes()
    if responses["source"] != sha256(raw).hexdigest():
        raise ValueError("playback and response differ")
    truth = json.loads(raw)["examiner"]
    prompts = [item for item in truth["prompts"] if item.get("phase")=="probe"]
    decisions = [row for row in responses["decisions"]
                 if row["at"] >= next(item["requested"] for item in truth["prompts"] if item["kind"]=="speech")]
    result = {}
    arms = ["expected", "corroborated", "swapped", "change"]
    if decisions and "unprocessed" in decisions[0]["variants"]:
        arms.append("unprocessed")
    for name in [*arms, "change_at_check"]:
        def selected(row):
            variants = row["variants"]
            if name == "change_at_check":
                return variants["change"] if variants["corroborated"] else None
            return variants[name]

        reads = [(row["decided"], selected(row)) for row in decisions if selected(row)]
        metrics = Counter()
        cases = []
        used = set()
        for event in prompts:
            start, kind = event["requested"], event["kind"]
            matches = [(i, t-start, obs) for i, (t, obs) in enumerate(reads)
                       if start < t <= start+int(event["duration"]*1000)]
            used.update(i for i, _, _ in matches)
            metrics[kind] += 1
            if not matches:
                outcome = "miss" if event["light"] is not None else "held"
            elif event["light"] is None:
                outcome = "unverified"
            else:
                target = truth["boxes"][event["light"]]
                title = truth["titles"][event["light"]]
                if len(matches) != 1:
                    outcome = "multiple"
                elif not inside(matches[0][2]["bounds"], target):
                    outcome = "wrong_region"
                elif words(title) not in words(matches[0][2]["text"]):
                    outcome = "unread"
                else:
                    outcome = "read"
            metrics[kind+"_"+outcome] += 1
            cases.append([kind, outcome, [delay for _, delay, _ in matches]])
        metrics.update(calls=len(reads), extra=len(reads)-len(used))
        result[name] = dict(counts=metrics, cases=cases)
    verified = [d for d in decisions if d["variants"]["corroborated"]]
    differing = sum(d["exchanged"] is not None and d["exchanged"] != d["variants"]["corroborated"]["bounds"]
                    for d in verified)
    return dict(result=result, events=len(decisions), verified=len(verified),
                alternative_location=differing, source=responses["source"])


if __name__ == "__main__":
    print(json.dumps(grade(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_bytes())), indent=2))
