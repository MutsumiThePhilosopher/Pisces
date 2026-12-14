"""Count full opportunities and failures in matched speech, mixed and quiet probes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from overlap_scene import A, B, NOVEL, SPEC

METHODS = ("original", "stream", "signature", "paired")


def arm(run, stage, kind):
    record = run[stage][kind]
    scores = Counter(record["counts"])
    classes = record["by_class"]
    def right(group):
        return sum(classes.get(key, {}).get("correct", 0) for key in group)
    total = 0 if kind == "speech" else 44
    known = 0 if kind == "speech" else (18 if stage == "first" else 36)
    if (sum(scores.values()) != total or scores["correct"] != right(A+B) or
            sum(scores[k] for k in ("wrong", "correct", "multiple", "missed")) != known or
            scores["false"]+scores["rejected"] != total-known or
            scores["correct"] + scores["rejected"] + len(record["failures"]) != total):
        raise ValueError("incomplete scoring")
    return dict(correct=scores["correct"], familiar=known, old=right(A), new=right(B),
                wrong=scores["wrong"], multiple=scores["multiple"], missed=scores["missed"],
                distractors=total-known, incorrect_attribution=scores["false"],
                extra_detections=len(record["extras"]), emitted=record["detected"])


def totals(path, split):
    raw = path.read_bytes()
    data = json.loads(raw)
    if list(data) != SPEC[split]:
        raise ValueError("recording split changed")
    result = {}
    for method in METHODS:
        by_book = {}
        classes = Counter()
        volume = Counter()
        for key, row in data.items():
            run = row[method]
            current = run["later"]["mixed"]
            by_book[key] = {label: arm(run, stage, kind) for label, stage, kind in (
                ("before", "first", "mixed"), ("after", "later", "mixed"),
                ("speech", "later", "speech"), ("quiet", "later", "quiet"))}
            for name in A+B:
                classes[name] += current["by_class"][name].get("correct", 0)
            for level, counts in current["by_gain"].items():
                volume[level] += counts.get("correct", 0)
        report = {}
        for label in ("before", "after", "speech", "quiet"):
            report[label] = {k: sum(row[label][k] for row in by_book.values())
                             for k in next(iter(by_book.values()))[label]}
        result[method] = dict(groups=report, by_book={k: [row["before"]["old"], row["after"]["old"],
                                              row["after"]["new"], row["speech"]["extra_detections"]]
                                              for k, row in by_book.items()}, by_class=classes, by_volume=volume)
    return dict(split=split, sha256=sha256(raw).hexdigest(), isolated=NOVEL,
                minutes=round(sum(row["paired"]["later"]["speech"]["minutes"] for row in data.values()), 3),
                by_book_columns=["first_three_before", "first_three_after", "new_three_after", "speech_extras"],
                results=result)


if __name__ == "__main__":
    print(json.dumps(totals(Path(sys.argv[1]), sys.argv[2]), indent=2))
