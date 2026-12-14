"""Replay the six preselected sessions with one fresh offline worker per session."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from panel_replay import run, BASE
from panel_grade import grade


def series(src, outputs, tessdata=None, *, regrade=False):
    plan = (BASE/"panel_protocol.json").read_bytes()
    if plan != (src/"protocol.json").read_bytes():
        raise ValueError("different desktop protocol")
    books = json.loads((BASE/"panel_books.json").read_bytes())
    if not regrade:
        outputs.mkdir(mode=0o700)
    cases = {}
    totals = {}
    for seed, book, lang, names, flags in json.loads(plan):
        folder = src/str(seed)
        raw = json.loads((folder/"trace.json").read_bytes())
        info = raw["examiner"]
        target = (seed, lang, "swap" in flags, "reverse" in flags, names[::-1] if "reverse" in flags else names)
        given = tuple(info[k] for k in ("seed", "language", "swap", "reverse", "titles"))
        if (target != given or raw["book"] != books[book] or
                not all((b[1] > raw["shape"][0]/2) == ("bottom" in flags) for b in info["boxes"])):
            raise ValueError("different scene")
        payload = outputs/(str(seed)+".json")
        if not regrade:
            with payload.open("x") as out:
                print(json.dumps(run(folder, tessdata), ensure_ascii=False, indent=2), file=out)
        answer = payload.read_bytes()
        response = json.loads(answer)
        report = grade(folder, response)
        for row in response["decisions"]:
            norm = row["variants"]["corroborated"]
            before = row["variants"]["unprocessed"]
            if ((norm or {}).get("bounds") != (before or {}).get("bounds") or
                    row["decided"] not in {t for t, _ in raw["frames"]}):
                raise ValueError("control arms had different opportunities")
        for name, condition in report["result"].items():
            stats = condition["counts"]
            if [stats[k] for k in ("pair","sound","silent","elsewhere")] != [10, 2, 2, 2]:
                raise ValueError("lost events")
            totals.setdefault(name, Counter()).update(stats)
        report.update(language=lang, responses=sha256(answer).hexdigest(), duration_ms=response["duration_ms"])
        cases[str(seed)] = report
        print(seed, "graded", file=sys.stderr, flush=True)
    return dict(protocol=sha256(plan).hexdigest(), totals=totals, cases=cases,
                duration_ms=sum(r["duration_ms"] for r in cases.values()),
                verified=sum(r["verified"] for r in cases.values()),
                alternative_location=sum(r["alternative_location"] for r in cases.values()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--regrade", action="store_true")
    parser.add_argument("--tessdata", type=Path)
    print(json.dumps(series(**vars(parser.parse_args())), indent=2, ensure_ascii=False))
