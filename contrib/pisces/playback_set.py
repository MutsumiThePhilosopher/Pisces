"""Run the fixed, local Linux playback series or regrade the recorded outputs alone."""

from collections import Counter
import json
from pathlib import Path
import sys

from chapter_source import prepare
from playback_trial import trial, grade

SPEC = json.loads(Path(__file__).with_name("playback_voices.json").read_bytes())


def run(root, usr, collection):
    collection.mkdir(mode=0o700)
    for book, seed in zip(SPEC["speakers"], SPEC["seeds"], strict=True):
        folder = collection/book
        trial(usr, root, folder, book, seed)
        print(book, "recorded", flush=True)


def summarize(collection):
    records = {}
    for book, seed in zip(SPEC["speakers"], SPEC["seeds"], strict=True):
        data = grade(collection/book)
        session = data["session"]
        if (session["chapter"] != book or session["seed"] != seed or session["quick"] or
                len(session["practice_events"]) != 30 or len(session["probe_events"]) != 22):
            raise ValueError("session does not match the preselected trial")
        records[book] = data
    methods = {}
    for key in ("original", "stream"):
        values = [data[key] for data in records.values()]
        counts = sum((Counter(v["counts"]) for v in values), Counter())
        if sum(counts.values()) != 22*len(values):
            raise ValueError("lost opportunities")
        totals = {k: sum(v[k] for v in values) for k in ("minutes", "detected")}
        totals["extra"] = sum(len(v["extras"]) for v in values)
        totals["by_gain"] = {gain: sum((Counter(v["by_gain"][gain]) for v in values), Counter())
                             for gain in values[0]["by_gain"]}
        totals["counts"] = counts
        totals["by_book"] = {book: [data[key]["counts"].get("correct", 0), len(data[key]["extras"])]
                             for book, data in records.items()}
        methods[key] = totals
    return dict(summary=methods, sessions=records)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "collect":
        run(*map(Path, args))
    elif mode == "prepare":
        print(json.dumps(prepare(*map(Path, args), selected=SPEC["speakers"]), indent=2))
    elif mode == "score":
        print(json.dumps(summarize(Path(args[0])), indent=2))
    else:
        raise SystemExit("choose prepare, collect or score")
