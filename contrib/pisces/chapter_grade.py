"""Score independent chapter workers, including wrong recall and justified uncertainty."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from chapter_questions import BASE, prepare, VARIANTS
from chapter_source import SPEC


def grade(row, cutoff, margin):
    response = row["response"]
    if row["variant"] == "question_only":
        answer = response["question_only"]
    else:
        choice = response["result"]
        eligible = choice and choice["strength"] >= cutoff and (
            row["kind"] == "order" or choice["separation"] >= margin)
        answer = choice["index"] if eligible else None
    truth = row["correct"]
    if truth is None:
        return "declined" if answer is None else "unsupported"
    if answer is None:
        return "held"
    return "right" if answer == truth else "wrong"


def collect(loc, split):
    dev = split == "development"
    file = BASE/("chapter_practice.json" if dev else "chapter_examination.json")
    original = file.read_bytes()
    bank = json.loads(original)
    rows = []
    for i, key in enumerate(SPEC[split]):
        prompts, truths = prepare(bank[key], 66371+i)
        if len(prompts) != 12 or sum(r["correct"] is None for r in truths) != 3:
            raise ValueError("unexpected question counts")
        for mode in ("reference", "audio"):
            for variant in (*VARIANTS, "question_only"):
                ref = "empty" if variant == "question_only" else variant
                tag = "reference" if ref == "empty" else mode
                data = json.loads((loc/f"{key}-{tag}-{ref}.json").read_bytes())
                if data["catalog"] != sha256(original).hexdigest():
                    raise ValueError("questions changed")
                for item, response in zip(truths, data["outputs"], strict=True):
                    rows.append(dict(key=key, mode=mode, variant=variant, response=response, **item))
    return rows


def select(rows):
    trials = []
    # Same price for unsupported confident answers and incorrect answers.
    for cutoff in (0., .10, .15, .20, .25, .30, .35, .40):
        for margin in (0., .01, .025, .05):
            totals = Counter(grade(r, cutoff, margin) for r in rows if r["variant"] == "adaptive")
            benefit = totals["right"]-totals["wrong"]-totals["unsupported"]
            trials.append(dict(cutoff=cutoff, margin=margin, benefit=benefit, **totals))
    best = max(trials, key=lambda t: (t["benefit"], t.get("right", 0)))
    return best["cutoff"], best["margin"], trials


def summary(rows, cutoff, margin):
    metrics = {}
    for row in rows:
        label = row["mode"]+"-"+row["variant"]
        record = metrics.setdefault(label, dict(total=Counter(), by_kind={}, by_chapter={}, cases={}))
        outcome = grade(row, cutoff, margin)
        record["total"][outcome] += 1
        record["by_kind"].setdefault(row["kind"], Counter())[outcome] += 1
        record["by_chapter"].setdefault(row["key"], Counter())[outcome] += 1
        record["cases"].setdefault(row["key"], {})[row["index"]] = outcome
    return metrics


def paired(rows, cutoff, margin):
    by_mode = {mode: {(row["key"], row["index"]): grade(row, cutoff, margin)
                      for row in rows if row["mode"] == mode and row["variant"] == "adaptive"}
               for mode in ("reference", "audio")}
    return Counter(v+"_then_"+by_mode["audio"][k] for k, v in by_mode["reference"].items())


def report(root, development):
    split = "development" if development else "holdout"
    rows = collect(root, split)
    data = {}
    if development:
        cutoff, margin, trials = select(rows)
        data["development_sweep"] = trials
    else:
        dev = json.loads((BASE/"evidence/chapter-practice.json").read_bytes())
        cutoff, margin = dev["cutoff"], dev["margin"]
    return dict(split=split, cutoff=cutoff, margin=margin, evaluation=summary(rows, cutoff, margin),
                no_threshold=summary(rows, 0., 0.), reference_to_audio=paired(rows, cutoff, margin), **data)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), "--development" in sys.argv[2:]), indent=2))
