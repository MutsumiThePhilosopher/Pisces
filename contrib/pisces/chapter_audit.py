"""Bind a fixed response archive to each actual memory intervention and published score."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from chapter_grade import report
from chapter_memory import BYTES
from chapter_questions import BASE, SPEC, VARIANTS, material


def checked(row, state, digest):
    if (row["state_digest"] != sha256(state).hexdigest() or row["state_bytes"] != BYTES
            or row["scope"] != ["lo"] or row["visible"] or row["catalog"] != digest
            or len(row["outputs"]) != 12):
        raise ValueError("answer origin changed")
    return [r["question_only"] for r in row["outputs"]]


def audit(root, split):
    dev = split == "development"
    folder = root/("development-v1" if dev else "holdout-v1")
    answers = root/("answers-dev" if dev else "answers-test")
    keyfile = BASE/("chapter_practice.json" if dev else "chapter_examination.json")
    digest = sha256(keyfile.read_bytes()).hexdigest()
    catalog = json.loads(keyfile.read_bytes())
    sources = json.loads((BASE/"evidence/chapter-sources.json").read_bytes())["chapters"]
    expected = BASE/"evidence"/("chapter-practice.json" if dev else "chapter-holdout.json")
    chapters = SPEC[split]
    workers = 0
    details = {}
    for i, key in enumerate(chapters):
        n = sources[key]["clips"]
        if not all(0 <= a < n for row in catalog[key] for a in row[-1]):
            raise ValueError("examiner anchor is out of bounds")
        details[key] = {}
        baseline = None
        for mode in ("reference", "audio"):
            source = json.loads((folder/f"{key}-{mode}.json").read_bytes())
            if (source["visible"] or source["scope"] != ["lo"] or source["mode"] != mode
                    or source["frames"] != (sources[key]["frames"] if mode == "audio" else 0)):
                raise ValueError("missing input or wrong processing scope")
            details[key][mode] = {k: v for k, v in source.items() if k not in ("states", "scope", "visible", "mode")}
            for variant in VARIANTS:
                if variant == "empty" and mode == "audio":
                    continue
                state = material(folder, key, mode, variant, chapters[(i+1)%len(chapters)])
                row = json.loads((answers/f"{key}-{mode}-{variant}.json").read_bytes())
                choices = checked(row, state, digest)
                if baseline is not None and choices != baseline:
                    raise ValueError("question-only choices depend on memory")
                baseline = choices
                workers += 1
    if workers != len(list(answers.glob("*.json"))):
        raise ValueError("unmatched answers")
    score = report(answers, dev)
    if json.loads(json.dumps(score)) != json.loads(expected.read_bytes()):
        raise ValueError("independent regrade differs")
    paired = Counter()
    full = score["evaluation"]["audio-adaptive"]["cases"]
    recent = score["evaluation"]["audio-recent"]["cases"]
    for key in chapters:
        for index, outcome in full[key].items():
            paired[recent[key][index]+"_to_"+outcome] += 1
    return dict(workers=workers, sources=details, recent_to_adaptive=paired,
                questions_sha256=digest, score_sha256=sha256(expected.read_bytes()).hexdigest())


def repeat(log):
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    if [r["key"] for r in rows] != SPEC["development"]+SPEC["holdout"]:
        raise ValueError("incomplete second pass")
    splits = {}
    for split in ("development", "holdout"):
        selected = [r for r in rows if r["key"] in SPEC[split]]
        errors = sum(r["edits"] for r in selected)
        length = sum(r["reference_words"] for r in selected)
        splits[split] = dict(reference_words=length, edits=errors, word_error_rate=round(errors/length, 6),
                             both_match=sum(r["both_match"] for r in selected))
    return dict(per_chapter=rows, splits=splits)


if __name__ == "__main__":
    if sys.argv[1] == "--repeat":
        data = repeat(Path(sys.argv[2]))
    else:
        data = {split: audit(Path(sys.argv[1]), split) for split in ("development", "holdout")}
    print(json.dumps(data, indent=2))
