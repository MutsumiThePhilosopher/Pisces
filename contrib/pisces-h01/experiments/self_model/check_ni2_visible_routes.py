"""Independently compare action receipts with and without visible-evidence weighting."""
from collections import Counter, defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
import sys

CAP = {"memory": 48, "minigrid": 24}


def rows(directory, name):
    with gzip.open(directory / name, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def outcome(run, cap):
    moves = run["moves"]
    success = bool(moves and moves[-1]["ended"] and moves[-1]["reward"] > 0)
    return [100 * success, len(moves) if success else cap]


def physical(run):
    return [tuple(move[k] for k in ("action", "cell", "reward", "ended", "truncated"))
            for move in run["moves"]]


def audit(directory):
    verified = json.loads((directory / "verified.json").read_text())
    wrong = json.loads((directory / "wrong-cue-verified.json").read_text())
    roster = json.loads((directory / "roster.json").read_text())
    horizon = CAP[verified["engine"]]
    cases = {}
    totals = Counter()
    correct = defaultdict(Counter)
    for row in rows(directory, "episodes.jsonl.gz"):
        family, seed, tie = (row[field] for field in ("family", "seed", "tie"))
        key = family, seed, tie
        if key in cases or seed not in roster[family] or len(row["memory"]["correct"]) != 24:
            raise ValueError("unexpected native layout or latent size")
        cases[key] = row
        runs = row["runs"]
        a, b = (runs[name] for name in ("correct", "ungated"))
        if a["initial"] != b["initial"] or row["memory"]["correct"] != row["memory"]["ungated"]:
            raise ValueError("ungated control did not hold the current input and history fixed")
        correct[family].update(runs=1, changed_routes=int(physical(a) != physical(b)),
                               success_delta=outcome(a, horizon)[0] - outcome(b, horizon)[0])
        totals.update(exposure=len(row["exposure"]["trace"]), actions=sum(len(v["moves"]) for v in runs.values()),
                      probes=len(runs["common"]["probes"]))
    exact_roster = {(family, seed, tie) for family, seeds in roster.items() for seed in seeds for tie in (101, 203)}
    if set(cases) != exact_roster:
        raise ValueError("matched main roster differs")

    replay = set()
    swapped = defaultdict(Counter)
    for row in rows(directory, "wrong-cue-actions.jsonl.gz"):
        family = row["family"]
        key = family, row["seed"], row["tie"]
        original = cases[key]
        if key in replay or row["cue"] != original["cue"]:
            raise ValueError("wrong-cue identity differs")
        replay.add(key)
        a, b = original["runs"]["swap"], row["ungated_wrong"]
        if a["initial"] != b["initial"]:
            raise ValueError("wrong-cue runs have different current input")
        left, right = outcome(a, horizon), outcome(b, horizon)
        if left != row["original_outcome"] or right != row["new_outcome"]:
            raise ValueError("reported wrong-cue outcome differs from its native reward")
        totals.update(wrong_cue_actions=len(b["moves"]))
        swapped[family].update(
            runs=1, changed_routes=int(a["moves"] != b["moves"]),
            success_delta=left[0] - right[0], steps_saved=right[1] - left[1],
        )
    expected = dict(exposure=verified["exposure_actions"], actions=verified["actions"],
                    probes=verified["probes"], wrong_cue_actions=wrong["native_replayed_actions"])
    if totals != expected or replay != exact_roster:
        raise ValueError("missing or altered native receipts")
    for family, manual in swapped.items():
        expected = wrong["panels"][family]
        if (not isclose(manual["success_delta"] / manual["runs"], expected["success_pp"]["gain"])
                or not isclose(manual["steps_saved"] / manual["runs"], expected["steps"]["gain"])
                or manual["changed_routes"] != expected["changed_native_paths"]):
            raise ValueError("wrong-cue paired estimate differs")
    return dict(engine=verified["engine"], matched_actions=totals,
                correct_history=correct, wrong_history=swapped)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, indent=2))
