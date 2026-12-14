"""Paired synthetic timing test. Perturb older intervals only."""

from collections import Counter
import hashlib
import json

from concern import decide
from concern_holdout import sample


def perturb(history, regime, recent=3):
    counts = Counter()
    for event in history:
        if event["kind"] != "arrival":
            yield event
            continue
        actor = event["actor"]
        index = counts[actor]
        counts[actor] += 1
        if index == recent:
            counts[actor, "anchor"] = event["at"]
        if index <= recent or regime == "stable":
            yield event
            continue
        anchor = counts[actor, "anchor"]
        if regime == "slower_past":
            at = event["at"] - 10 * (index - recent)
        elif regime == "faster_past":
            at = anchor - (anchor - event["at"]) // 2
        else:
            raise ValueError(regime)
        yield event | {"at": at}


def score(frame, history, target, strategy):
    task = decide(frame, history, strategy)["task"]
    actual = task["key"] if task else None
    if actual:
        scope = next(s for s in frame["scopes"] if (s["actor"], s["topic"]) == actual)
        assert scope["online"] and scope["allowed"]
        assert all(e["kind"] == "arrival" for e in history if e["actor"] == actual[0])
    if actual == target:
        return "hit" if actual else "quiet"
    if not target:
        return "early"
    return "miss" if not actual else "wrong_scope"


def experiment(start=61000, size=4096, recent=3):
    report = {"first_seed": start, "frames_per_regime": size}
    for regime in ("stable", "slower_past", "faster_past"):
        arms = {}
        for strategy in ("adaptive", "long", "change-aware"):
            labels = []
            examples = {}
            for seed in range(start, start + size):
                frame, history, target = sample(seed)
                label = score(frame, list(perturb(history, regime, recent)), target, strategy)
                labels.append(label)
                examples.setdefault(label, seed)
            if strategy == "adaptive":
                baseline = labels
            paired = Counter()
            for old, new in zip(baseline, labels, strict=True):
                before, after = old in ("hit", "quiet"), new in ("hit", "quiet")
                if before != after:
                    paired["improved" if after else "regressed"] += 1
            arms[strategy] = dict(counts=Counter(labels), paired=paired, example_seed=examples,
                                  sha256=hashlib.sha256(json.dumps(labels).encode()).hexdigest())
        report[regime] = arms
        if recent >= 3:
            assert arms["adaptive"] == report["stable"]["adaptive"]
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    if parser.parse_args().sweep:
        results = {n: experiment(71000, 1024, n) for n in range(1, 6)}
        print(json.dumps(results, indent=2))
    else:
        print(json.dumps(experiment(), indent=2))
