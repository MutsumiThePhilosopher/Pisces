"""Matched visible changes with independently simulated, opaque local observations."""
from collections import Counter
import json
import random

import numpy as np

from agency import Agency
from source_inquiry import Examples


def surprise(seed):
    model = Agency(seed, 20)
    before = np.zeros((32, 64, 3), np.uint8)
    for i in range(20):
        proposal = model.propose(before)
        frame = before.copy()
        if proposal["act"] or i >= 12:
            frame[:8,:8] = 255
        outcome = model.observe("acknowledged" if proposal["act"] else "waited", frame)
        if outcome == "prediction_failed":
            return proposal, outcome
    raise RuntimeError("no unexpected event")


def experiment(seed, arm):
    rng = random.Random(seed)
    names = rng.sample(range(1000), 4)
    probes = [str(n) for n in rng.sample(range(1000), 5)]
    a, b, c, nuisance, constant = probes
    def sample(i):
        return {a: str(int(i >= 2)), b: str(int(i == 1)), c: str(int(i == 3)),
                nuisance: str(rng.getrandbits(1)), constant: "0"}
    archive = Examples(len(names))
    for i in range(4):
        for j in range(12):
            row = sample(i)
            row[nuisance] = str(j%2)
            archive.revise((i,j), 1, names[i], row, verified=True)
    current = seed % 4
    values = sample(current)
    if arm == "unseen":
        values[a] = "?"
    if arm == "withdrawn":
        for j in range(12):
            archive.revise((current,j), 2, None, {}, verified=True)
    if arm == "corrected":
        # Independent records later show a fifth source with the same signature.
        for j in range(12):
            archive.revise(("other", j), 1, -1, sample(current), verified=True)
    if arm == "collision":
        # An outsider producing the same observable signature is undetectable.
        current = -1
    question, outcome = surprise(seed)
    costs = dict.fromkeys(probes, 1)
    if arm == "denied":
        costs.clear()
    if arm == "fixed":
        costs = {key: 1 for key in sorted(probes)[:2]}

    def read(event, key):
        if key not in costs:
            raise AssertionError("unpermitted read")
        if arm == "revoked":
            costs.clear()
        return dict(verified=True, event=event, probe=key, value=values[key])
    result = archive.investigate("new", question, outcome, lambda: costs.copy(), read,
                                 1 if arm == "limited" else 2)
    if archive.confirmed_source("new") is not None:
        raise AssertionError("a hypothesis became a label")
    found = result["hypothesis"]
    return dict(reads=len(result["probes"]), state="unknown" if found is None else
                "matched" if current >= 0 and found == names[current] else "wrong",
                path=[probes.index(p["key"]) for p in result["probes"]])


def sweep():
    report = {}
    for arm in ("available", "fixed", "limited", "unseen", "withdrawn", "denied", "revoked", "collision", "corrected"):
        rows = [experiment(seed, arm) for seed in range(64)]
        report[arm] = dict(states=dict(Counter(row["state"] for row in rows)),
                           reads=sum(row["reads"] for row in rows),
                           paths=dict(Counter(str(row["path"]) for row in rows)))
    return report


if __name__ == "__main__":
    print(json.dumps(sweep(), indent=2))
