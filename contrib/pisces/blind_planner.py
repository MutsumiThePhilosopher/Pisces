"""Plan a bounded scheduling edit from examples, with optional behavior queries."""

import ast
from collections import Counter, defaultdict
from itertools import combinations, product
import json
from math import log2
from pathlib import Path
import sys

FEATURES = ("accept_exact", "subtract_buffer", "exclude_closed", "earliest_start")


def flip(settings, edits):
    return tuple(not value if offset in edits else value for offset, value in enumerate(settings))


def simulate(settings, case):
    exact, buffer, exclude, ordered = settings
    candidates = []
    for label, start, duration, reserve, closed in case["slots"]:
        spare = duration - reserve if buffer else duration
        if (not closed or not exclude) and (spare >= case["need"] if exact else spare > case["need"]):
            candidates.append((label, start))
    if not candidates:
        return None
    return (min(candidates, key=lambda row: row[1]) if ordered else candidates[0])[0]


def known_options(source):
    if source is None:
        return product((False, True), repeat=len(FEATURES))
    for item in ast.parse(source).body:
        if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name) and item.targets[0].id == "settings":
            return (ast.literal_eval(item.value),)
    raise ValueError("source-visible control expected settings")


def compatible(task, old, desired):
    examples = task["examples"]
    options = [edits for count in range(1, task["hypothesis_edits"] + 1)
               for edits in combinations(range(len(FEATURES)), count)]
    return [(config, edit) for config in known_options(task.get("source"))
            if all(simulate(config, examples[index]) == output for index, output in old.items())
            for edit in options
            if all(simulate(flip(config, edit), examples[index]) == output for index, output in desired.items())]


def entropy(candidates):
    counts = Counter(edit for _, edit in candidates)
    return -sum(count / len(candidates) * log2(count / len(candidates)) for count in counts.values())


def choose_queries(examples, candidates, evidence, *, paired):
    current = entropy(candidates)
    options = [((kind, index),) for kind, seen in evidence.items() for index in range(len(examples)) if index not in seen]
    if paired:
        options.extend((("current", index), ("desired", index)) for index in range(len(examples))
                       if index not in evidence["current"] and index not in evidence["desired"])
    valued = []
    for request in options:
        groups = defaultdict(list)
        for config, edit in candidates:
            outputs = tuple(simulate(config if kind == "current" else flip(config, edit), examples[index])
                            for kind, index in request)
            groups[outputs].append((config, edit))
        remaining = sum(len(group) / len(candidates) * entropy(group) for group in groups.values())
        valued.append(((current - remaining) / len(request), request))
    if not valued:
        return ()
    benefit, request = max(valued, key=lambda row: row[0])
    return request if benefit > 1e-8 else ()


def receive():
    return json.loads(sys.stdin.readline())


def send(value):
    print(json.dumps(value), flush=True)


def main():
    task = receive()
    net = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    send({"sandbox": {"workspace_visible": Path("/workspace").exists(),
                      "interfaces": [line.split(":", 1)[0].strip() for line in net]}})
    evidence = {"current": dict(task["current"]), "desired": dict(task["desired"])}
    remaining = task["budget"]
    while remaining:
        candidates = compatible(task, evidence["current"], evidence["desired"])
        if not candidates:
            break
        if task["strategy"] == "fixed":
            unused = next((index for index in range(len(task["examples"])) if index not in evidence["current"]), None)
            requests = () if unused is None else (("current", unused),)
        else:
            requests = choose_queries(task["examples"], candidates, evidence, paired=task["strategy"] == "paired" and remaining >= 2)
        if not requests:
            break
        for kind, index in requests:
            send({"probe": {"kind": kind, "index": index}})
            evidence[kind][index] = receive()["output"]
        remaining -= len(requests)
    candidates = compatible(task, evidence["current"], evidence["desired"])
    counts = Counter(edit for _, edit in candidates)
    selected = min(counts, key=lambda edit: (-counts[edit], len(edit), edit)) if counts else ()
    status = "planned"
    if not counts:
        status = "no_matching_plan"
    elif task["require_unique"] and len(counts) != 1:
        status = "needs_more_evidence"
    elif len(selected) > task["allowed_edits"]:
        status = "needs_wider_scope"
    send({"edits": [FEATURES[index] for index in selected] if status == "planned" else [], "status": status,
          "support": {"+".join(FEATURES[index] for index in edit): count for edit, count in counts.items()}})


if __name__ == "__main__":
    main()
