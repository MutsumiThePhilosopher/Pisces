"""Fit on single interventions, then grade anonymous edits on unseen starting states."""

from itertools import combinations, product
import json
from pathlib import Path
import random
import subprocess

from blind_plan_replay import EXAMPLES, changed, execute_source, expected, hidden_cases, source_for

OPS = range(4)
STATES = list(product((False, True), repeat=4))
TRAIN = [s for s in STATES if sum(s) % 2 == 0]
TEST = [s for s in STATES if s not in TRAIN]


def observe(old, new, probes):
    return sum(int(old(case) != new(case)) << i for i, case in enumerate(probes))


def fit(probes):
    counts = [[0] * len(probes) for _ in OPS]
    for state in TRAIN:
        before = execute_source(source_for(state))
        for op in OPS:
            after = execute_source(source_for(changed(state, (op,))))
            mask = observe(before, after, probes)
            for j in range(len(probes)):
                counts[op][j] += mask >> j & 1
    return counts


def read(counts, queries):
    reader = Path(__file__).with_name("impression_reader.py").resolve()
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", reader, "/reader.py",
           "--chdir", "/tmp", "--", "/usr/bin/python3", "-I", "-B", "/reader.py"]
    packet = "\n".join(map(json.dumps, [counts, *queries])) + "\n"
    output = subprocess.run(cmd, input=packet, text=True, capture_output=True, timeout=15, check=True)
    sandbox, *answers = map(json.loads, output.stdout.splitlines())
    if sandbox != {"interfaces": ["lo"], "workspace": False} or len(answers) != len(queries):
        raise RuntimeError("incomplete or unisolated replay")
    return answers


def grade(state, ops, answer, seed, limit):
    proposal = answer["ops"]
    assert len(proposal) <= limit and len(set(proposal)) == len(proposal)
    assert all(type(i) is int and i in OPS for i in proposal)
    if not proposal:
        return False
    patched = execute_source(source_for(changed(state, proposal)))
    goal = changed(state, ops)
    return all(patched(case) == expected(goal, case) for case in hidden_cases(random.Random(seed)))


def select(pool, budget):
    """Prefer reliable contrasts that distinguish still-confusable edit sets."""
    counts = fit(pool)
    options = [ops for k in (1, 2) for ops in combinations(OPS, k)]
    pairs = set(combinations(options, 2))
    chosen = []
    for _ in range(budget):
        best = set()
        for j, col in enumerate(zip(*counts)):
            if not set(col) <= {0, len(TRAIN)}:
                continue
            def parity(ops):
                return sum(col[i] > 0 for i in ops) % 2
            split = {(a, b) for a, b in pairs if parity(a) != parity(b)}
            if len(split) > len(best):
                best, index = split, j
        if not best:
            break
        chosen.append(index)
        pairs -= best
    return chosen


def study():
    rng = random.Random(30791)
    probes = rng.sample(EXAMPLES, len(EXAMPLES))
    counts = fit(probes)
    cases = [(s, ops) for s in TEST for k in (1, 2) for ops in combinations(OPS, k)]
    rng.shuffle(cases)
    masks = [observe(execute_source(source_for(s)), lambda case: expected(changed(s, ops), case), probes)
             for s, ops in cases]
    permuted = masks.copy()
    rng.shuffle(permuted)
    report = {"protocol": "binary-change-v1", "counts": counts, "train_states": len(TRAIN),
              "probe_order": [EXAMPLES.index(p) for p in probes], "arms": {}}
    for name, model, inputs, limit in (
            ("learned", counts, masks, 2), ("one_edit_scope", counts, masks, 1),
            ("shuffled", counts, permuted, 2), ("zero", counts, [0]*len(cases), 2),
            ("rotated_training", counts[1:] + counts[:1], masks, 2),
            ("missing_probe", [r[:-1] for r in counts], [m & 255 for m in masks], 2)):
        results = read(model, list(zip(inputs, [limit]*len(inputs))))
        totals = {"single": 0, "double": 0, "declined": 0, "wrong": 0}
        failures = []
        for i, ((state, ops), answer) in enumerate(zip(cases, results, strict=True)):
            passed = grade(state, ops, answer, 81000+i, limit)
            if passed:
                totals["single" if len(ops) == 1 else "double"] += 1
            elif not answer["ops"]:
                totals["declined"] += 1
            else:
                totals["wrong"] += 1
            if not passed:
                failures.append([i, inputs[i], list(ops), answer["ops"], answer["status"]])
        report["arms"][name] = dict(totals=totals, failures=failures)
    report["random_pools"] = {}
    for seed in range(600, 604):
        generator = random.Random(seed)
        pool = [case for _ in range(16) for case in hidden_cases(generator)[4:]]
        selected = select(pool, 9)
        frequency = list(map(sum, zip(*fit(pool))))
        frequent = sorted(range(len(pool)), key=frequency.__getitem__, reverse=True)[:len(selected)]
        arms = {}
        for name, indices in (("first", list(range(9))), ("frequent", frequent), ("selected", selected)):
            subset = [pool[j] for j in indices]
            queries = [(observe(execute_source(source_for(s)),
                                lambda case: expected(changed(s, ops), case), subset), 2)
                       for s, ops in cases]
            answers = read(fit(subset), queries)
            failed = [i for i, ((s, ops), answer) in enumerate(zip(cases, answers, strict=True))
                      if not grade(s, ops, answer, 81000+i, 2)]
            arms[name] = dict(indices=indices, passed=len(cases)-len(failed),
                              declined=sum(not a["ops"] for a in answers), failed=failed)
        report["random_pools"][seed] = arms
    return report


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
