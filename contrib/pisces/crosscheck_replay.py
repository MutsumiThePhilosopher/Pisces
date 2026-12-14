"""Compare repeated and distinct behavioral queries with a shared error budget."""
import json
import random

from active_replay import replay
from blind_plan_replay import EXAMPLES, example


def pool(seed):
    probes = list(EXAMPLES)
    rng = random.Random(seed)
    # A separate synthetic catalogue, without the hidden grader's cases.
    for n in range(512):
        need = rng.randint(2, 7)
        slots = [(f"public-{n}-{i}", rng.randrange(12), need+rng.randint(-1, 5),
                  rng.randint(0, 3), rng.random() < .25) for i in range(rng.randint(1, 3))]
        probes.append(example(need, slots))
    rng.shuffle(probes)
    return probes


def study():
    report = {}
    for seed in range(48, 56):
        probes = pool(seed)
        for name, budget, verify, fault in (
                ("repeat", 9, True, "persistent"), ("clean", 9, "distinct", False),
                ("single", 9, "distinct", "persistent"), ("short", 8, "distinct", "persistent"),
                ("correlated", 9, "distinct", "correlated")):
            result = report.setdefault(name, dict(passed=0, wrong=0, declined=0, questions=0, examples={}))
            for case, row in enumerate(replay(probes, budget, flip=fault, verify=verify)):
                status = "passed" if row["passed"] else "wrong" if row["proposed"] else "declined"
                result[status] += 1
                result["questions"] += len(row["path"])
                result["examples"].setdefault(status, dict(seed=seed, case=case, **row))
    return report


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, sort_keys=True))
