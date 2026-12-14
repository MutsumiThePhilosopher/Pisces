"""Hold the question limit fixed and move the faulty answer across the path."""

import json

from active_replay import replay
from crosscheck_replay import pool


def study():
    report = {}
    for seed in (48, 55):
        probes = pool(seed)
        for method in ("distinct", "one-error"):
            for fault in (False, *range(1, 9), "correlated"):
                name = str(fault or "clean")
                group = report.setdefault(method, {}).setdefault(name, dict(
                    passed=0, wrong=0, declined=0, questions=0, injected=0, examples={}))
                for case, row in enumerate(replay(probes, 8, flip=fault, verify=method)):
                    status = "passed" if row["passed"] else "wrong" if row["proposed"] else "declined"
                    group[status] += 1
                    length = len(row["path"])
                    group["questions"] += length
                    group["injected"] += int(fault == "correlated" or bool(fault) and length >= fault)
                    group["examples"].setdefault(status, dict(seed=seed, case=case, **row))
    return report


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",", ":")))
