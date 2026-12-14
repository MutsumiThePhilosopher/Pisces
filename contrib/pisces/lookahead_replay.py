"""Compare the same transition prior with one and three decision opportunities."""
import json
import random

from drift_replay import replay


def study():
    cases = dict(absent=[False]*48, returned=[False]*12+[True]*36,
                 alternating=[True,False]*24, broken=[False,True]*12+[False]*24)
    for seed in range(8921, 8929):
        rng = random.Random(seed)
        cases[str(seed)] = [rng.random() < .5 for _ in range(48)]
    for n in range(8, 25):
        cases[f"return_{n}"] = [False]*n+[True]*(48-n)
    report = {}
    for name, truth in cases.items():
        report[name] = {}
        for mode in ("mixture", "lookahead"):
            rows = replay(truth, mode)
            report[name][mode] = dict(cost=sum(row["cost"] for row in rows),
                checks=[r["visit"] for r in rows if r["check"]],
                missed=[r["visit"] for r in rows if not r["check"] and r["actual"]])
    return report


if __name__ == "__main__":
    print(json.dumps(study(),separators=(",",":")))
