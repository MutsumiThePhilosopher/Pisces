"""Pair desktop visits and compare changes at the burst as well as request level."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from recent_replay import MODES

SPEC = json.loads(Path(__file__).with_name("recent_protocol.json").read_bytes())


def score(root, name, spec=None):
    raw = (root/name/"trace.json").read_bytes()
    trace = json.loads(raw)
    trial = json.loads((root/(name+"-recent.json")).read_bytes())
    if sha256(raw).hexdigest() != trial["source"]:
        raise ValueError("trace changed")
    settings = [trace["server"], trace["corpus"], trace["seed"], trace["period"],
                trace.get("placement", "default"), trace.get("workload", "terminal")]
    if spec is not None and settings != spec:
        raise ValueError("condition changed")
    events = trace["events"]
    if len(events) != 24 or trace["rounds"] != 12:
        raise ValueError("missing events")
    base = trial["results"]["masked"]
    metrics = {}
    for mode in MODES:
        actual = trial["results"][mode]
        if base["reads"] != actual["reads"] or actual["requests"] != len(events):
            raise ValueError("incomparable trials")
        before = set(base["missed"])
        after = set(actual["missed"])
        if len(events)-len(after) != actual["exact"]:
            raise ValueError("missing event outcomes")
        bursts = Counter()
        for i in before ^ after:
            bursts[events[i]["burst"]] += 1 if i in before else -1
        metrics[mode] = dict(requests=len(events), looks=actual["reads"], changed=actual["changed"],
                             located=actual["located"], exact=actual["exact"], gains=len(before-after),
                             losses=len(after-before), bursts_improved=sum(v>0 for v in bursts.values()),
                             bursts_worse=sum(v<0 for v in bursts.values()),
                             starts=actual["by_kind"].get("start", 0),
                             updates=actual["exact"]-actual["by_kind"].get("start", 0),
                             counters=actual["by_kind"].get("counter", 0))
    return dict(name=name, settings=settings, trial=trial, metrics=metrics)


def aggregate(rows):
    out = {}
    for key in ("all", "editor", "terminal", "xfce", "dunst", "zh", "en"):
        group = [row for row in rows if key == "all" or key in row["settings"]]
        if not group:
            continue
        out[key] = {}
        for mode in MODES:
            totals = Counter()
            for row in group:
                totals.update(row["metrics"][mode])
            out[key][mode] = dict(totals)
    return out


def report(root, development=False):
    if development:
        rows = [score(root, name) for name in SPEC["development"]]
    else:
        rows = [score(root, "-".join(map(str, spec[:3])), spec) for spec in SPEC["evaluation"]]
    return dict(totals=aggregate(rows), traces={r["name"]: r["trial"] for r in rows})


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), development="--dev" in sys.argv[2:]), indent=2))
