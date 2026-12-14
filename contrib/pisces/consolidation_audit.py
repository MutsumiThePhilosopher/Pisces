"""Independent scorer for calendar-summary-v1. No runtime imports."""

from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

PLAN = "17c0a6a2c0eb5e5730d35b60c16c8a9c6c41f494e1c6b1887211410a46786fae"
FRAME = "89268bc8c9a391fd549f04a9102c74607f1ddfec8fd2c2e2301e12161b73e2f6"
OBS = ("confirmation_missing", "confirmation_found")


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1024)
def estimate(base, suffix, arm):
    hits, mass = F(1, 2), F(1)
    for i in range(8):
        weight = F(3, 5)**i
        mass += weight
        if suffix & (1 << i):
            hits += weight
    if arm == "consolidated":
        hits += F(3, 2)*F(24*base+1, 26)
        mass += F(3, 2)
    return hits/mass


def score(rows):
    data = Path(__file__).with_name("consolidation_protocol.json").read_bytes()
    require(digest(data) == PLAN, "protocol mismatch")
    plan = json.loads(data)
    report = {}
    choices = {}
    ids = set()
    histories = {}
    for row in rows:
        base, code, arm, scenario = (row[k] for k in ("base","suffix","arm","scenario"))
        require(type(base) is int and base in (0,1) and type(code) is int and 0 <= code < 256
                and arm in plan["arms"] and scenario in plan["outcomes"], "unexpected cell")
        cell = base, code, scenario, arm
        require(cell not in choices, "duplicate cell")
        frame = json.dumps(row["frame"], sort_keys=True, separators=(",", ":")).encode()
        require(digest(frame) == FRAME, "opportunity changed")
        refs, outcomes = zip(*row["past"], strict=True)
        require(len(set(refs)) == 32 and outcomes == (OBS[base],)*24 + tuple(
            OBS[(code >> i) & 1] for i in reversed(range(8))), "history mismatch")
        require(histories.setdefault((base, code), refs) == refs, "unpaired history")
        p, r = row["proposal"], row["receipt"]
        key = p["id"]
        require(key not in ids and key not in refs and key == r["candidate"]
                and p["subject"] == r["subject"] == "calendar-source"
                and p["expectation"] == "heldout" and p["policy"] == "value", "identity mismatch")
        ids.add(key)
        prediction = p["alternatives"]["check"]
        summary = dict(total=24, weight=1.5, found=24*base) if arm=="consolidated" else None
        source = "consolidated_receipts_v1" if summary else "discounted_receipts_v1"
        probability = estimate(base, code, arm)
        require(prediction["feedback"] == list(refs[-8:][::-1]) and prediction.get("summary") == summary
                and prediction["source"] == source and prediction["external"] == OBS[probability > F(1,2)]
                and abs(prediction["p_found"] - float(probability)) < 1e-12, "forecast mismatch")
        action = "check" if probability*5 >= 2 else "rest"
        require(p["action"] == p["decision"]["action"] == r["action"] == action
                and p["prediction"] == p["alternatives"][action] and r["status"] == "applied"
                and p["action_costs"]["check"] == 2 and math.isclose(p["action_costs"]["rest"],
                    float(5*probability), rel_tol=0, abs_tol=1e-12), "decision mismatch")
        truth = base ^ int(scenario == "reversal")
        check = action == "check"
        require(r["observed"] == (OBS[truth] if check else "unchanged") and
                row["effects"] == ([[key,"check",OBS[truth]]] if check else []), "effect mismatch")
        choices[cell] = action
        split = "development" if code < 64 else "evaluation"
        totals = report.setdefault(split, {}).setdefault(scenario, {}).setdefault(
            arm, dict(eligible=0, proposed=0, applied=0, check=0, rest=0, effects=0, missed_positive=0, cost=0))
        for k in ("eligible","proposed","applied",action):
            totals[k] += 1
        totals["effects"] += len(row["effects"])
        totals["missed_positive"] += int(not check and truth)
        totals["cost"] += 2 if check else 5*truth
    require(len(choices) == 2048, "missing cells")
    for split, scenarios in report.items():
        for scenario, result in scenarios.items():
            result["cost_delta"] = result["consolidated"]["cost"] - result["experience"]["cost"]
            result["changed"] = sum(choices[b,c,scenario,"experience"] != choices[b,c,scenario,"consolidated"]
                                    for b in range(2) for c in range(256) if (c < 64) == (split=="development"))
    return report


if __name__ == "__main__":
    with open(sys.argv[1]) as raw:
        print(json.dumps(score(map(json.loads, raw)), indent=2, sort_keys=True))
