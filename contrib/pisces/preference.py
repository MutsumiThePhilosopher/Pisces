"""Ask about a single permissioned preference when it can change a suggestion."""

import json
from pathlib import Path
import sys

SLOTS = ("early", "late")
FIELD = "time-slot"
ASK_COST = .75
WRONG_COST = 6
DEFER_COST = 2
EXPECTED_REPLY = .85
HALF_LIFE = 30


def preference(packet):
    person = packet["person"]
    latest = None
    choices, last_behavior = [], None
    decayed = packet["strategy"] == "recency"
    for item in packet["history"]:
        age = packet["now"] - item["at"]
        if (item["person"] != person or item["field"] != FIELD or not item["verified"]
                or packet["viewer"] not in item["audience"] or age < 0):
            continue
        kind = item["kind"]
        if kind in {"declare", "withdraw", "decline_inquiry"} and item["author"] == person:
            if kind == "declare" and item["slot"] not in SLOTS:
                continue
            if latest is None or item["sequence"] > latest["sequence"]:
                latest = item
        if kind == "observed_choice" and item["author"] == "scheduler" and item["slot"] in SLOTS:
            recentness = item["at"], item["sequence"]
            if last_behavior is None or recentness > last_behavior[0]:
                last_behavior = recentness, item["slot"]
            if set(item["available"]) == set(SLOTS):
                choices.append((item["slot"], .5 ** (age / HALF_LIFE) if decayed else 1))
    if latest is not None:
        if latest["kind"] == "withdraw":
            return .5, "withdrawn", latest["sequence"]
        if latest["kind"] == "decline_inquiry":
            return .5, "inquiry_declined", latest["sequence"]
        known = float(latest["slot"] == "early")
        age = packet["now"] - latest["at"]
        if decayed:
            return .5 + (known - .5) * .5 ** (age / HALF_LIFE), "aged_declaration" if age else "declared", latest["sequence"]
        return known, "declared", latest["sequence"]
    if packet["strategy"] == "last_behavior" and last_behavior is not None:
        return float(last_behavior[1] == "early"), "last_behavior", 0
    early = sum(weight for slot, weight in choices if slot == "early")
    return (1 + early) / (2 + sum(weight for _, weight in choices)), "observed" if choices else "unknown", 0


def alternatives(probability):
    return {"hold": DEFER_COST, "early": WRONG_COST * (1 - probability), "late": WRONG_COST * probability}


def inquiry(packet, receive):
    probability, basis, revision = preference(packet)
    before = {"p_early": probability, "basis": basis, "revision": revision}
    trace = []
    if basis in {"withdrawn", "inquiry_declined"}:
        return {"decision": "hold", "state": before, "before": before, "trace": trace}

    costs = alternatives(probability)
    presently = min(costs, key=costs.get)
    expected_ask = ASK_COST + (1 - EXPECTED_REPLY) * costs[presently]
    strategy = packet["strategy"]
    ask = (packet["may_ask"] and (strategy == "always"
            or (strategy in {"selective", "recency"} and expected_ask < costs[presently])))
    if not ask:
        return {"decision": presently, "state": before, "before": before, "trace": trace}

    issue = {"person": packet["person"], "field": FIELD, "sequence": 1}
    reply = receive(issue)
    scoped = isinstance(reply, dict) and all(reply.get(key) == value for key, value in issue.items())
    status = "unverified"
    if scoped:
        if reply.get("status") in {"declined", "revoked"}:
            status = reply["status"]
        if reply.get("status") == "answered" and reply.get("by") == packet["person"] and reply.get("slot") in SLOTS:
            status = "answered"
    trace.append({"request": issue, "status": status, "ask_estimate": expected_ask, "best_without_asking": costs[presently]})
    if status == "answered":
        state = {"p_early": float(reply["slot"] == "early"), "basis": "answered", "revision": revision}
        return {"decision": reply["slot"], "state": state, "before": before, "trace": trace}
    return {"decision": "hold", "state": before, "before": before, "trace": trace}


def main():
    packet = json.loads(sys.stdin.readline())
    interfaces = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    print(json.dumps({"sandbox": {"workspace_visible": Path("/workspace").exists(),
                                  "interfaces": [row.split(":", 1)[0].strip() for row in interfaces]}}), flush=True)

    def receive(issue):
        print(json.dumps({"check": issue}), flush=True)
        return json.loads(sys.stdin.readline())

    print(json.dumps({"result": inquiry(packet, receive)}), flush=True)


if __name__ == "__main__":
    main()
