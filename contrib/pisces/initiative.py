"""Form and revise a small diagnostic task from observed outcomes."""

import json
from math import exp, log
from pathlib import Path
import sys

HYPOTHESES = ("local", "shared", "transient")
PROBES = ("repeat", "bypass", "peer")
REFERENCE_RESULTS = {"bypass": False, "peer": True}
REFERENCE_PASS_PRIOR = .9
FAILURE_LIKELIHOOD = {"repeat": (.9, .9, .1), "bypass": (.9, .1, .1), "peer": (.1, .9, .1)}
INITIAL_BELIEF = (.40, .35, .25)
MIN_CHANGE = .80
MIN_DIAGNOSIS = .74
PROBE_COST = .5
WRONG_COST = 8
UNCONFIRMED_COST = 2.5


def change_scores(past, recent):
    subjects = sorted({row["subject"] for row in past})
    scores = {}
    for subject in subjects:
        old = [row["failed"] for row in past if row["subject"] == subject and row["verified"]]
        observed = [row["failed"] for row in recent if row["subject"] == subject and row["verified"]]
        if len(old) < 4 or len(observed) < 3:
            continue
        baseline = (sum(old) + 1) / (len(old) + 2)
        odds = log(.1 / .9)
        for failed in observed:
            odds += log(.85 / baseline) if failed else log(.15 / (1 - baseline))
        scores[subject] = 1 / (1 + exp(-odds))
    return scores


def task_subject(packet):
    if packet["strategy"] == "latest":
        return next((row["subject"] for row in reversed(packet["frame"]) if row["verified"] and row["failed"]), None)
    scores = change_scores(packet["past"], packet["recent"])
    if scores:
        subject = max(scores, key=scores.get)
        if scores[subject] >= MIN_CHANGE:
            return subject
    return None


def posterior(belief, probe, failed):
    likelihood = FAILURE_LIKELIHOOD[probe]
    weighted = tuple(rate * weight if failed else (1 - rate) * weight for rate, weight in zip(likelihood, belief, strict=True))
    chance = sum(weighted)
    return chance, tuple(weight / chance for weight in weighted)


def choices(belief, probes, depth, corroboration=0, unchecked=(), probe_cost=PROBE_COST):
    best = max(range(len(belief)), key=belief.__getitem__)
    estimates = {"insufficient": UNCONFIRMED_COST}
    if corroboration == 0 and belief[best] >= MIN_DIAGNOSIS:
        estimates[HYPOTHESES[best]] = WRONG_COST * (1 - belief[best])
    if depth > 0:
        for probe in probes:
            remaining = tuple(item for item in probes if item != probe)
            if probe in unchecked:
                after_review = tuple(item for item in unchecked if item != probe)
                accept = min(choices(belief, probes, depth - 1, corroboration, after_review, probe_cost).values())
                reject = min(choices(belief, remaining, depth - 1, corroboration, after_review, probe_cost).values())
                estimates[f"reference-{probe}"] = probe_cost + REFERENCE_PASS_PRIOR * accept + (1 - REFERENCE_PASS_PRIOR) * reject
                continue
            expected = probe_cost
            for failed in (False, True):
                chance, revised = posterior(belief, probe, failed)
                future = choices(revised, remaining, depth - 1, max(0, corroboration - 1), unchecked, probe_cost)
                expected += chance * min(future.values())
            estimates[probe] = expected
    return estimates


def receipt_status(issue, receipt):
    if not isinstance(receipt, dict) or any(receipt.get(name) != value for name, value in issue.items()):
        return "unverified"
    if receipt.get("status") == "observed" and type(receipt.get("failed")) is bool:
        return "observed"
    return "blocked" if receipt.get("status") == "revoked" else "unverified"


def reference_scope(permissions):
    pending = tuple(probe for probe in REFERENCE_RESULTS if probe in permissions and f"reference-{probe}" in permissions)
    instruments = tuple(probe for probe in PROBES if probe in permissions and (probe not in REFERENCE_RESULTS or probe in pending))
    return instruments, pending


def reference_read(subject, probe, receive, trace, belief):
    issue = {"subject": subject, "probe": f"reference-{probe}", "sequence": len(trace) + 1}
    receipt = receive(issue)
    status = receipt_status(issue, receipt)
    observed = status == "observed"
    passed = receipt["failed"] == REFERENCE_RESULTS[probe] if observed else None
    trace.append({"request": issue, "receipt": receipt, "before": belief, "after": belief,
                  "reference_passed": passed, "charged": int(observed)})
    return status, passed


def check_references(subject, permissions, budget, receive, trace):
    instruments, references = reference_scope(permissions)
    if len(instruments) < 2 or budget < len(references) + 2:
        return (), budget, "insufficient"
    permitted = [probe for probe in instruments if probe not in references]
    for probe in references:
        status, passed = reference_read(subject, probe, receive, trace, INITIAL_BELIEF)
        if status != "observed":
            return (), budget, status
        budget -= 1
        if passed:
            permitted.append(probe)
    return tuple(permitted), budget, None


def diagnose(packet, subject, receive):
    belief = INITIAL_BELIEF
    budget = packet["budget"]
    probe_cost = packet.get("probe_cost", PROBE_COST)
    strategy = packet["strategy"]
    corroboration = 2 if strategy in {"corroborated", "reference_filtered", "reference_adaptive"} else 0
    permitted = tuple(packet["permissions"])
    unchecked = ()
    trace = []
    if not permitted:
        return {"subject": subject, "status": "blocked", "belief": belief, "trace": trace}
    if strategy == "reference_filtered":
        permitted, budget, stop = check_references(subject, permitted, budget, receive, trace)
        if stop is not None:
            return {"subject": subject, "status": stop, "belief": belief, "trace": trace}
    elif strategy == "reference_adaptive":
        permitted, unchecked = reference_scope(permitted)
    else:
        permitted = tuple(probe for probe in permitted if probe in PROBES)
    while True:
        costs = choices(belief, permitted, budget, corroboration, unchecked, probe_cost)
        decision = min(costs, key=costs.get)
        if decision.startswith("reference-"):
            probe = decision.removeprefix("reference-")
            status, passed = reference_read(subject, probe, receive, trace, belief)
            if status != "observed":
                return {"subject": subject, "status": status, "belief": belief, "trace": trace}
            budget -= 1
            unchecked = tuple(item for item in unchecked if item != probe)
            if not passed:
                permitted = tuple(item for item in permitted if item != probe)
            continue
        if decision not in PROBES:
            if decision != "insufficient":
                return {"subject": subject, "status": "concluded", "cause": decision, "belief": belief, "trace": trace}
            status = "budget_exhausted" if budget == 0 else "insufficient"
            return {"subject": subject, "status": status, "belief": belief, "trace": trace}
        issue = {"subject": subject, "probe": decision, "sequence": len(trace) + 1}
        receipt = receive(issue)
        before = belief
        status = receipt_status(issue, receipt)
        if status == "observed":
            _, belief = posterior(belief, decision, receipt["failed"])
            budget -= 1
            corroboration = max(0, corroboration - 1)
            permitted = tuple(probe for probe in permitted if probe != decision)
            trace.append({"request": issue, "receipt": receipt, "before": before, "after": belief,
                          "modeled_costs": costs, "charged": 1})
        else:
            trace.append({"request": issue, "receipt": receipt, "before": before, "after": belief,
                          "modeled_costs": costs, "charged": 0})
            return {"subject": subject, "status": status, "belief": belief, "trace": trace}


def main():
    packet = json.loads(sys.stdin.readline())
    interface_rows = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    interfaces = [row.split(":", 1)[0].strip() for row in interface_rows]
    print(json.dumps({"sandbox": {"workspace_visible": Path("/workspace").exists(), "interfaces": interfaces}}), flush=True)
    subject = task_subject(packet)
    if subject is None:
        print(json.dumps({"result": {"subject": None, "status": "quiet", "trace": []}}), flush=True)
        return

    def receive(issue):
        print(json.dumps({"check": issue}), flush=True)
        return json.loads(sys.stdin.readline())

    print(json.dumps({"result": diagnose(packet, subject, receive)}), flush=True)


if __name__ == "__main__":
    main()
