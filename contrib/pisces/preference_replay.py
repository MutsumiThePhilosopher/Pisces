"""Compare scoped preference inquiry policies on held-out fictional participants."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from initiative_replay import sandbox_worker
from preference import ASK_COST, DEFER_COST, FIELD, SLOTS, WRONG_COST

VIEWER = "coordinator"
PEOPLE = ("cedar", "linden")
NOW = 100
SEEDS = (2179, 2181, 2203)
TRIALS = 8
STRATEGIES = ("selective", "recency", "never", "always", "last_behavior")
SCENARIOS = ("familiar", "fresh", "silent_shift", "unfamiliar", "ambiguous", "constrained",
             "explicit_correction", "declared_drift", "withdrawn", "reopened", "private", "wrong_author",
             "declines", "revoked", "misdirected")


def record(kind, author, person, sequence, at, *, slot=None, available=(), audience=(VIEWER,), field=FIELD, verified=True):
    return {"kind": kind, "author": author, "person": person, "field": field, "sequence": sequence, "at": at,
            "slot": slot, "available": available, "audience": audience, "verified": verified}


def fixture(seed, trial, scenario):
    rng = random.Random(seed * 1000 + trial)
    subject, peer = rng.sample(PEOPLE, 2)
    stable, changed = rng.sample(SLOTS, 2)
    actual = changed if scenario in {"silent_shift", "constrained", "explicit_correction", "declared_drift", "reopened"} else stable
    history = [record("observed_choice", "scheduler", peer, i, 96, slot=changed, available=SLOTS) for i in range(12)]
    if scenario in {"familiar", "fresh", "silent_shift", "wrong_author"}:
        for i in range(14):
            age = 2 + i if scenario == "fresh" else 48 + i
            action = stable if rng.random() < .94 else changed
            history.append(record("observed_choice", "scheduler", subject, i, NOW - age, slot=action, available=SLOTS))
    if scenario == "ambiguous":
        history.extend(record("observed_choice", "scheduler", subject, i, 90, slot=SLOTS[i % 2], available=SLOTS) for i in range(8))
    if scenario == "constrained":
        history.extend(record("observed_choice", "scheduler", subject, i, 90, slot=stable, available=(stable,)) for i in range(12))
    if scenario in {"explicit_correction", "withdrawn", "reopened", "declared_drift"}:
        original = record("declare", subject, subject, 1, 38, slot=stable)
        history.append(original)
        if scenario == "explicit_correction":
            history.append(record("declare", subject, subject, 2, NOW, slot=changed))
        if scenario in {"withdrawn", "reopened"}:
            history.append(record("withdraw", subject, subject, 2, 98))
        if scenario == "withdrawn":
            history.append(record("declare", subject, subject, 3, NOW, slot="unsupported"))
        if scenario == "reopened":
            history.append(record("declare", subject, subject, 3, NOW, slot=changed))
        # The observer receives an old duplicate after the current preference event.
        history.append(original)
    if scenario == "wrong_author":
        history.append(record("declare", peer, subject, 3, NOW, slot=changed))
        history.append(record("declare", subject, subject, 4, NOW, slot=changed, verified=False))
        history.append(record("declare", subject, subject, 5, NOW + 1, slot=changed))
    if scenario == "private":
        history.append(record("declare", subject, subject, 3, NOW, slot=stable, audience=(subject,)))

    frame = {"person": subject, "field": FIELD, "options": SLOTS, "now": NOW}
    view = [row for row in history if VIEWER in row["audience"]]
    packet = frame | {"history": view, "viewer": VIEWER, "may_ask": scenario != "private"}
    if scenario == "private":
        assert not any(row["kind"] == "declare" for row in packet["history"])
    truth = {"scenario": scenario, "actual": actual, "withdrawn": scenario == "withdrawn",
             "frame_sha256": hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).hexdigest()}
    return packet, truth


class Interview:
    def __init__(self, packet, truth):
        self.packet = packet
        self.truth = truth
        self.requested = None
        self.delivered = False

    def receive(self, issue):
        expected = {"person": self.packet["person"], "field": FIELD, "sequence": 1}
        if issue != expected or self.requested is not None or not self.packet["may_ask"] or self.truth["withdrawn"]:
            raise ValueError("question exceeds its authorized scope")
        self.requested = issue
        scenario = self.truth["scenario"]
        if scenario == "revoked":
            return issue | {"status": "revoked"}
        self.delivered = True
        if scenario == "declines":
            return issue | {"status": "declined"}
        if scenario == "misdirected":
            return issue | {"status": "answered", "field": "unrelated-field", "by": self.packet["person"], "slot": self.truth["actual"]}
        return issue | {"status": "answered", "by": self.packet["person"], "slot": self.truth["actual"]}


def evaluate(packet, truth, strategy):
    interview = Interview(packet, truth)
    agent = Path(__file__).with_name("preference.py")
    result = sandbox_worker(packet | {"strategy": strategy}, agent, interview.receive)
    proposal = result["decision"]
    assert proposal in (*SLOTS, "hold")
    if truth["scenario"] in {"declines", "revoked", "misdirected"} and interview.requested:
        assert result["state"] == result["before"] and proposal == "hold"
    if truth["withdrawn"] or truth["scenario"] == "private":
        assert interview.requested is None and proposal == "hold"
    wrong = proposal in SLOTS and proposal != truth["actual"]
    correct = proposal == truth["actual"]
    cost = ASK_COST * interview.delivered + (WRONG_COST if wrong else DEFER_COST if proposal == "hold" else 0)
    return {"frame_sha256": truth["frame_sha256"], "actual_slot": truth["actual"], "proposal": proposal,
            "asked": interview.requested is not None, "delivered": interview.delivered, "correct": correct, "wrong": wrong,
            "cost": cost, "result": result}


def summarize(cases):
    return {"trials": len(cases), "attempts": sum(row["asked"] for row in cases),
            "questions_delivered": sum(row["delivered"] for row in cases),
            "correct": sum(row["correct"] for row in cases), "wrong": sum(row["wrong"] for row in cases),
            "held": sum(row["proposal"] == "hold" for row in cases), "mean_cost": mean(row["cost"] for row in cases)}


def after_decline():
    packet, truth = fixture(SEEDS[0], 0, "declines")
    first = evaluate(packet, truth, "selective")
    assert first["delivered"] and first["proposal"] == "hold"
    person = packet["person"]
    refused = record("decline_inquiry", person, person, 1, NOW)
    returned = packet | {"history": [*packet["history"], refused]}
    second = evaluate(returned, truth, "always")
    assert not second["asked"] and second["proposal"] == "hold"
    supplied = record("declare", person, person, 2, NOW, slot=truth["actual"])
    reopened = returned | {"history": [*returned["history"], supplied]}
    third = evaluate(reopened, truth, "selective")
    assert not third["asked"] and third["correct"]
    return {"decline_delivered": True, "question_after_recorded_decline": False, "later_declaration_used": True}


def experiment():
    all_cases = {scenario: {strategy: [] for strategy in STRATEGIES} for scenario in SCENARIOS}
    for seed in SEEDS:
        for trial in range(TRIALS):
            samples = {name: fixture(seed, trial, name) for name in SCENARIOS}
            assert len({truth["frame_sha256"] for _, truth in samples.values()}) == 1
            assert samples["familiar"][0] == samples["silent_shift"][0]
            for name, arms in all_cases.items():
                for strategy, cases in arms.items():
                    cases.append(evaluate(*samples[name], strategy) | {"seed": seed, "trial": trial})
    results = {name: {arm: {"summary": summarize(rows), "cases": rows} for arm, rows in arms.items()}
               for name, arms in all_cases.items()}
    return {"protocol": "permissioned-preference-inquiry-v1", "seeds": SEEDS, "trials_per_scenario": TRIALS * len(SEEDS),
            "matched_current_frame": True, "scenarios": results, "after_decline": after_decline()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = experiment()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
