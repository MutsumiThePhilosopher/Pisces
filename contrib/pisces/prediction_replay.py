"""Paired, one-decision CPU replay for receipt-conditioned forecasts."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
from statistics import mean
import tempfile

from cognition import decision_for
from ledger import Ledger, SOURCES, encode
from prediction import CHECK_COST, FOUND, MISSED_FOUND_COST

NOW = 2_000_000_000
SUBJECT = "calendar-source"
HISTORIES = {"recent-found": (False, False, True, True), "recent-missing": (True, True, False, False)}
# The shifted pair is part of the frozen fixture and tests cost under reversal.
PAIRS = (
    ("atrium", True, False), ("orchard", True, False), ("studio", True, False),
    ("reversal", False, True),
)
MODES = (("table", "baseline"), ("experience", "baseline"), ("experience", "value"))


def event(kind, identifier, value, *, subject=SUBJECT, version=1, at=NOW):
    return {"id": identifier, "kind": kind, "source": SOURCES[kind], "at": at, "version": version,
            "visible_to": ["pisces"], "subject": subject, "value": value}


def seed(ledger, history, *, label, healthy=True, now=NOW):
    ledger.ingest(event("grant", "check-grant", {"action": "check", "allowed": True}, at=now - 100))
    ledger.ingest(event("health", "online", {"healthy": True}, at=now - 100))
    for version, found in enumerate(history, 1):
        old_time = now - (len(history) - version + 1) * 10
        ledger.ingest(event("expectation", f"past-{version}", {"due": old_time - 1, "label": label},
                            version=version, at=old_time - 2))
        ledger.ingest(event("lookup", f"past-observation-{version}", {"expected_version": version, "found": found},
                            version=version, at=old_time))
        snapshot = ledger.snapshot("timer", old_time)
        decision = {"action": "check", "model": "script", "reason": "Frozen observation protocol."}
        candidate = ledger.propose(snapshot, decision, old_time)
        receipt = ledger.settle(candidate["id"], old_time)
        assert receipt["status"] == "applied" and (receipt["observed"] == FOUND) == found
    version = len(history) + 1
    ledger.ingest(event("health", "heldout-channel", {"healthy": healthy}, version=2, at=now))
    ledger.ingest(event("expectation", "heldout", {"due": now - 1, "label": label}, version=version, at=now))
    return version


def replay(path, predictor, policy, history, found, label, *, healthy=True):
    ledger = Ledger(path, predictor=predictor, policy=policy)
    with closing(ledger.db):
        version = seed(ledger, history, label=label, healthy=healthy)
        before_hidden = ledger.snapshot("timer", NOW)
        ledger.ingest(event("lookup", "heldout-hidden", {"expected_version": version, "found": found}, version=version))
        snapshot = ledger.snapshot("timer", NOW)
        assert snapshot == before_hidden, "hidden future leaked before the action"
        projected = ledger.db.execute("SELECT count(*) FROM audit WHERE body LIKE '%heldout-hidden%'").fetchone()[0]
        assert projected == 0, "hidden future entered the trajectory"
        decision = decision_for(snapshot, "script")
        candidate = ledger.propose(snapshot, decision, NOW)
        receipt = ledger.settle(candidate["id"], NOW)
        forecast = snapshot["forecasts"].get("check")
        p_found = forecast["p_found"] if forecast else None
        frame = {key: snapshot[key] for key in ("target", "condition", "options", "dependencies", "notes", "trigger", "now")}
        frame_hash = hashlib.sha256(encode(frame).encode()).hexdigest()
        score = None
        if forecast is not None:
            # The fixture scorer knows the held-out workbench truth, including in the rest arm.
            score = CHECK_COST if receipt["action"] == "check" else MISSED_FOUND_COST * found
        return {"frame_sha256": frame_hash, "condition": snapshot["condition"], "label": label, "healthy": healthy,
                "predictor": predictor, "policy": policy, "found": found, "p_found": p_found,
                "feedback_count": len(forecast["feedback"]) if forecast else 0, "action": receipt["action"],
                "status": receipt["status"], "observed": receipt.get("observed"), "cost": score,
                "brier": (p_found - found) ** 2 if p_found is not None else None}


def reference_problem(prior, accuracy):
    """A04's two-state loss calculation, independent of the calendar fixture."""
    direct = 10 * min(prior, 1 - prior)
    positive_error = min(prior * accuracy, (1 - prior) * (1 - accuracy))
    negative_error = min(prior * (1 - accuracy), (1 - prior) * accuracy)
    probe = 2 + 10 * (positive_error + negative_error)
    return {"prior": prior, "accuracy": accuracy, "direct": direct, "probe": probe,
            "choice": "probe" if probe < direct else "direct"}


def experiment():
    rows = []
    for predictor, policy in MODES:
        for label, high_outcome, low_outcome in PAIRS:
            pair = []
            for history_name, found in zip(HISTORIES, (high_outcome, low_outcome)):
                result = replay(":memory:", predictor, policy, HISTORIES[history_name], found, label)
                result["history"] = history_name
                pair.append(result)
            assert pair[0]["frame_sha256"] == pair[1]["frame_sha256"], "visible last frames differ"
            rows.extend(pair)
    offline = replay(":memory:", "experience", "value", HISTORIES["recent-found"], True, "offline", healthy=False)
    assert offline["action"] == "rest" and offline["p_found"] is None
    summary = []
    for predictor, policy in MODES:
        arm = [row for row in rows if (row["predictor"], row["policy"]) == (predictor, policy)]
        chosen = [row for row in arm if row["action"] == "check"]
        summary.append({"predictor": predictor, "policy": policy, "opportunities": len(arm),
                        "check_choices": len(chosen), "checks_applied": sum(row["status"] == "applied" for row in chosen),
                        "checks_found": sum(row["observed"] == FOUND for row in chosen),
                        "mean_cost": mean(row["cost"] for row in arm), "brier": mean(row["brier"] for row in arm)})
    return {"protocol": "one-deadline-v1", "case_count_per_arm": len(PAIRS) * 2, "summary": summary,
            "rows": rows, "offline_control": offline,
            "a04_two_state": [reference_problem(.5, .9), reference_problem(.5, .5), reference_problem(.9, .9)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
