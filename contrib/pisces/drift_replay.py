"""Compare settled decisions against a hidden sequence with censored feedback."""

from contextlib import closing
import json
import random
from statistics import mean

from cognition import decision_for
from ledger import Ledger
from prediction import CHECK_COST, MISSED_FOUND_COST, drift
from prediction_replay import NOW, SUBJECT, event

ARMS = ("table", "experience", "static", "drift")


def replay(outcomes, arm):
    predictor = "drift" if arm == "static" else arm
    ledger = Ledger(":memory:", predictor=predictor, policy="value")
    rows = []
    with closing(ledger.db):
        ledger.ingest(event("health", "online", {"healthy": True}))
        ledger.ingest(event("grant", "authorized", {"action": "check", "allowed": True}))
        for version, found in enumerate(outcomes, 1):
            now = NOW+version
            target = f"visit-{version}"
            ledger.ingest(event("expectation", target, dict(label="test", due=now), version=version, at=now))
            view = ledger.snapshot("timer", now)
            ledger.ingest(event("lookup", f"truth-{version}", dict(expected_version=version, found=found),
                                version=version, at=now))
            assert ledger.snapshot("timer", now) == view
            if arm == "static":
                view["forecasts"]["check"] = drift(ledger.drift_history(SUBJECT, target, now), switch=0)
                view["forecasts"]["check"]["source"] = "zero_switch_control"
            forecast = view["forecasts"]["check"]
            choice = ledger.propose(view, decision_for(view, "script"), now)
            receipt = ledger.settle(choice["id"], now)
            assert receipt["status"] == "applied" and receipt["action"] in ("check", "rest")
            checked = receipt["action"] == "check"
            rows.append(dict(visit=version, actual=found, check=checked, p=round(forecast["p_found"], 5),
                             feedback=len(forecast["feedback"]), skipped=forecast.get("skipped"),
                             error=receipt.get("prediction_error"),
                             cost=CHECK_COST if checked else MISSED_FOUND_COST*found))
    return rows


def experiment():
    report = {}
    for name, rates in (("absent", [0.]*32), ("return", [0.]*12+[1.]*20),
                        ("intermittent", [.1]*12+[.9]*10+[.1]*10), ("random", [.5]*32)):
        groups = {arm: [] for arm in ARMS}
        for seed in range(730, 731 if name in ("absent", "return") else 746):
            rng = random.Random(seed)
            outcomes = [rng.random() < rate for rate in rates]
            for arm in ARMS:
                rows = replay(outcomes, arm)
                groups[arm].append(dict(seed=seed, cost=sum(r["cost"] for r in rows),
                                        checks=sum(r["check"] for r in rows),
                                        missed=sum(r["actual"] and not r["check"] for r in rows)))
                if name == "return" and arm == "drift":
                    report["return_trace"] = rows
        report[name] = {a: dict(mean_cost=mean(r["cost"] for r in g),
                                mean_checks=mean(r["checks"] for r in g), runs=g) for a,g in groups.items()}
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
