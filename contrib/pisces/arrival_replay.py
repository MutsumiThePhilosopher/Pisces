"""Matched simulated calendar traces, including delayed and missing reports."""

from collections import Counter
from contextlib import closing
import json
from random import Random
from statistics import mean

from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event
from timing import COVERED, REVIEW_OFFSETS

PRACTICE = [(0, lag) if lag is not None else None for lag in (8, 11, None, 12, 9, None)]
REGIMES = {"immediate": (0, 0), "routine_sync": (1, 1), "slower_sync": (2, 2),
           "sync_starts": (0, 1), "sync_stops": (1, 0)}
SEED = 491807
TRIALS = 160


def register(db, history, *, start=NOW, late_registration=0, clock=True):
    def send(packet, lag=0):
        return db.ingest(packet, received_at=packet["at"] + lag if clock else None)

    send(event("grant", "check-grant", dict(action="check", allowed=True), at=start-2000))
    send(event("health", "online", dict(healthy=True), at=start-2000))
    for version, delivery in enumerate(history, 1):
        due = start - 120 * (len(history) - version + 1)
        send(event("expectation", f"old-{version}", dict(label="Reply", due=due), version=version, at=due-30))
        if delivery is not None:
            source, lag = delivery
            send(event("confirmation", f"response-{version}", dict(expected_version=version),
                       version=version, at=due+source), lag)
    version = len(history) + 1
    send(event("expectation", "current", dict(label="Reply", due=start), version=version, at=start-30),
         late_registration)
    return version


def replay(mode, history, delivery):
    db = Ledger(":memory:", timing=mode)
    with closing(db.db):
        version = register(db, history)
        when = sum(delivery) if delivery is not None else None
        at_check = None
        sent = False
        forecast = None
        for tick in REVIEW_OFFSETS:
            if when is not None and when <= tick and not sent:
                db.ingest(event("confirmation", "report", dict(expected_version=version),
                                version=version, at=NOW+delivery[0]), received_at=NOW+when)
                sent = True
            view = db.snapshot("timer", NOW + tick)
            if not tick:
                forecast = view.get("timing")
            choice = db.propose(view, decision_for(view, "script"), NOW + tick)
            receipt = db.settle(choice["id"], NOW + tick)
            if receipt["action"] == "check" and receipt["status"] == "applied":
                assert at_check is None and (when is None or tick < when)
                at_check = tick
        if when is None:
            assert at_check is not None
        return dict(received=when, checked=at_check, forecast=forecast)


def sample(rng, sync):
    if rng.random() < .30:
        return None
    # Source can report exactly on schedule, slightly ahead, or a few seconds late.
    at = rng.choice([-4, -2, 0, 0, 0, 0, 1, 3, 6])
    lo, hi = ((0, 0), (3, 12), (17, 33))[sync]
    return at, rng.randint(lo, hi)


def aggregate(trials):
    delivered = [r for r in trials if r["received"] is not None]
    missing = [r["checked"] for r in trials if r["received"] is None]
    scores = [(r["forecast"]["p_missing"] - int(r["received"] is None))**2
              for r in trials if r["forecast"] and r["forecast"]["p_missing"] is not None]
    return dict(delivered=len(delivered), checked_before_delivery=sum(r["checked"] is not None for r in delivered),
                missing=len(missing), delay_seconds=sum(missing), mean_seconds=round(mean(missing), 3),
                checks_when_missing=dict(Counter(missing)), forecasts=len(scores),
                brier_at_due=round(mean(scores), 6))


def experiment():
    practice = {k: {mode: replay(mode, PRACTICE, delivery) for mode in COVERED}
                for k, delivery in {"delayed": (0, 10), "missing": None}.items()}
    rng = Random(SEED)
    results = {}
    for key, (before, current) in REGIMES.items():
        matched = [([sample(rng, before) for _ in range(8)], sample(rng, current)) for _ in range(TRIALS)]
        runs = {mode: [replay(mode, *pair) for pair in matched] for mode in COVERED}
        differences = Counter()
        for a, b in zip(*runs.values(), strict=True):
            if a["received"] is None:
                differences["later" if a["checked"] < b["checked"] else
                            "earlier" if a["checked"] > b["checked"] else "same_missing"] += 1
            elif (a["checked"] is None) == (b["checked"] is None):
                differences["same_detection"] += 1
            else:
                differences["avoided" if b["checked"] is None else "added"] += 1
        results[key] = dict(matched=differences, **{k: aggregate(v) for k, v in runs.items()})
    return dict(practice=practice, seed=SEED, trials_per_regime=TRIALS, results=results)


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
