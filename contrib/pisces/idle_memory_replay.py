"""Compare six idle wakes after six settled observations and no new inputs."""

from contextlib import closing
import json
import time

from attention import decision_view
from cognition import decision_for
from ledger import Ledger
from prediction_replay import event
from test_forecast_inquiry import append_checks


def prepare(ledger, groups):
    for group in range(groups):
        append_checks(ledger, 1, [1]*(6//groups), subject=f"source-{group}")


def trial(groups, mode="idle-memory", busy=None):
    db = Ledger(":memory:", attention=mode)
    with closing(db.db):
        db.idle_choice = True
        prepare(db, groups)
        now = int(time.time())
        if busy is not None:
            db.ingest(event("resource", "cpu", {"cpu_busy_pct":busy}, subject="local-host", at=now))
        trace = []
        seen = set()
        for tick in range(8):
            view = db.snapshot("timer", now+tick)
            if view["target"] or view["notes"]:
                raise RuntimeError("unexpected work")
            decision = decision_for(decision_view(view), "script")
            candidate = db.propose(view, decision, now+tick)
            receipt = db.settle(candidate["id"], now+tick)
            refs = candidate.get("recollection",{}).get("refs",[])
            if seen.intersection(refs) or receipt["status"] != "applied":
                raise RuntimeError("unexpected replay or rejection")
            seen.update(refs)
            trace.append(dict(action=receipt["action"], source=candidate["workspace"]["consumed"]["source"],
                              replayed=len(refs), units=receipt["internal_units"]))
        return dict(trace=trace, distinct_episodes=len(seen),
                    effects=db.db.execute("SELECT count(*) FROM effects").fetchone()[0])


def study():
    return {str(n): dict(ranked=trial(n), control=trial(n,"competition"), load=trial(n,busy=60))
            for n in (1,3,6)}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
