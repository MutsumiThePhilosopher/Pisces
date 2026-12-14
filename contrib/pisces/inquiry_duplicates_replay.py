"""Inject replayed receipt audit rows without creating a second applied check."""
from contextlib import closing
import json
import time

from forecast_inquiry import advance, plan
from ledger import Ledger
from test_forecast_inquiry import append_checks


def repeat(db, number, times):
    with db.db:
        body, = db.db.execute("""SELECT r.body FROM receipts r JOIN effects e
            ON e.candidate=r.id WHERE e.expectation=?""", (f"source-expectation-{number}",)).fetchone()
        for _ in range(times):
            db.audit("receipt", **json.loads(body))


def case(name):
    db = Ledger(":memory:")
    with closing(db.db):
        db.idle_choice = True
        append_checks(db, 1, [1] * (1 if name == "single" else 6))
        if name == "single":
            repeat(db, 1, 5)
        else:
            advance(db, int(time.time()), "discovery")
            if name == "followup":
                append_checks(db, 7, [1]*6)
                advance(db, int(time.time()), "first")
                append_checks(db, 13, [1]*5)
                repeat(db, 12, 1)
            else:
                append_checks(db, 7, [1]*5)
                if name == "flood":
                    repeat(db, 1, 150)
                elif name == "stale":
                    repeat(db, 6, 1)
                elif name == "current":
                    repeat(db, 11, 1)
                elif name == "complete":
                    append_checks(db, 12, [1])
                    repeat(db, 9, 1)
        item = plan(db, int(time.time())) or {}
        refs = item.get("refs", [])
        return dict(effects=db.db.execute("SELECT count(*) FROM effects").fetchone()[0],
                    decision=item.get("state"), refs=len(refs), unique=len(set(refs)))


def replay():
    return {key: case(key) for key in ("single", "stale", "current", "flood", "followup", "complete")}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
