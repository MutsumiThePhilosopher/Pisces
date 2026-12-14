"""Compare questions and precommitted errors on a shared stream of local outcomes."""
from contextlib import closing
import json
import time

from forecast_inquiry import advance, history
from ledger import Ledger
from test_forecast_inquiry import append_checks


def replay():
    result = {}
    for name, tail in (("stable", [0, 1, 1]*4), ("shift", [1, 0, 0]*4)):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            rows = []
            for version, observation in enumerate([0, 1, 1]*8 + tail, 1):
                append_checks(db, version, [observation])
                if advance(db, int(time.time()), str(version)):
                    task = history(db)[0]
                    row = {k: task[k] for k in ("method", "state", "question")}
                    row["after"] = version
                    if task["state"] != "waiting":
                        row["original_errors"] = task["original_errors"]
                        row["trial_errors"] = task["trial_errors"]
                        row["trial_brier"] = round(task["trial_brier"], 5)
                    rows.append(row)
            result[name] = rows
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
