"""Replay an omitted receipt in one six-observation prospective block."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time

from forecast_inquiry import advance, plan
from ledger import Ledger
from test_forecast_inquiry import append_checks


def trial(path, case):
    db = Ledger(path)
    with closing(db.db):
        db.idle_choice = True
        append_checks(db, 1, [1]*6)
        if not advance(db, int(time.time()), "discover"):
            raise RuntimeError("missing discovery")
        start = 7
        if case == "followup":
            append_checks(db, 7, [1]*6)
            if not advance(db, int(time.time()), "second"):
                raise RuntimeError("missing review")
            start = 13
        subject = "other" if case == "unrelated" else "source"
        version = 1 if subject == "other" else start
        if case != "clean":
            append_checks(db, version, [0], subject=subject)
            key, = db.db.execute("SELECT candidate FROM effects ORDER BY rowid DESC LIMIT 1").fetchone()
            with db.db:
                if case == "missing_receipt":
                    db.db.execute("DELETE FROM receipts WHERE id=?", (key,))
                elif case == "future":
                    db.db.execute("UPDATE receipts SET body=json_set(body,'$.at',?) WHERE id=?",
                                  (int(time.time())+3600, key))
                else:
                    db.db.execute("DELETE FROM audit WHERE kind='receipt' AND json_extract(body,'$.candidate')=?",
                                  (key,))
            if subject == "source":
                start += 1
    db = Ledger(path)
    with closing(db.db):
        db.idle_choice = True
        append_checks(db, start, [1]*6)
        result = plan(db, int(time.time()))
        trials = db.db.execute("""SELECT count(*) FROM candidates WHERE
            json_extract(body,'$.trial') IS NOT NULL AND id IN
            (SELECT candidate FROM effects ORDER BY rowid DESC LIMIT 6)""").fetchone()[0]
        return dict(predictions=trials, state=result["state"], followup=bool(result.get("followup")),
                    scored=result.get("trial_brier") is not None,
                    effects=db.db.execute("SELECT count(*) FROM effects").fetchone()[0])


def study():
    with tempfile.TemporaryDirectory() as root:
        return {name: trial(Path(root)/name, name) for name in
                ("clean", "unrelated", "missing_audit", "missing_receipt", "future", "followup")}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
