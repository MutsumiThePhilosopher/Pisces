"""Inject missing or inconsistent evidence in isolated copies of a local trial."""

from contextlib import closing
import json
import time

from forecast_inquiry import advance, plan
from ledger import Ledger
from test_forecast_inquiry import append_checks


def case(fault):
    db = Ledger(":memory:")
    with closing(db.db):
        db.idle_choice = True
        append_checks(db,1,[1]*6)
        if not advance(db,int(time.time()),"discover"):
            raise RuntimeError("no question")
        append_checks(db,7,[1,1,1,1,0,1])
        key = db.db.execute("SELECT candidate FROM effects WHERE expectation='source-expectation-11'").fetchone()[0]
        seq, body = db.db.execute("""SELECT seq,body FROM audit WHERE kind='prediction'
            AND json_extract(body,'$.id')=?""",(key,)).fetchone()
        with db.db:
            if fault in ("missing","late"):
                db.db.execute("DELETE FROM audit WHERE seq=?",(seq,))
            if fault in ("late","duplicate"):
                db.audit("prediction",**json.loads(body))
            if fault in ("edited","coordinated"):
                altered = json.loads(body)
                altered["trial"]["p_found"] = 0.
                db.db.execute("UPDATE candidates SET body=? WHERE id=?",(json.dumps(altered),key))
                if fault == "coordinated":
                    db.db.execute("UPDATE audit SET body=? WHERE seq=?",(json.dumps(altered),seq))
                    db.db.execute("UPDATE receipts SET body=json_set(body,'$.trial_brier',0.0) WHERE id=?",(key,))
                    db.db.execute("""UPDATE audit SET body=(SELECT body FROM receipts WHERE id=?)
                        WHERE kind='receipt' AND json_extract(body,'$.candidate')=?""",(key,key))
            if fault == "score":
                db.db.execute("UPDATE receipts SET body=json_set(body,'$.trial_brier',0.0) WHERE id=?",(key,))
        outcome = plan(db,int(time.time()))
        return {k:outcome[k] for k in ("state","trial_brier","baseline_brier","surprises","followup",
                                       "trial_errors","original_errors") if k in outcome}


def study():
    return {k:case(k) for k in ("clean","missing","late","duplicate","edited","coordinated","score")}


if __name__ == "__main__":
    print(json.dumps(study(),indent=2))
