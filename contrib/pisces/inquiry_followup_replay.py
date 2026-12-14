"""Inspect prospective follow-ups after new evidence and a controller restart."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import time

from forecast_inquiry import advance, history, plan
from ledger import Ledger
from test_forecast_inquiry import append_checks


def trial(path, first, second, extra=(), disabled=False):
    db = Ledger(path)
    with closing(db.db):
        db.idle_choice = True
        append_checks(db, 1, [1]*6)
        if not advance(db, int(time.time()), "discover"):
            raise RuntimeError("no initial question")
        append_checks(db, 7, first + list(extra))
        if not advance(db, int(time.time()), "review"):
            raise RuntimeError("no review")
        review, original = history(db)
        if not review.get("followup"):
            return dict(first=review["state"], followup=False)
    db = Ledger(path)
    with closing(db.db):
        db.idle_choice = not disabled
        start = 13+len(extra)
        append_checks(db, start, second[:5])
        if plan(db, int(time.time())) is not None:
            raise RuntimeError("premature review")
        append_checks(db, start+5, second[5:])
        db.idle_choice = True
        if not advance(db, int(time.time()), "finish"):
            raise RuntimeError("no follow-up result")
        final = history(db)[0]
        chain = [db.candidate(key).get("trial") for key in final["refs"]]
        if (set(final["refs"]) & set(review["refs"]+original["refs"])
                or final["origin"] != review["trigger"] or final["discovery"] != original["trigger"]
                or final["method"] != original["method"] or plan(db, int(time.time())) is not None):
            raise RuntimeError("invalid inquiry lineage")
        return dict(first=review["state"], followup=True, skipped=review["skipped"], final=final["state"],
                    probabilities=[round(t["p_found"],5) if t else None for t in chain],
                    actual=second, brier=final["trial_brier"], continued=bool(final.get("followup")))


def study():
    yes, no, mixed = [1]*6, [0]*6, [1,0,0,0,0,0]
    cases = dict(stable=(yes,yes), reversal=(yes,no), abandon=(no,yes), delayed=(yes,yes,[1,0]),
                 unresolved=(mixed,no), improved=(mixed,yes), missing=(yes,yes,[],True))
    with tempfile.TemporaryDirectory() as root:
        return {key:trial(Path(root)/key, *args) for key,args in cases.items()}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
