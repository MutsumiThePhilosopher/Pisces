"""Collect raw scripted ledger trials from a separately archived predictor."""

from contextlib import closing
from itertools import product

from cognition import decision_for
from ledger import Ledger, encode
from prediction_replay import NOW, seed, event


def collect():
    for base, suffix in product(range(2), range(256)):
        history = [bool(base)]*24 + [bit == "1" for bit in f"{suffix:08b}"]
        original = Ledger(":memory:")
        with closing(original.db):
            version = seed(original, history, label="shared")
            past = [list(row) for row in original.db.execute(
                "SELECT candidate,observed FROM effects ORDER BY rowid")]
            for arm, scenario in product(("experience","consolidated"), ("stable","reversal")):
                db = Ledger(":memory:", predictor=arm, policy="value")
                with closing(db.db):
                    original.db.backup(db.db)
                    view = db.snapshot("timer", NOW)
                    proposal = db.propose(view, decision_for(view, "script"), NOW)
                    # Reveal the answer only after recording the prediction.
                    truth = bool(base) == (scenario == "stable")
                    db.ingest(event("lookup", "sealed", dict(expected_version=version, found=truth), version=version))
                    receipt = db.settle(proposal["id"], NOW)
                    effects = [list(row) for row in db.db.execute(
                        "SELECT candidate,action,observed FROM effects WHERE expectation='heldout'")]
                    frame = {k:v for k,v in view.items() if k != "forecasts"}
                    yield dict(base=base, suffix=suffix, arm=arm, scenario=scenario,
                               past=past, frame=frame, proposal=proposal, receipt=receipt, effects=effects)


if __name__ == "__main__":
    for trial in collect():
        print(encode(trial))
