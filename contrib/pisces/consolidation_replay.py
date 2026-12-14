"""Hold recent observations fixed while changing the older empirical prior."""

from contextlib import closing
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile

from cognition import decision_for
from ledger import Ledger, encode
from prediction import FOUND, MISSING, consolidated, action_costs, CHECK_COST, MISSED_FOUND_COST
from prediction_replay import NOW, seed, event


def paired(path, older, recent, truth):
    history = older + recent
    db = Ledger(path)
    with closing(db.db):
        version = seed(db, history, label="shared")
    db = Ledger(path, predictor="consolidated", policy="value")
    with closing(db.db):
        view = db.snapshot("timer", NOW)
        db.ingest(event("lookup", "sealed", dict(expected_version=version, found=truth), version=version))
        if view != db.snapshot("timer", NOW):
            raise RuntimeError("hidden observation changed the view")
        frame = {key: value for key, value in view.items() if key != "forecasts"}
        rows = db.drift_history(view["target"]["subject"], "heldout", NOW)
        full = view["forecasts"]["check"]
        reduced = consolidated(rows, use_summary=False)
        without = dict(view, forecasts={**view["forecasts"], "check": reduced})
        baseline = decision_for(without, "script")["action"]
        proposal = db.propose(view, decision_for(view, "script"), NOW)
        receipt = db.settle(proposal["id"], NOW)
        return dict(frame=hashlib.sha256(encode(frame).encode()).hexdigest(),
                    summary=full.get("summary"), p=full["p_found"], recent_p=reduced["p_found"],
                    same_refs=full["feedback"] == reduced["feedback"], action=receipt["action"],
                    status=receipt["status"], recent_action=baseline, truth=truth)


def sweep():
    counts = dict(pairs=0, changed=0, stable=[0,0], reversal=[0,0])
    for base, suffix in product((0,1), product((0,1), repeat=8)):
        rows = [(str(i), FOUND if hit else MISSING)
                for i, hit in enumerate(suffix+(base,)*24)]
        counts["pairs"] += 1
        choices = []
        for i in (0,1):
            costs = action_costs({"check": consolidated(rows, use_summary=bool(i))})
            action = min(costs, key=costs.get)
            choices.append(action)
            for label, outcome in (("stable", base), ("reversal", 1-base)):
                counts[label][i] += CHECK_COST if action == "check" else MISSED_FOUND_COST*outcome
        counts["changed"] += choices[0] != choices[1]
    return counts


def study():
    with tempfile.TemporaryDirectory() as directory:
        recent = [False,False,False,True]*2
        tests = {"frequent": ([True]*24, recent, True),
                 "rare": ([False]*24, recent, False),
                 "reversal": ([False]*24, recent, True),
                 "corrected": ([True]*24, [False]*8, False),
                 "aged_out": ([True]*24+[False]*56, recent, False),
                 "no_prior": ([], recent, False)}
        return dict(cases={k: paired(Path(directory)/k, *v) for k,v in tests.items()}, sweep=sweep())


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
