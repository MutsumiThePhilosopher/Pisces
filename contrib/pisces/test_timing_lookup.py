"""Hidden workbench responses must not be read ahead under clock rollback."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from cognition import decision_for
from ledger import Ledger
from timing_replay import NOW, MISSING_HISTORY, event, seed


def attempt(db, now):
    view = db.snapshot("timer", now)
    choice = db.propose(view, decision_for(view, "script"), now)
    receipt = db.settle(choice["id"], now)
    return {k: receipt.get(k) for k in ("action", "status", "reason", "observed")}


def trial(found, offset):
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/"state.db"
        db = Ledger(path, timing="coverage")
        with closing(db.db):
            v = seed(db, MISSING_HISTORY, due=NOW-15)
            db.ingest(event("grant", "backup", dict(action="continue", allowed=True)))
            before = db.snapshot("timer", NOW)
            deadline = db.next_deadline(NOW)
            db.ingest(event("lookup", "hidden", dict(expected_version=v, found=found), at=NOW+offset))
            assert before == db.snapshot("timer", NOW) and deadline == db.next_deadline(NOW)
            first = attempt(db, NOW)
            effects = len(db.status()["effects"])
        db = Ledger(path, timing="coverage")
        with closing(db.db):
            options = db.snapshot("startup", NOW+1)["options"]
            later = attempt(db, NOW+15)
            return dict(first=first, effects_before=effects, options_after_restart=options,
                        later=later, effects_after=len(db.status()["effects"]))


def study():
    return {f"{found}-{offset}": trial(found, offset) for found in (True, False) for offset in (0, 15)}


class HiddenLookup(unittest.TestCase):
    @needs_fixture("timing-lookup.json")
    def test_reopen(self):
        rows = study()
        for found in (True, False):
            expected = "confirmation_found" if found else "confirmation_missing"
            current, future = rows[f"{found}-0"], rows[f"{found}-15"]
            self.assertEqual(current["first"]["observed"], expected)
            self.assertEqual(future["first"]["reason"], "lookup_not_yet_visible")
            self.assertIsNone(future["first"]["observed"])
            self.assertEqual(future["effects_before"], 0)
            self.assertNotIn("continue", future["options_after_restart"])
            self.assertEqual(future["later"]["observed"], expected)
            self.assertEqual(future["effects_after"], 1)
        self.assertEqual(rows["True-15"]["first"], rows["False-15"]["first"])
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("timing-lookup.json").read_text()))

    def test_rollback_during_check(self):
        db = Ledger(":memory:", timing="coverage")
        with closing(db.db):
            v = seed(db, MISSING_HISTORY, due=NOW-15)
            db.ingest(event("lookup", "hidden", dict(expected_version=v, found=True), at=NOW+2))
            view = db.snapshot("timer", NOW+2)
            proposal = db.propose(view, decision_for(view, "script"), NOW+2)
            first = db.settle(proposal["id"], NOW+1)
            self.assertEqual(first["reason"], "lookup_not_yet_visible")
            self.assertEqual(db.settle(proposal["id"], NOW+2), first)
            self.assertFalse(db.status()["effects"])
            self.assertEqual(attempt(db, NOW+2)["observed"], "confirmation_found")

    def test_superseded_lookup(self):
        db = Ledger(":memory:", timing="coverage")
        with closing(db.db):
            v = seed(db, MISSING_HISTORY, due=NOW-15)
            db.ingest(event("lookup", "old", dict(expected_version=v, found=True), at=NOW+20))
            db.ingest(event("expectation", "next", dict(label="next", due=NOW-15), version=v+1, at=NOW-15))
            self.assertEqual(attempt(db, NOW+5)["observed"], "confirmation_missing")


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
