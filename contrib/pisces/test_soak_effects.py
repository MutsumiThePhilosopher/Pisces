"""Keep sampled resource rates tied to observed, ordered effects."""

from archive_fixture import needs_fixture
from datetime import datetime, timezone
import json
from pathlib import Path
import unittest

from ledger import Ledger
from prediction_replay import event, NOW
from soak_effects import audit


def stamp(n):
    return datetime.fromtimestamp(n, timezone.utc).isoformat()


class EffectTests(unittest.TestCase):
    def setUp(self):
        ledger = Ledger(":memory:")
        self.db = ledger.db
        self.addCleanup(self.db.close)
        ledger.ingest(event("health","ok",dict(healthy=True)))
        for action in ("check","continue"):
            ledger.ingest(event("grant","allow-"+action,dict(action=action,allowed=True)))
        for i in (1,2):
            at = NOW+i*10
            ledger.ingest(event("expectation",f"soak-{i}",dict(due=at+3,label="fixture"),version=i,at=at))
            ledger.ingest(event("lookup",f"world-{i}",dict(expected_version=i,found=i==1),version=i,at=at))
            for action in (["check"] if i==1 else ["check","continue"]):
                when = at+3+int(action=="continue")
                view = ledger.snapshot("timer",when)
                candidate = ledger.propose(view,dict(action=action,model="script",reason="test"),when)
                self.assertEqual(ledger.settle(candidate["id"],when)["status"],"applied")
        self.sample = dict(start_utc=stamp(NOW), last_sample_utc=stamp(NOW+30), exercise_count=2,
                           finished_exercises=2, receipts=3, effect_count=3, epoch=1,
                           sampled_process_cpu_seconds=6)

    def test_valid(self):
        row = audit(self.db,self.sample)
        self.assertEqual(row["due_to_completion_seconds"],[0,1])
        self.assertEqual(row["sampled_cpu_seconds_per_effect"],2)
        self.assertEqual(row["sampled_cpu_seconds_per_verified_exercise"],3)

    def test_missing_or_late(self):
        for changes in (dict(receipts=2),dict(receipts=4),dict(effect_count=4),
                        dict(last_sample_utc=stamp(NOW+23)),dict(finished_exercises=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit(self.db,self.sample | changes)

    def test_incorrect_effect(self):
        self.db.execute("UPDATE effects SET observed='confirmation_found' WHERE expectation='soak-2'")
        with self.assertRaisesRegex(ValueError,"effect mismatch"):
            audit(self.db,self.sample)

    def test_coordinated_error(self):
        self.db.execute("UPDATE effects SET observed='confirmation_missing' WHERE expectation='soak-1'")
        self.db.execute("UPDATE receipts SET body=json_set(body,'$.observed','confirmation_missing') WHERE rowid=1")
        with self.assertRaisesRegex(ValueError,"wrong outcome"):
            audit(self.db,self.sample)

    def test_clock(self):
        self.db.execute("UPDATE receipts SET body=json_set(body,'$.at',?) WHERE rowid=1",(NOW+12,))
        with self.assertRaisesRegex(ValueError,"invalid latency"):
            audit(self.db,self.sample)

    @needs_fixture("soak-effects-first.json", "soak-effects-second.json")
    def test_archived(self):
        root = Path(__file__).with_name("evidence")
        for key in ("first","second"):
            data = json.loads((root/f"soak-effects-{key}.json").read_text())
            result = data["verified"]
            self.assertEqual((result["verified_exercises"],result["verified_effects"]),(13,19))
            self.assertEqual(result["first_check_epochs"],[1,1]+[2]*11)
            self.assertEqual(data["sampled_cpu_seconds_per_finished"],
                             result["sampled_cpu_seconds_per_verified_exercise"])
            self.assertIsNone(data["energy_joules"])
