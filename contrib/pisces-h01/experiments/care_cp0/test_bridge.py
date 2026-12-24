import unittest
from .contracts import Observation
from .world import project
from .bridge import choose, nominations, still_current

class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.events = [Observation("r1", "person", "private", 1, "x", None)]
        self.current = project(self.events, subject="person", scope="private", now=1)
    def test_candidate_current_and_revoked(self):
        cards = nominations(self.current, allowed_refs=frozenset({"r1"}))
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["body"]["permission"], "internal_candidate_only")
        self.assertTrue(still_current(cards[0], self.current, allowed_refs={"r1"}))
        self.assertFalse(still_current(cards[0], self.current, allowed_refs=set()))
        self.assertEqual(nominations(self.current, allowed_refs=frozenset()), ())
    def test_competes_with_other_actual_native_lane(self):
        other = dict(id="high", kind="observation", scope=("private",),
                     refs=("r2",), priority=100, body="unrelated")
        result = choose(self.current, allowed_refs={"r1", "r2"},
                        other_candidates=(other,), slots=1)
        self.assertEqual(result["decisions"]["high"], "selected")
        self.assertIn("capacity", result["decisions"].values())
        self.assertFalse(choose(self.current, allowed_refs={"r1"}, slots=1,
                                bytes_budget=1)["broadcasts"])
    def test_other_scope_not_read(self):
        foreign = project(self.events, subject="other", scope="private", now=1)
        self.assertEqual(nominations(foreign, allowed_refs=frozenset({"r1"})), ())
    def test_no_time_tick_invented_gap(self):
        known = [Observation("r3", "person", "private", 1, "x", "a")]
        for now in (1, 5, 500000):
            snapshot = project(known, subject="person", scope="private", now=now)
            self.assertEqual(nominations(snapshot, allowed_refs=frozenset({"r3"})), ())
