"""The read view exposes the difference between observation and completion."""
import unittest

from pisces_h01.continuity.activity import describe


class ActivityCoverage(unittest.TestCase):
    def test_item_scope_does_not_follow_most_recent_work_item(self):
        stored = {"kind": "shelf_pages", "passage": {"text": "source"}}
        first = "terminal-action-1"
        second = "terminal-action-2"
        rows = [(stored, first, ("paired",), True),
                ({"kind": "work_read"}, second, ("paired",), False)]
        out = describe(rows)
        item, other = out["recent"]
        self.assertEqual(item["presentation"], "source_excerpt")
        self.assertEqual(other["presentation"], "receipt_only")
        self.assertEqual(item["work_state"], "in_progress")
        self.assertEqual(other["work_state"], "not_active")
        self.assertEqual([item["observation_ref"], other["observation_ref"]], [first, second])
        self.assertNotIn("observation_ref", stored)
        self.assertNotIn("domains", item)


class TopicEvidence(unittest.TestCase):
    def test_older_topical_excerpt_outweighs_unrelated_recent_receipt(self):
        from pisces_h01.continuity.activity import order_relevant
        recent = ({"kind": "writing", "writing": {"text": "banana tax"}}, "new", (), True)
        old = ({"book": "彩虹光学", "passage": {"text": "水滴半径"}}, "old", (), False)
        self.assertEqual(order_relevant([recent, old], "那份彩虹光学说了什么", 1), [old])
        self.assertEqual(order_relevant([recent, old], "木材", 1), [recent])
        self.assertEqual(order_relevant([recent, old], "", 1), [recent])
