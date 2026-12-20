import json
import unittest

from framing import pack


class FrameTest(unittest.TestCase):
    def test_utf8_budget_never_splits_a_group_or_leaves_an_optional_orphan(self):
        pair = dict(id="pair", parent=None, cards=["主张", "反证"])
        extra = dict(id="extra", parent="pair", cards=["旁证"])
        loose = dict(id="loose", parent=None, cards=["小"])
        layers = dict(workset=["固定任务"], focus=["局部"], broadcast=[pair])
        full = pack(layers, byte_cap=4096)
        cap = len(full.wire) - 1
        clipped = pack(dict(layers, broadcast=[pair, extra, loose]), byte_cap=cap)
        self.assertLessEqual(len(clipped.wire), cap)
        self.assertEqual(clipped.groups, ("loose",))
        self.assertEqual([json.loads(row)[0] for row in clipped.wire.splitlines()],
                         ["workset", "focus", "broadcast"])
        exact = pack(layers, byte_cap=len(full.wire))
        self.assertEqual(exact, full)

    def test_only_workset_edits_change_the_stable_prefix(self):
        one = dict(workset=[dict(revision=1, content="固定任务")], focus=["左"], broadcast=[])
        base = pack(one, byte_cap=1000)
        right = pack(dict(one, focus=["右"]), byte_cap=1000)
        self.assertEqual(base.prefix_hash, right.prefix_hash)
        self.assertTrue(right.wire.startswith(base.prefix))
        self.assertNotEqual(base.wire, right.wire)
        edit = pack(dict(one, workset=[dict(revision=2, content="固定任务")]), byte_cap=1000)
        self.assertNotEqual(base.prefix_hash, edit.prefix_hash)
