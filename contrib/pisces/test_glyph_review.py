import unittest
from unittest.mock import Mock

import numpy as np

from glyph_review import Verify, glyphs, features
from gtk_labels import scenes


class GlyphTests(unittest.TestCase):
    def test_split_labels_do_not_repeat(self):
        train = {s[2] for s in scenes(False)}
        test = list(scenes(True))
        self.assertEqual(len(test), 720)
        distinct = {s[2] for s in test}
        self.assertEqual(len(distinct), 240)
        self.assertFalse(train & distinct)

    def test_withhold_without_anchor(self):
        model = Verify()
        answer, trials = model.inspect(np.zeros((10, 20), np.uint8), "消息", "会话")
        self.assertEqual((answer, trials), ("??", []))
        self.assertFalse(model.banks)

    def test_cost_gate_and_mismatch(self):
        r = Mock()
        r.read.return_value = ("文件", 93)
        result = Verify().read(np.zeros((64, 128, 3),np.uint8), r, below=90)
        self.assertEqual(r.read.call_count, 1)
        self.assertFalse(result["reread"])
        r.read.side_effect = [("文件", 75), ("文仵", 85)]
        result = Verify(limit=0).read(np.zeros((64, 128, 3),np.uint8), r)
        self.assertEqual(result["text"], "文?")

    def test_font_is_not_a_lookup_table_of_phrases(self):
        bank = glyphs("Sans", 12, "通知")
        self.assertEqual(bank.shape, (2,32,32))
        self.assertLess(np.dot(features(bank[0]), features(bank[1])), .98)
