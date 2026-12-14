import unittest

import numpy as np

from notice_capture import schedule, stimuli
from notice_readout_replay import words
from visual_shape import dense, ShapedReadout, LIMIT


class ShapeTests(unittest.TestCase):
    def test_motion_with_sparse_neighbor(self):
        mask = np.zeros((78, 200), bool)
        mask[12:74, 5:193] = True
        mask[:13, 12:14] = True
        self.assertEqual(dense(mask), (5, 12, 193, 74))

    def test_size_limit_and_fresh_part(self):
        image = np.zeros((512, 800, 3), np.uint8)
        model = ShapedReadout()
        model.read(0, image, lambda: True, self.fail)
        for t, y in [(.35, 11), (.70, 75)]:
            image[y:y+64, 100:450] = 240
            patch = model.read(t, image, lambda: True, lambda pixels: pixels)
            self.assertEqual(patch.shape, (64, 350, 3))
            self.assertLessEqual(patch.size//3, LIMIT)
            self.assertTrue((patch == 240).all())
        model.read(1., image, lambda: False, self.fail)
        self.assertIsNone(model.attention.previous)

    def test_languages_and_existing_workload(self):
        self.assertEqual(words("提醒：今天 12 点"), ["提", "醒", "今", "天", "12", "点"])
        self.assertEqual(words("One more thing..."), ["one", "more", "thing"])
        self.assertEqual(list(schedule(719, 4)), list(stimuli(719, 4, "original")))
        for lang in ("en", "zh"):
            self.assertEqual(len(list(stimuli(719, 12, lang))), 24)
