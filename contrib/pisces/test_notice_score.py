"""An update must cause a visible new change, regardless of ID or number of frames."""
import unittest
import numpy as np

from notice_capture import schedule
from notice_score import activity, score


class ScoreTests(unittest.TestCase):
    def test_bursts(self):
        for seed in (7109, 8017, 9067):
            stream = list(schedule(seed, 20))
            self.assertEqual(len(stream), 40)
            self.assertEqual(sum(t[2] == "counter" for t in stream), 10)
            self.assertTrue(all(a[0] < b[0] for a, b in zip(stream, stream[1:])))

    def test_changed_cell_inside(self):
        blank = np.zeros((70, 72, 3), np.uint8)
        image = blank.copy()
        image[24, 20:44] = 255
        self.assertEqual(activity(blank, image, [[18, 20, 14, 5]]), {(0, 0)})
        self.assertEqual(activity(blank, image, [[33, 20, 8, 12]]), {(0, 1)})
        self.assertEqual(activity(blank, image, [[33, 25, 8, 12]]), set())
        self.assertEqual(activity(blank, blank, [[18, 20, 14, 5]]), set())

    def test_replacement_miss_close_and_excess(self):
        events = [dict(t=.10, ack=.15, kind="start"), dict(t=.55, ack=.59, kind="replace"),
                  dict(t=4., ack=4.05, kind="start")]
        a, b = {(0, 1)}, set()
        rows = [(0, b, b), (.17, a, b), (.33, a, b), (.58, a, b), (.69, a, b),
                (1., b, b), (3., b, a), (4.3, b, b), (5., a, b), (6., b, b)]
        choices = [None, [0, 1], [0, 1], [0, 1], [0, 1], None, [0, 1], [0, 1], [0, 1], None]
        result = score(events, rows, choices)
        self.assertEqual(result["hits"], {"start": 1, "replace": 1})
        self.assertEqual(result["unmatched"], dict(background=1, other_visible=3, disappearance=1))
        self.assertEqual(result["missed"], [2])
        self.assertEqual(result["observable"], {"start": 1, "replace": 1})
        self.assertEqual(result["median_ms"], 105)
