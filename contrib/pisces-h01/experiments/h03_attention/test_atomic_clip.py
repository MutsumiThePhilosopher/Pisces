import unittest
from itertools import combinations

from atomic_clip import admissible_prefix


class AtomicClip(unittest.TestCase):
    def test_all_small_group_pairs_match_exhaustive_maximum(self):
        ids = ("a", "b", "c", "d")
        possible = (*combinations((*ids, "absent"), 2), ("a", "b", "d"))
        for a in possible:
            for b in possible:
                for measured in range(len(ids) + 1):
                    legal = [
                        n for n in range(measured + 1)
                        if all(not set(g) & set(ids[:n]) or set(g) <= set(ids[:n])
                               for g in (a, b))
                    ]
                    self.assertEqual(admissible_prefix(ids, measured, (a, b)), max(legal))

    def test_unrelated_prefix_remains_and_group_reappears_at_exact_boundary(self):
        ids = ("unrelated", "claim", "rebuttal")
        pair = (("claim", "rebuttal"),)
        self.assertEqual(admissible_prefix(ids, 2, pair), 1)
        self.assertEqual(admissible_prefix(ids, 3, pair), 3)
        self.assertEqual(admissible_prefix(ids, 2, ()), 2)

    def test_bad_input_is_not_silently_coerced(self):
        for ids, measured, groups in [
            (("a", "a"), 1, ()), (("a",), True, ()), (("a",), 2, ()),
            (("a",), 1, ((),)),
        ]:
            with self.assertRaises(ValueError):
                admissible_prefix(ids, measured, groups)
