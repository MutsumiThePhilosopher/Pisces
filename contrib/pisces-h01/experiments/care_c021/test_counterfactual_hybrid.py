import unittest
from .contracts import Episode,Case
from .partition import train,missing_discriminators
from .counterfactual import propose as old
from .counterfactual_hybrid import propose

class Hybrid(unittest.TestCase):
    def test_actual_constant_rule_pair_preserved(self):
        # Independently authored evidence: b changes consequence based on
        # constant token, a unrelated. Train on full seen cells.
        hist=tuple(Episode(f"r{i}-{j}","s",(("a",f"x{i}"),("b",f"y{j}")),"g",j==0)
                   for i in range(8) for j in range(3))
        m=train(hist,"s")
        c=Case("s",(("a","x1"),),"g",("current",))
        self.assertTrue(missing_discriminators(m,c))
        self.assertFalse(old(m,c))
        result=propose(m,c)
        self.assertEqual(result[0].kind,"historical")
        self.assertEqual(result[0].key,"b")
        self.assertEqual(set(result[0].predictions),{"clear","obstacle"})
        # Unknown unrelated key and novel object without transferable pair are
        # still not evidence of a useful question.
        self.assertFalse(propose(m,Case("s",(("b","y0"),),"g",("current",))))
        self.assertFalse(propose(m,Case("s",(("a","new"),),"g",("current",))))
