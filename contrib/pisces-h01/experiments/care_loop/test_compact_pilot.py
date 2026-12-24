import unittest
from dataclasses import replace
from . import test_pilot
from .compact_pilot import compact_pulse

class CompactPilot(unittest.TestCase):
    def base(self):
        b=test_pilot.Pilot();b.setUp()
        refs=tuple(f"historical-{i:03d}-"+("a"*46) for i in range(101))
        o=replace(b.o,refs=refs)
        a=replace(b.auth,refs=frozenset(refs))
        return b,o,a
    def test_original_capacity_real_effect_compact(self):
        b,o,a=self.base()
        board,result=b.step(opportunity=o,authority=a)
        self.assertIsNone(result);self.assertIn("capacity",board["decisions"].values())
        self.assertFalse(b.env.effects)
        b,o,a=self.base()
        board,result=compact_pulse(o,b.aff,b.events,b.actions,a,b.env,now=5)
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(len(b.env.effects),1)
        self.assertEqual(set(b.actions[0].refs),set(o.refs))
        self.assertEqual(len(b.actions[0].refs),101)
        self.assertTrue(all(x.startswith("~") for group in board["broadcasts"] for card in group["cards"] for x in card["refs"]))
    def test_withdrawn_full_reference_no_effect(self):
        b,o,a=self.base()
        a=replace(a,refs=a.refs-{o.refs[0]})
        board,result=compact_pulse(o,b.aff,b.events,b.actions,a,b.env,now=5)
        self.assertIsNone(result);self.assertFalse(b.env.effects)
