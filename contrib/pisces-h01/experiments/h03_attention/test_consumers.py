import unittest

from consumer_probe import compare, recall_links, reconcile
from shadow import select
from test_shadow import card, unit


class Consumers(unittest.TestCase):
    def setUp(self):
        a=card("a","gauge")
        b=card("b","survey")
        c=card("c","private",("private",))
        a["body"]={"variable":"level","value":2}
        b["body"]={"variable":"level","value":5}
        c["body"]={"variable":"pressure","value":11}
        self.live=dict(gauge=1,survey=1,private=1)
        self.d=select([a,b,c],[unit("core",[a,b]),unit("private",[c],scope=("private",))],
                      self.live,slots=3,byte_cap=3000)

    def test_two_subscribers_are_independently_affected_by_the_same_input(self):
        off,on,used=compare(reconcile,{"level":1},self.d,["synthetic"],self.live)
        self.assertTrue(used)
        self.assertEqual(off.state,{"level":1})
        self.assertEqual(on.state,{"level":(2,5)})
        self.assertEqual(on.consumed,(("gauge",1),("survey",1)))
        _,recall,used=compare(recall_links,{},self.d,["synthetic"],self.live)
        self.assertTrue(used)
        self.assertEqual(recall.state,{"level":(("gauge",1),("survey",1))})
        self.assertEqual(on.consumed,recall.consumed)

    def test_revision_withdraws_atomic_core_in_both_consumers(self):
        for f in (reconcile,recall_links):
            off,on,used=compare(f,{},self.d,["synthetic"],dict(self.live,survey=2))
            self.assertFalse(used)
            self.assertEqual(off,on)

    def test_no_change_does_not_count_as_use_and_private_stays_private(self):
        _,state,used=compare(reconcile,{"level":(2,5)},self.d,["synthetic"],self.live)
        self.assertFalse(used)
        self.assertNotIn("private",dict(state.consumed))
        _,state,used=compare(reconcile,{},self.d,["private"],self.live)
        self.assertTrue(used)
        self.assertEqual(state.state,{"pressure":11})
