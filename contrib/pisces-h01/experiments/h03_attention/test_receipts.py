import copy
from pathlib import Path
import tempfile
import unittest

from receipts import Receipts, Stale
from shadow import project, select
from test_shadow import card, unit


class ReceiptsTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path=Path(t.name)/"shadow.sqlite"
        self.r=Receipts(self.path)
        self.addCleanup(self.r.close)
        a,b,c=card("a","r1"),card("b","r2"),card("c","r3",("private",))
        self.live=dict(r1=1,r2=1,r3=1)
        self.d=select([a,b,c],[unit("core",[a,b]),unit("private",[c],scope=("private",))],
                      self.live,slots=3,byte_cap=1000)
        self.r.put("scope-a",1,self.d)
        self.v=project(self.d,["synthetic"],self.live)

    def ack(self,reader,**kw):
        args=dict(authorized=["synthetic"],live=self.live,observed=self.v)
        args.update(kw)
        return self.r.acknowledge("scope-a",1,self.d,reader,**args)

    def test_selected_alone_is_not_presented(self):
        self.assertEqual(self.r.readers("scope-a",1),())

    def test_two_consumers_same_decision_duplicate_idempotent_after_restart(self):
        t,new=self.ack("terra")
        self.assertTrue(new)
        self.assertNotEqual(t,self.ack("flash")[0])
        second=Receipts(self.path)
        try:
            self.assertEqual(second.acknowledge("scope-a",1,self.d,"terra",authorized=["synthetic"],
                                                live=self.live,observed=self.v),(t,False))
            self.assertEqual(second.readers("scope-a",1),("flash","terra"))
        finally:
            second.close()

    def test_payload_and_cross_scope_receipt_rejected(self):
        changed=copy.deepcopy(self.v)
        changed[0]["cards"][0]["body"]["text"]="different"
        for proof in (changed, project(self.d,["private"],self.live)):
            with self.assertRaises(Stale):
                self.ack("terra",observed=proof)
        self.assertEqual(self.r.readers("scope-a",1),())

    def test_revoked_or_new_decision_reject_old_receipt(self):
        with self.assertRaises(Stale):
            self.ack("terra",live=dict(self.live,r2=2))
        self.r.put("scope-a",2,self.d)
        with self.assertRaises(Stale):
            self.ack("terra")
        self.assertEqual(self.r.readers("scope-a",1),())
